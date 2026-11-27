#include "graph_algorithms.h"
#include "matrix_la.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Matrix = sparseMtx<int>;
using Clock = std::chrono::steady_clock;
enum class Workload { mxm, triangles, truss };

struct Variant {
    const char* algorithm;
    bool rvv;
    mspgemmAlgorithm<int> multiply;
    Matrix output;
    int64_t triangles = 0;
    std::vector<double> samples;
};

int positive_int(std::string_view text, const char* name) {
    int n = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || n < 1)
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    return n;
}

Workload parse_workload(std::string_view name) {
    if (name == "mxm") return Workload::mxm;
    if (name == "triangles") return Workload::triangles;
    if (name == "k-truss") return Workload::truss;
    throw std::invalid_argument("unknown workload");
}

Matrix read_graph(const char* filename, const std::string& format) {
    MM_typecode type{};
    if (format == "bin") {
        std::ifstream stream(filename, std::ios::binary);
        if (!stream.read(type, sizeof(type)))
            throw std::runtime_error("cannot read binary matrix header");
    } else {
        FILE* file = std::fopen(filename, "r");
        if (!file)
            throw std::runtime_error("cannot open Matrix Market input");
        const int status = mm_read_banner(file, &type);
        std::fclose(file);
        if (status != 0)
            throw std::runtime_error("invalid Matrix Market header");
    }
    if (!mm_is_matrix(type) || !mm_is_sparse(type))
        throw std::invalid_argument("expected a sparse matrix");
    if (mm_is_real(type))
        return build_adjacency_matrix(sparseMtx<double>(filename, format));
    if (mm_is_integer(type) || mm_is_pattern(type))
        return build_adjacency_matrix(sparseMtx<int>(filename, format));
    throw std::invalid_argument("expected a real, integer or pattern matrix");
}

void validate_graph(const Matrix& a, Workload workload) {
    if (a.m != a.n || a.m == 0)
        throw std::invalid_argument("expected a nonempty square graph matrix");
    if (a.Rst[0] != 0 || a.Rst[a.m] < 0 || static_cast<size_t>(a.Rst[a.m]) != a.nz)
        throw std::invalid_argument("invalid CSR row offsets");
    for (size_t row = 0; row < a.m; ++row) {
        if (a.Rst[row] < 0 || a.Rst[row] > a.Rst[row + 1] ||
            static_cast<size_t>(a.Rst[row + 1]) > a.nz)
            throw std::invalid_argument("invalid CSR row offsets");
        int previous = -1;
        for (int i = a.Rst[row]; i < a.Rst[row + 1]; ++i) {
            const int col = a.Col[i];
            if (col <= previous || static_cast<size_t>(col) >= a.n)
                throw std::invalid_argument("CSR columns must be in bounds, sorted and unique");
            previous = col;
        }
    }
    if (workload == Workload::mxm)
        return;
    for (size_t row = 0; row < a.m; ++row) {
        for (int i = a.Rst[row]; i < a.Rst[row + 1]; ++i) {
            const int col = a.Col[i];
            if (row == static_cast<size_t>(col) ||
                !std::binary_search(a.Col + a.Rst[col], a.Col + a.Rst[col + 1], row))
                throw std::invalid_argument("triangle and k-truss benchmarks require a symmetric loop-free graph");
        }
    }
}

double microseconds(Clock::duration elapsed) {
    return std::chrono::duration<double, std::micro>(elapsed).count();
}

void run_once(Variant& variant, Workload workload, const Matrix& a, int k) {
    switch (workload) {
    case Workload::mxm:
        variant.multiply(variant.rvv, a, a, a, variant.output);
        break;
    case Workload::triangles:
        variant.triangles = triangle_counting_test(a, variant.multiply, variant.rvv);
        break;
    case Workload::truss:
        variant.output = k_truss_test(a, k, variant.multiply, variant.rvv);
        break;
    }
}

std::string csv_quote(const std::string& text) {
    std::string quoted = "\"";
    for (char c : text) {
        if (c == '"') quoted += '"';
        quoted += c;
    }
    return quoted + '"';
}

} // namespace

extern Clock::time_point start_test, finish_test;

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 6) {
        std::cerr << "Usage: graph_benchmark <mxm|triangles|k-truss> <graph.mtx|graph.bin> [threads=1] [samples=11] [k=3]\n";
        return 2;
    }
    try {
        const Workload workload = parse_workload(argv[1]);
        const int threads = argc > 3 ? positive_int(argv[3], "threads") : 1;
        const int sample_count = argc > 4 ? positive_int(argv[4], "samples") : 11;
        const int k = argc > 5 ? positive_int(argv[5], "k") : 3;
        if (argc > 5 && (workload != Workload::truss || k < 2))
            throw std::invalid_argument("k must be at least 2 and is only accepted for k-truss");

        const std::filesystem::path path(argv[2]);
        const auto suffix = path.extension().string();
        if (suffix != ".mtx" && suffix != ".bin")
            throw std::invalid_argument("expected a .mtx or .bin input");
        const Matrix graph = read_graph(argv[2], suffix.substr(1));
        validate_graph(graph, workload);

        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        int actual_threads = 0;
#pragma omp parallel
        {
#pragma omp single
            actual_threads = omp_get_num_threads();
        }
        std::vector<Variant> variants;
        variants.push_back({"MCA", false, mspgemm_mca<int>});
        variants.push_back({"MSA", false, mspgemm_msa<int>});
#ifdef USE_RVV
        variants.push_back({"MCA", true, mspgemm_mca<int>});
        variants.push_back({"MSA", true, mspgemm_msa<int>});
#endif
        for (auto& variant : variants)
            run_once(variant, workload, graph, k);

        const auto& reference = variants.front();
        for (const auto& candidate : variants) {
            const bool matches = workload == Workload::triangles
                ? reference.triangles == candidate.triangles
                : reference.output == candidate.output;
            if (!matches)
                throw std::runtime_error(std::string(candidate.algorithm) + " differs from MCA scalar");
        }

        // Batch small MxM calls to reduce the impact of the timer's granularity.
        const int calls = workload == Workload::mxm && graph.nz < 100 ? 1000 : 1;
        for (int sample = 0; sample < sample_count; ++sample) {
            for (size_t i = 0; i < variants.size(); ++i) {
                auto& variant = variants[(i + sample) % variants.size()];
                const auto begin = Clock::now();
                for (int call = 0; call < calls; ++call)
                    run_once(variant, workload, graph, k);
                const double elapsed = workload == Workload::mxm
                    ? microseconds(Clock::now() - begin) / calls
                    : microseconds(finish_test - start_test);
                variant.samples.push_back(elapsed);
            }
        }

        std::cout << "graph,workload,k,algorithm,implementation,threads,vertices,entries,samples,calls_per_sample,median_us,min_us\n";
        for (auto& variant : variants) {
            auto& measurements = variant.samples;
            std::sort(measurements.begin(), measurements.end());
            const double median = (measurements[(measurements.size()-1)/2] + measurements[measurements.size()/2]) / 2;
            std::cout << csv_quote(path.stem().string()) << ',' << argv[1] << ',';
            if (workload == Workload::truss) std::cout << k;
            std::cout << ',' << variant.algorithm << ',' << (variant.rvv ? "rvv" : "scalar")
                      << ',' << actual_threads << ',' << graph.m << ',' << graph.nz
                      << ',' << sample_count << ',' << calls << ',' << std::setprecision(9)
                      << median << ',' << measurements.front() << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
    } catch (const char* error) {
        std::cerr << "Benchmark failed: " << error << '\n';
    }
    return 1;
}

