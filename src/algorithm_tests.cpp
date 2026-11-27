#include "graph_algorithms.h"
#include "matrix_la.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Row = std::vector<std::pair<int, int>>;

sparseMtx<int> make_matrix(const std::vector<Row>& rows, size_t columns) {
    size_t nonzeros = 0;
    for (const Row& row : rows)
        nonzeros += row.size();

    sparseMtx<int> matrix(rows.size(), columns, nonzeros);
    size_t pos = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        matrix.Rst[i] = static_cast<int>(pos);
        for (const auto& entry : rows[i]) {
            matrix.Col[pos] = entry.first;
            matrix.Val[pos] = entry.second;
            ++pos;
        }
    }
    matrix.Rst[rows.size()] = static_cast<int>(pos);
    return matrix;
}

sparseMtx<int> make_undirected_graph(
    size_t vertex_count, const std::vector<std::pair<int, int>>& edges) {
    std::vector<Row> rows(vertex_count);
    for (const auto& edge : edges) {
        rows[edge.first].emplace_back(edge.second, 1);
        rows[edge.second].emplace_back(edge.first, 1);
    }
    for (Row& row : rows)
        std::sort(row.begin(), row.end());
    return make_matrix(rows, vertex_count);
}

struct Algorithm {
    const char* name;
    mspgemmAlgorithm<int> multiply;
};

const std::vector<Algorithm>& algorithms() {
    static const std::vector<Algorithm> entries = {
        {"MCA", mspgemm_mca<int>},
        {"MSA", mspgemm_msa<int>},
        {"heap", mspgemm_heap<int>}
    };
    return entries;
}

template <typename Check>
void for_each_mode(const Algorithm& algorithm, Check check) {
    check(algorithm, false);
    check(algorithm, true);
}

void test_masked_multiplication_with_empty_rows() {
    const sparseMtx<int> a = make_matrix({
        {{1, 2}, {2, 3}},
        {},
        {}
    }, 3);
    const sparseMtx<int> b = make_matrix({
        {},
        {{0, 7}, {2, 11}},
        {}
    }, 3);
    const sparseMtx<int> mask = make_matrix({
        {{0, 0}, {1, 0}, {2, 0}},
        {},
        {{0, 0}}
    }, 3);
    const sparseMtx<int> expected = make_matrix({
        {{0, 14}, {1, 0}, {2, 22}},
        {},
        {{0, 0}}
    }, 3);

    for (const Algorithm& algorithm : algorithms()) {
        for_each_mode(algorithm, [&](const Algorithm& alg, bool vectorized) {
            sparseMtx<int> actual;
            alg.multiply(vectorized, a, b, mask, actual);
            if (!(actual == expected))
                throw std::runtime_error(std::string(alg.name) +
                    " masked multiplication failed with empty CSR rows");
        });
    }
}

void test_masked_multiplication_wide_rows() {
    const auto a = make_matrix({{{0, 2}, {1, -1}}}, 2);
    std::vector<Row> b_rows(2), mask_rows(1), expected_rows(1);
    for (int col = 0; col < 260; ++col) {
        b_rows[1].emplace_back(col, 3);
        if (col % 2 == 0) {
            const bool from_short_row = col == 64 || col == 258;
            if (from_short_row)
                b_rows[0].emplace_back(col, 4);
            mask_rows[0].emplace_back(col, 0);
            expected_rows[0].emplace_back(col, from_short_row ? 5 : -3);
        }
    }
    const auto b = make_matrix(b_rows, 260);
    const auto mask = make_matrix(mask_rows, 260);
    const auto expected = make_matrix(expected_rows, 260);
    for (const Algorithm& algorithm : algorithms()) {
        for_each_mode(algorithm, [&](const Algorithm& alg, bool vectorized) {
            sparseMtx<int> actual;
            for (int pass = 0; pass < 2; ++pass) {
                alg.multiply(vectorized, a, b, mask, actual);
                if (!(actual == expected))
                    throw std::runtime_error(std::string(alg.name) +
                        " masked multiplication failed with wide CSR rows");
            }
        });
    }
}

void test_masked_multiplication_output_contract() {
    const auto a = make_matrix({{{0, 2}}}, 1);
    const auto b = make_matrix({{{1, 3}}}, 2);
    const auto mask = make_matrix({{{0, 0}, {1, 0}}}, 2);
    const auto expected = make_matrix({{{0, 0}, {1, 6}}}, 2);
    const auto empty_mask = make_matrix({{}}, 2);
    const auto empty_left = make_matrix({}, 1);
    const auto empty_result = make_matrix({}, 2);
    const auto bad_a = make_matrix({{{0, 2}}}, 2);
    const auto bad_b = make_matrix({{{0, 1}}, {}}, 2);
    const auto bad_mask_rows = make_matrix({}, 2);
    const auto bad_mask_columns = make_matrix({{{0, 0}}}, 1);

    for (const Algorithm& algorithm : algorithms()) {
        if (std::string(algorithm.name) == "heap")
            continue;
        for_each_mode(algorithm, [&](const Algorithm& alg, bool vectorized) {
            auto actual = a;
            alg.multiply(vectorized, actual, b, mask, actual);
            if (!(actual == expected))
                throw std::runtime_error(std::string(alg.name) + " failed with aliased A");
            actual = b;
            alg.multiply(vectorized, a, actual, mask, actual);
            if (!(actual == expected))
                throw std::runtime_error(std::string(alg.name) + " failed with aliased B");
            actual = mask;
            alg.multiply(vectorized, a, b, actual, actual);
            if (!(actual == expected))
                throw std::runtime_error(std::string(alg.name) + " failed with aliased mask");

            const auto expect_mismatch = [&](const auto& lhs, const auto& rhs, const auto& m) {
                bool rejected = false;
                try {
                    alg.multiply(vectorized, lhs, rhs, m, actual);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                if (!rejected || !(actual == expected))
                    throw std::runtime_error(std::string(alg.name) +
                        " failed to reject incompatible dimensions without touching C");
            };
            expect_mismatch(bad_a, b, mask);
            expect_mismatch(a, bad_b, mask);
            expect_mismatch(a, b, bad_mask_rows);
            expect_mismatch(a, b, bad_mask_columns);

            alg.multiply(vectorized, a, b, empty_mask, actual);
            if (!(actual == empty_mask))
                throw std::runtime_error(std::string(alg.name) + " failed with an empty mask");
            alg.multiply(vectorized, empty_left, b, empty_result, actual);
            if (!(actual == empty_result))
                throw std::runtime_error(std::string(alg.name) + " failed with zero output rows");
        });
    }
}

void test_triangle_count_and_k_truss() {
    const sparseMtx<int> graph = make_undirected_graph(
        5, {{0, 1}, {0, 2}, {1, 2}, {2, 3}});
    const sparseMtx<int> expected_k3 = make_undirected_graph(
        5, {{0, 1}, {0, 2}, {1, 2}});

    for (const Algorithm& algorithm : algorithms()) {
        for_each_mode(algorithm, [&](const Algorithm& alg, bool vectorized) {
            const int64_t triangles =
                triangle_counting_test(graph, alg.multiply, vectorized);
            if (triangles != 1)
                throw std::runtime_error(std::string(alg.name) +
                    " triangle count should be 1");

            const sparseMtx<int> truss =
                k_truss_test(graph, 3, alg.multiply, vectorized);
            if (!(truss == expected_k3))
                throw std::runtime_error(std::string(alg.name) +
                    " 3-truss result did not match the expected triangle");
        });
    }
}

void test_k_truss_cascade() {
    const auto graph = make_undirected_graph(4, {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}});
    const auto empty = make_matrix({{}, {}, {}, {}}, 4);
    for (const Algorithm& algorithm : algorithms()) {
        for_each_mode(algorithm, [&](const Algorithm& alg, bool vectorized) {
            if (triangle_counting_test(graph, alg.multiply, vectorized) != 2 ||
                !(k_truss_test(graph, 3, alg.multiply, vectorized) == graph) ||
                !(k_truss_test(graph, 4, alg.multiply, vectorized) == empty))
                throw std::runtime_error(std::string(alg.name) + " failed on a cascading k-truss");
        });
    }
}

} // namespace

int main() {
    try {
        test_masked_multiplication_with_empty_rows();
        test_masked_multiplication_wide_rows();
        test_masked_multiplication_output_contract();
        test_triangle_count_and_k_truss();
        test_k_truss_cascade();
    } catch (const std::exception& error) {
        std::cerr << "Algorithm test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "All algorithm correctness tests passed\n";
    return 0;
}
