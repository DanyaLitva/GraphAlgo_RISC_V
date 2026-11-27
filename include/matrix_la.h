#pragma once

#include "matrix.h"
#include "matrix_la_scalar.h"
#include <vector>
#include <utility>
#include <typeinfo>
#include <type_traits>
#include <memory>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <algorithm>

#ifdef USE_RVV
#include <riscv_vector.h>
#endif

// declarations

template <typename T>
struct MCA {
  T* values;
  size_t  len;

  MCA(size_t n) {
    values = new T[n]();
    len = n;
  }

  ~MCA() {
    delete[] values;
  }
};

template <typename T>
struct heap_iterator {
  int b_pos;
  int b_max_pos;
  int b_col;
  T   val;

  heap_iterator() {}
  heap_iterator(int x, int y, int z, const T& val) :
    b_pos(x), b_max_pos(y), b_col(z), val(val) {
  }
  
  bool operator<(const heap_iterator<T>& other) const {
    return b_col > other.b_col;
  }
};

// MCA
template<typename T, typename U>
void _mspgemm_mca_parallel_scalar(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
void _mspgemm_mca_parallel_vectorized(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
sparseMtx<T> mspgemm_mca(bool isVectorization,
  const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M);

template<typename T, typename U>
void mspgemm_mca(bool isVectorization,
  const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

// MSA
template<typename T, typename U>
void _mspgemm_msa_parallel_scalar(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
void _mspgemm_msa_parallel_vectorized(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
void mspgemm_msa(bool isVectorization,
  const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);


// Heap
template<typename T, typename U>
void _mspgemm_heap_parallel_scalar(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
void _mspgemm_heap_parallel_vectorized(const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);

template<typename T, typename U>
sparseMtx<T> mspgemm_heap(bool isVectorization,
  const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M);

template<typename T, typename U>
void mspgemm_heap(bool isVectorization,
  const sparseMtx<T>& A,
  const sparseMtx<T>& B,
  const sparseMtx<U>& M,
  sparseMtx<T>& C);


// definitions

namespace masked_spmm_utils {

template<typename T>
void zero_result_chunk(sparseMtx<T>& C) {
  const size_t threads = omp_get_num_threads();
  const size_t tid = omp_get_thread_num();
  const size_t chunk = C.nz / threads;
  const size_t remainder = C.nz % threads;
  const size_t begin = tid * chunk + std::min(tid, remainder);
  const size_t count = chunk + (tid < remainder);
  if (count == 0)
    return;
  if constexpr (std::is_arithmetic_v<T>)
    std::memset(C.Val + begin, 0, count * sizeof(T));
  else
    std::fill_n(C.Val + begin, count, T{});
}

template<typename T, typename U>
void prepare_result(const sparseMtx<T>& A, const sparseMtx<T>& B,
                    const sparseMtx<U>& M, sparseMtx<T>& C) {
  if (A.n != B.m || M.m != A.m || M.n != B.n)
    throw std::invalid_argument("invalid dimensions for masked sparse matrix multiplication");
  C.resize_rows(M.m);
  if (C.Rst == nullptr)
    C.Rst = new int[M.m + 1];
  if (M.m == 0)
    C.Rst[0] = 0;
  else
    std::memcpy(C.Rst, M.Rst, (M.m + 1) * sizeof(int));
  C.resize_vals(M.nz);
  C.n = M.n;
  if (M.nz != 0)
    std::memcpy(C.Col, M.Col, M.nz * sizeof(int));
}

} // namespace masked_spmm_utils

// MCA. Column indices in B and M rows must be sorted and unique.
template<typename T, typename U>
void _mspgemm_mca_parallel_scalar(const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
#pragma omp parallel
  {
    masked_spmm_utils::zero_result_chunk(C);
#pragma omp barrier
#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A.m; ++i) {
      int m_row_len = M.Rst[i + 1] - M.Rst[i];
      if (m_row_len == 0)
        continue;
      int m_pos;

      for (int t = A.Rst[i]; t < A.Rst[i + 1]; ++t) {
        int k = A.Col[t];
        int b_pos = B.Rst[k];
        int b_max = B.Rst[k + 1];
        T a_val = A.Val[t];
        m_pos = M.Rst[i];
        for (int j = 0; j < m_row_len; ++j, ++m_pos) {
          while (b_pos < b_max && B.Col[b_pos] < M.Col[m_pos])
            ++b_pos;
          if (b_pos == b_max)
            break;
          if (B.Col[b_pos] == M.Col[m_pos])
            C.Val[m_pos] += a_val * B.Val[b_pos];
        }
      }

    }
  }
}

template<typename T, typename U>
void _mspgemm_mca_parallel_vectorized(const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
#ifdef USE_RVV
  const size_t A_m = A.m;
  const int *A_Rst = A.Rst;
  const int *A_Col = A.Col;
  const T *A_Val = A.Val;
  const int *B_Rst = B.Rst;
  const int *B_Col = B.Col;
  const T *B_Val = B.Val;
  const int *M_Rst = M.Rst;
  const int *M_Col = M.Col;
  T *C_Val = C.Val;

#pragma omp parallel
  {
    masked_spmm_utils::zero_result_chunk(C);
#pragma omp barrier
#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A_m; ++i) {
      int m_start = M_Rst[i];
      int m_max = M_Rst[i + 1];
      int m_row_len = m_max - m_start;
      if (m_row_len == 0)
        continue;

      int A_Rst_end = A_Rst[i + 1];
      for (int t = A_Rst[i]; t < A_Rst_end; ++t) {
        int m_pos = m_start;
        int k = A_Col[t];
        T a_val = A_Val[t];
        int b_pos = B_Rst[k];
        int b_max = B_Rst[k + 1];

        // Vectorize the longer row
        if ((b_max - b_pos) <= m_row_len) { // vectorize M row
          while (b_pos < b_max && m_pos < m_max) {
#if defined(MCA_LMUL1)
            size_t vl = __riscv_vsetvl_e32m1(m_max - m_pos);
#elif defined(MCA_LMUL2)
            size_t vl = __riscv_vsetvl_e32m2(m_max - m_pos);
#elif defined(MCA_LMUL4)
            size_t vl = __riscv_vsetvl_e32m4(m_max - m_pos);
#else
#error                                                                         \
    "MCA_LMUL1, MCA_LMUL2 or MCA_LMUL4 must be defined"
#endif
            const int block_end = m_pos + static_cast<int>(vl);
            const int last_col = M_Col[block_end - 1];
            if (B_Col[b_pos] > last_col) {
              m_pos = block_end;
              continue;
            }

#if defined(MCA_LMUL1)
            vint32m1_t v_m_cols = __riscv_vle32_v_i32m1(M_Col + m_pos, vl);
#elif defined(MCA_LMUL2)
            vint32m2_t v_m_cols = __riscv_vle32_v_i32m2(M_Col + m_pos, vl);
#elif defined(MCA_LMUL4)
            vint32m4_t v_m_cols = __riscv_vle32_v_i32m4(M_Col + m_pos, vl);
#endif
            do {
#if defined(MCA_LMUL1)
              vbool32_t v_match =
                  __riscv_vmseq_vx_i32m1_b32(v_m_cols, B_Col[b_pos], vl);
              long match_idx = __riscv_vfirst_m_b32(v_match, vl);
#elif defined(MCA_LMUL2)
              vbool16_t v_match =
                  __riscv_vmseq_vx_i32m2_b16(v_m_cols, B_Col[b_pos], vl);
              long match_idx = __riscv_vfirst_m_b16(v_match, vl);
#elif defined(MCA_LMUL4)
              vbool8_t v_match =
                  __riscv_vmseq_vx_i32m4_b8(v_m_cols, B_Col[b_pos], vl);
              long match_idx = __riscv_vfirst_m_b8(v_match, vl);
#endif
              if (match_idx >= 0)
                C_Val[m_pos + match_idx] += a_val * B_Val[b_pos];
              ++b_pos;
            } while (b_pos < b_max && B_Col[b_pos] <= last_col);
            m_pos = block_end;
          }
        } else { // vectorize B row
          while (b_pos < b_max && m_pos < m_max) {
#if defined(MCA_LMUL1)
            size_t vl = __riscv_vsetvl_e32m1(b_max - b_pos);
#elif defined(MCA_LMUL2)
            size_t vl = __riscv_vsetvl_e32m2(b_max - b_pos);
#elif defined(MCA_LMUL4)
            size_t vl = __riscv_vsetvl_e32m4(b_max - b_pos);
#else
#error                                                                         \
    "MCA_LMUL1, MCA_LMUL2 or MCA_LMUL4 must be defined"
#endif
            const int block_end = b_pos + static_cast<int>(vl);
            const int last_col = B_Col[block_end - 1];
            if (M_Col[m_pos] > last_col) {
              b_pos = block_end;
              continue;
            }

#if defined(MCA_LMUL1)
            vint32m1_t v_b_cols = __riscv_vle32_v_i32m1(B_Col + b_pos, vl);
#elif defined(MCA_LMUL2)
            vint32m2_t v_b_cols = __riscv_vle32_v_i32m2(B_Col + b_pos, vl);
#elif defined(MCA_LMUL4)
            vint32m4_t v_b_cols = __riscv_vle32_v_i32m4(B_Col + b_pos, vl);
#endif
            do {
#if defined(MCA_LMUL1)
              vbool32_t v_match =
                  __riscv_vmseq_vx_i32m1_b32(v_b_cols, M_Col[m_pos], vl);
              long match_idx = __riscv_vfirst_m_b32(v_match, vl);
#elif defined(MCA_LMUL2)
              vbool16_t v_match =
                  __riscv_vmseq_vx_i32m2_b16(v_b_cols, M_Col[m_pos], vl);
              long match_idx = __riscv_vfirst_m_b16(v_match, vl);
#elif defined(MCA_LMUL4)
              vbool8_t v_match =
                  __riscv_vmseq_vx_i32m4_b8(v_b_cols, M_Col[m_pos], vl);
              long match_idx = __riscv_vfirst_m_b8(v_match, vl);
#endif
              if (match_idx >= 0)
                C_Val[m_pos] += a_val * B_Val[b_pos + match_idx];
              ++m_pos;
            } while (m_pos < m_max && M_Col[m_pos] <= last_col);
            b_pos = block_end;
          }
        }
      }

    }
  }
#else
  _mspgemm_mca_parallel_scalar(A, B, M, C);
#endif
}

template<typename T, typename U>
void mspgemm_mca(bool isVectorization, const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
  if (&C == &A || &C == &B || static_cast<const void*>(&C) == static_cast<const void*>(&M)) {
    sparseMtx<T> result;
    mspgemm_mca(isVectorization, A, B, M, result);
    C = std::move(result);
    return;
  }

  masked_spmm_utils::prepare_result(A, B, M, C);
  if (C.nz == 0)
    return;
  if (isVectorization)
    _mspgemm_mca_parallel_vectorized(A, B, M, C);
  else
    _mspgemm_mca_parallel_scalar(A, B, M, C);
}

template<typename T, typename U>
sparseMtx<T> mspgemm_mca(bool isVectorization, const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M) {
  sparseMtx<T> result;
  mspgemm_mca(isVectorization, A, B, M, result);
  return result;
}

// MSA. The RVV accumulation requires unique column indices in each B row.
template<typename T, typename U>
void _mspgemm_msa_parallel_scalar(const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
#pragma omp parallel
  {
    auto accum = std::make_unique<T[]>(B.n);
    T *accum_ptr = accum.get();
    const T zero{};

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A.m; ++i) {
      int m_min = M.Rst[i];
      int m_max = M.Rst[i + 1];
      if (m_min == m_max)
        continue;

      for (int j = m_min; j < m_max; ++j)
        accum_ptr[M.Col[j]] = zero;

      for (int t = A.Rst[i]; t < A.Rst[i + 1]; ++t) {
        int k = A.Col[t];
        int b_pos = B.Rst[k];
        int b_max = B.Rst[k + 1];
        T a_val = A.Val[t];

        for (int j = b_pos; j < b_max; ++j)
          accum_ptr[B.Col[j]] += a_val * B.Val[j];
      }

      for (int j = m_min; j < m_max; ++j)
        C.Val[j] = accum_ptr[M.Col[j]];
    }
  }
}

template<typename T, typename U>
void _mspgemm_msa_parallel_vectorized(const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
  _mspgemm_msa_parallel_scalar(A, B, M, C);
}

template<typename U>
inline void _mspgemm_msa_parallel_vectorized(const sparseMtx<double>& A, const sparseMtx<double>& B, const sparseMtx<U>& M, sparseMtx<double>& C) {
#ifdef USE_RVV
  const size_t A_m = A.m;
  const int *A_Rst = A.Rst;
  const int *A_Col = A.Col;
  const double *A_Val = A.Val;
  const int *B_Rst = B.Rst;
  const int *B_Col = B.Col;
  const double *B_Val = B.Val;
  const int *M_Rst = M.Rst;
  const int *M_Col = M.Col;
  double *C_Val = C.Val;

#pragma omp parallel
  {
    std::vector<double> accum(B.n, double{});
    double *accum_ptr = accum.data();

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A_m; ++i) {
      int m_min = M_Rst[i];
      int m_max = M_Rst[i + 1];
      if (m_min == m_max)
        continue;

      int j_init = m_min;
      int remain_init = m_max - m_min;
      while (remain_init > 0) {
        const size_t vl = __riscv_vsetvl_e64m2(remain_init);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_init]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 3, vl);
        vfloat64m2_t v_zero = __riscv_vfmv_v_f_f64m2(0.0, vl);
        __riscv_vsuxei32_v_f64m2(accum_ptr, v_byte_offsets, v_zero, vl);
        j_init += vl;
        remain_init -= vl;
      }

      int A_Rst_end = A_Rst[i + 1];
      for (int t = A_Rst[i]; t < A_Rst_end; ++t) {
        int k = A_Col[t];
        int b_pos = B_Rst[k];
        int b_max = B_Rst[k + 1];
        double a_val = A_Val[t];

        int j_calc = b_pos;
        int remain_calc = b_max - b_pos;
        while (remain_calc > 0) {
          const size_t vl = __riscv_vsetvl_e64m2(remain_calc);
          vuint32m1_t vb_col = __riscv_vle32_v_u32m1(
              reinterpret_cast<const uint32_t *>(&B_Col[j_calc]), vl);
          vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vb_col, 3, vl);
          vfloat64m2_t vb_val = __riscv_vle64_v_f64m2(&B_Val[j_calc], vl);
          vfloat64m2_t v_acc =
              __riscv_vluxei32_v_f64m2(accum_ptr, v_byte_offsets, vl);
          v_acc = __riscv_vfmacc_vf_f64m2(v_acc, a_val, vb_val, vl);
          __riscv_vsuxei32_v_f64m2(accum_ptr, v_byte_offsets, v_acc, vl);
          j_calc += vl;
          remain_calc -= vl;
        }
      }

      int j_store = m_min;
      int remain_store = m_max - m_min;
      while (remain_store > 0) {
        const size_t vl = __riscv_vsetvl_e64m2(remain_store);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_store]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 3, vl);
        vfloat64m2_t v_acc_res =
            __riscv_vluxei32_v_f64m2(accum_ptr, v_byte_offsets, vl);
        __riscv_vse64_v_f64m2(&C_Val[j_store], v_acc_res, vl);
        j_store += vl;
        remain_store -= vl;
      }
    }
  }
#else
  _mspgemm_msa_parallel_scalar(A, B, M, C);
#endif
}

template<typename U>
inline void _mspgemm_msa_parallel_vectorized(const sparseMtx<float>& A, const sparseMtx<float>& B, const sparseMtx<U>& M, sparseMtx<float>& C) {
#ifdef USE_RVV
  const size_t A_m = A.m;
  const int *A_Rst = A.Rst;
  const int *A_Col = A.Col;
  const float *A_Val = A.Val;
  const int *B_Rst = B.Rst;
  const int *B_Col = B.Col;
  const float *B_Val = B.Val;
  const int *M_Rst = M.Rst;
  const int *M_Col = M.Col;
  float *C_Val = C.Val;

#pragma omp parallel
  {
    std::vector<float> accum(B.n, float{});
    float *accum_ptr = accum.data();

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A_m; ++i) {
      int m_min = M_Rst[i];
      int m_max = M_Rst[i + 1];
      if (m_min == m_max)
        continue;

      int j_init = m_min;
      int remain_init = m_max - m_min;
      while (remain_init > 0) {
        const size_t vl = __riscv_vsetvl_e32m1(remain_init);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_init]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 2, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vsuxei32_v_f32m1(accum_ptr, v_byte_offsets, v_zero, vl);
        j_init += vl;
        remain_init -= vl;
      }

      int A_Rst_end = A_Rst[i + 1];
      for (int t = A_Rst[i]; t < A_Rst_end; ++t) {
        int k = A_Col[t];
        int b_pos = B_Rst[k];
        int b_max = B_Rst[k + 1];
        float a_val = A_Val[t];

        int j_calc = b_pos;
        int remain_calc = b_max - b_pos;
        while (remain_calc > 0) {
          const size_t vl = __riscv_vsetvl_e32m1(remain_calc);
          vuint32m1_t vb_col = __riscv_vle32_v_u32m1(
              reinterpret_cast<const uint32_t *>(&B_Col[j_calc]), vl);
          vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vb_col, 2, vl);
          vfloat32m1_t vb_val = __riscv_vle32_v_f32m1(&B_Val[j_calc], vl);
          vfloat32m1_t v_acc =
              __riscv_vluxei32_v_f32m1(accum_ptr, v_byte_offsets, vl);
          v_acc = __riscv_vfmacc_vf_f32m1(v_acc, a_val, vb_val, vl);
          __riscv_vsuxei32_v_f32m1(accum_ptr, v_byte_offsets, v_acc, vl);
          j_calc += vl;
          remain_calc -= vl;
        }
      }

      int j_store = m_min;
      int remain_store = m_max - m_min;
      while (remain_store > 0) {
        const size_t vl = __riscv_vsetvl_e32m1(remain_store);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_store]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 2, vl);
        vfloat32m1_t v_acc_res =
            __riscv_vluxei32_v_f32m1(accum_ptr, v_byte_offsets, vl);
        __riscv_vse32_v_f32m1(&C_Val[j_store], v_acc_res, vl);
        j_store += vl;
        remain_store -= vl;
      }
    }
  }
#else
  _mspgemm_msa_parallel_scalar(A, B, M, C);
#endif
}

template<typename U>
inline void _mspgemm_msa_parallel_vectorized(const sparseMtx<int>& A, const sparseMtx<int>& B, const sparseMtx<U>& M, sparseMtx<int>& C) {
#ifdef USE_RVV
  const size_t A_m = A.m;
  const int *A_Rst = A.Rst;
  const int *A_Col = A.Col;
  const int *A_Val = A.Val;
  const int *B_Rst = B.Rst;
  const int *B_Col = B.Col;
  const int *B_Val = B.Val;
  const int *M_Rst = M.Rst;
  const int *M_Col = M.Col;
  int *C_Val = C.Val;

#pragma omp parallel
  {
    std::vector<int> accum(B.n, int{});
    int *accum_ptr = accum.data();

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A_m; ++i) {
      int m_min = M_Rst[i];
      int m_max = M_Rst[i + 1];
      if (m_min == m_max)
        continue;

      int j_init = m_min;
      int remain_init = m_max - m_min;
      while (remain_init > 0) {
        const size_t vl = __riscv_vsetvl_e32m1(remain_init);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_init]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 2, vl);
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsuxei32_v_i32m1(accum_ptr, v_byte_offsets, v_zero, vl);
        j_init += vl;
        remain_init -= vl;
      }

      int A_Rst_end = A_Rst[i + 1];
      for (int t = A_Rst[i]; t < A_Rst_end; ++t) {
        int k = A_Col[t];
        int b_pos = B_Rst[k];
        int b_max = B_Rst[k + 1];
        int a_val = A_Val[t];

        int j_calc = b_pos;
        int remain_calc = b_max - b_pos;
        while (remain_calc > 0) {
          const size_t vl = __riscv_vsetvl_e32m1(remain_calc);
          vuint32m1_t vb_col = __riscv_vle32_v_u32m1(
              reinterpret_cast<const uint32_t *>(&B_Col[j_calc]), vl);
          vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vb_col, 2, vl);
          vint32m1_t vb_val = __riscv_vle32_v_i32m1(&B_Val[j_calc], vl);
          vint32m1_t v_acc =
              __riscv_vluxei32_v_i32m1(accum_ptr, v_byte_offsets, vl);
          v_acc = __riscv_vmacc_vx_i32m1(v_acc, a_val, vb_val, vl);
          __riscv_vsuxei32_v_i32m1(accum_ptr, v_byte_offsets, v_acc, vl);
          j_calc += vl;
          remain_calc -= vl;
        }
      }

      int j_store = m_min;
      int remain_store = m_max - m_min;
      while (remain_store > 0) {
        const size_t vl = __riscv_vsetvl_e32m1(remain_store);
        vuint32m1_t vm_col = __riscv_vle32_v_u32m1(
            reinterpret_cast<const uint32_t *>(&M_Col[j_store]), vl);
        vuint32m1_t v_byte_offsets = __riscv_vsll_vx_u32m1(vm_col, 2, vl);
        vint32m1_t v_acc_res =
            __riscv_vluxei32_v_i32m1(accum_ptr, v_byte_offsets, vl);
        __riscv_vse32_v_i32m1(&C_Val[j_store], v_acc_res, vl);
        j_store += vl;
        remain_store -= vl;
      }
    }
  }
#else
  _mspgemm_msa_parallel_scalar(A, B, M, C);
#endif
}

template<typename T, typename U>
void mspgemm_msa(bool isVectorization, const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
  if (&C == &A || &C == &B || static_cast<const void*>(&C) == static_cast<const void*>(&M)) {
    sparseMtx<T> result;
    mspgemm_msa(isVectorization, A, B, M, result);
    C = std::move(result);
    return;
  }

  masked_spmm_utils::prepare_result(A, B, M, C);
  if (C.nz == 0)
    return;
  if (isVectorization)
    _mspgemm_msa_parallel_vectorized(A, B, M, C);
  else
    _mspgemm_msa_parallel_scalar(A, B, M, C);
}

// Heap parallel scalar
template<typename T, typename U>
void _mspgemm_heap_parallel_scalar(const sparseMtx<T>& A, const sparseMtx<T>& B,
  const sparseMtx<U>& M, sparseMtx<T>& C)
{
  memset(C.Val, 0, C.nz * sizeof(T));

  size_t max_row_len = 0;
#pragma omp parallel for reduction(max:max_row_len)
  for (size_t i = 0; i < A.m; ++i) {
    size_t len = A.Rst[i + 1] - A.Rst[i];
    if (len > max_row_len) max_row_len = len;
  }

#pragma omp parallel
  {
    int m_pos;
    int m_col;
    int m_max_pos;
    std::vector<heap_iterator<T>> heap_vec;
    heap_vec.reserve(max_row_len);
    heap_iterator<T> iter;

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A.m; ++i) {
      const int row_start = A.Rst[i];
      const int row_end = A.Rst[i + 1];
      const int mask_start = M.Rst[i];
      const int mask_end = M.Rst[i + 1];
      if (mask_start == mask_end)
        continue;

      for (int j = row_start; j < row_end; ++j) {
        int k = B.Rst[A.Col[j]];
        int b_max = B.Rst[A.Col[j] + 1];
        if (k < b_max)
          heap_vec.emplace_back(k, b_max, B.Col[k], A.Val[j]);
      }
      std::make_heap(heap_vec.begin(), heap_vec.end());

      m_pos = mask_start;
      m_col = M.Col[m_pos];
      m_max_pos = mask_end;

      while (!heap_vec.empty()) {
        iter = heap_vec.front();
        std::pop_heap(heap_vec.begin(), heap_vec.end());
        heap_vec.pop_back();

        while (m_pos < m_max_pos && m_col < iter.b_col) {
          ++m_pos;
          if (m_pos < m_max_pos)
            m_col = M.Col[m_pos];
        }
        if (m_pos == m_max_pos)
          break;

        if (m_col == iter.b_col && iter.b_pos < iter.b_max_pos)
          C.Val[m_pos] += iter.val * B.Val[iter.b_pos];

        ++iter.b_pos;
        while (iter.b_pos < iter.b_max_pos && B.Col[iter.b_pos] < m_col)
          ++iter.b_pos;
        if (iter.b_pos < iter.b_max_pos) {
          iter.b_col = B.Col[iter.b_pos];
          heap_vec.push_back(iter);
          std::push_heap(heap_vec.begin(), heap_vec.end());
        }
      }
      heap_vec.clear();
    }
  }
}

// Heap parallel vectorized (generic)
template<typename T, typename U>
void _mspgemm_heap_parallel_vectorized(const sparseMtx<T>& A, const sparseMtx<T>& B,
  const sparseMtx<U>& M, sparseMtx<T>& C) {
#ifdef USE_RVV
  const size_t A_m = A.m;
  const int* A_Rst = A.Rst;
  const int* A_Col = A.Col;
  const T* A_Val = A.Val;
  const int* B_Rst = B.Rst;
  const int* B_Col = B.Col;
  const T* B_Val = B.Val;
  const int* M_Rst = M.Rst;
  const int* M_Col = M.Col;
  T* C_Val = C.Val;
  const size_t C_nz = C.nz;

  memset(C_Val, 0, C_nz * sizeof(T));
  size_t max_row_len = 0;
#pragma omp parallel for reduction(max:max_row_len)
  for (size_t i = 0; i < A_m; ++i) {
    size_t len = A_Rst[i + 1] - A_Rst[i];
    if (len > max_row_len) max_row_len = len;
  }

#pragma omp parallel
  {
    int m_pos;
    int m_col;
    int m_max_pos;
    std::vector<heap_iterator<T>> heap_vec;
    heap_vec.reserve(max_row_len);
    heap_iterator<T> iter;

#pragma omp for schedule(dynamic, 32)
    for (size_t i = 0; i < A_m; ++i) {
      const int row_start = A_Rst[i];
      const int row_end = A_Rst[i + 1];
      const int mask_start = M_Rst[i];
      const int mask_end = M_Rst[i + 1];
      if (mask_start == mask_end)
        continue;

      heap_vec.clear();
      for (int j = row_start; j < row_end; ++j) {
        int k = B_Rst[A_Col[j]];
        int b_max = B_Rst[A_Col[j] + 1];
        if (k < b_max)
          heap_vec.emplace_back(k, b_max, B_Col[k], A_Val[j]);
      }
      std::make_heap(heap_vec.begin(), heap_vec.end());

      m_pos = mask_start;
      m_max_pos = mask_end;
      if (m_pos < m_max_pos)
        m_col = M_Col[m_pos];

      while (!heap_vec.empty()) {
        iter = heap_vec.front();
        std::pop_heap(heap_vec.begin(), heap_vec.end());
        heap_vec.pop_back();

        bool matched = false;
        while (m_pos < m_max_pos) {
          size_t vl = __riscv_vsetvl_e32m1(m_max_pos - m_pos);
          vint32m1_t v_m_cols = __riscv_vle32_v_i32m1(&M_Col[m_pos], vl);
          vbool32_t v_match = __riscv_vmseq_vx_i32m1_b32(v_m_cols, iter.b_col, vl);
          long match_idx = __riscv_vfirst_m_b32(v_match, vl);

          if (match_idx >= 0) {
            m_pos += match_idx;
            m_col = M_Col[m_pos];
            matched = true;
            break;
          } else {
            if (M_Col[m_pos + vl - 1] < iter.b_col) {
              m_pos += vl;
            } else {
              if (m_pos < m_max_pos)
                m_col = M_Col[m_pos];
              break;
            }
          }
        }

        if (m_pos == m_max_pos)
          break;

        if (matched && m_col == iter.b_col && iter.b_pos < iter.b_max_pos)
          C_Val[m_pos] += iter.val * B_Val[iter.b_pos];

        ++iter.b_pos;
        while (iter.b_pos < iter.b_max_pos && B_Col[iter.b_pos] < m_col)
          ++iter.b_pos;
        
        if (iter.b_pos < iter.b_max_pos) {
          iter.b_col = B_Col[iter.b_pos];
          heap_vec.push_back(iter);
          std::push_heap(heap_vec.begin(), heap_vec.end());
        }
      }
    }
  }
#else
  _mspgemm_heap_parallel_scalar(A, B, M, C);
#endif
}

// Heap dispatchers
template<typename T, typename U>
sparseMtx<T> mspgemm_heap(bool isVectorization, const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M) {
  sparseMtx<T> C(A.m, B.n, M.nz);
  memcpy(C.Col, M.Col, M.nz * sizeof(int));
  memcpy(C.Rst, M.Rst, (M.m + 1) * sizeof(int));

  if (isVectorization)
    _mspgemm_heap_parallel_vectorized(A, B, M, C);
  else
    _mspgemm_heap_parallel_scalar(A, B, M, C);

  return C;
}

template<typename T, typename U>
void mspgemm_heap(bool isVectorization, const sparseMtx<T>& A, const sparseMtx<T>& B, const sparseMtx<U>& M, sparseMtx<T>& C) {
  C.resize_rows(M.m);
  C.resize_vals(M.nz);
  C.n = M.n;
  memcpy(C.Col, M.Col, C.nz * sizeof(int));
  memcpy(C.Rst, M.Rst, (C.m + 1) * sizeof(int));

  if (isVectorization)
    _mspgemm_heap_parallel_vectorized(A, B, M, C);
  else
    _mspgemm_heap_parallel_scalar(A, B, M, C);
}
