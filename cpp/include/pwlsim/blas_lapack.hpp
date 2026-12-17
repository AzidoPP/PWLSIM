#pragma once

#include "types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace pwlsim {

// Dynamic OpenBLAS / LAPACK binding supporting both ILP64 (64-bit Fortran int)
// and LP64 (32-bit Fortran int), with row-major C++ helpers.
class BlasLapack {
public:
    static BlasLapack& instance();

    bool init_from_path(const char* dll_path, std::string& err_msg);
    bool is_initialized() const noexcept { return initialized_; }
    bool is_ilp64() const noexcept { return ilp64_; }
    const std::string& loaded_path() const noexcept { return loaded_path_; }

    // ------------------------------------------------------------------------
    // Row-major BLAS operations (inline fast paths for small N + CBLAS)
    // ------------------------------------------------------------------------
    double dot(int32_t n, const double* x, const double* y) const;

    // y = alpha * op(A) * x + beta * y ; A is (m x k) row-major
    void gemv(bool transA, int32_t m, int32_t k, double alpha, const double* A,
              const double* x, double beta, double* y) const;

    // C = alpha * op(A) * op(B) + beta * C ; row-major
    // If !transA: A is (m x k), else (k x m)
    // If !transB: B is (k x n), else (n x k)
    // C is (m x n)
    void gemm(bool transA, bool transB, int32_t m, int32_t n, int32_t k,
              double alpha, const double* A, int32_t lda,
              const double* B, int32_t ldb,
              double beta, double* C, int32_t ldc) const;

    void gemm(bool transA, bool transB, int32_t m, int32_t n, int32_t k,
              double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C) const;

    // Compact helper: C = A * B (all row-major, no transpose)
    Matrix matmul(const Matrix& A, const Matrix& B) const;
    // Compact helper: y = A * x (row-major)
    std::vector<double> matvec(const Matrix& A, const double* x) const;

    // ------------------------------------------------------------------------
    // Row-major LAPACK operations
    // ------------------------------------------------------------------------

    // Equilibrated / general LU factorization on col-major buffer
    int32_t dgetrf_col(int32_t m, int32_t n, double* colA, int32_t lda, std::vector<int64_t>& ipiv) const;
    int32_t dgetrs_col(char trans, int32_t n, int32_t nrhs, const double* colLU, int32_t lda,
                       const std::vector<int64_t>& ipiv, double* colB, int32_t ldb) const;
    double dgecon_col(char norm, int32_t n, const double* colLU, int32_t lda, double anorm) const;

    // Solve A * X = B (row-major A (n x n), B (n x nrhs) -> X (n x nrhs)), returns true on success
    bool linear_solve(const Matrix& A, const Matrix& B, Matrix& X) const;

    // Reuse the LAPACK work arrays for consecutive QR factorizations of the same shape.
    struct QRWorkspace {
        int32_t rows = 0, cols = 0;
        std::vector<double> tau, work;
    };
    // Factor an m x n column-major matrix. The upper triangle holds R on return.
    bool qr_col(int32_t m, int32_t n, double* a, QRWorkspace& scratch) const;

    // Economic QR with column pivoting: A[:, piv] = Q * R
    // Matches scipy.linalg.qr(A, mode='economic', pivoting=True)
    bool qr_pivoted_econ(const Matrix& A, Matrix& Q_out, Matrix& R_out, std::vector<int32_t>& piv_out) const;

    // Full QR: A = Q * R where Q is m x m
    bool qr_full(const Matrix& A, Matrix& Q_out, Matrix& R_out) const;

    // SVD: A = U * diag(S) * Vt (dgesdd with dgesvd fallback)
    bool svd(const Matrix& A, bool compute_uv, bool full_matrices,
             Matrix* U_out, std::vector<double>* S_out, Matrix* Vt_out) const;

    // General real matrix eigenvalues (dgeev)
    bool eigvals(const Matrix& A, std::vector<std::complex<double>>& out) const;

    // General real matrix eigenvalues and right eigenvectors (dgeev jobvr='V'): VR in LAPACK's real form (a complex
    // pair j, j+1: VR(:, j) +- i VR(:, j+1))
    bool eig(const Matrix& A, std::vector<std::complex<double>>& vals, Matrix& VR) const;

    // Ordered real Schur form (dgees sort='S'): colA (n x n, column-major) is overwritten by T, colQ receives the Schur
    // vectors (column-major); the eigenvalues for which select(re, im) is nonzero lead (k of them)
    // (wr, wi: the eigenvalues of T in its order when given)
    bool schur_sorted(int32_t n, double* colA, double* colQ, int32_t& k,
                      int64_t (*select)(const double*, const double*),
                      std::vector<double>* wr_out = nullptr, std::vector<double>* wi_out = nullptr) const;

    // Sylvester equation (dtrsyl, quasi-triangular A m x m, B n x n, column-major): A X - X B = scale C, X over C
    bool sylvester(int32_t m, int32_t n, const double* colA, const double* colB, double* colC, double& scale) const;

    // Complex Schur form (zgees, jobvs='V', sort='N'): colA (n x n, column-major) is overwritten by the upper
    // triangular T, colQ receives the Schur vectors (column-major)
    bool schur_complex(int32_t n, std::complex<double>* colA, std::complex<double>* colQ) const;

    // Complex Schur form A = Q T Q^H of a real matrix (colA n x n, column-major, unchanged) from its real Schur form
    // (dgees, jobvs='V', sort='N'): every 2 x 2 block of a complex pair is made upper triangular by the unitary rotation
    // whose first row is the block's eigenvector of the eigenvalue with Im > 0 (python: config.complex_schur).  colT,
    // colQ: n x n column-major
    bool schur_complex_of_real(int32_t n, const double* colA, std::complex<double>* colT,
                               std::complex<double>* colQ) const;

    // Reordered complex Schur form (ztrsen, job='V', compq='V'): the eigenvalues T(i, i) with select[i] lead; sep: the
    // estimate of sep(T11, T22); false on an error of the routine
    bool reorder_schur_complex(int32_t n, const std::vector<bool>& select, std::complex<double>* colT,
                               std::complex<double>* colQ, double& sep) const;

    // Complex Sylvester equation (ztrsyl, upper triangular A m x m, B n x n, column-major): A X - X B = scale C, X
    // over C
    bool sylvester_complex(int32_t m, int32_t n, const std::complex<double>* colA, const std::complex<double>* colB,
                           std::complex<double>* colC, double& scale) const;

    // Symmetric matrix eigendecomposition (dsyevd): A = Q * diag(w) * Q^T (ascending eigenvalues)
    bool sym_eigh(const Matrix& A, std::vector<double>& w_out, Matrix& Q_out) const;

    // Matrix balance (dgebal job='S', permute=False, scale=True): B = T^-1 A T
    bool balance_scale(const Matrix& A, Matrix& B_out, std::vector<double>& scale_out) const;

    // Least-squares: min ||A X - B||_2 (dgelsd with dgelsy fallback)
    bool lstsq(const Matrix& A, const Matrix& B, Matrix& X_out) const;

    // Complex LU factor and solve (col-major buffers, 1-to-1 with zgetrf/zgetrs)
    int32_t zgetrf_col(int32_t m, int32_t n, std::complex<double>* colA, int32_t lda,
                       std::vector<int64_t>& ipiv) const;
    int32_t zgetrs_col(char trans, int32_t n, int32_t nrhs, const std::complex<double>* colLU, int32_t lda,
                       const std::vector<int64_t>& ipiv, std::complex<double>* colB, int32_t ldb) const;

private:
    BlasLapack() = default;
    bool initialized_ = false;
    bool ilp64_ = false;
    std::string loaded_path_;
    void* handle_ = nullptr;

    // Raw function pointers (stored as void* and cast according to ilp64_)
    void* fn_ddot_ = nullptr;
    void* fn_dgemv_ = nullptr;
    void* fn_dgemm_ = nullptr;
    void* fn_dgetrf_ = nullptr;
    void* fn_dgetrs_ = nullptr;
    void* fn_dgecon_ = nullptr;
    void* fn_dgeqrf_ = nullptr;
    void* fn_dgeqp3_ = nullptr;
    void* fn_dorgqr_ = nullptr;
    void* fn_dgesdd_ = nullptr;
    void* fn_dgesvd_ = nullptr;
    void* fn_dgeev_ = nullptr;
    void* fn_dgebal_ = nullptr;
    void* fn_dgelsd_ = nullptr;
    void* fn_dgelsy_ = nullptr;
    void* fn_dsyevd_ = nullptr;
    void* fn_dgesv_ = nullptr;
    void* fn_zgetrf_ = nullptr;
    void* fn_zgetrs_ = nullptr;
    void* fn_dgees_ = nullptr;
    void* fn_dtrsyl_ = nullptr;
    void* fn_zgees_ = nullptr;
    void* fn_ztrsen_ = nullptr;
    void* fn_ztrsyl_ = nullptr;
};

// Layout conversion helpers
inline void row_to_col_major(int32_t m, int32_t n, const double* src, double* dst) {
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            dst[static_cast<size_t>(j) * m + i] = src[static_cast<size_t>(i) * n + j];
        }
    }
}

inline void col_to_row_major(int32_t m, int32_t n, const double* src, double* dst) {
    for (int32_t j = 0; j < n; ++j) {
        for (int32_t i = 0; i < m; ++i) {
            dst[static_cast<size_t>(i) * n + j] = src[static_cast<size_t>(j) * m + i];
        }
    }
}

} // namespace pwlsim
