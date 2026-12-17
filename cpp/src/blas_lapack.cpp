#include "pwlsim/blas_lapack.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace pwlsim {

namespace {

using cblas_ddot_64_fn = double (*)(int64_t, const double*, int64_t, const double*, int64_t);
using cblas_ddot_32_fn = double (*)(int32_t, const double*, int32_t, const double*, int32_t);

using cblas_dgemv_64_fn = void (*)(int, int, int64_t, int64_t, double, const double*, int64_t,
                                   const double*, int64_t, double, double*, int64_t);
using cblas_dgemv_32_fn = void (*)(int, int, int32_t, int32_t, double, const double*, int32_t,
                                   const double*, int32_t, double, double*, int32_t);

using cblas_dgemm_64_fn = void (*)(int, int, int, int64_t, int64_t, int64_t, double, const double*, int64_t,
                                   const double*, int64_t, double, double*, int64_t);
using cblas_dgemm_32_fn = void (*)(int, int, int, int32_t, int32_t, int32_t, double, const double*, int32_t,
                                   const double*, int32_t, double, double*, int32_t);

template <typename Int>
using dgetrf_fn_t = void (*)(const Int*, const Int*, double*, const Int*, Int*, Int*);
template <typename Int>
using dgetrs_fn_t = void (*)(const char*, const Int*, const Int*, const double*, const Int*,
                             const Int*, double*, const Int*, Int*, size_t);
template <typename Int>
using dgecon_fn_t = void (*)(const char*, const Int*, const double*, const Int*, const double*,
                             double*, double*, Int*, Int*, size_t);
template <typename Int>
using dgeqrf_fn_t = void (*)(const Int*, const Int*, double*, const Int*, double*, double*, const Int*, Int*);
template <typename Int>
using dgeqp3_fn_t = void (*)(const Int*, const Int*, double*, const Int*, Int*, double*, double*, const Int*, Int*);
template <typename Int>
using dorgqr_fn_t = void (*)(const Int*, const Int*, const Int*, double*, const Int*, const double*,
                             double*, const Int*, Int*);
template <typename Int>
using dgesdd_fn_t = void (*)(const char*, const Int*, const Int*, double*, const Int*, double*,
                             double*, const Int*, double*, const Int*, double*, const Int*, Int*, Int*, size_t);
template <typename Int>
using dgesvd_fn_t = void (*)(const char*, const char*, const Int*, const Int*, double*, const Int*, double*,
                             double*, const Int*, double*, const Int*, double*, const Int*, Int*, size_t, size_t);
template <typename Int>
using dgeev_fn_t = void (*)(const char*, const char*, const Int*, double*, const Int*, double*, double*,
                            double*, const Int*, double*, const Int*, double*, const Int*, Int*, size_t, size_t);
template <typename Int>
using dgebal_fn_t = void (*)(const char*, const Int*, double*, const Int*, Int*, Int*, double*, Int*, size_t);
template <typename Int>
using dgelsd_fn_t = void (*)(const Int*, const Int*, const Int*, double*, const Int*, double*, const Int*,
                             double*, const double*, Int*, double*, const Int*, Int*, Int*);
template <typename Int>
using dgelsy_fn_t = void (*)(const Int*, const Int*, const Int*, double*, const Int*, double*, const Int*,
                             Int*, const double*, Int*, double*, const Int*, Int*);
template <typename Int>
using dsyevd_fn_t = void (*)(const char*, const char*, const Int*, double*, const Int*, double*,
                             double*, const Int*, Int*, const Int*, Int*, size_t, size_t);
template <typename Int>
using dgesv_fn_t = void (*)(const Int*, const Int*, double*, const Int*, Int*, double*, const Int*, Int*);
template <typename Int>
using dgees_fn_t = void (*)(const char*, const char*, int64_t (*)(const double*, const double*), const Int*, double*,
                            const Int*, Int*, double*, double*, double*, const Int*, double*, const Int*, int64_t*,
                            Int*, size_t, size_t);
template <typename Int>
using dtrsyl_fn_t = void (*)(const char*, const char*, const Int*, const Int*, const Int*, const double*, const Int*,
                             const double*, const Int*, double*, const Int*, double*, Int*, size_t, size_t);
template <typename Int>
using zgees_fn_t = void (*)(const char*, const char*, int64_t (*)(const std::complex<double>*), const Int*,
                            std::complex<double>*, const Int*, Int*, std::complex<double>*, std::complex<double>*,
                            const Int*, std::complex<double>*, const Int*, double*, int64_t*, Int*, size_t, size_t);
template <typename Int>
using ztrsen_fn_t = void (*)(const char*, const char*, const Int*, const Int*, std::complex<double>*, const Int*,
                             std::complex<double>*, const Int*, std::complex<double>*, Int*, double*, double*,
                             std::complex<double>*, const Int*, Int*, size_t, size_t);
template <typename Int>
using ztrsyl_fn_t = void (*)(const char*, const char*, const Int*, const Int*, const Int*, const std::complex<double>*,
                             const Int*, const std::complex<double>*, const Int*, std::complex<double>*, const Int*,
                             double*, Int*, size_t, size_t);
template <typename Int>
using zgetrf_fn_t = void (*)(const Int*, const Int*, std::complex<double>*, const Int*, Int*, Int*);
template <typename Int>
using zgetrs_fn_t = void (*)(const char*, const Int*, const Int*, const std::complex<double>*, const Int*,
                             const Int*, std::complex<double>*, const Int*, Int*, size_t);

constexpr int CBLAS_ROW_MAJOR = 101;
constexpr int CBLAS_NO_TRANS = 111;
constexpr int CBLAS_TRANS = 112;

void* lookup_sym(void* lib, const std::string& name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name.c_str()));
#else
    return dlsym(lib, name.c_str());
#endif
}

} // namespace

BlasLapack& BlasLapack::instance() {
    static BlasLapack inst;
    return inst;
}

bool BlasLapack::init_from_path(const char* dll_path, std::string& err_msg) {
    if (initialized_ && dll_path && loaded_path_ == dll_path) {
        return true;
    }
    if (!dll_path || !*dll_path) {
        err_msg = "Empty BLAS/LAPACK library path";
        return false;
    }
#ifdef _WIN32
    HMODULE h = LoadLibraryA(dll_path);
    if (!h) {
        err_msg = std::string("LoadLibraryA failed for ") + dll_path;
        return false;
    }
    void* lib = reinterpret_cast<void*>(h);
#else
    void* lib = dlopen(dll_path, RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen(dll_path, RTLD_LAZY);
    if (!lib) {
        err_msg = std::string("dlopen failed for ") + dll_path;
        return false;
    }
#endif

    const char* prefixes[] = {"", "scipy_"};
    struct Mode { bool ilp64; const char* cb; const char* fn; };
    const Mode modes[] = {{true, "64_", "_64_"}, {false, "", "_"}};

    for (const char* pfx : prefixes) {
        for (const Mode& md : modes) {
            auto sym_cb = [&](const char* base) {
                return lookup_sym(lib, std::string(pfx) + "cblas_" + base + md.cb);
            };
            auto sym_fn = [&](const char* base) {
                return lookup_sym(lib, std::string(pfx) + base + md.fn);
            };
            void* p_ddot   = sym_cb("ddot");
            void* p_dgemv  = sym_cb("dgemv");
            void* p_dgemm  = sym_cb("dgemm");
            void* p_dgetrf = sym_fn("dgetrf");
            void* p_dgetrs = sym_fn("dgetrs");
            void* p_dgecon = sym_fn("dgecon");
            void* p_dgeqrf = sym_fn("dgeqrf");
            void* p_dgeqp3 = sym_fn("dgeqp3");
            void* p_dorgqr = sym_fn("dorgqr");
            void* p_dgesdd = sym_fn("dgesdd");
            void* p_dgesvd = sym_fn("dgesvd");
            void* p_dgeev  = sym_fn("dgeev");
            void* p_dgebal = sym_fn("dgebal");
            void* p_dgelsd = sym_fn("dgelsd");
            void* p_dgelsy = sym_fn("dgelsy");
            void* p_dsyevd = sym_fn("dsyevd");
            void* p_dgesv  = sym_fn("dgesv");
            void* p_zgetrf = sym_fn("zgetrf");
            void* p_zgetrs = sym_fn("zgetrs");
            void* p_dgees  = sym_fn("dgees");
            void* p_dtrsyl = sym_fn("dtrsyl");
            void* p_zgees  = sym_fn("zgees");
            void* p_ztrsen = sym_fn("ztrsen");
            void* p_ztrsyl = sym_fn("ztrsyl");

            if (p_ddot && p_dgemv && p_dgemm && p_dgetrf && p_dgetrs && p_dgecon &&
                p_dgeqrf && p_dgeqp3 && p_dorgqr && p_dgesdd && p_dgeev && p_dgebal &&
                p_dgelsd && p_dgelsy && p_dsyevd && p_zgetrf && p_zgetrs && p_dgees && p_dtrsyl &&
                p_zgees && p_ztrsen && p_ztrsyl) {
                handle_ = lib;
                ilp64_ = md.ilp64;
                loaded_path_ = dll_path;
                fn_ddot_ = p_ddot;
                fn_dgemv_ = p_dgemv;
                fn_dgemm_ = p_dgemm;
                fn_dgetrf_ = p_dgetrf;
                fn_dgetrs_ = p_dgetrs;
                fn_dgecon_ = p_dgecon;
                fn_dgeqrf_ = p_dgeqrf;
                fn_dgeqp3_ = p_dgeqp3;
                fn_dorgqr_ = p_dorgqr;
                fn_dgesdd_ = p_dgesdd;
                fn_dgesvd_ = p_dgesvd;
                fn_dgeev_ = p_dgeev;
                fn_dgebal_ = p_dgebal;
                fn_dgelsd_ = p_dgelsd;
                fn_dgelsy_ = p_dgelsy;
                fn_dsyevd_ = p_dsyevd;
                fn_dgesv_ = p_dgesv;
                fn_zgetrf_ = p_zgetrf;
                fn_zgetrs_ = p_zgetrs;
                fn_dgees_ = p_dgees;
                fn_dtrsyl_ = p_dtrsyl;
                fn_zgees_ = p_zgees;
                fn_ztrsen_ = p_ztrsen;
                fn_ztrsyl_ = p_ztrsyl;
                initialized_ = true;
                return true;
            }
        }
    }
    err_msg = std::string("Required BLAS/LAPACK symbols not found in ") + dll_path;
    return false;
}

double BlasLapack::dot(int32_t n, const double* x, const double* y) const {
    if (n <= 0) return 0.0;
    if (n <= 64 || !initialized_) {
        double s = 0.0;
        for (int32_t i = 0; i < n; ++i) s += x[i] * y[i];
        return s;
    }
    if (ilp64_) {
        return reinterpret_cast<cblas_ddot_64_fn>(fn_ddot_)(n, x, 1, y, 1);
    } else {
        return reinterpret_cast<cblas_ddot_32_fn>(fn_ddot_)(n, x, 1, y, 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Inline kernels for small products (OpenBLAS call overhead dominates there).  Fixed summation order (four partial
// sums, no FMA: -ffp-contract=off), so a product's value does not depend on the CPU or the OpenBLAS kernel and the
// Windows / Linux builds agree for these sizes.  Thresholds measured: gemv up to 256 elements and gemm
// up to 1024 multiply-adds; larger products go to OpenBLAS (its AVX2 / FMA kernels win from about n = 14 on).
// ---------------------------------------------------------------------------------------------------------------
namespace {
constexpr int64_t SMALL_GEMV_ELEMS = 256;    // m * k
constexpr int64_t SMALL_GEMM_FLOPS = 1024;   // m * n * k
constexpr int32_t SMALL_ROW = 256;           // accumulator row length on the stack

inline double dot_fixed(const double* a, const double* b, int32_t len) noexcept {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int32_t j = 0;
    for (; j + 4 <= len; j += 4) {
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; j < len; ++j) s += a[j] * b[j];
    return s;
}

inline void store_scaled(double* y, double v, double alpha, double beta) noexcept {
    if (alpha != 1.0) v *= alpha;
    *y = (beta == 0.0) ? v : (v + beta * *y);
}

bool small_gemv(bool transA, int32_t m, int32_t k, double alpha, const double* A,
                const double* x, double beta, double* y) noexcept {
    if (static_cast<int64_t>(m) * k > SMALL_GEMV_ELEMS) return false;
    if (!transA) {
        for (int32_t i = 0; i < m; ++i) store_scaled(y + i, dot_fixed(A + static_cast<size_t>(i) * k, x, k), alpha, beta);
        return true;
    }
    if (k > SMALL_ROW) return false;
    double acc[SMALL_ROW];
    for (int32_t j = 0; j < k; ++j) acc[j] = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        const double xi = x[i];
        const double* rp = A + static_cast<size_t>(i) * k;
        for (int32_t j = 0; j < k; ++j) acc[j] += xi * rp[j];
    }
    for (int32_t j = 0; j < k; ++j) store_scaled(y + j, acc[j], alpha, beta);
    return true;
}

bool small_gemm(bool transA, bool transB, int32_t m, int32_t n, int32_t k, double alpha,
                const double* A, int32_t lda, const double* B, int32_t ldb,
                double beta, double* C, int32_t ldc) noexcept {
    if (static_cast<int64_t>(m) * n * k > SMALL_GEMM_FLOPS || n > SMALL_ROW || k > SMALL_ROW) return false;
    double acc[SMALL_ROW];
    double arow[SMALL_ROW];
    for (int32_t i = 0; i < m; ++i) {
        double* cp = C + static_cast<size_t>(i) * ldc;
        const double* ap;
        if (transA) {
            for (int32_t p = 0; p < k; ++p) arow[p] = A[static_cast<size_t>(p) * lda + i];
            ap = arow;
        } else {
            ap = A + static_cast<size_t>(i) * lda;
        }
        if (transB) {
            for (int32_t j = 0; j < n; ++j) store_scaled(cp + j, dot_fixed(ap, B + static_cast<size_t>(j) * ldb, k), alpha, beta);
        } else {
            for (int32_t j = 0; j < n; ++j) acc[j] = 0.0;
            for (int32_t p = 0; p < k; ++p) {
                const double av = ap[p];
                const double* bp = B + static_cast<size_t>(p) * ldb;
                for (int32_t j = 0; j < n; ++j) acc[j] += av * bp[j];
            }
            for (int32_t j = 0; j < n; ++j) store_scaled(cp + j, acc[j], alpha, beta);
        }
    }
    return true;
}
}  // namespace

void BlasLapack::gemv(bool transA, int32_t m, int32_t k, double alpha, const double* A,
                      const double* x, double beta, double* y) const {
    if (m <= 0 || k <= 0) {
        if (beta == 0.0) {
            std::fill_n(y, transA ? k : m, 0.0);
        } else if (beta != 1.0) {
            int32_t len = transA ? k : m;
            for (int32_t i = 0; i < len; ++i) y[i] *= beta;
        }
        return;
    }
    if (!initialized_) {
        if (!transA) {
            for (int32_t i = 0; i < m; ++i) {
                const double* rp = A + static_cast<size_t>(i) * k;
                double s = 0.0;
                for (int32_t j = 0; j < k; ++j) s += rp[j] * x[j];
                y[i] = (beta == 0.0) ? (alpha * s) : (alpha * s + beta * y[i]);
            }
        } else {
            for (int32_t j = 0; j < k; ++j) {
                y[j] = (beta == 0.0) ? 0.0 : (beta * y[j]);
            }
            for (int32_t i = 0; i < m; ++i) {
                double ax = alpha * x[i];
                const double* rp = A + static_cast<size_t>(i) * k;
                for (int32_t j = 0; j < k; ++j) y[j] += ax * rp[j];
            }
        }
        return;
    }
    if (small_gemv(transA, m, k, alpha, A, x, beta, y)) return;
    int ta = transA ? CBLAS_TRANS : CBLAS_NO_TRANS;
    if (ilp64_) {
        reinterpret_cast<cblas_dgemv_64_fn>(fn_dgemv_)(
            CBLAS_ROW_MAJOR, ta, m, k, alpha, A, k, x, 1, beta, y, 1);
    } else {
        reinterpret_cast<cblas_dgemv_32_fn>(fn_dgemv_)(
            CBLAS_ROW_MAJOR, ta, m, k, alpha, A, k, x, 1, beta, y, 1);
    }
}

void BlasLapack::gemm(bool transA, bool transB, int32_t m, int32_t n, int32_t k,
                      double alpha, const double* A, int32_t lda,
                      const double* B, int32_t ldb,
                      double beta, double* C, int32_t ldc) const {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        if (beta == 0.0) {
            for (int32_t i = 0; i < m; ++i) std::fill_n(C + static_cast<size_t>(i) * ldc, n, 0.0);
        } else if (beta != 1.0) {
            for (int32_t i = 0; i < m; ++i) {
                double* cp = C + static_cast<size_t>(i) * ldc;
                for (int32_t j = 0; j < n; ++j) cp[j] *= beta;
            }
        }
        return;
    }
    if (!initialized_) {
        for (int32_t i = 0; i < m; ++i) {
            for (int32_t j = 0; j < n; ++j) {
                double s = 0.0;
                for (int32_t p = 0; p < k; ++p) {
                    double av = transA ? A[static_cast<size_t>(p) * lda + i] : A[static_cast<size_t>(i) * lda + p];
                    double bv = transB ? B[static_cast<size_t>(j) * ldb + p] : B[static_cast<size_t>(p) * ldb + j];
                    s += av * bv;
                }
                double& cij = C[static_cast<size_t>(i) * ldc + j];
                cij = (beta == 0.0) ? (alpha * s) : (alpha * s + beta * cij);
            }
        }
        return;
    }
    if (small_gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)) return;
    int ta = transA ? CBLAS_TRANS : CBLAS_NO_TRANS;
    int tb = transB ? CBLAS_TRANS : CBLAS_NO_TRANS;
    if (ilp64_) {
        reinterpret_cast<cblas_dgemm_64_fn>(fn_dgemm_)(
            CBLAS_ROW_MAJOR, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        reinterpret_cast<cblas_dgemm_32_fn>(fn_dgemm_)(
            CBLAS_ROW_MAJOR, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

void BlasLapack::gemm(bool transA, bool transB, int32_t m, int32_t n, int32_t k,
                      double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C) const {
    gemm(transA, transB, m, n, k, alpha, A.ptr(), A.cols, B.ptr(), B.cols, beta, C.ptr(), C.cols);
}

Matrix BlasLapack::matmul(const Matrix& A, const Matrix& B) const {
    Matrix C(A.rows, B.cols, 0.0);
    gemm(false, false, A.rows, B.cols, A.cols, 1.0, A.ptr(), A.cols, B.ptr(), B.cols, 0.0, C.ptr(), C.cols);
    return C;
}

std::vector<double> BlasLapack::matvec(const Matrix& A, const double* x) const {
    std::vector<double> y(static_cast<size_t>(A.rows), 0.0);
    gemv(false, A.rows, A.cols, 1.0, A.ptr(), x, 0.0, y.data());
    return y;
}

int32_t BlasLapack::dgetrf_col(int32_t m, int32_t n, double* colA, int32_t lda,
                               std::vector<int64_t>& ipiv) const {
    int32_t k = std::min(m, n);
    ipiv.resize(static_cast<size_t>(k));
    if (k == 0) return 0;
    if (ilp64_) {
        int64_t m64 = m, n64 = n, lda64 = lda, info = 0;
        reinterpret_cast<dgetrf_fn_t<int64_t>>(fn_dgetrf_)(&m64, &n64, colA, &lda64, ipiv.data(), &info);
        return static_cast<int32_t>(info);
    } else {
        std::vector<int32_t> ip32(static_cast<size_t>(k));
        int32_t info = 0;
        reinterpret_cast<dgetrf_fn_t<int32_t>>(fn_dgetrf_)(&m, &n, colA, &lda, ip32.data(), &info);
        for (int32_t i = 0; i < k; ++i) ipiv[i] = ip32[i];
        return info;
    }
}

int32_t BlasLapack::dgetrs_col(char trans, int32_t n, int32_t nrhs, const double* colLU, int32_t lda,
                               const std::vector<int64_t>& ipiv, double* colB, int32_t ldb) const {
    if (n == 0 || nrhs == 0) return 0;
    if (ilp64_) {
        int64_t n64 = n, nr64 = nrhs, lda64 = lda, ldb64 = ldb, info = 0;
        reinterpret_cast<dgetrs_fn_t<int64_t>>(fn_dgetrs_)(
            &trans, &n64, &nr64, colLU, &lda64, ipiv.data(), colB, &ldb64, &info, 1);
        return static_cast<int32_t>(info);
    } else {
        std::vector<int32_t> ip32(ipiv.size());
        for (size_t i = 0; i < ipiv.size(); ++i) ip32[i] = static_cast<int32_t>(ipiv[i]);
        int32_t info = 0;
        reinterpret_cast<dgetrs_fn_t<int32_t>>(fn_dgetrs_)(
            &trans, &n, &nrhs, colLU, &lda, ip32.data(), colB, &ldb, &info, 1);
        return info;
    }
}

double BlasLapack::dgecon_col(char norm, int32_t n, const double* colLU, int32_t lda, double anorm) const {
    if (n == 0) return 1.0;
    double rcond = 0.0;
    std::vector<double> work(static_cast<size_t>(4) * n);
    if (ilp64_) {
        std::vector<int64_t> iwork(static_cast<size_t>(n));
        int64_t n64 = n, lda64 = lda, info = 0;
        reinterpret_cast<dgecon_fn_t<int64_t>>(fn_dgecon_)(
            &norm, &n64, colLU, &lda64, &anorm, &rcond, work.data(), iwork.data(), &info, 1);
        return (info == 0) ? rcond : 0.0;
    } else {
        std::vector<int32_t> iwork(static_cast<size_t>(n));
        int32_t info = 0;
        reinterpret_cast<dgecon_fn_t<int32_t>>(fn_dgecon_)(
            &norm, &n, colLU, &lda, &anorm, &rcond, work.data(), iwork.data(), &info, 1);
        return (info == 0) ? rcond : 0.0;
    }
}

bool BlasLapack::linear_solve(const Matrix& A, const Matrix& B, Matrix& X) const {
    int32_t n = A.rows;
    int32_t nrhs = B.cols;
    if (n == 0) {
        X.resize(0, nrhs);
        return true;
    }
    std::vector<double> colA(static_cast<size_t>(n) * n);
    std::vector<double> colB(static_cast<size_t>(n) * nrhs);
    row_to_col_major(n, n, A.ptr(), colA.data());
    row_to_col_major(n, nrhs, B.ptr(), colB.data());
    std::vector<int64_t> ipiv;
    int32_t info = dgetrf_col(n, n, colA.data(), n, ipiv);
    if (info != 0) return false;
    info = dgetrs_col('N', n, nrhs, colA.data(), n, ipiv, colB.data(), n);
    if (info != 0) return false;
    X.resize(n, nrhs);
    col_to_row_major(n, nrhs, colB.data(), X.ptr());
    return true;
}

bool BlasLapack::qr_col(int32_t m, int32_t n, double* a, QRWorkspace& scratch) const {
    if (m == 0 || n == 0) return true;
    auto factor = [&]<class Int>() {
        auto geqrf = reinterpret_cast<dgeqrf_fn_t<Int>>(fn_dgeqrf_);
        Int rows = m, cols = n, lda = m, info = 0;
        if (scratch.rows != m || scratch.cols != n) {
            scratch.tau.resize(std::min(m, n));
            double size = 0.;
            Int query = -1;
            geqrf(&rows, &cols, a, &lda, scratch.tau.data(), &size, &query, &info);
            if (info != 0) return false;
            scratch.work.resize(static_cast<size_t>(size));
            scratch.rows = m;
            scratch.cols = n;
        }
        Int lwork = static_cast<Int>(scratch.work.size());
        geqrf(&rows, &cols, a, &lda, scratch.tau.data(), scratch.work.data(), &lwork, &info);
        return info == 0;
    };
    return ilp64_ ? factor.operator()<int64_t>() : factor.operator()<int32_t>();
}

bool BlasLapack::qr_pivoted_econ(const Matrix& A, Matrix& Q_out, Matrix& R_out, std::vector<int32_t>& piv_out) const {
    int32_t m = A.rows;
    int32_t n = A.cols;
    int32_t k = std::min(m, n);
    if (m == 0 || n == 0) {
        Q_out.assign_zeros(m, k);
        R_out.assign_zeros(k, n);
        piv_out.resize(static_cast<size_t>(n));
        for (int32_t j = 0; j < n; ++j) piv_out[j] = j;
        return true;
    }
    std::vector<double> colA(static_cast<size_t>(m) * n);
    row_to_col_major(m, n, A.ptr(), colA.data());
    std::vector<double> tau(static_cast<size_t>(k));
    piv_out.resize(static_cast<size_t>(n));

    double work_q = 0.0;
    if (ilp64_) {
        std::vector<int64_t> jpvt(static_cast<size_t>(n), 0);
        int64_t m64 = m, n64 = n, k64 = k, lda64 = m, lwork = -1, info = 0;
        reinterpret_cast<dgeqp3_fn_t<int64_t>>(fn_dgeqp3_)(
            &m64, &n64, colA.data(), &lda64, jpvt.data(), tau.data(), &work_q, &lwork, &info);
        if (info != 0) return false;
        int64_t lw1 = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        lwork = -1;
        reinterpret_cast<dorgqr_fn_t<int64_t>>(fn_dorgqr_)(
            &m64, &k64, &k64, colA.data(), &lda64, tau.data(), &work_q, &lwork, &info);
        if (info != 0) return false;
        int64_t lw2 = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        lwork = std::max(lw1, lw2);
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeqp3_fn_t<int64_t>>(fn_dgeqp3_)(
            &m64, &n64, colA.data(), &lda64, jpvt.data(), tau.data(), work.data(), &lwork, &info);
        if (info != 0) return false;
        for (int32_t j = 0; j < n; ++j) piv_out[j] = static_cast<int32_t>(jpvt[j] - 1);
        R_out.assign_zeros(k, n);
        for (int32_t i = 0; i < k; ++i) {
            for (int32_t j = i; j < n; ++j) R_out(i, j) = colA[static_cast<size_t>(j) * m + i];
        }
        reinterpret_cast<dorgqr_fn_t<int64_t>>(fn_dorgqr_)(
            &m64, &k64, &k64, colA.data(), &lda64, tau.data(), work.data(), &lwork, &info);
        if (info != 0) return false;
    } else {
        std::vector<int32_t> jpvt(static_cast<size_t>(n), 0);
        int32_t lwork = -1, info = 0;
        reinterpret_cast<dgeqp3_fn_t<int32_t>>(fn_dgeqp3_)(
            &m, &n, colA.data(), &m, jpvt.data(), tau.data(), &work_q, &lwork, &info);
        if (info != 0) return false;
        int32_t lw1 = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        lwork = -1;
        reinterpret_cast<dorgqr_fn_t<int32_t>>(fn_dorgqr_)(
            &m, &k, &k, colA.data(), &m, tau.data(), &work_q, &lwork, &info);
        if (info != 0) return false;
        int32_t lw2 = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        lwork = std::max(lw1, lw2);
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeqp3_fn_t<int32_t>>(fn_dgeqp3_)(
            &m, &n, colA.data(), &m, jpvt.data(), tau.data(), work.data(), &lwork, &info);
        if (info != 0) return false;
        for (int32_t j = 0; j < n; ++j) piv_out[j] = jpvt[j] - 1;
        R_out.assign_zeros(k, n);
        for (int32_t i = 0; i < k; ++i) {
            for (int32_t j = i; j < n; ++j) R_out(i, j) = colA[static_cast<size_t>(j) * m + i];
        }
        reinterpret_cast<dorgqr_fn_t<int32_t>>(fn_dorgqr_)(
            &m, &k, &k, colA.data(), &m, tau.data(), work.data(), &lwork, &info);
        if (info != 0) return false;
    }
    Q_out.resize(m, k);
    col_to_row_major(m, k, colA.data(), Q_out.ptr());
    return true;
}

bool BlasLapack::qr_full(const Matrix& A, Matrix& Q_out, Matrix& R_out) const {
    int32_t m = A.rows;
    int32_t n = A.cols;
    int32_t k = std::min(m, n);
    if (m == 0) {
        Q_out.assign_zeros(0, 0);
        R_out.assign_zeros(0, n);
        return true;
    }
    std::vector<double> colQ(static_cast<size_t>(m) * std::max(m, n), 0.0);
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            colQ[static_cast<size_t>(j) * m + i] = A(i, j);
        }
    }
    std::vector<double> tau(static_cast<size_t>(k));
    double work_q = 0.0;
    if (ilp64_) {
        int64_t m64 = m, n64 = n, k64 = k, lda64 = m, lwork = -1, info = 0;
        if (k > 0) {
            reinterpret_cast<dgeqrf_fn_t<int64_t>>(fn_dgeqrf_)(
                &m64, &n64, colQ.data(), &lda64, tau.data(), &work_q, &lwork, &info);
            if (info != 0) return false;
            lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dgeqrf_fn_t<int64_t>>(fn_dgeqrf_)(
                &m64, &n64, colQ.data(), &lda64, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return false;
        }
        R_out.assign_zeros(m, n);
        for (int32_t i = 0; i < k; ++i) {
            for (int32_t j = i; j < n; ++j) R_out(i, j) = colQ[static_cast<size_t>(j) * m + i];
        }
        if (k > 0) {
            lwork = -1;
            reinterpret_cast<dorgqr_fn_t<int64_t>>(fn_dorgqr_)(
                &m64, &m64, &k64, colQ.data(), &lda64, tau.data(), &work_q, &lwork, &info);
            if (info != 0) return false;
            lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dorgqr_fn_t<int64_t>>(fn_dorgqr_)(
                &m64, &m64, &k64, colQ.data(), &lda64, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return false;
        } else {
            Q_out = Matrix::eye(m);
            return true;
        }
    } else {
        int32_t lwork = -1, info = 0;
        if (k > 0) {
            reinterpret_cast<dgeqrf_fn_t<int32_t>>(fn_dgeqrf_)(
                &m, &n, colQ.data(), &m, tau.data(), &work_q, &lwork, &info);
            if (info != 0) return false;
            lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dgeqrf_fn_t<int32_t>>(fn_dgeqrf_)(
                &m, &n, colQ.data(), &m, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return false;
        }
        R_out.assign_zeros(m, n);
        for (int32_t i = 0; i < k; ++i) {
            for (int32_t j = i; j < n; ++j) R_out(i, j) = colQ[static_cast<size_t>(j) * m + i];
        }
        if (k > 0) {
            lwork = -1;
            reinterpret_cast<dorgqr_fn_t<int32_t>>(fn_dorgqr_)(
                &m, &m, &k, colQ.data(), &m, tau.data(), &work_q, &lwork, &info);
            if (info != 0) return false;
            lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dorgqr_fn_t<int32_t>>(fn_dorgqr_)(
                &m, &m, &k, colQ.data(), &m, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return false;
        } else {
            Q_out = Matrix::eye(m);
            return true;
        }
    }
    Q_out.resize(m, m);
    col_to_row_major(m, m, colQ.data(), Q_out.ptr());
    return true;
}

bool BlasLapack::svd(const Matrix& A, bool compute_uv, bool full_matrices,
                     Matrix* U_out, std::vector<double>* S_out, Matrix* Vt_out) const {
    int32_t m = A.rows;
    int32_t n = A.cols;
    int32_t k = std::min(m, n);
    std::vector<double> S_loc(static_cast<size_t>(k));
    int32_t u_cols = full_matrices ? m : k;
    int32_t vt_rows = full_matrices ? n : k;
    if (m == 0 || n == 0) {
        if (S_out) S_out->clear();
        if (compute_uv) {
            if (U_out) *U_out = full_matrices ? Matrix::eye(m) : Matrix::zeros(m, k);
            if (Vt_out) *Vt_out = full_matrices ? Matrix::eye(n) : Matrix::zeros(k, n);
        }
        return true;
    }

    char jobz = compute_uv ? (full_matrices ? 'A' : 'S') : 'N';
    std::vector<double> colA(static_cast<size_t>(m) * n);
    row_to_col_major(m, n, A.ptr(), colA.data());
    std::vector<double> colU(compute_uv ? static_cast<size_t>(m) * u_cols : 1);
    std::vector<double> colVt(compute_uv ? static_cast<size_t>(vt_rows) * n : 1);
    int32_t ldu = m;
    int32_t ldvt = compute_uv ? vt_rows : 1;

    bool ok = false;
    double work_q = 0.0;
    if (ilp64_) {
        std::vector<int64_t> iwork(static_cast<size_t>(8) * k);
        int64_t m64 = m, n64 = n, lda64 = m, ldu64 = ldu, ldvt64 = ldvt, lwork = -1, info = 0;
        reinterpret_cast<dgesdd_fn_t<int64_t>>(fn_dgesdd_)(
            &jobz, &m64, &n64, colA.data(), &lda64, S_loc.data(),
            colU.data(), &ldu64, colVt.data(), &ldvt64, &work_q, &lwork, iwork.data(), &info, 1);
        if (info == 0) {
            lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dgesdd_fn_t<int64_t>>(fn_dgesdd_)(
                &jobz, &m64, &n64, colA.data(), &lda64, S_loc.data(),
                colU.data(), &ldu64, colVt.data(), &ldvt64, work.data(), &lwork, iwork.data(), &info, 1);
            ok = (info == 0);
        }
        if (!ok && fn_dgesvd_) {
            row_to_col_major(m, n, A.ptr(), colA.data());
            lwork = -1; info = 0;
            reinterpret_cast<dgesvd_fn_t<int64_t>>(fn_dgesvd_)(
                &jobz, &jobz, &m64, &n64, colA.data(), &lda64, S_loc.data(),
                colU.data(), &ldu64, colVt.data(), &ldvt64, &work_q, &lwork, &info, 1, 1);
            if (info == 0) {
                lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
                std::vector<double> work(static_cast<size_t>(lwork));
                reinterpret_cast<dgesvd_fn_t<int64_t>>(fn_dgesvd_)(
                    &jobz, &jobz, &m64, &n64, colA.data(), &lda64, S_loc.data(),
                    colU.data(), &ldu64, colVt.data(), &ldvt64, work.data(), &lwork, &info, 1, 1);
                ok = (info == 0);
            }
        }
    } else {
        std::vector<int32_t> iwork(static_cast<size_t>(8) * k);
        int32_t lwork = -1, info = 0;
        reinterpret_cast<dgesdd_fn_t<int32_t>>(fn_dgesdd_)(
            &jobz, &m, &n, colA.data(), &m, S_loc.data(),
            colU.data(), &ldu, colVt.data(), &ldvt, &work_q, &lwork, iwork.data(), &info, 1);
        if (info == 0) {
            lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
            std::vector<double> work(static_cast<size_t>(lwork));
            reinterpret_cast<dgesdd_fn_t<int32_t>>(fn_dgesdd_)(
                &jobz, &m, &n, colA.data(), &m, S_loc.data(),
                colU.data(), &ldu, colVt.data(), &ldvt, work.data(), &lwork, iwork.data(), &info, 1);
            ok = (info == 0);
        }
        if (!ok && fn_dgesvd_) {
            row_to_col_major(m, n, A.ptr(), colA.data());
            lwork = -1; info = 0;
            reinterpret_cast<dgesvd_fn_t<int32_t>>(fn_dgesvd_)(
                &jobz, &jobz, &m, &n, colA.data(), &m, S_loc.data(),
                colU.data(), &ldu, colVt.data(), &ldvt, &work_q, &lwork, &info, 1, 1);
            if (info == 0) {
                lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
                std::vector<double> work(static_cast<size_t>(lwork));
                reinterpret_cast<dgesvd_fn_t<int32_t>>(fn_dgesvd_)(
                    &jobz, &jobz, &m, &n, colA.data(), &m, S_loc.data(),
                    colU.data(), &ldu, colVt.data(), &ldvt, work.data(), &lwork, &info, 1, 1);
                ok = (info == 0);
            }
        }
    }
    if (!ok) return false;
    if (S_out) *S_out = std::move(S_loc);
    if (compute_uv) {
        if (U_out) {
            U_out->resize(m, u_cols);
            col_to_row_major(m, u_cols, colU.data(), U_out->ptr());
        }
        if (Vt_out) {
            Vt_out->resize(vt_rows, n);
            col_to_row_major(vt_rows, n, colVt.data(), Vt_out->ptr());
        }
    }
    return true;
}

bool BlasLapack::schur_sorted(int32_t n, double* colA, double* colQ, int32_t& k,
                              int64_t (*select)(const double*, const double*), std::vector<double>* wr_out,
                              std::vector<double>* wi_out) const {
    k = 0;
    if (n == 0) return true;
    std::vector<double> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    std::vector<int64_t> bwork(static_cast<size_t>(n));    // LOGICAL of either integer width
    double work_q = 0.0;
    const char jobvs = 'V', sort = 'S';
    if (ilp64_) {
        int64_t n64 = n, sdim = 0, lwork = -1, info = 0;
        reinterpret_cast<dgees_fn_t<int64_t>>(fn_dgees_)(&jobvs, &sort, select, &n64, colA, &n64, &sdim, wr.data(),
            wi.data(), colQ, &n64, &work_q, &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgees_fn_t<int64_t>>(fn_dgees_)(&jobvs, &sort, select, &n64, colA, &n64, &sdim, wr.data(),
            wi.data(), colQ, &n64, work.data(), &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        k = static_cast<int32_t>(sdim);
        if (wr_out) *wr_out = wr;
        if (wi_out) *wi_out = wi;
    } else {
        int32_t sdim = 0, lwork = -1, info = 0;
        reinterpret_cast<dgees_fn_t<int32_t>>(fn_dgees_)(&jobvs, &sort, select, &n, colA, &n, &sdim, wr.data(),
            wi.data(), colQ, &n, &work_q, &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgees_fn_t<int32_t>>(fn_dgees_)(&jobvs, &sort, select, &n, colA, &n, &sdim, wr.data(),
            wi.data(), colQ, &n, work.data(), &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        k = sdim;
        if (wr_out) *wr_out = wr;
        if (wi_out) *wi_out = wi;
    }
    return true;
}

bool BlasLapack::sylvester(int32_t m, int32_t n, const double* colA, const double* colB, double* colC,
                           double& scale) const {
    scale = 1.0;
    if (m == 0 || n == 0) return true;
    const char trans = 'N';
    if (ilp64_) {
        int64_t isgn = -1, m64 = m, n64 = n, info = 0;
        reinterpret_cast<dtrsyl_fn_t<int64_t>>(fn_dtrsyl_)(&trans, &trans, &isgn, &m64, &n64, colA, &m64, colB, &n64,
            colC, &m64, &scale, &info, 1, 1);
        return info >= 0;
    }
    int32_t isgn = -1, info = 0;
    reinterpret_cast<dtrsyl_fn_t<int32_t>>(fn_dtrsyl_)(&trans, &trans, &isgn, &m, &n, colA, &m, colB, &n, colC, &m,
        &scale, &info, 1, 1);
    return info >= 0;
}

namespace {
int64_t select_none(const std::complex<double>*) { return 0; }
}  // namespace

bool BlasLapack::schur_complex(int32_t n, std::complex<double>* colA, std::complex<double>* colQ) const {
    using cd = std::complex<double>;
    if (n == 0) return true;
    std::vector<cd> w(static_cast<size_t>(n));
    std::vector<double> rwork(static_cast<size_t>(n));
    std::vector<int64_t> bwork(static_cast<size_t>(n));    // LOGICAL of either integer width, not referenced
    cd work_q(0.0, 0.0);
    const char jobvs = 'V', sort = 'N';
    if (ilp64_) {
        int64_t n64 = n, sdim = 0, lwork = -1, info = 0;
        auto f = reinterpret_cast<zgees_fn_t<int64_t>>(fn_zgees_);
        f(&jobvs, &sort, select_none, &n64, colA, &n64, &sdim, w.data(), colQ, &n64, &work_q, &lwork, rwork.data(),
          bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q.real()));
        std::vector<cd> work(static_cast<size_t>(lwork));
        f(&jobvs, &sort, select_none, &n64, colA, &n64, &sdim, w.data(), colQ, &n64, work.data(), &lwork, rwork.data(),
          bwork.data(), &info, 1, 1);
        return info == 0;
    }
    int32_t sdim = 0, lwork = -1, info = 0;
    auto f = reinterpret_cast<zgees_fn_t<int32_t>>(fn_zgees_);
    f(&jobvs, &sort, select_none, &n, colA, &n, &sdim, w.data(), colQ, &n, &work_q, &lwork, rwork.data(), bwork.data(),
      &info, 1, 1);
    if (info != 0) return false;
    lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q.real()));
    std::vector<cd> work(static_cast<size_t>(lwork));
    f(&jobvs, &sort, select_none, &n, colA, &n, &sdim, w.data(), colQ, &n, work.data(), &lwork, rwork.data(),
      bwork.data(), &info, 1, 1);
    return info == 0;
}

namespace {
int64_t select_none_real(const double*, const double*) { return 0; }
}  // namespace

bool BlasLapack::schur_complex_of_real(int32_t n, const double* colA, std::complex<double>* colT,
                                       std::complex<double>* colQ) const {
    using cd = std::complex<double>;
    if (n == 0) return true;
    const size_t nn = static_cast<size_t>(n) * n;
    std::vector<double> t(colA, colA + nn), z(nn), wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    std::vector<int64_t> bwork(static_cast<size_t>(n));    // LOGICAL of either integer width, not referenced
    double work_q = 0.0;
    const char jobvs = 'V', sort = 'N';
    if (ilp64_) {
        int64_t n64 = n, sdim = 0, lwork = -1, info = 0;
        auto f = reinterpret_cast<dgees_fn_t<int64_t>>(fn_dgees_);
        f(&jobvs, &sort, select_none_real, &n64, t.data(), &n64, &sdim, wr.data(), wi.data(), z.data(), &n64, &work_q,
          &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        f(&jobvs, &sort, select_none_real, &n64, t.data(), &n64, &sdim, wr.data(), wi.data(), z.data(), &n64,
          work.data(), &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
    } else {
        int32_t sdim = 0, lwork = -1, info = 0;
        auto f = reinterpret_cast<dgees_fn_t<int32_t>>(fn_dgees_);
        f(&jobvs, &sort, select_none_real, &n, t.data(), &n, &sdim, wr.data(), wi.data(), z.data(), &n, &work_q, &lwork,
          bwork.data(), &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        f(&jobvs, &sort, select_none_real, &n, t.data(), &n, &sdim, wr.data(), wi.data(), z.data(), &n, work.data(),
          &lwork, bwork.data(), &info, 1, 1);
        if (info != 0) return false;
    }
    for (size_t q = 0; q < nn; ++q) {
        colT[q] = cd(t[q], 0.0);
        colQ[q] = cd(z[q], 0.0);
    }
    auto T = [&](int32_t i, int32_t j) -> cd& { return colT[static_cast<size_t>(j) * n + i]; };
    auto Q = [&](int32_t i, int32_t j) -> cd& { return colQ[static_cast<size_t>(j) * n + i]; };
    for (int32_t m = n - 1; m >= 1; --m) {
        if (t[static_cast<size_t>(m - 1) * n + m] == 0.0) continue;
        // the block [[a, b], [c, d]] (rows and columns m - 1, m); mu its eigenvalue with Im > 0 and v = (mu - d, c) / r
        // its eigenvector; G = [[conj v1, v2], [-v2, v1]] (v2 real) puts mu at (m - 1, m - 1) and 0 at (m, m - 1)
        const double a = t[static_cast<size_t>(m - 1) * n + m - 1], b = t[static_cast<size_t>(m) * n + m - 1];
        const double c = t[static_cast<size_t>(m - 1) * n + m], d = t[static_cast<size_t>(m) * n + m];
        const double p = 0.5 * (a - d), disc = p * p + b * c;
        const cd mu(0.5 * (a + d), std::sqrt(std::max(-disc, 0.0)));
        const cd e = mu - d;
        const double r = std::sqrt(std::norm(e) + c * c);
        const cd v1 = e / r;
        const double v2 = c / r;
        for (int32_t j = m - 1; j < n; ++j) {
            const cd x = T(m - 1, j), y = T(m, j);
            T(m - 1, j) = std::conj(v1) * x + v2 * y;
            T(m, j) = -v2 * x + v1 * y;
        }
        for (int32_t i = 0; i <= m; ++i) {
            const cd x = T(i, m - 1), y = T(i, m);
            T(i, m - 1) = x * v1 + y * v2;
            T(i, m) = -x * v2 + y * std::conj(v1);
        }
        for (int32_t i = 0; i < n; ++i) {
            const cd x = Q(i, m - 1), y = Q(i, m);
            Q(i, m - 1) = x * v1 + y * v2;
            Q(i, m) = -x * v2 + y * std::conj(v1);
        }
        T(m, m - 1) = cd(0.0, 0.0);
        --m;
    }
    return true;
}

bool BlasLapack::reorder_schur_complex(int32_t n, const std::vector<bool>& select, std::complex<double>* colT,
                                       std::complex<double>* colQ, double& sep) const {
    using cd = std::complex<double>;
    sep = 0.0;
    if (n == 0) return true;
    int32_t m = 0;
    for (int32_t i = 0; i < n; ++i) m += select[static_cast<size_t>(i)] ? 1 : 0;
    const int32_t lw = std::max<int32_t>(1, 2 * m * (n - m));
    std::vector<cd> w(static_cast<size_t>(n)), work(static_cast<size_t>(lw));
    double s = 0.0;
    const char job = 'V', compq = 'V';
    if (ilp64_) {
        std::vector<int64_t> sel(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) sel[static_cast<size_t>(i)] = select[static_cast<size_t>(i)] ? 1 : 0;
        int64_t n64 = n, m64 = 0, lw64 = lw, info = 0;
        reinterpret_cast<ztrsen_fn_t<int64_t>>(fn_ztrsen_)(&job, &compq, sel.data(), &n64, colT, &n64, colQ, &n64,
            w.data(), &m64, &s, &sep, work.data(), &lw64, &info, 1, 1);
        return info == 0;
    }
    std::vector<int32_t> sel(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) sel[static_cast<size_t>(i)] = select[static_cast<size_t>(i)] ? 1 : 0;
    int32_t m32 = 0, lw32 = lw, info = 0;
    reinterpret_cast<ztrsen_fn_t<int32_t>>(fn_ztrsen_)(&job, &compq, sel.data(), &n, colT, &n, colQ, &n, w.data(),
        &m32, &s, &sep, work.data(), &lw32, &info, 1, 1);
    return info == 0;
}

bool BlasLapack::sylvester_complex(int32_t m, int32_t n, const std::complex<double>* colA,
                                   const std::complex<double>* colB, std::complex<double>* colC, double& scale) const {
    scale = 1.0;
    if (m == 0 || n == 0) return true;
    const char trans = 'N';
    if (ilp64_) {
        int64_t isgn = -1, m64 = m, n64 = n, info = 0;
        reinterpret_cast<ztrsyl_fn_t<int64_t>>(fn_ztrsyl_)(&trans, &trans, &isgn, &m64, &n64, colA, &m64, colB, &n64,
            colC, &m64, &scale, &info, 1, 1);
        return info >= 0;
    }
    int32_t isgn = -1, info = 0;
    reinterpret_cast<ztrsyl_fn_t<int32_t>>(fn_ztrsyl_)(&trans, &trans, &isgn, &m, &n, colA, &m, colB, &n, colC, &m,
        &scale, &info, 1, 1);
    return info >= 0;
}

bool BlasLapack::eigvals(const Matrix& A, std::vector<std::complex<double>>& out) const {
    int32_t n = A.rows;
    out.resize(static_cast<size_t>(n));
    if (n == 0) return true;
    std::vector<double> colA(static_cast<size_t>(n) * n);
    row_to_col_major(n, n, A.ptr(), colA.data());
    std::vector<double> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    double dum = 0.0;
    double work_q = 0.0;
    char job = 'N';
    if (ilp64_) {
        int64_t n64 = n, lda64 = n, ld1 = 1, lwork = -1, info = 0;
        reinterpret_cast<dgeev_fn_t<int64_t>>(fn_dgeev_)(
            &job, &job, &n64, colA.data(), &lda64, wr.data(), wi.data(),
            &dum, &ld1, &dum, &ld1, &work_q, &lwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeev_fn_t<int64_t>>(fn_dgeev_)(
            &job, &job, &n64, colA.data(), &lda64, wr.data(), wi.data(),
            &dum, &ld1, &dum, &ld1, work.data(), &lwork, &info, 1, 1);
        if (info != 0) return false;
    } else {
        int32_t ld1 = 1, lwork = -1, info = 0;
        reinterpret_cast<dgeev_fn_t<int32_t>>(fn_dgeev_)(
            &job, &job, &n, colA.data(), &n, wr.data(), wi.data(),
            &dum, &ld1, &dum, &ld1, &work_q, &lwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeev_fn_t<int32_t>>(fn_dgeev_)(
            &job, &job, &n, colA.data(), &n, wr.data(), wi.data(),
            &dum, &ld1, &dum, &ld1, work.data(), &lwork, &info, 1, 1);
        if (info != 0) return false;
    }
    for (int32_t i = 0; i < n; ++i) {
        out[i] = std::complex<double>(wr[i], wi[i]);
    }
    return true;
}

bool BlasLapack::eig(const Matrix& A, std::vector<std::complex<double>>& vals, Matrix& VR) const {
    int32_t n = A.rows;
    vals.resize(static_cast<size_t>(n));
    VR.resize(n, n);
    if (n == 0) return true;
    std::vector<double> colA(static_cast<size_t>(n) * n);
    row_to_col_major(n, n, A.ptr(), colA.data());
    std::vector<double> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    std::vector<double> colV(static_cast<size_t>(n) * n);
    double dum = 0.0;
    double work_q = 0.0;
    char jobl = 'N', jobr = 'V';
    if (ilp64_) {
        int64_t n64 = n, lda64 = n, ld1 = 1, ldv = n, lwork = -1, info = 0;
        reinterpret_cast<dgeev_fn_t<int64_t>>(fn_dgeev_)(
            &jobl, &jobr, &n64, colA.data(), &lda64, wr.data(), wi.data(),
            &dum, &ld1, colV.data(), &ldv, &work_q, &lwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeev_fn_t<int64_t>>(fn_dgeev_)(
            &jobl, &jobr, &n64, colA.data(), &lda64, wr.data(), wi.data(),
            &dum, &ld1, colV.data(), &ldv, work.data(), &lwork, &info, 1, 1);
        if (info != 0) return false;
    } else {
        int32_t ld1 = 1, ldv = n, lwork = -1, info = 0;
        reinterpret_cast<dgeev_fn_t<int32_t>>(fn_dgeev_)(
            &jobl, &jobr, &n, colA.data(), &n, wr.data(), wi.data(),
            &dum, &ld1, colV.data(), &ldv, &work_q, &lwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        std::vector<double> work(static_cast<size_t>(lwork));
        reinterpret_cast<dgeev_fn_t<int32_t>>(fn_dgeev_)(
            &jobl, &jobr, &n, colA.data(), &n, wr.data(), wi.data(),
            &dum, &ld1, colV.data(), &ldv, work.data(), &lwork, &info, 1, 1);
        if (info != 0) return false;
    }
    for (int32_t i = 0; i < n; ++i) vals[i] = std::complex<double>(wr[i], wi[i]);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) VR(i, j) = colV[static_cast<size_t>(j) * n + i];
    }
    return true;
}

bool BlasLapack::sym_eigh(const Matrix& A, std::vector<double>& w_out, Matrix& Q_out) const {
    int32_t n = A.rows;
    w_out.resize(static_cast<size_t>(n));
    if (n == 0) {
        Q_out.assign_zeros(0, 0);
        return true;
    }
    std::vector<double> colA(static_cast<size_t>(n) * n);
    row_to_col_major(n, n, A.ptr(), colA.data());
    char jobz = 'V', uplo = 'U';
    double work_q = 0.0;
    if (ilp64_) {
        int64_t n64 = n, lda64 = n, lwork = -1, liwork = -1, iwork_q = 0, info = 0;
        reinterpret_cast<dsyevd_fn_t<int64_t>>(fn_dsyevd_)(
            &jobz, &uplo, &n64, colA.data(), &lda64, w_out.data(), &work_q, &lwork, &iwork_q, &liwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
        liwork = std::max<int64_t>(1, iwork_q);
        std::vector<double> work(static_cast<size_t>(lwork));
        std::vector<int64_t> iwork(static_cast<size_t>(liwork));
        reinterpret_cast<dsyevd_fn_t<int64_t>>(fn_dsyevd_)(
            &jobz, &uplo, &n64, colA.data(), &lda64, w_out.data(), work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
        if (info != 0) return false;
    } else {
        int32_t lwork = -1, liwork = -1, iwork_q = 0, info = 0;
        reinterpret_cast<dsyevd_fn_t<int32_t>>(fn_dsyevd_)(
            &jobz, &uplo, &n, colA.data(), &n, w_out.data(), &work_q, &lwork, &iwork_q, &liwork, &info, 1, 1);
        if (info != 0) return false;
        lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
        liwork = std::max<int32_t>(1, iwork_q);
        std::vector<double> work(static_cast<size_t>(lwork));
        std::vector<int32_t> iwork(static_cast<size_t>(liwork));
        reinterpret_cast<dsyevd_fn_t<int32_t>>(fn_dsyevd_)(
            &jobz, &uplo, &n, colA.data(), &n, w_out.data(), work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
        if (info != 0) return false;
    }
    Q_out.resize(n, n);
    col_to_row_major(n, n, colA.data(), Q_out.ptr());
    return true;
}

bool BlasLapack::balance_scale(const Matrix& A, Matrix& B_out, std::vector<double>& scale_out) const {
    int32_t n = A.rows;
    scale_out.assign(static_cast<size_t>(n), 1.0);
    if (n == 0) {
        B_out.assign_zeros(0, 0);
        return true;
    }
    std::vector<double> colA(static_cast<size_t>(n) * n);
    row_to_col_major(n, n, A.ptr(), colA.data());
    std::vector<double> ps(static_cast<size_t>(n), 1.0);
    char job = 'S';
    int32_t lo = 0, hi = n - 1;
    if (ilp64_) {
        int64_t n64 = n, lda64 = n, ilo = 1, ihi = n, info = 0;
        reinterpret_cast<dgebal_fn_t<int64_t>>(fn_dgebal_)(
            &job, &n64, colA.data(), &lda64, &ilo, &ihi, ps.data(), &info, 1);
        if (info != 0) return false;
        lo = static_cast<int32_t>(ilo - 1);
        hi = static_cast<int32_t>(ihi - 1);
    } else {
        int32_t ilo = 1, ihi = n, info = 0;
        reinterpret_cast<dgebal_fn_t<int32_t>>(fn_dgebal_)(
            &job, &n, colA.data(), &n, &ilo, &ihi, ps.data(), &info, 1);
        if (info != 0) return false;
        lo = ilo - 1;
        hi = ihi - 1;
    }
    for (int32_t i = lo; i <= hi && i < n; ++i) {
        if (i >= 0) scale_out[i] = ps[i];
    }
    B_out.resize(n, n);
    col_to_row_major(n, n, colA.data(), B_out.ptr());
    return true;
}

bool BlasLapack::lstsq(const Matrix& A, const Matrix& B, Matrix& X_out) const {
    int32_t m = A.rows;
    int32_t n = A.cols;
    int32_t nrhs = B.cols;
    if (m == 0 || n == 0) {
        X_out.assign_zeros(n, nrhs);
        return true;
    }
    int32_t ldb = std::max(m, n);
    int32_t k = std::min(m, n);
    std::vector<double> colA(static_cast<size_t>(m) * n);
    std::vector<double> colB(static_cast<size_t>(ldb) * nrhs, 0.0);
    row_to_col_major(m, n, A.ptr(), colA.data());
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < nrhs; ++j) {
            colB[static_cast<size_t>(j) * ldb + i] = B(i, j);
        }
    }
    std::vector<double> S(static_cast<size_t>(k));
    double rcond = static_cast<double>(std::max(m, n)) * MACHINE_EPSILON;
    double work_q = 0.0;
    bool ok = false;

    if (ilp64_) {
        int64_t m64 = m, n64 = n, nr64 = nrhs, lda64 = m, ldb64 = ldb, rank = 0;
        int64_t lwork = -1, iwork_q = 0, info = 0;
        reinterpret_cast<dgelsd_fn_t<int64_t>>(fn_dgelsd_)(
            &m64, &n64, &nr64, colA.data(), &lda64, colB.data(), &ldb64,
            S.data(), &rcond, &rank, &work_q, &lwork, &iwork_q, &info);
        if (info == 0) {
            lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
            int64_t liwork = std::max<int64_t>(1, iwork_q);
            std::vector<double> work(static_cast<size_t>(lwork));
            std::vector<int64_t> iwork(static_cast<size_t>(liwork));
            reinterpret_cast<dgelsd_fn_t<int64_t>>(fn_dgelsd_)(
                &m64, &n64, &nr64, colA.data(), &lda64, colB.data(), &ldb64,
                S.data(), &rcond, &rank, work.data(), &lwork, iwork.data(), &info);
            ok = (info == 0);
        }
        if (!ok && fn_dgelsy_) {
            row_to_col_major(m, n, A.ptr(), colA.data());
            std::fill(colB.begin(), colB.end(), 0.0);
            for (int32_t i = 0; i < m; ++i) {
                for (int32_t j = 0; j < nrhs; ++j) colB[static_cast<size_t>(j) * ldb + i] = B(i, j);
            }
            std::vector<int64_t> jpvt(static_cast<size_t>(n), 0);
            double rcond_y = std::max(m, n) * MACHINE_EPSILON;
            lwork = -1; info = 0;
            reinterpret_cast<dgelsy_fn_t<int64_t>>(fn_dgelsy_)(
                &m64, &n64, &nr64, colA.data(), &lda64, colB.data(), &ldb64,
                jpvt.data(), &rcond_y, &rank, &work_q, &lwork, &info);
            if (info == 0) {
                lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
                std::vector<double> work(static_cast<size_t>(lwork));
                reinterpret_cast<dgelsy_fn_t<int64_t>>(fn_dgelsy_)(
                    &m64, &n64, &nr64, colA.data(), &lda64, colB.data(), &ldb64,
                    jpvt.data(), &rcond_y, &rank, work.data(), &lwork, &info);
                ok = (info == 0);
            }
        }
    } else {
        int32_t rank = 0, lwork = -1, iwork_q = 0, info = 0;
        reinterpret_cast<dgelsd_fn_t<int32_t>>(fn_dgelsd_)(
            &m, &n, &nrhs, colA.data(), &m, colB.data(), &ldb,
            S.data(), &rcond, &rank, &work_q, &lwork, &iwork_q, &info);
        if (info == 0) {
            lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
            int32_t liwork = std::max<int32_t>(1, iwork_q);
            std::vector<double> work(static_cast<size_t>(lwork));
            std::vector<int32_t> iwork(static_cast<size_t>(liwork));
            reinterpret_cast<dgelsd_fn_t<int32_t>>(fn_dgelsd_)(
                &m, &n, &nrhs, colA.data(), &m, colB.data(), &ldb,
                S.data(), &rcond, &rank, work.data(), &lwork, iwork.data(), &info);
            ok = (info == 0);
        }
        if (!ok && fn_dgelsy_) {
            row_to_col_major(m, n, A.ptr(), colA.data());
            std::fill(colB.begin(), colB.end(), 0.0);
            for (int32_t i = 0; i < m; ++i) {
                for (int32_t j = 0; j < nrhs; ++j) colB[static_cast<size_t>(j) * ldb + i] = B(i, j);
            }
            std::vector<int32_t> jpvt(static_cast<size_t>(n), 0);
            double rcond_y = std::max(m, n) * MACHINE_EPSILON;
            lwork = -1; info = 0;
            reinterpret_cast<dgelsy_fn_t<int32_t>>(fn_dgelsy_)(
                &m, &n, &nrhs, colA.data(), &m, colB.data(), &ldb,
                jpvt.data(), &rcond_y, &rank, &work_q, &lwork, &info);
            if (info == 0) {
                lwork = std::max<int32_t>(1, static_cast<int32_t>(work_q));
                std::vector<double> work(static_cast<size_t>(lwork));
                reinterpret_cast<dgelsy_fn_t<int32_t>>(fn_dgelsy_)(
                    &m, &n, &nrhs, colA.data(), &m, colB.data(), &ldb,
                    jpvt.data(), &rcond_y, &rank, work.data(), &lwork, &info);
                ok = (info == 0);
            }
        }
    }
    if (!ok) return false;
    X_out.resize(n, nrhs);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < nrhs; ++j) {
            X_out(i, j) = colB[static_cast<size_t>(j) * ldb + i];
        }
    }
    return true;
}

int32_t BlasLapack::zgetrf_col(int32_t m, int32_t n, std::complex<double>* colA, int32_t lda,
                               std::vector<int64_t>& ipiv) const {
    int32_t k = std::min(m, n);
    ipiv.resize(static_cast<size_t>(k));
    if (k == 0) return 0;
    if (ilp64_) {
        int64_t m64 = m, n64 = n, lda64 = lda, info = 0;
        reinterpret_cast<zgetrf_fn_t<int64_t>>(fn_zgetrf_)(&m64, &n64, colA, &lda64, ipiv.data(), &info);
        return static_cast<int32_t>(info);
    } else {
        std::vector<int32_t> ip32(static_cast<size_t>(k));
        int32_t info = 0;
        reinterpret_cast<zgetrf_fn_t<int32_t>>(fn_zgetrf_)(&m, &n, colA, &lda, ip32.data(), &info);
        for (int32_t i = 0; i < k; ++i) ipiv[i] = ip32[i];
        return info;
    }
}

int32_t BlasLapack::zgetrs_col(char trans, int32_t n, int32_t nrhs, const std::complex<double>* colLU, int32_t lda,
                               const std::vector<int64_t>& ipiv, std::complex<double>* colB, int32_t ldb) const {
    if (n == 0 || nrhs == 0) return 0;
    if (ilp64_) {
        int64_t n64 = n, nr64 = nrhs, lda64 = lda, ldb64 = ldb, info = 0;
        reinterpret_cast<zgetrs_fn_t<int64_t>>(fn_zgetrs_)(
            &trans, &n64, &nr64, colLU, &lda64, ipiv.data(), colB, &ldb64, &info, 1);
        return static_cast<int32_t>(info);
    } else {
        std::vector<int32_t> ip32(ipiv.size());
        for (size_t i = 0; i < ipiv.size(); ++i) ip32[i] = static_cast<int32_t>(ipiv[i]);
        int32_t info = 0;
        reinterpret_cast<zgetrs_fn_t<int32_t>>(fn_zgetrs_)(
            &trans, &n, &nrhs, colLU, &lda, ip32.data(), colB, &ldb, &info, 1);
        return info;
    }
}

} // namespace pwlsim
