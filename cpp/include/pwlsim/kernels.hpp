#pragma once

#include "blas_lapack.hpp"
#include "dd.hpp"
#include "types.hpp"
#include <complex>
#include <cstdint>
#include <vector>

namespace pwlsim {

// ============================================================================
// Compact Matrix Exponentials (E = exp(M*tau) - I) & Integrals
// ============================================================================

// Partition indices for block-triangular / decoupled dynamics
struct BlockGroup {
    std::vector<int32_t> rows; // evolving rows in global coordinates
    std::vector<int32_t> cols; // evolving rows + used constant columns
    int32_t cut = 0;           // > 0 means lower block-triangular split at `cut`
};

// Returns empty optional-equivalent (false) when one dense group covers >= 93% of M
bool block_partition(const Matrix& M, std::vector<BlockGroup>& groups_out);

// Full matrix exponential levels E[j] = exp(M * tau * 2^-j) - I, j = 0..max(s, levels)
// When levels == 0, returns vector of length 1 containing E[0] = exp(M * tau) - I.
std::vector<Matrix> expm_e_real(const Matrix& M, double tau, int32_t levels = 0,
                                double theta = TAYLOR_NORM_LIMIT, bool use_blocks = true);

struct ManifoldMap;
// Compact top-rows exponential: bottom rows (n_top..N-1) of M must be zero.
// Each returned Matrix has shape (n_top x N). If levels == 0, returns size 1.  With levels > 0 the chain is doubled
// from its Taylor level down to level `lowest` only; the entries below it are empty (the levels it holds are those of
// the full chain).  With a manifold map every level returned is that of the configuration's minimal coordinates,
// Pi Phi Pi - I (project_top, beta 0, gamma 1, applied to each level of the chain).
std::vector<Matrix> expm_e_top(const Matrix& M, int32_t n_top, double tau, int32_t levels = 0,
                               double theta = TAYLOR_NORM_LIMIT, bool use_blocks = true, int32_t lowest = 0,
                               const ManifoldMap* map = nullptr);

// Complex matrix exponential E = exp(M * tau) - I (levels == 0 only, used by Fourier E-form)
CMatrix expm_e_complex(const CMatrix& M, double tau, double theta = TAYLOR_NORM_LIMIT);

// Exact integral Taylor bases on compact top rows (n_top x N):
// psi1(tau) = int_0^tau exp(M s) ds  (bottom N - n_top rows are [0, tau * I])
// pt(tau)   = int_0^tau (exp(M s) - I) ds (bottom N - n_top rows are 0)
Matrix psi1_taylor_top(const Matrix& M, int32_t n_top, double tau, double tol = 1e-19);
Matrix pt_taylor_top(const Matrix& M, int32_t n_top, double tau, double tol = 1e-19);

// Map of a configuration's minimal coordinates written in z = [x; u]: Pi = I - Z K, Z = [P; 0], K = [C' c']
// (k x N), K Z = I.  project_top replaces the top rows X (n_top x N) of an augmented propagator table whose bottom
// rows are [0, beta I] by the top rows of Pi X Pi - gamma Z K:
//   levels E (beta 0, gamma 1) -> Pi E Pi - Z K = G - I with G = Pi Phi Pi; first integrals psi1 (beta tau, gamma 0);
//   offsets pt (beta 0, gamma tau).  The configuration's flow keeps K z constant, so the propagator of the redundant z
// carries the constraint residual with multiplier 1 (rounding accumulates in it); G maps onto the manifold (multiplier
// 0), and the doubling / power / integral recurrences of the tables are unchanged (python: kernels.project_propagator).
struct ManifoldMap {
    bool valid = false;
    Matrix K;   // k x N
    Matrix P;   // n x k
};
void project_top(Matrix& X, const ManifoldMap& map, int32_t n_top, double beta, double gamma);

// Build all first_integrals levels psi1_top[0..L] (each n_top x N) from E_top[0..L]; with a manifold map, the base
// level is projected (project_top, beta = tau_L) so that the table is that of the minimal coordinates
std::vector<Matrix> build_first_integrals_top(const Matrix& M, int32_t n_top, double h,
                                              const std::vector<Matrix>& E_top,
                                              const ManifoldMap* map = nullptr);
// The first integral over 2 tau from the level of step tau: 2 psi + E_xx psi + tau E_xu (top rows)
Matrix first_integral_doubled(const Matrix& E_half, const Matrix& psi_half, int32_t n_top, double tau_half);

// Binary digits of frac in [0, 1): levels j in 1..L
std::vector<int32_t> dyadic_bits(double frac, int32_t L);

// ============================================================================
// Equilibration, Equilibrated LU, Null Spaces & Tie-Safe Pivots
// ============================================================================
bool equilibrate(const Matrix& G, Matrix& G_scaled, std::vector<double>& dr, std::vector<double>& dc);
void equilibrate_safe(const Matrix& G, Matrix& G_scaled, std::vector<double>& dr, std::vector<double>& dc);

struct LUFactor {
    bool valid = false;
    int32_t n = 0;
    std::vector<double> colLU;
    std::vector<int64_t> ipiv;
    std::vector<double> dr;
    std::vector<double> dc;
    Matrix G2; // row-major equilibrated matrix for iterative refinement
    double rcond = 0.0;
};

LUFactor factorize_lu(const Matrix& G);
bool solve_lu(const LUFactor& fac, const Matrix& rhs, Matrix& X_out, double& rcond_out);
bool try_solve(const Matrix& G, const Matrix& rhs, Matrix& X_out, double& rcond_out);

Matrix null_left(const Matrix& A, double rtol = 1e-13);
// null_left and the relative rounding of its basis: max(rows, cols) eps s_max / s_gap of the equilibrated matrix
// (python kernels._null_left_rounding)
Matrix null_left_rounding(const Matrix& A, double& rounding, double rtol = 1e-13);
Matrix null_right(const Matrix& A, double rtol = 1e-13);
std::vector<int32_t> pivots_tiesafe(const Matrix& B, double rtol = PIVOT_TIE_TOLERANCE);

// ============================================================================
// Factored Moment Kernels (Increment Flow, Gauss/QR Moments, Quad Refinement)
// ============================================================================
struct BalancedFlow {
    std::vector<int32_t> active;
    std::vector<double> scale;
    Matrix linear; // active.size() x active.size()
};

BalancedFlow balanced_flow(const Matrix& M);
void forcing_words(const Matrix& M, const std::vector<int32_t>& active,
                   const double* initial, std::vector<double>& high_out, std::vector<double>& low_out);
Matrix increment_flow(const Matrix& M, const double* initial, const BalancedFlow& bal);

struct IncrementMoments {
    std::vector<double> mean; // length n (n = active.size() + 2)
    Matrix factor;            // (n x n) such that W_norm ~ factor * factor^T
};

IncrementMoments increment_moments(const Matrix& flow, double duration, bool square_root = true);

// Quad-precision (__float128) increment mean (bottom 2 rows of flow are zero)
std::vector<qreal> refined_increment_mean(const QMatrix& generator, double duration);
// the same in software __float128 (reference; ~10x slower)
std::vector<qreal> refined_increment_mean_quad(const QMatrix& generator, double duration);

struct CoordTransform {
    int32_t pivot = 0;
    std::vector<double> change;
};

void observable_coordinates(Matrix& flow, const double* output, int32_t len,
                            std::vector<CoordTransform>& transforms_out);
void observable_coordinates_quad(QMatrix& flow, const qreal* output, int32_t len,
                                 std::vector<CoordTransform>& transforms_out);

inline double near_ideal_knee(double t0, double S, double k, double c) noexcept {
    if (!std::isfinite(c)) return t0;
    double rhs = std::max((k * MACHINE_EPSILON) * S, (c * c) / t0);
    return std::min(t0, rhs);
}

} // namespace pwlsim
