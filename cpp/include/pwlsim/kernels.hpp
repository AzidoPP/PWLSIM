#pragma once

#include "blas_lapack.hpp"
#include "dd.hpp"
#include "types.hpp"
#include <complex>
#include <cstdint>
#include <vector>

namespace pwlsim {

// ============================================================================
// Compact Matrix Exponentials (E = exp(M*tau) - I)
// ============================================================================

struct ManifoldMap;
// squarings of the Taylor series of a matrix of 1-norm nrm: nrm 2^-s <= TAYLOR_NORM_LIMIT
int32_t squarings(double nrm);
// The top rows (n_top x N) of E[j] = exp(M tau 2^-j) - I, j = 0 .. max(s, levels), of a matrix whose rows n_top .. N-1
// are zero (s: the squarings the norm of M tau needs); levels 0: E[0] alone.  With levels > 0 the chain is doubled from
// its Taylor level down to level `lowest` only; the entries below it are empty (the levels it holds are those of the
// full chain).  With a manifold map every level returned is that of the configuration's minimal coordinates,
// Pi Phi Pi - I (project_top applied to each level of the chain).
std::vector<Matrix> expm_e_top(const Matrix& M, int32_t n_top, double tau, int32_t levels = 0, int32_t lowest = 0,
                               const ManifoldMap* map = nullptr);

// Complex matrix exponential E = exp(M * tau) - I (levels == 0 only, used by Fourier E-form)
CMatrix expm_e_complex(const CMatrix& M, double tau);

// Map of a configuration's minimal coordinates written in z = [x; u]: Pi = I - Z K, Z = [P; 0], K = [C' c']
// (k x N), K Z = I.  project_top replaces the top rows E (n_top x N) of an augmented propagator table Phi - I, whose
// bottom rows are zero, by the top rows of Pi E Pi - Z K = G - I with G = Pi Phi Pi.
// The configuration's flow keeps K z constant, so the propagator of the redundant z carries the constraint residual
// with multiplier 1 (rounding accumulates in it); G maps onto the manifold (multiplier 0), and the doubling and power
// recurrences of the tables are unchanged.
struct ManifoldMap {
    bool valid = false;
    Matrix K;   // k x N
    Matrix P;   // n x k
};
void project_top(Matrix& E, const ManifoldMap& map, int32_t n_top);
// The directions P (n x k, cons_x P = I) along which the rounding of the constraints cons_x is corrected on the way: the
// correction of the least energy together with the change of the state that it drives in the time h (state matrix A; Wih, Wh:
// W^-1/2 and W^1/2 of the energy metric).
Matrix quiet_correction(const Matrix& A, const Matrix& cons_x, const Matrix& Wih, const Matrix& Wh, double h);

// Binary digits of frac in [0, 1): levels j in 1..L
std::vector<int32_t> dyadic_bits(double frac, int32_t L);

// ============================================================================
// Equilibration, Equilibrated LU, Null Spaces & Tie-Safe Pivots
// ============================================================================
// A matrix scaled = diag(dr) G diag(dc) by powers of two, first its rows, then its columns, to largest entries near 1; an empty
// line has the factor 1
struct Equilibrated {
    Matrix scaled;
    std::vector<double> dr, dc;
    bool empty_line = false;           // a row or a column of G is zero
};
Equilibrated equilibrate(const Matrix& G);

// An equilibrated matrix with its LU factors; a matrix that the factorization rejects (LU_RCOND_MIN) is held without
struct LUFactor {
    bool valid = false;
    Equilibrated matrix;
    std::vector<double> colLU;
    std::vector<int64_t> ipiv;
    double rcond = 0.0;
    size_t nbytes() const {
        return (colLU.size() + ipiv.size() + matrix.dr.size() + matrix.dc.size()) * sizeof(double) + matrix.scaled.nbytes();
    }
};

LUFactor factorize_lu(const Matrix& G);
bool solve_lu(const LUFactor& fac, const Matrix& rhs, Matrix& X_out, double& rcond_out);
bool try_solve(const Matrix& G, const Matrix& rhs, Matrix& X_out, double& rcond_out);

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

// Increment mean of a quad-precision (__float128) generator (bottom 2 rows of flow are zero)
std::vector<qreal> refined_increment_mean(const QMatrix& generator, double duration);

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
