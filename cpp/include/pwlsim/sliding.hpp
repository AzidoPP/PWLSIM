#pragma once
// Filippov sliding along the guard of a zero-hysteresis comparator loop (python: pwlsim.sliding).  Two
// configurations A and B with z' = M_A z and z' = M_B z on the augmented state, a guard c z = 0 that A drives up and
// B down: z' = (1 - lam) M_A z + lam M_B z, lam = c M_A z / (c M_A z - c M_B z).  Affine case (M_B - M_A nonzero
// only on the constant coordinates): the linear flow M_S = M_A + d0 l^T, propagated by the matrix exponential.
// Otherwise the field is integrated numerically (embedded Runge-Kutta 5(4) of Dormand and Prince with error control,
// relative tolerance SLIDING_RTOL, absolute SLIDING_RTOL x the state scale; dense output by its continuous
// extension) and the segment is marked numerically integrated.
#include "pwlsim/types.hpp"
#include <functional>
#include <string>
#include <vector>

namespace pwlsim {

constexpr double SLIDING_RTOL = 1e-12;
constexpr int32_t SLIDING_SAMPLES = 64;
constexpr double SLIDING_ROOT_RTOL = 1e-15;

struct SlidingMode {
    int32_t N = 0;
    Matrix MA, MB, MS;
    std::vector<double> c, cMA, cMB, ell, d0, scale;
    bool affine = false;

    // returns false (reason) when no sliding flow exists (the two configurations move the guard alike)
    bool init(const Matrix& MA_, const Matrix& MB_, const std::vector<double>& c_, const std::vector<double>& z,
              const std::vector<double>& scale_, std::string& reason);
    double lam(const double* z) const;
    void field(const double* z, double* out) const;
    void jacobian(const double* z, Matrix& J) const;
    void project(std::vector<double>& z) const;
    // entry from the configuration with matrix M_in: S = I + (f_S - f_in) c / (c f_in)
    Matrix saltation(const std::vector<double>& z, const Matrix& M_in) const;
    // segment from z0 over at most tau_max: tau, end state, Jz (if non-empty: Jz <- Phi Jz), reason (0 none, 1 lam0,
    // 2 lam1, 3 + k guard k), and the states at the requested offsets (sample_taus, filled after the exit is known)
    struct Segment {
        double tau = 0.0;
        std::vector<double> z;
        int32_t reason = 0;
        // dense evaluation of the segment's states at offsets in [0, tau]
        std::function<void(double, double*)> flow;
    };
    Segment propagate(const std::vector<double>& z0, double tau_max, const Matrix& G, Matrix* Jz) const;
};

} // namespace pwlsim
