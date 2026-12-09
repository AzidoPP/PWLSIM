#pragma once
// Filippov sliding along the guards of zero-hysteresis comparator loops, on one surface or on the intersection of k
// surfaces (python: pwlsim.sliding, which states the mathematics).  2^k configurations z' = M_b z (bit i of b: surface
// i on its side B_i), guard rows C (k x N, side A_i drives row i up): z' = M_0 z + sum_i lam_i D_i z with
// D_i = M_{e_i} - M_0 when the switchings act additively (checked: M_b = M_0 + sum_{i in b} D_i), the shares from the
// tangency conditions (C D(z)) lam = -C M_0 z.  Affine case (every D_i nonzero only on the constant coordinates):
// lam = L z, the linear flow M_S = M_0 + D L, propagated by the matrix exponential.  Otherwise the field is integrated
// numerically (embedded Runge-Kutta 5(4) of Dormand and Prince with error control, relative tolerance SLIDING_RTOL,
// absolute SLIDING_RTOL x the state scale; dense output by its continuous extension) and the segment is marked
// numerically integrated.
#include "pwlsim/types.hpp"
#include <functional>
#include <string>
#include <vector>

namespace pwlsim {

constexpr double SLIDING_RTOL = 1e-12;
constexpr int32_t SLIDING_SAMPLES = 64;
constexpr double SLIDING_ROOT_RTOL = 1e-15;
constexpr double SLIDING_ADDITIVE_RTOL = 1e-11;
constexpr double SLIDING_GAIN_RCOND = 1e-12;

struct SlidingMode {
    int32_t N = 0;
    int32_t k = 0;
    std::vector<Matrix> Ms;              // 2^k configurations
    std::vector<Matrix> dM;              // D_i = M_{e_i} - M_0
    Matrix C;                            // k x N guard rows
    Matrix CM0;                          // k x N
    std::vector<Matrix> CdM;             // k matrices k x N
    Matrix MS, D, L;                     // affine case: N x N, N x k, k x N
    std::vector<double> scale;
    bool affine = false;
    bool coupled = false;                // init failed because the switchings interact / C D is singular

    // returns false (reason) when no unique sliding flow exists
    bool init(const std::vector<Matrix>& Ms_, const Matrix& C_, const std::vector<double>& z,
              const std::vector<double>& scale_, std::string& reason);
    void lam(const double* z, double* out) const;                 // k shares
    void weights(const double* z, double* out) const;             // 2^k shares
    void field(const double* z, double* out) const;
    void gains(const double* z, double* out) const;               // c_i D_i z
    bool attractive(const double* z) const;
    void jacobian(const double* z, Matrix& J) const;
    void project(std::vector<double>& z) const;
    // entry from the flow M_in across surface i: S = I + (f_S - f_in) c_i / (c_i f_in)
    Matrix saltation(const std::vector<double>& z, const Matrix& M_in, int32_t i) const;
    // exits: functions E z + off (positive or zero at the start; the first to turn negative ends the segment)
    struct Segment {
        double tau = 0.0;
        std::vector<double> z;
        int32_t reason = 0;   // 0 none, 1 lam_i = 0, 2 lam_i = 1, 3 a guard exit function
        int32_t which = -1;   // the surface (reasons 1, 2) or the exit function's index (reason 3)
        std::function<void(double, double*)> flow;
    };
    Segment propagate(const std::vector<double>& z0, double tau_max, const Matrix& E, const std::vector<double>& off,
                      Matrix* Jz) const;
};

// w_b = prod_i (lam_i if bit i of b else 1 - lam_i)
void sliding_mix_weights(const double* lam, int32_t k, double* out);

} // namespace pwlsim
