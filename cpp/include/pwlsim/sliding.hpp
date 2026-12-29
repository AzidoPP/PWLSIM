#pragma once
// Filippov sliding along the guards of zero-hysteresis comparator loops, on one surface or on the intersection of k
// surfaces.  2^k configurations z' = M_b z (bit i of b: surface i on its side B_i), guard rows C (k x N, side A_i drives
// row i up).  The sliding motion stays on every surface: z' = sum_b w_b M_b z with w_b = prod_i (lam_i if bit i of b
// else 1 - lam_i) and c_i z' = 0, lam_i the share of time the chattering switch of surface i spends on B_i; it holds
// while every lam_i lies in [0, 1] and every surface is attractive (c_i D_i z < 0).  It is one field where the
// switchings act additively, D_i = M_{e_i} - M_0 (checked: M_b = M_0 + sum_{i in b} D_i), and C D(z) is regular;
// otherwise the circuit does not determine the motion and the segment is refused.  Then z' = M_0 z + sum_i lam_i D_i z
// with the shares from the tangency conditions (C D(z)) lam = -C M_0 z.  Affine case (every D_i nonzero only on the
// constant coordinates):
// lam = L z, the linear flow M_S = M_0 + D L, propagated by the matrix exponential.  Otherwise the field is integrated
// numerically (embedded Runge-Kutta 5(4) of Dormand and Prince with error control, relative tolerance SLIDING_RTOL,
// absolute SLIDING_RTOL x the state scale; dense output by its continuous extension) and the segment is marked
// numerically integrated.  Its exits lam_i = 0 and lam_i = 1 are read from the pole-free forms N_i / d_0 and
// (d - N_i) / d_0 of the shares lam_i = N_i / d (Cramer, d = det C D(z), d_0 = d at the entry), at SLIDING_STEP_SAMPLES
// points of every step; for the part of a step past an exit the field continues with the shares held
// SLIDING_SHARE_MARGIN outside [0, 1].
#include "pwlsim/types.hpp"
#include <array>
#include <functional>
#include <string>
#include <vector>

namespace pwlsim {

constexpr double SLIDING_RTOL = 1e-12;
constexpr int32_t SLIDING_SAMPLES = 64;
constexpr int32_t SLIDING_PERIOD_SAMPLES = 16;
constexpr double SLIDING_DECAYED = 36.0;
constexpr double SLIDING_EXCITED = 1e-12;
constexpr int32_t SLIDING_PANELS = 32;
constexpr int32_t SLIDING_PANEL_LIMIT = 20000;
constexpr size_t SLIDING_PANEL_STEPS = 8;      // integration steps of a numerically integrated segment per panel
constexpr int32_t SLIDING_STEP_SAMPLES = 8;
constexpr double SLIDING_SHARE_MARGIN = 1.0;
constexpr double SLIDING_ROOT_RTOL = 1e-15;
constexpr double SLIDING_GRIP = 1e-8;
constexpr double SLIDING_ADDITIVE_RTOL = 1e-11;
constexpr double SLIDING_NEGLIGIBLE = 1e-9;
constexpr double SLIDING_GAIN_RCOND = 1e-12;

// The motion of a segment from its start z0: e^{MS tau} z0 of an exact flow, else the continuous extension of the steps of
// its integration
struct SlidingFlow {
    struct Step {
        double t0 = 0.0, h = 0.0;
        std::array<std::vector<double>, 5> r;
        void at(double tau, double* out) const;
    };
    std::vector<double> z0;
    Matrix MS;                           // empty: integrated
    std::vector<Step> steps;

    void operator()(double tau, double* out) const;
};

struct SlidingMode {
    int32_t N = 0;
    int32_t k = 0;
    std::vector<Matrix> Ms;              // 2^k configurations
    std::vector<Matrix> dM;              // D_i = M_{e_i} - M_0
    Matrix C;                            // k x N guard rows
    Matrix CM0;                          // k x N
    std::vector<Matrix> CdM;             // k matrices k x N
    Matrix MS, D, L;                     // affine case: N x N, N x k, k x N
    Matrix onto;                         // N x k: C onto = 1, in the span of the switching directions (project)
    std::vector<double> scale;
    double period = 0.0;                 // that of the timing (0: none), of the test for equal entries
    bool affine = false;
    bool coupled = false;                // init failed because the switchings interact / C D is singular

    // returns false (reason) when no unique sliding flow exists
    bool init(const std::vector<Matrix>& Ms_, const Matrix& C_, const std::vector<double>& z,
              const std::vector<double>& scale_, double period_, std::string& reason);
    void lam(const double* z, double* out) const;                 // k shares
    void weights(const double* z, double* out) const;             // 2^k shares
    void cramer(const double* z, double* N_, double& d) const;    // lam_i = N_i / d
    // the field with the shares held outside [0, 1] and, when J is given, its derivative
    void continued(const double* z, double d0, double* f, Matrix* J) const;
    // the field at z on a segment entered at z0, finite at its exit too
    std::vector<double> motion(const double* z, const double* z0) const;
    // whether a segment entered at z0 ends at z because the switchings no longer move the surfaces (d = 0): the share is
    // inside [0, 1] there and the motion after it does not continue the field
    bool grip_lost(const double* z, const double* z0) const;
    void gains(const double* z, double* out) const;               // c_i D_i z
    bool attractive(const double* z) const;
    void project(std::vector<double>& z) const;
    Matrix directions(const double* z) const;
    Matrix saltation(const std::vector<double>& z) const;
    // exits: functions E z + off, positive or zero at the start.  The first with arms -1 to turn negative ends the
    // segment; one with arms g >= 0 ends nothing: once it is negative, function g is watched from there on (and not
    // before), and armed says so
    struct Segment {
        double tau = 0.0;
        std::vector<double> z;
        int32_t reason = 0;   // 0 none, 1 lam_i = 0, 2 lam_i = 1, 3 a guard exit function
        int32_t which = -1;   // the surface (reasons 1, 2) or the exit function's index (reason 3)
        std::vector<uint8_t> armed;       // per function: it has armed the one it stands before
        bool failed = false;  // no step goes on from z, at tau, with a finite state
        SlidingFlow flow;
    };
    Segment propagate(const std::vector<double>& z0, double tau_max, const Matrix& E, const std::vector<double>& off,
                      const std::vector<int32_t>& arms, Matrix* Jz) const;
};

// the edges of panels of [0, tau] on each of which the flow of a segment is one smooth piece: at the dyadic points of the
// first panel and half a period of the fastest oscillation alive wide (exact flow), or at integration steps
std::vector<double> sliding_panels(const SlidingMode& mode, double tau, const SlidingFlow& flow);
// the states at the points (fractions of a panel) of every panel, one row each in the order of time
Matrix sliding_states(const SlidingMode& mode, const std::vector<double>& edges, const std::vector<double>& points,
                      const SlidingFlow& flow);

// w_b = prod_i (lam_i if bit i of b else 1 - lam_i)
void sliding_mix_weights(const double* lam, int32_t k, double* out);

} // namespace pwlsim
