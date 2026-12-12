#pragma once

#include "pwlsim/config.hpp"
#include "pwlsim/lcp.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace pwlsim {

// mode of the configuration resolution: allow_jump = the instantaneous solver decides state jumps (run start,
// source step); exact = the state is exact (a run start: the pairs are decided with the arithmetic bound, a crossing
// ahead of the start is a later instant); active = active elements (non-uniqueness checks); jump_ok = the strict
// projection test of the current run (set by run_core); lcp_stats = the run's solver counters
struct ResolutionPolicy {
    const std::vector<qreal>* precise_z = nullptr;
    const std::vector<int32_t>* root_diodes = nullptr;
    const ConfigKey* contact_key = nullptr;    // incoming configuration of a bracketed single guard
    const std::vector<int32_t>* banded_pairs = nullptr;   // pairs that keep the banded binary64 verdicts
    bool allow_jump = false;
    bool exact = false;
    bool active = false;
    std::function<bool(const Alg&, const double*)> jump_ok;
    InstantStats* lcp_stats = nullptr;
};

struct EventCrossing {
    std::vector<double> z;
    std::vector<double> zlo;
    std::vector<double> dz;
    std::vector<uint8_t> crossed;
    std::vector<uint8_t> armed;
    std::vector<int32_t> path_hi;
    int32_t bracketed_guard = -1;
    std::vector<qreal> precise_z;
    std::vector<qreal> precise_zlo;
};

struct PreciseGuardPoint {
    std::vector<qreal> z;
    std::vector<double> value, slope, scale, tolerance;
};

class PreciseGuardSearch {
public:
    PreciseGuardSearch(const CompiledNet& net, const Alg& alg, const Dyn& dyn,
                       const std::vector<TriggerDef>& triggers, bool near_ideal,
                       const double* tolc, const double* cap);
    PreciseGuardPoint opening_point(std::vector<qreal> z) const;
    PreciseGuardPoint point(std::vector<qreal> z) const;
    void unresolved(const EventCrossing& event, double limit, std::vector<int32_t>& contacts) const;
    bool interval(int32_t level, bool scan_left, bool hump, const uint8_t* suppressed,
                  std::vector<uint8_t>& armed, PreciseGuardPoint& left,
                  std::vector<int32_t>& path, EventCrossing& event) const;
private:
    PreciseGuardPoint advance(const std::vector<qreal>& state, int32_t level) const;
    void prepare_flow_bounds() const;
    bool maximum_can_cross(const PreciseGuardPoint& left, const PreciseGuardPoint& right,
                           int32_t level, const uint8_t* suppressed,
                           const std::vector<uint8_t>& armed) const;
    mutable std::vector<double> flow_bound_;
    mutable double generator_norm_ = 0.;
    double arithmetic_unit_ = 0.;
    const Dyn& dyn_;
    QMatrix guards_, slopes_;
    std::vector<std::vector<int32_t>> guard_columns_, slope_columns_;
    std::vector<uint8_t> current_guard_;
    double guard_roundoff_ = 0;
    const double* tolc_;
    const double* cap_;
};

enum class SearchMode : int32_t {
    Plain = 0,
    BisectionCount = 1,
    Interpolation = 2,
    Verified = 3
};

struct EventSearchStats {
    SearchMode mode = SearchMode::Plain;
    int64_t trials = 0;
    int64_t hits = 0;
    int64_t levels = 0;
    int64_t matvecs = 0;
};

// ============================================================================
// Tolerance, Diode Tracking & Complementarity Resolution
// ============================================================================
inline void compute_event_tolerance(int32_t nev, const double* S, const double* tolc,
                                    const double* cap_or_null, double* out_tol) noexcept {
    if (!cap_or_null) {
        for (int32_t i = 0; i < nev; ++i) {
            out_tol[i] = EVENT_RELATIVE_TOLERANCE * S[i] + tolc[i];
        }
    } else {
        for (int32_t i = 0; i < nev; ++i) {
            double c = cap_or_null[i];
            double t0 = EVENT_RELATIVE_TOLERANCE * S[i];
            if (std::isfinite(c)) {
                t0 = near_ideal_knee(t0, S[i], NEAR_IDEAL_NOISE_FACTOR, c);
            }
            out_tol[i] = t0 + tolc[i];
        }
    }
}

void track_diode_currents(std::vector<double>& diode_maxima, const Alg& alg,
                          const double* G_rows, int32_t num_rows);

bool build_event_knees(const std::vector<double>* diode_maxima, const Alg& alg,
                       std::vector<double>& cap_out);

void constraint_bands(const CompiledNet& net, const Alg& alg, const double* viq,
                      double time_tol, const double* z,
                      std::vector<double>& bi_out, std::vector<double>& bv_out);

bool constraint_inconsistent(const Alg& alg, const double* z);

ConfigKey resolve_configuration(
    const CompiledNet& net, ConfigurationCache& cache,
    const ResolutionPolicy& policy, double time_tol, const double* viq,
    const double* z, const ConfigKey& start_key);

// ============================================================================
// First Crossing, Dyadic Bisection, Interpolation & Hump Detection
// ============================================================================
// Returns row index k >= 0 (with `armed_out` updated to arming status just BEFORE row k),
// or -1 (with `armed_out` updated to arming status AFTER the last row).
int32_t first_crossing(const double* G, const double* TOL, int32_t nrows, int32_t nev,
                       const uint8_t* armed_in, const uint8_t* supp_or_null,
                       uint8_t* armed_out);

// Taylor jet of the trajectory about an anchor state z_A (used for the dyadic levels finer than Dyn::Lm):
//   z(tau) = z_A + sum_{k=1..K} tau^k u_k,   u_k = M^k z_A / k!   (state rows; the inputs are constant),
// for 0 <= tau <= tau_max.  With sigma_i = max(|z_A,i|, scale_i), D = diag(sigma), alpha = ||D^-1 A D||_inf and
// beta = ||D^-1 M_top z_A||_inf, the omitted tail obeys, in every state component,
//   |tail_i| <= sigma_i (beta tau) (alpha tau)^K / (K+1)! / (1 - alpha tau / (K+2)),
// and K is the smallest order that makes this <= 2^-56 sigma_i: the jet equals the exact exponential to below the
// round-off of the dyadic-chain products it replaces (whose error is ~ L u |E| |z|).  ok = false when
// alpha tau_max > 1/2 or a sigma_i is 0: the caller then uses the matrix levels.
struct TaylorJet {
    bool ok = false;
    int32_t n = 0;
    int32_t K = 0;
    double tau_max = 0.0;
    std::vector<double> u;  // K x n, row k-1 = u_k
    void build(const Alg& alg, const double* zA, const double* scale, double tau_max);
    // dz = z(tau) - z_A (n entries)
    void eval(double tau, double* dz) const;
    // dz = z(tau1) - z(tau0) (n entries)
    void diff(double tau0, double tau1, double* dz) const;
};

void bisect_event(
    const CompiledNet& net, const Alg& alg, const Dyn& dyn,
    const double* z_lo_in, const std::vector<int32_t>& path_lo_in, int32_t lev_in,
    const double* z_hi_in, const std::vector<int32_t>& path_hi_in,
    const uint8_t* armed_in, int32_t Lb, const uint8_t* supp_or_null,
    const double* tolc, const double* event_cap_or_null,
    const double* z0_or_null, const double* dz_lo_in, const double* dz_hi_in,
    double cap_in, double bisect_rtol, const std::vector<double>& state_scale_vec,
    EventSearchStats* search_stats,
    EventCrossing& out_ev);

struct HumpResult {
    bool found = false;
    int32_t interval_idx = 0; // 1-based index into Rz matching Python (i + 1)
    std::vector<int32_t> path;
    std::vector<double> z_star;
    std::vector<double> dz_star;
    double cap = 0.0;
};

HumpResult interior_maximum(
    const Alg& alg, const Dyn& dyn,
    const double* Rz, const double* Rd, const double* G, const double* D,
    const double* TOL, int32_t m_intervals, const int32_t* lev,
    const uint8_t* armed0, const uint8_t* supp_or_null, int32_t Lb);

void unresolved_contacts(
    const Alg& alg, const EventCrossing& crossing,
    const double* start_z, double limit,
    std::vector<int32_t>& out_indices, const std::vector<double>* state_scale = nullptr);

} // namespace pwlsim
