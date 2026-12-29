#pragma once

#include "pwlsim/pair.hpp"

#include "pwlsim/config.hpp"
#include "pwlsim/lcp.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/small_linalg.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace pwlsim {

struct EventCrossing {
    std::vector<double> z;
    std::vector<double> zlo;
    std::vector<double> dz;
    std::vector<uint8_t> crossed;
    std::vector<uint8_t> armed;
    std::vector<int32_t> path_hi;
    int32_t bracketed_guard = -1;
    bool resolved = false;  // the states move by less than bisect_rtol of their scales between zlo and z
    PairState precise_z;
    PairState precise_zlo;
    PairState field_z;      // binary64 stepping on tables from the exact stamps: the pair state at the crossing
};

// A state of the precise flow (pair) with its guard values, their time derivatives, the summed absolute terms of
// the guard values and the event tolerances.
struct PreciseGuardPoint {
    PairState z;
    std::vector<double> value, slope, scale, tolerance;
    // |guard| and |slope| rows times the pair spread of the state (pair_envelope): the arithmetic uncertainty of the
    // values and slopes in units of the noise factor
    std::vector<double> spread, slope_spread;
};

// The precise flow of one configuration: the oriented guard rows
// from the generator of the exact stamps (pairs) and their time derivatives, pair-state table steps down to the
// Taylor level (dyn.precise_top, |M|_1 h 2^-top <= TAYLOR_NORM_LIMIT / 4) and the Taylor series of the generator
// inside a tile of that level; states are kept on the constraint manifold.
class PreciseFlow {
public:
    PreciseFlow(const CompiledNet& net, const Alg& alg, const Dyn& dyn, const std::vector<TriggerDef>& triggers);
    // Taylor terms beyond this are below the pair unit on a tile of the Taylor level (16^-17 / 17! < 2^-110)
    static constexpr int32_t SERIES_TERMS = 16;
    void project(PairState& z) const;
    PairState step(PairState z, int32_t level) const;
    // the state after the dyadic steps of levels (largest first): table steps to the Taylor level, below it one
    // point of the Taylor series of its tile
    PairState advance(PairState z, const std::vector<int32_t>& levels) const;
    // Taylor terms T_k = (M w)^k z / k!, w = h 2^-level
    std::vector<PairState> series(const PairState& z, int32_t level) const;
    // sum_k T_k u^k (projected)
    PairState combine(const std::vector<PairState>& terms, double u) const;
    void observe(const PairState& z, double* value, double* slope, double* scale) const;
    // the second derivative of a guard along the flow
    double curvature(const PairState& z, int32_t guard) const;
    // the guard values of the Taylor terms of a tile, guard i and term k at (i, k)
    void observe_terms(const std::vector<PairState>& terms, Matrix& hi, Matrix& lo) const;
    // |guard| and |slope| rows times the pair spread of a state (pair_envelope)
    void spread(const PairState& z, double* guard, double* slope) const;
    // the pair spread of a state (pair_envelope with the energy weights' roots of the flow)
    void envelope(const double* z, double* out) const;
    const CompiledNet& net() const noexcept { return net_; }
    int32_t top() const noexcept { return dyn_.precise_top; }
    int32_t guard_count() const noexcept { return guards_.rows(); }
    const PairMatrix& guards() const noexcept { return guards_; }
    const Matrix& guard_abs() const noexcept { return guard_abs_; }
    const Dyn& dyn() const noexcept { return dyn_; }
    int32_t size() const noexcept { return N_; }
private:
    const Dyn& dyn_;
    int32_t n_, N_;
    PairMatrix guards_, slopes_;
    const CompiledNet& net_;
    Matrix guard_abs_, slope_abs_;
    // the guard rows stacked over the slope rows, kept with the transpose (observe: all rows at once), and the
    // transposed absolute rows (scale, spread: all rows at once, each in the order of its entries)
    PairOperator observer_;
    Matrix guard_abs_columns_, slope_abs_columns_;
    std::vector<double> roots_;     // sqrt of the energy weights of the states (0: no weight), pair_envelope
};

// The precise flow of configuration alg on its propagator d, kept with d (built on first use; the guard rows depend on
// the configuration, its rows from the exact stamps and the triggers, which a propagator's cache keeps fixed)
const PreciseFlow& precise_flow_of(const CompiledNet& net, const Alg& alg, const Dyn& d,
                                   const std::vector<TriggerDef>& triggers);

// Pair arithmetic error of a guard value of the precise flow per unit of its summed absolute terms
double precise_guard_roundoff(const PreciseFlow& flow);

// The guard scan of one interval of the precise flow.  Blocks are full base
// steps (levels {0}) or the remainder (its dyadic bits); the first block of an interval opens on doubling tiles.
class PreciseScan {
public:
    PreciseScan(const PreciseFlow& flow, const Alg& alg, bool near_ideal, bool hump, const double* tolc,
                const double* cap, const uint8_t* suppressed, std::vector<uint8_t>& armed, int32_t L);
    PreciseGuardPoint sample(PairState z) const;
    void open(PreciseGuardPoint start);
    // one block from the current state; path: the levels of the tiles passed in this block (and of the event tile);
    // true on a state event (event filled, the current state its right end)
    bool block(const std::vector<int32_t>& levels, bool opening, std::vector<int32_t>& path, EventCrossing& event);
    const PreciseGuardPoint& current() const noexcept { return previous_; }
private:
    bool search(const PreciseGuardPoint& left, const PreciseGuardPoint& right, int32_t level,
                std::vector<int32_t>& path, EventCrossing& event);
    // the crossing in the Taylor tile that starts at left, up to its grid point limit; passed: the grid points before left
    bool resolve(const PreciseGuardPoint& left, std::vector<int32_t>& path, EventCrossing& event,
                 int64_t limit, PreciseGuardPoint* end, int64_t passed = 0);
    // a trigger that is not armed: it fires once its function has been below zero
    bool waits(int32_t i) const { return hump_ && alg_.ev_kind[i] == EV_TRIG && !armed_[i]; }
    bool maximum_can_cross(const PreciseGuardPoint& left, int32_t level, const std::vector<uint8_t>& maximum) const;
    void crossing(const PreciseGuardPoint& p, std::vector<uint8_t>& crossed) const;
    void arm(const PreciseGuardPoint& p);
    void make_event(const PreciseGuardPoint& left, const PreciseGuardPoint& right, EventCrossing& event) const;
    const PreciseFlow& flow_;
    const Alg& alg_;
    bool hump_;
    const double* tolc_;
    const double* cap_;
    const uint8_t* supp_;
    std::vector<uint8_t>& armed_;
    std::vector<uint8_t> current_guard_;
    int32_t L_;
    double noise_;
    PreciseGuardPoint previous_;
    mutable std::vector<double> envelope_;
    mutable double norm_m_ = 0.0;
};

// Contacts of a precise crossing: guards that crossed within their arithmetic uncertainty and do not rise beyond it
// before they turn
void precise_contacts(const PreciseFlow& flow, const EventCrossing& event, double limit,
                      std::vector<int32_t>& contacts);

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

// the absolute floor of the event tolerance of guard `row` of configuration a: CIRCUIT_SCALE_FLOOR of the circuit scale of
// the guard's quantity (viq: StateScales::viq, zero before the first run)
inline double guard_floor(const Alg& a, int32_t row, const double* viq) noexcept {
    return CIRCUIT_SCALE_FLOOR * viq[a.ev_sk[static_cast<size_t>(row)]];
}

// The guards of configuration a at the state z, one entry per row of a.Cev: value; scale, the summed absolute terms of the
// value; floor (guard_floor) and tolerance, the event tolerance (compute_event_tolerance, with the knees of the near-ideal
// diodes where they are given); rate, the exact time derivative.  a and z must outlive the
// reading.
struct GuardReading {
    const Alg* a = nullptr;
    const double* z = nullptr;
    std::vector<double> value, scale, floor, tolerance;

    void read(const Alg& alg, const double* state, const double* viq, const double* knees = nullptr);
    // floor and tolerance for the scales the reading holds
    void set_tolerance(const double* viq, const double* knees);

    int32_t size() const noexcept { return a->Cev.rows; }
    double rate(int32_t i) const noexcept { return dot_n(a->CevM.cols, a->CevM.row(i), z); }
    // below zero by more than the event tolerance: such a guard is armed
    bool clear_below(int32_t i) const noexcept { return value[i] < -tolerance[i]; }
    // below zero: negative, or within the zero band and falling (the sign of the exact derivative)
    bool below(int32_t i) const noexcept { return value[i] < 0.0 || (value[i] <= tolerance[i] && rate(i) < 0.0); }
    // above the band in which an unarmed guard does not fire
    bool above(int32_t i) const noexcept { return value[i] > UNARMED_THRESHOLD_FACTOR * tolerance[i]; }
    // clearly below zero or rising: a guard armed before the instant of the reading stays armed
    bool approaching(int32_t i) const noexcept { return clear_below(i) || rate(i) > 0.0; }
    // the arming at a point without propagation history: clearly below zero, or, for a trigger, resolved below zero (beyond
    // rounding) and rising (a restart near the root)
    bool point_armed(int32_t i) const noexcept {
        return clear_below(i) || (a->ev_kind[i] == EV_TRIG && resolved_below(i) && rate(i) > 0.0);
    }
    // ... of an exact state, a run start whose pairs were decided with this resolution (lcp.hpp, resolution 'exact'): the diode
    // guards too
    bool exact_armed(int32_t i) const noexcept {
        const int32_t kind = a->ev_kind[i];
        return point_armed(i) || ((kind == EV_DON || kind == EV_DOFF) && resolved_below(i) && rate(i) > 0.0);
    }
    // below zero beyond the rounding of the value
    bool resolved_below(int32_t i) const noexcept {
        return value[i] < -(4.0 * a->Cev.cols * MACHINE_EPSILON) * scale[i];
    }
    std::vector<uint8_t> all(bool (GuardReading::*side)(int32_t) const noexcept) const {
        std::vector<uint8_t> out(static_cast<size_t>(size()));
        for (int32_t i = 0; i < size(); ++i) out[static_cast<size_t>(i)] = (this->*side)(i) ? 1 : 0;
        return out;
    }
};

// (value, event tolerance) of guard `row` alone
std::pair<double, double> read_guard(const Alg& a, int32_t row, const double* z, const double* viq);

// a guard whose rate on the flow is within this fraction of the rate's summed terms crosses zero as a tangent
constexpr double TANGENT_RTOL = 1e-12;
// d t / d (columns of Jz) of the zero crossing of the guard c = row on a motion with the rate flow: -(c Jz) / (c flow);
// none where the guard defines no time: a tangent crossing, |c flow| <= TANGENT_RTOL |c| |flow|
std::optional<std::vector<double>> crossing_time_gradient(const double* row, const std::vector<double>& flow,
                                                          const Matrix& Jz);
// the guards among the crossed rows of the state event ev (at z, in configuration a) that define its time, the earliest
// crossing first
std::vector<int32_t> timing_guards(const Alg& a, const EventCrossing& ev, const std::vector<int32_t>& rows, const double* z);

void track_diode_currents(std::vector<double>& diode_maxima, const Alg& alg,
                          const double* G_rows, int32_t num_rows);

bool build_event_knees(const std::vector<double>* diode_maxima, const Alg& alg,
                       std::vector<double>& cap_out);

// ============================================================================
// First Crossing, Dyadic Bisection & Hump Detection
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
    const double* z0, const double* dz_lo_in, const double* dz_hi_in,
    double cap_in, double bisect_rtol, const std::vector<double>& state_scale_vec,
    EventCrossing& out_ev);

struct HumpResult {
    bool found = false;
    int32_t guard = -1;
    int32_t interval_idx = 0; // 1-based index into Rz (i + 1)
    std::vector<int32_t> path;
    std::vector<double> z_star;
    std::vector<double> dz_star;
    double cap = 0.0;
};

// Whether a guard with the values g0, g1 and the rates d0, d1 at the ends of a step dt can lie beyond `target` inside it although
// both ends do not (e 1: above, -1: below), judged by its tangents; of a maximum also where the guard turns twice and the right
// end lies beyond: the first of three crossings
inline bool can_turn(double e, double g0, double g1, double d0, double d1, double dt, double target) noexcept {
    g0 *= e, g1 *= e, d0 *= e, d1 *= e, target *= e;
    if (!(g0 < target)) return false;
    // A function that turns twice: its concave part lies below the tangent of the end that part is at, and a rate that touches
    // zero between its ends, a parabola, has at most a third of the larger one as its mean (a half is asked for).  The first of
    // three crossings when the far end lies beyond the target
    if (d0 * d1 > 0.0 && std::abs(g1 - g0) > 0.5 * std::max(std::abs(d0), std::abs(d1)) * dt) return false;
    if (d0 > 0.0 && d1 > 0.0) return (g1 < target || e > 0.0) && g0 + d0 * dt >= target;
    if (!(g1 < target)) return false;
    if (d0 > 0.0 && d1 < 0.0) {
        // the tangents of both ends meet above a concave function; half as far again for one that is not
        const double at = std::clamp((g1 - g0 - d1 * dt) / (d0 - d1), 0.0, dt);
        return 2.0 * (g0 + d0 * at) - std::max(g0, g1) >= target;
    }
    return d0 < 0.0 && d1 < 0.0 && g1 - d1 * dt >= target;
}
// ... and, where its rate has one sign at both ends, whether it can turn twice between the states left and right: its second
// derivative takes the rate towards zero at the left end and away from it at the right end
bool turns_twice(const Alg& alg, int32_t guard, double rate, const double* left, const double* right);

// The first extremum inside one of the intervals between the points Rz (Rd: their increments; G, D, TOL: the guards, their rates
// and event tolerances; lev: the level of each interval).  e = 1: a maximum at which a guard crosses.  e = -1: a minimum at which a
// trigger that is not armed lies below zero by more than its event tolerance: it is armed there, and crosses where its
// function comes back.  Extrema are looked for between points where the rate changes its sign, and where the guard turns twice
// between two points (its second derivative changes its sign)
HumpResult interior_turn(
    const Alg& alg, const Dyn& dyn, double e,
    const double* Rz, const double* Rd, const double* G, const double* D,
    const double* TOL, int32_t m_intervals, const int32_t* lev,
    const uint8_t* armed0, const uint8_t* supp_or_null, int32_t Lb);

void unresolved_contacts(
    const Alg& alg, const EventCrossing& crossing,
    const double* start_z, double limit,
    std::vector<int32_t>& out_indices, const std::vector<double>* state_scale = nullptr,
    const PairOperator* generator = nullptr);   // the pair generator of a configuration on tables from the exact stamps

} // namespace pwlsim
