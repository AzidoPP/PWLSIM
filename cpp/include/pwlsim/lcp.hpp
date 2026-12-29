#pragma once

#include "pwlsim/pair.hpp"

// The configuration at an instant: one complementarity solver.
//
// The state z = [x; u] is fixed at the instant.  Each diode is a complementarity pair in one of two modes; the modes of
// all pairs with the switch states and the charge segments are the configuration sigma, in which the basic variable of
// each pair (mode on: its current i_j >= 0; mode off: its margin vf_j - v_j >= 0) is affine in z.  For an ideal pair
// (r_off = inf) this is the linear complementarity problem of the port network; with a finite r_off the two branch
// lines do not meet at the threshold, the pair is a relay with a hysteresis vf R_th / r_off wide, and inside it the mode
// of the starting key stays.  sigma is consistent when for every pair the sequence (y, y', ..., y^(N)) of its basic
// variable along sigma's own trajectory, y^(k) = c_j M^k z+, is lexicographically >= 0: the first entry outside its zero
// band is positive, or all are inside (the pair rests on its threshold).  Where sigma's loop / cut-set constraints do not
// hold at z, z+ is z projected onto them (impulsive charge / flux redistribution in the energy metric); such a jump is
// admissible only where the caller allows it (run start, source step), there with impulses in the ideal pairs' own
// directions, and during a run only within the jump allowance.
//
// Zero bands: level 0 the resolution band of the instant (rounding band plus the distance the value moves within the
// event-time tolerance, capped at INSTANT_BAND_CAP of the circuit scale): two crossings within that tolerance are one instant;
// levels >= 1 the rounding band.  A pair whose decision cycles under them is decided with the arithmetic bound
// (RES_EXACT: its crossing is a separate instant, located by its event function); if it still cycles, a violation that
// needs more than LCP_WINDOW_FACTOR event-time tolerances to leave its band counts as resting (RES_WINDOW).
//
// Pivoting: least-index criss-cross in configuration space (finite for sufficient LCP matrices, which passive networks
// give).  The violated pair of least index is flipped if that configuration is admissible, else together with the least
// pair s for which the double flip is; repeat until no pair is violated.  A start configuration that is not admissible
// is left by the least admissible single flip, else pair flip.  The CQ segments and the modes of the mode blocks are set
// by the departures of every configuration visited, between the pair pivots.  Where the cycle survives every
// resolution, the configurations of the cycling pairs, then of all pairs (at most LCP_SEARCH_PAIRS), are judged directly
// in the order of fewest changes from the starting key.
//
// Transients of sigma that are over within the event-time tolerance belong to the instant: where the state as it stands
// decides nothing, or only by the time resolution, sigma is sought behind them (Behind, Passage) and the state goes the
// way of the pivots.
//
// Reports: no consistent configuration or an undecidable cycle: ConsistencyError with the pairs.  In a network with
// active elements, a pair whose port resistance is negative or undetermined, or that rests on its threshold, is checked
// for the other mode: a second consistent configuration with another trajectory is a NonUniqueConfigError.

#include "pwlsim/cache.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/types.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace pwlsim {

constexpr double LCP_ARITH_FACTOR = 4.0;      // (arith) resolution 'exact': k N eps sum |c||z|
constexpr double LCP_WINDOW_FACTOR = 1e3;     // (tol) resolution 'window': violations needing >= this many event-time
                                              // tolerances to leave their band are below the time resolution
constexpr double LCP_CONSTRAINT_RTOL = 1e-10; // (tol) constraints hold at z without a projection within this residual
constexpr double INSTANT_BAND_CAP = 1e-6;     // (tol) of the circuit's scale: the most that the time tolerance adds to a band
constexpr int32_t LCP_SEARCH_PAIRS = 12;      // (budget) last-stage search over at most this many cycling pairs
constexpr int32_t RES_INSTANT = 0;
constexpr int32_t RES_EXACT = 1;
constexpr int32_t RES_WINDOW = 2;

inline int32_t lcp_pivot_budget(int32_t npairs) noexcept { return 8 * npairs + 64; }   // (budget)

struct InstantStats {
    int64_t solves = 0;
    int64_t pivots = 0;
    int64_t exchanges = 0;
    int64_t exact = 0;
    int64_t window = 0;
    int64_t max_level = 0;
    int64_t jumps = 0;
    int64_t checks = 0;
    int64_t searched = 0;
    void add(const InstantStats& o) {
        solves += o.solves;
        pivots += o.pivots;
        exchanges += o.exchanges;
        exact += o.exact;
        window += o.window;
        max_level = std::max(max_level, o.max_level);
        jumps += o.jumps;
        checks += o.checks;
        searched += o.searched;
    }
};

// a configuration judged behind its transients
struct Behind {
    std::shared_ptr<const Passage> passage;          // null: it is not
    bool held = false;                               // it is so only where the solver asks widely (InstantProblem::passage)
    std::vector<double> current, voltage;            // per diode the values that count as zero
};

// The unrounded state at an instant (null: none, its binary64 value stands for it) and what the solver reads on it
struct UnroundedState {
    enum Use {
        Rates,       // the derivatives of a stiff configuration (a crossing of binary64 stepping on tables from the exact stamps);
                     // the values are those of the binary64 state
        Scheduled,   // the values too, at an instant whose time is exact
        Crossing     // the values too, at a located crossing
    } use = Rates;
    const PairState* z = nullptr;
    std::vector<int32_t> roots = {};     // Crossing: the diodes whose guards located it
    const Alg* left = nullptr;           // Crossing: the configuration left, where a single guard brackets it
    std::vector<int32_t> banded = {};    // Scheduled: the pairs read on the binary64 state all the same
};

struct InstantProblem {
    const CompiledNet& net;
    ConfigurationCache& cache;
    const double* viq;                   // the scales of the circuit (StateScales::viq), zero before the first run
    double time_tol;
    const UnroundedState& unrounded;
    bool allow_jump;                     // jumps are decided here (run start, source step)
    bool exact;                          // an exact state (run start): every pair starts at the resolution 'exact'
    // during a run: can the constraints of a be enforced at z without a state jump (strict projection test)?
    std::function<bool(const Alg&, const double*)> jump_ok;
    // whether a configuration is judged behind its transients at a pair state; the last argument (wide): the pivoting cycles at
    // the state as it stands (none: none is)
    std::function<Behind(const Alg&, const PairState&, bool)> passage;
    InstantStats& stats;
};

// The constraints C'x + c'u = 0 of configuration a (a.cons.any()) at z = [x; u].
// residual v and its scale |C'||x| + |c'||u|
void constraint_residual(const Alg& a, const double* z, std::vector<double>& v, std::vector<double>* scale = nullptr);
// whether a residual exceeds LCP_CONSTRAINT_RTOL of its scale: the configuration does not hold at z without a projection
bool constraints_violated(const Alg& a, const double* z);
// the move of x onto the constraints by the least energy (two passes), read through the rows of Alg::onto, in which a winding
// that its diodes block stands alone: its current is then zero, not the rounding of the other currents
std::vector<double> constraint_correction(const Alg& a, const double* z);

// The bands of level 0 of the diodes of configuration a at z: of a current and of a voltage, the rounding band plus the distance
// the value moves within the event-time tolerance, capped at INSTANT_BAND_CAP of the circuit's scale.  A current reads the
// voltages of the network, so its band is at least that of its own voltage through d_sens
class InstantBands {
public:
    // rate: z' of the states; floors: per diode the values that count as zero (null: CIRCUIT_SCALE_FLOOR of the circuit's scales viq)
    InstantBands(const Alg& a, const double* viq, double time_tol, const double* z, std::vector<double> rate,
                 const Behind* floors = nullptr)
        : a_(a), viq_(viq), time_tol_(time_tol), z_(z), rate_(std::move(rate)), floors_(floors) {}
    double voltage(int32_t j) const;
    double current(int32_t j) const;
private:
    double band(const Matrix& row, const Matrix& size, int32_t j, double floor, double scale) const;
    const Alg& a_;
    const double* viq_;
    double time_tol_;
    const double* z_;
    std::vector<double> rate_;
    const Behind* floors_;
};

// the diodes of configuration a violated at z (resolution 'instant')
std::vector<int32_t> violated_pairs(const CompiledNet& net, const Alg& a, const double* viq, double time_tol, const double* z);

// (element, step) of the CQ segments that configuration a leaves at z: at a breakpoint to rounding, moving on by resolved_slope
void charge_departures(const Alg& a, const double* z, std::vector<std::pair<int32_t, int32_t>>& out);

// reached: in, the pair state that another solve reached at this instant, from which this one goes on (empty: z stands); out,
// the one this solve reached
ConfigKey solve_instant(const InstantProblem& p, const double* z, const ConfigKey& key, std::optional<PairState>& reached);

} // namespace pwlsim
