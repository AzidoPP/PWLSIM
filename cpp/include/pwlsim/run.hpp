#pragma once
// The state of one run, which its loop (integrate.cpp), its instants
// (instant.cpp) and its sliding segments (sliding_watch.cpp) share.
#include "pwlsim/discrete.hpp"
#include "pwlsim/instant.hpp"
#include "pwlsim/integrate.hpp"
#include "pwlsim/sliding_watch.hpp"
#include "pwlsim/small_linalg.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pwlsim {

// the guards at a point of an interval (read_guards)
struct GuardPoint {
    std::vector<double> value, rate, tolerance;
};

// The buffers of a run
struct IntegratorWorkspace {
    // an interval (Interval): the tables of its guards, its dyadic levels, its step states
    std::vector<double> floor, knees;
    std::vector<uint8_t> suppressed;
    std::vector<int32_t> path;
    std::vector<double> grid_store;
    // a chunk of steps: increments, states and their magnitudes, guard values, scales, tolerances and rates
    std::vector<double> inc, Z, Z_abs, G, S, TOL, Dz;
    // the points of a chunk with its start before them (interior_maximum)
    std::vector<double> here, Rd, Rz, Tr;
    std::vector<size_t> waiting;
    std::vector<uint8_t> armed_next;
    std::vector<double> scale, state_scale;
    // the points of the start scan, and the Taylor jet of its fine levels
    std::vector<double> pi_dZ, pi_Z, pi_G, pi_Zabs, pi_S, pi_TOL;
    std::vector<int32_t> pi_lv;
    TaylorJet jet;
    std::vector<double> jet_us, jet_wg, jet_ws;
    // the sub-steps of the remainder: its start, the next point, the guards at both ends of a sub-step
    std::vector<double> z_start, dz_start, z_next, dz_next;
    std::vector<uint8_t> armed_start;
    GuardPoint left, right;
    GuardReading opening;            // the guards where the interval opens
    GuardReading instant;            // the guards read while an instant is settled (settle_sensed_gates)
};

using EventLabel = std::pair<std::string, std::string>;           // (kind, element)

// The state events of a run and the cluster the last one belongs to: consecutive events at most 4 time tolerances apart
struct EventCluster {
    struct Entered {
        ConfigKey key;
        std::vector<int32_t> gv;
        bool operator==(const Entered& o) const noexcept { return key == o.key && gv == o.gv; }
    };
    struct EnteredHash {
        size_t operator()(const Entered& c) const noexcept {
            uint64_t h = ConfigKeyHash{}(c.key);
            for (int32_t g : c.gv) h = (h * 1315423911ULL) ^ static_cast<uint64_t>(g);
            return static_cast<size_t>(h);
        }
    };
    // of the run: its events and their number per label with the order in which the labels came; the most events it may have
    // (max_events_period per period of its length)
    int64_t n_ev = 0;
    std::map<EventLabel, std::pair<int64_t, int64_t>> counts;     // (number, order)
    double limit = INF, periods = 1.0;
    double width = 0.0;                    // 4 time tolerances
    // of the cluster: its events less one, the entries into a configuration visited before, its first and last time and the
    // number of its distinct times, the labels of its events
    int32_t same = 0, rep = 0, times = 0;
    double first = -INF, last = -INF;
    std::unordered_map<Entered, int32_t, EnteredHash> visited;
    std::vector<std::vector<EventLabel>> recent;

    // an event at t
    void add(double t) {
        ++n_ev;
        if (t - last <= width) {
            ++same;
            if (t != last) ++times;
        } else {
            same = rep = 0;
            visited.clear();
            recent.clear();
            first = t;
            times = 1;
        }
        last = t;
    }
    // the configuration key with the gates gv is entered: whether the cluster was in it before
    bool enter(const ConfigKey& key, const std::vector<int32_t>& gv) {
        const bool before = visited[Entered{key, gv}]++ > 0;
        rep += before;
        return before;
    }
    // which kind of chattering the cluster is: a cycle of configurations at one instant, or events accumulating at advancing
    // times
    std::string kind() const;
    std::string last_ones() const;
};

// Everything that changes during one run from t0 to t1
struct Run {
    const RunContext& context;
    RecorderSink* rec;
    std::vector<BorderEntry>* border_log;    // the run adds its intervals, events and instants (null: no)
    const double t0, t1;
    const bool jac;                          // with the sensitivity Jz

    double t;
    std::vector<double> z;                   // [x; u]
    Matrix Jz;
    ConfigKey key;
    std::vector<int32_t> gv;
    Schedule schedule;
    const int32_t section, nsec;             // the run stops at the nsec-th firing of this trigger (-1: none)
    int32_t hits = 0;
    std::optional<std::pair<int32_t, int32_t>> section_hit;     // (guard row, trigger)
    std::vector<double> fixed;               // the time gradient of a fixed instant

    // z - z_start as the sum of the exact increments of all sub-steps and projections: x(t1) - x(t0) is then accurate to the
    // rounding of the increments, not of the states
    std::vector<double> z_start, increments;
    Carry carry;                             // what the next interval is handed
    EventSet suppress;                       // the triggers that fired and wait for their function to come back to zero
    std::vector<EventId> suppress_start;
    std::optional<RunState> handed;          // the state of the next run where that starts at an instant before the end of this
                                             // one (left_to_next)
    ConfigKey key_start;
    SlidingWatch sliding;
    std::optional<EventId> exit_guard;       // the guard on whose zero the sliding segment before ended
    EventCluster cluster;
    int32_t idle = 0;                        // rounds of the loop since the time moved on that were no event

    // jacobian_bad: the sensitivity is not defined (tangent guard, unknown action time); jacobian_nonsmooth: simultaneous
    // transitions whose orders disagree, the sensitivity is the one-sided one of the realized order
    bool jacobian_bad = false, jacobian_nonsmooth = false;
    std::vector<double> register_rounding;                 // per state: rounding bound of its register writes
    std::vector<std::pair<double, double>> source_jumps;   // (t, J) constraint projections at source steps
    std::vector<std::pair<std::string, double>> start_jumps, start_projections;
    std::vector<StartJumpEnergy> start_energy;
    double stiffness = 0.0;                  // largest propagation error estimate per base step of the configurations
    double error_rate = 0.0;                 // largest rounding rate of the configurations propagated (stiffness_span):
                                             // binary64 tables lose up to eps |lambda|max per unit time along a conserved
                                             // quantity, tables from the exact stamps their error per base step over h
    double accumulated = 0.0;                // RunOutput::accumulated
    std::vector<ConfigKey> pattern;          // the configurations in the order visited
    // the moves of the states in the finest step of the last crossing where one is beyond the bar (empty: none), with its time
    // and guard, until the configuration after it is known; and per state the largest that was kept (LateEvent, size: absolute)
    std::vector<double> open_step;
    LateEvent open_event;
    std::vector<LateEvent> late;
    std::vector<RoundingEvent> on_rounding;  // of each trigger the first firing on what was rounding until then
    IntegratorWorkspace ws;

    Run(const RunContext& context_, const RunRequest& request);
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    const DiscreteNet* discrete() const { return context.timing.discrete.get(); }
    Matrix* sensitivity() { return jac ? &Jz : nullptr; }
    const std::vector<double>* fixed_gradient() const { return jac ? &fixed : nullptr; }
    std::optional<std::vector<double>> fixed_time() const { return jac ? std::optional(fixed) : std::nullopt; }
    std::shared_ptr<const Alg> configuration(const ConfigKey& k) const { return context.cache->lookup(k); }
    ConfigKey scheduled_key(const ConfigKey& k) const { return context.scheduled_key(k, gv); }
    // the configuration at the state of the run, from key k; a refusal names the time
    ConfigKey resolve(const ConfigKey& k, const Decision& decision, std::optional<PairState>* reached = nullptr) const;
    // the state is the pair state that the solver reached at an instant, in configuration a, from the pair state stood; the
    // sensitivity passes the transients of a like the state
    void reach(const Alg& a, const PairState& state, const PairState& stood);
    // the rate of the state in configuration a
    std::vector<double> flow(const Alg& a) const { return flow_rate(a, z.data()); }

    // state q was given a value (a source event, a register write): its increment follows
    void written(int32_t q) { increments[q] = z[q] - z_start[q]; }
    void written(const SourceGenerator& g) {
        for (int32_t i = 0; i < g.dim; ++i) written(g.offset + i);
    }
    // the register writes of the sampled blocks clocked, all of them before any write; the vectors are mapped as the state is,
    // the unrounded state pair (null or empty: none) takes the writes
    void write_registers(const ClockedBlocks& clocked, std::vector<std::vector<double>>& vectors, PairState* pair) {
        discrete()->write(clocked, z, sensitivity(), vectors, &register_rounding);
        for (int32_t q : discrete()->reg_index) {
            written(q);
            if (!pair || pair->empty() || pair->hi[q] == z[q]) continue;
            pair->hi[q] = z[q];
            pair->lo[q] = 0.0;
        }
    }
    // to the end of an interval; end.z keeps the state where it started
    void advance(IntervalResult& end) {
        z.swap(end.z);
        t = end.t;
        const bool pair = !end.pair.empty();
        for (size_t q = 0; q < z.size(); ++q) {
            increments[q] += end.dz[q];
            if (!pair) z[q] = z_start[q] + increments[q];
        }
        context.scales.update(context.net, z.data());
    }
    // the state moves to z_new, without time or as the end of a sliding segment
    void shift(const std::vector<double>& z_new) {
        for (size_t q = 0; q < z.size(); ++q) {
            increments[q] += z_new[q] - z[q];
            z[q] = z_start[q] + increments[q];
        }
    }
    // an entry of the border test's record
    void log_border(BorderEntry::Kind kind, const std::shared_ptr<const Alg>& a, std::vector<int32_t> rows = {}) {
        if (!border_log || !jac) return;
        BorderEntry entry{kind, a, t, z, Jz, std::move(rows), {}};
        for (int32_t i = 0; kind == BorderEntry::Interval && i < a->Cev.rows; ++i)
            entry.floor.push_back(guard_floor(*a, i, context.viq()));
        border_log->push_back(std::move(entry));
    }
};

} // namespace pwlsim
