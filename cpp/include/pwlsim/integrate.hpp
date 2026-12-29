#pragma once

#include "pwlsim/pair.hpp"

#include "pwlsim/cache.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/generators.hpp"
#include "pwlsim/instant.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/schedule.hpp"
#include "pwlsim/sliding.hpp"
#include "pwlsim/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

// a clock bit: high on [offset + k period, offset + k period + high)
struct ClockStream {
    int32_t bit = 0;
    double period = 0.0;
    double offset = 0.0;
    double high = 0.0;
};

struct DiscreteNet;

struct GateTiming {
    double period = 0.0;
    double tolerance = 1e-12;
    std::vector<int32_t> initial; // initial gate values at t = 0+
    // Sorted edges strictly inside [0, period): (t_edge, gate_idx, value)
    struct RawEdge {
        double t = 0.0;
        int32_t gate = 0;
        int32_t value = 0;
    };
    std::vector<RawEdge> edges;
    // generators of the time-varying sources (null without): anchors and the merged source event stream
    std::shared_ptr<const SourceSet> sources;
    // the discrete layer of the network (null without): clock streams (their edges merge with the schedule's within
    // 1e-12 period), logic nodes, sampled blocks
    std::shared_ptr<const DiscreteNet> discrete;
    std::vector<ClockStream> clocks;

    std::vector<int32_t> gates_at(double t) const;
    std::vector<GateEdge> edges_inside(double t0, double t1) const;
    std::vector<std::pair<int32_t, int32_t>> edges_at(double t) const;
    // the gates gv with the scheduled edges at t undone
    std::vector<int32_t> gates_before(double t, std::vector<int32_t> gv) const {
        for (const auto& [gate, value] : edges_at(t)) gv[gate] = 1 - value;
        return gv;
    }
    // ... and with them done
    std::vector<int32_t> gates_after(double t, std::vector<int32_t> gv) const {
        for (const auto& [gate, value] : edges_at(t)) gv[gate] = value;
        return gv;
    }
    void append_clock_edges_at(double tm, double eps, std::vector<std::pair<int32_t, int32_t>>& out) const;
};

// the settings of a run (pwlsim/options.py, scope 'run')
struct RunOptions {
    bool hump = false;
    bool scan = false;
    bool start_fire = false;
    bool near_ideal = false;
    int32_t max_same = 0;
    int32_t max_cascade = 0;
    int32_t max_events = 0;
    int32_t max_events_period = 0;
    int32_t rec_steps_max = 0;
    double loop_jump_rtol = 0.0;
    double bisect_rtol = 0.0;
};

// maximum: per state, the largest |x_i| over the start of the run, the ends of its intervals, the states after its jumps
// and the base steps passed inside the intervals: all of them where the configuration has guards, else those of
// observed_step.  The same states count with and without a record.  update forms the class and energy
// scales from it
struct StateScales {
    double energy = 0.0;
    bool tracking = false;
    std::vector<double> maximum;
    std::array<double, 4> viq{0.0, 0.0, 0.0, 0.0};
    double signal = 0.0;          // running maximum of the block states (scale class 'signal')
    bool has_viq = false;
    std::vector<double> diode_maximum;
    bool track_diode = false;
    std::vector<uint8_t> v_src_mask;
    std::vector<uint8_t> i_src_mask;

    // take `rows` states [x; ...], `stride` entries apart, into the running maximum
    void track(const double* z, int64_t rows = 1, int32_t stride = 0) noexcept {
        const size_t n = maximum.size();
        for (; rows > 0; --rows, z += stride)
            for (size_t i = 0; i < n; ++i) maximum[i] = std::max(maximum[i], std::abs(z[i]));
    }
    // whether the k-th step (1, 2, ...) of an interval without guards counts: the first OBSERVED_STEPS and the 2^j-th
    // after them, which a long interval passes on its way by doublings
    static bool observed_step(int64_t k) noexcept {
        return k <= OBSERVED_STEPS || std::has_single_bit(static_cast<uint64_t>(k - OBSERVED_STEPS));
    }
    void init_for_run(const CompiledNet& net, const RunOptions& opts, const double* z);
    void update(const CompiledNet& net, const double* z);
    void energy_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
    void kind_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
    void state_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
};

// What an interval returns; one is filled again and again
struct IntervalResult {
    double t = 0.0;
    std::vector<double> z;
    bool hit = false;              // a state event ended it: ev
    EventCrossing ev;
    std::vector<double> dz;        // the increment of the state from the exact increments of the sub-steps (precise also for
                                   // slow states)
    std::vector<uint8_t> armed;    // the arming of the guards at its end (empty: none)
    PairState pair;                // the unrounded end (empty: binary64 stepping)
};

struct StartJumpEnergy {
    std::string element;
    double resistive_J = 0.0;
    double vf_J = 0.0;
    double total_J = 0.0;
};

// The state of a public call: an event density refusal of one of its runs ends it, whatever catches it on the way
struct PublicCall {
    bool busy = false;
    bool has_density_abort = false;
    ErrorInfo density_abort;

    void refuse(const ErrorInfo& err) {
        if (!busy) return;
        density_abort = err;
        has_density_abort = true;
    }
    void leave() {
        busy = has_density_abort = false;
        density_abort.clear();
    }
};

// An entry of the border test's record of a run: the start of an interval, a state event
// (rows: the guards crossed), a tangent contact (its guard), a scheduled instant (its time alone)
struct BorderEntry {
    enum Kind : int32_t { Interval, Event, Contact, Instant };
    Kind kind = Interval;
    std::shared_ptr<const Alg> a;
    double t = 0.0;
    std::vector<double> z;
    Matrix Jz;
    std::vector<int32_t> rows;
    std::vector<double> floor;      // an interval: the absolute floor of each guard's event tolerance
};

struct IntegrateStats {
    int64_t n_runs = 0;
    int64_t n_events = 0;
    int64_t start_jumps = 0;
    int64_t start_fire = 0;
    int64_t near_ideal = 0;
    double drift_max = 0.0;
    double t_simulated = 0.0;
    InstantStats lcp;            // counters of the instantaneous solver
};

class RecorderSink {
public:
    virtual ~RecorderSink() = default;
    virtual void on_begin(double t0, double t1, const double* z0, const ConfigKey& key0,
                          const int32_t* gv0) = 0;
    virtual bool needs_step_grid(int32_t K, double t_a, double t_b) const = 0;
    // an interval [t_a, t_b] stepped on d (base: the configuration's base propagator, d itself or the parent of a
    // coarse grid); continued: the same flow continues the previous interval on a coarser grid (one piece)
    virtual void on_piece(const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
                          const std::shared_ptr<const Dyn>& base, bool continued,
                          double t_a, double t_b, const double* z_a, const double* z_b,
                          const double* Zg_or_null, int32_t ksteps,
                          const std::vector<int32_t>& path, PairState&& precise_start,
                          const PairState& precise_end) = 0;
    virtual void on_event(double t, bool is_gate, const std::shared_ptr<const Alg>& a_old,
                          const ConfigKey& key_old, const ConfigKey& key_new, const double* z,
                          const int32_t* gv_old_or_null, const int32_t* gv_new,
                          const std::vector<std::pair<int32_t, int32_t>>& triggered_ke) = 0;
    virtual void on_end(double t, const double* z, const ConfigKey& key) = 0;
    // a Filippov sliding segment on the configurations configs (2^k, bit i: surface i on its second side) over
    // [t_a, t_b]; surfaces: the trigger pair of each
    virtual void on_sliding(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs,
                            double t_a, double t_b, const double* z_a, const double* z_b,
                            const SlidingFlow& flow, const std::vector<std::pair<std::string, std::string>>& surfaces) {
        (void)mode; (void)configs; (void)t_a; (void)t_b; (void)z_a; (void)z_b; (void)flow; (void)surfaces;
    }
};

// What a run hands to the run that continues it: the state at t before the changes due there.  t: the end of the run, or within
// the timing tolerance before it a crossing or an action that is one instant with changes due there
struct RunState {
    double t = 0.0;
    std::vector<double> x;                  // with the states of the time-varying sources
    ConfigKey key;
    std::vector<int32_t> gates;
    std::vector<PendingAction> pending;     // times after t
    std::vector<EventId> fired;             // the guards that crossed and wait for their function to come back to zero
    // of a state that a run reached: the guards that cross where they reach zero (none: not such a state), and those that
    // reached it at t, one instant with the changes due: they cross in the run that starts here
    std::optional<std::vector<EventId>> armed = {};
    std::vector<EventId> crossing = {};
    std::vector<double> x_low = {};         // of a run in more than binary64: its state is x + x_low (empty: binary64)
};

// A switching that acts late.  A crossing is located to the finest step of the event search; where a transient of the
// configuration moves a state in that step and the configuration after the crossing keeps it there, the state is wrong by up to
// that move.  size: the largest one of a run, in the largest value of the state (at least SHOOTING_SCALE_FLOOR of its circuit scale)
struct LateEvent {
    double size = 0.0, t = 0.0;
    std::string state, kind, element;
};

// A trigger that fired on a function that is zero up to rounding in the whole run: size, the sum of its terms at the largest
// values of the states; rounding, that of the states it reads in one base step
struct RoundingEvent {
    double size = 0.0, rounding = 0.0, t = 0.0;
    std::string trigger;
    std::vector<double> terms;           // the absolute row of its function
};

struct RunOutput {
    std::vector<double> z;
    std::vector<double> x;
    ConfigKey key;
    ConfigKey key_start;
    ConfigKey key0;              // the configuration before the changes at t0 this run was given (has_key0)
    bool has_key0 = false;
    std::vector<int32_t> gv;
    Matrix Jz; // N x jcols (empty if jac == false)
    bool has_jac = false;
    double t = 0.0;
    int64_t n_ev = 0;
    std::vector<PendingAction> pending;
    bool has_sec_hit = false;
    std::pair<int32_t, int32_t> sec_hit{-1, -1};
    std::vector<double> x_start;
    std::vector<double> dx;
    bool jac_bad = false;
    bool jac_nonsmooth = false;
    RunState end_state;            // for the run that goes on
    std::vector<EventId> suppress; // the triggers that fired, those a run that starts here by hand would not find by itself
    std::vector<EventId> suppress_start;    // ... and this run, of those given to it
    std::vector<std::pair<double, double>> delayed; // (fired_t, due_t)
    std::vector<std::pair<std::string, double>> start_jumps;
    std::vector<StartJumpEnergy> start_jump_energy;
    double stiffness = 0.0;
    double stiffness_span = 0.0;      // largest rounding rate of the configurations * (t - t0): accumulated rounding
    double accumulated = 0.0;         // the errors of the base steps taken on tables from the exact stamps or the precise flow
    std::vector<ConfigKey> pattern;   // the configurations of the run in the order visited
    std::vector<std::pair<double, double>> source_jumps;   // (t, J) constraint projections at source steps
    std::vector<double> register_rounding;   // per state: rounding bound of the register writes of the run
    std::optional<LateEvent> late;           // above STIFFNESS_WARNING_THRESHOLD
    std::optional<RoundingEvent> on_rounding;    // the first one
};

// the warning of a late switching, where the run has one
void build_late_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out);
// the warning of a trigger that fired on rounding
void build_rounding_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out);
// the warning of an accumulated error above STIFFNESS_WARNING_THRESHOLD whose single steps are below it
void build_accumulated_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out);

// What is constant during a run, with the operations on configurations that need nothing else.
// The scales, the counters and the public call are the engine's: they outlive the run.
struct RunContext {
    const CompiledNet& net;
    const std::shared_ptr<ConfigurationCache> cache;
    const std::vector<TriggerDef>& triggers;
    const GateTiming& timing;
    const RunOptions& opts;
    const double* u;                 // the source vector (null: that of the network)
    StateScales& scales;
    IntegrateStats& stats;
    PublicCall& call;

    // the circuit scales V, I, Q, 0 (null before the first run)
    const double* viq() const noexcept { return scales.viq.data(); }
    // the key with the switches at the gates gv
    ConfigKey scheduled_key(const ConfigKey& key, const std::vector<int32_t>& gv) const;
    ConfigKey initial_key(const double* z, const std::vector<int32_t>& gv) const;
    // the name of the element of a guard
    std::string event_name(int32_t kind, int32_t el) const;

    // the configuration at an instant, from key: one complementarity solver (lcp.cpp solve_instant)
    // reached: the pair state behind the transients of the instant, in and out (null: it is not asked for)
    ConfigKey resolve(const double* z, const ConfigKey& key, const Decision& decision,
                      std::optional<PairState>* reached = nullptr) const;
    // configuration a judged behind its transients at the pair state z, where these hold no more of it than the bracket of a
    // located event leaves open, and where wide than PASSAGE_CONTENT^2 of the stored energy besides
    Behind passage(const Alg& a, const PairState& z, const Bracket& bracket, bool wide = true) const;
    // allowed violation of the constraints of configuration a at z without a state jump, and their scale: running maxima of
    // the involved states and the sources, with an absolute floor in the circuit scales; the change of the constraint across
    // the bracket of a located event
    void jump_allowance(const Alg& a, const double* z, const Bracket& bracket, std::vector<double>& allowed,
                        std::vector<double>& scale) const;
    // whether the strict projection of a configuration change refuses the constraints of configuration a at z: beyond the
    // jump allowance and not the violation of a capacitor loop by rounding only (within loop_jump_rtol of its scale), which
    // is projected.  v: the residual
    bool refused_constraints(const Alg& a, const double* z, const Bracket& bracket, std::vector<double>& v,
                             std::vector<double>& allowed, std::vector<double>& scale) const;
    // whether the constraints of configuration a can be enforced at z by the strict projection of a configuration change: the
    // instantaneous solver tells by it a configuration that needs a state jump (not admissible during a run) from one whose
    // constraints hold to rounding
    bool strict_jump_ok(const Alg& a, const double* z, const Bracket& bracket) const;
    // check, do not repair: the residual of the constraints of configuration a, just propagated, on the state that arrives
    // at a configuration change.  The tables of a configuration are those of its minimal coordinates (kernels.hpp
    // project_top), so it is the rounding of the last step; it is recorded relative to its rounding scale |C'||x| + |c'||u|
    // (stats.drift_max, a report)
    void check_arrival(const Alg& a, const double* z) const;
};

// One run from t0 to t1
struct RunRequest {
    const double* x0 = nullptr;
    double t0 = 0.0;
    double t1 = 0.0;
    // the configuration before the changes scheduled at t0 (the left limit; gv0 holds the gates after them, with left those
    // before them, as a run hands them over at its end): the start of such a run is an instant like every other.  Without it
    // the run starts afresh, and a section run starts at a located crossing
    const ConfigKey* key0 = nullptr;
    bool jac = false;                                        // with the sensitivity
    RecorderSink* rec = nullptr;
    const int32_t* gv0 = nullptr;
    bool left = false;
    int32_t section = -1;                                    // the trigger whose nsec-th firing ends the run
    const std::vector<PendingAction>* pending0 = nullptr;
    const std::vector<EventId>* suppress0 = nullptr;         // guards that crossed before t0 and wait
    const std::vector<EventId>* armed = nullptr;             // of a state that a run reached (RunState), with left
    const std::vector<EventId>* crossing = nullptr;
    const double* x_low = nullptr;                           // n
    int32_t nsec = 1;
    std::vector<BorderEntry>* border_log = nullptr;          // the run adds its record for the border test
};

RunOutput run_core(const RunContext& context, const RunRequest& request);

// the gates a solve starts from at request.t0 with the state request.x0: those of the schedule and the clocks there (gv0 null:
// a fresh start) or gv0 (the bits of an earlier orbit, the sequential ones kept), with the comparator levels and the
// combinational outputs of the left limit; its runs settle the edges at t0 from there.  Only with a discrete layer
std::vector<int32_t> start_gates(const RunContext& context, const RunRequest& request);

} // namespace pwlsim
