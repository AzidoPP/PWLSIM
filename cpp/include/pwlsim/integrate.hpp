#pragma once

#include "pwlsim/pair.hpp"

#include "pwlsim/config.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/generators.hpp"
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
    void append_clock_edges_at(double tm, double eps, std::vector<std::pair<int32_t, int32_t>>& out) const;
};

struct RunOptions {
    bool reduce = true;
    bool hump = true;
    bool scan = true;
    bool start_fire = true;
    bool near_ideal = true;
    int32_t max_same = 60;
    int32_t max_cascade = 20000;
    int32_t max_events = 200000;
    int32_t max_events_period = 20000;
    int32_t rec_steps_max = 20000;
    double loop_jump_rtol = 1e-6;
    double bisect_rtol = 1e-10;
};

// maximum: per state, the largest |x_i| over the start of the run, the ends of its intervals, the states after its jumps
// and the base steps passed inside the intervals: all of them where the configuration has guards, else those of
// observed_step.  The same states count on both backends, with and without a record.  update forms the class and energy
// scales from it (python: integrate.StateScales)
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
    // after them, which a long interval passes on its way by doublings (python: integrate.observed_steps)
    static bool observed_step(int64_t k) noexcept {
        return k <= OBSERVED_STEPS || std::has_single_bit(static_cast<uint64_t>(k - OBSERVED_STEPS));
    }
    void init_for_run(const CompiledNet& net, const RunOptions& opts, const double* z);
    void update(const CompiledNet& net, const double* z);
    void energy_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
    void kind_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
    void state_scale_vector(const CompiledNet& net, std::vector<double>& out) const;
};

// What an interval is handed where it starts (python: integrate.Carry)
struct Carry {
    // what lies between the arming and the start: Instant, changes of an instant (a trigger stays armed while it is below
    // zero or rising); SameFlow, an instant that only re-anchored the source generators (the diode guards stay armed on the
    // same terms); Continued, nothing: the flow goes on (every guard stays armed)
    enum class Since { Instant, SameFlow, Continued };
    std::vector<uint8_t> armed;    // the arming of the guards of its configuration, left by the interval or the instant before
                                   // it; empty: no history, the arming of a point
    Since since = Since::Instant;
    PairState pair;                // the end of the interval before it, unrounded (empty: binary64 stepping)

    // the pair state whose binary64 value is z: null where the state was moved since, or where there is none
    const PairState* unrounded(const std::vector<double>& z) const { return !pair.empty() && pair.hi == z ? &pair : nullptr; }
};

// What an interval returns (python: integrate.IntervalResult); one is filled again and again
struct IntervalResult {
    double t = 0.0;
    std::vector<double> z;
    bool hit = false;              // a state event ended it: ev
    EventCrossing ev;
    std::vector<double> dz;        // the increment of the state from the exact increments of the sub-steps (precise also for
                                   // slow states)
    std::vector<uint8_t> armed;    // the arming of the guards at its end (empty: none)
    PairState pair;                // the unrounded end (empty: binary64 stepping)
    std::vector<int32_t> path;     // the dyadic levels after the last base step
};

struct StartJumpEnergy {
    std::string element;
    double resistive_J = 0.0;
    double vf_J = 0.0;
    double total_J = 0.0;
};

struct RunState {
    bool jacobian_bad = false;
    bool jacobian_nonsmooth = false;
    bool busy = false;
    bool has_density_abort = false;
    ErrorInfo density_abort;
    std::vector<std::pair<std::string, double>> start_jumps;
    std::vector<std::pair<std::string, double>> start_projections;
    std::vector<StartJumpEnergy> start_energy;
    std::vector<double> increments;
    bool track_increments = false;
    std::vector<std::pair<double, double>> source_jumps;   // (t, J) projections at source steps of the run
    std::vector<double> register_rounding;                // per state: rounding bound of its register writes
    // the border test's record of a run (python RunState.border_log): kind 0 interval start, 1 state event (rows
    // crossed), 2 tangent contact (row), 3 scheduled instant; null: no record
    struct BorderEntry {
        int32_t kind = 0;
        std::shared_ptr<const Alg> a;
        double t = 0.0;
        std::vector<double> z;
        Matrix Jz;
        std::vector<int32_t> rows;
        std::vector<double> floor;      // an interval: the absolute floor of each guard's event tolerance
    };
    std::vector<BorderEntry>* border_log = nullptr;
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
    // [t_a, t_b]; surfaces: the trigger pair of each (python: record.RecordingSession.sliding)
    virtual void on_sliding(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs,
                            double t_a, double t_b, const double* z_a, const double* z_b,
                            const std::function<void(double, double*)>& flow, const std::vector<double>& times,
                            const std::vector<std::pair<std::string, std::string>>& surfaces) {
        (void)mode; (void)configs; (void)t_a; (void)t_b; (void)z_a; (void)z_b; (void)flow; (void)times; (void)surfaces;
    }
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
    std::vector<EventId> suppress; // triggers (EV_TRIG) a continued run has to be told
    std::vector<EventId> suppress_start;    // ... and this run, of those given to it (python: stated_suppression)
    std::vector<std::pair<double, double>> delayed; // (fired_t, due_t)
    std::vector<std::pair<std::string, double>> start_jumps;
    std::vector<StartJumpEnergy> start_jump_energy;
    double stiffness = 0.0;
    double stiffness_span = 0.0;      // largest rounding rate of the configurations * (t - t0): accumulated rounding
    std::vector<ConfigKey> pattern;   // the configurations of the run in the order visited
    std::vector<std::pair<double, double>> source_jumps;   // (t, J) constraint projections at source steps
    std::vector<double> register_rounding;   // per state: rounding bound of the register writes of the run
};

// key0: the configuration before the changes scheduled at t0 (the left limit; gv0 holds the gates after them): the start
// of such a run is an instant like every other.  Without it the run starts afresh, and a section run starts at a located
// crossing (python: integrate.run_core)
RunOutput run_core(
    const CompiledNet& net,
    ConfigurationCache& cache,
    const std::vector<TriggerDef>& triggers,
    const GateTiming& timing,
    const RunOptions& opts,
    const double* u_vec,
    StateScales& scales,
    RunState& run_state,
    IntegrateStats& stats,
    const double* x0,
    double t0,
    double t1,
    const ConfigKey* key0_or_null = nullptr,
    bool jac = false,
    RecorderSink* rec = nullptr,
    const int32_t* gv0_or_null = nullptr,
    int32_t section = -1,
    const std::vector<PendingAction>* pending0_or_null = nullptr,
    const std::vector<EventId>* suppress0_or_null = nullptr,
    int32_t nsec = 1);

} // namespace pwlsim
