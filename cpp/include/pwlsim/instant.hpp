#pragma once
// An instant of a run (python: pwlsim.instant): a time at which gates, registers or source generators change, or guards cross,
// and the configuration, the comparators, the logic network and the constraints have to agree again.  A state event
// (project_event_transition), a scheduled instant (apply_instant), a jump of the inputs (input_jump) and the start of a
// continued run (StartInstant, start_transition), with what they share: the constraints (project_state), the triggers that
// wait for their function to come back (release_turned, suppress_fired) and the sensed gates (settle_sensed_gates).
#include "pwlsim/config.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/lcp.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/schedule.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pwlsim {

struct Run;
struct RunContext;
struct LogicHook;
struct IntervalResult;
class RecorderSink;

// of the period: a scheduled change this near the end of a run belongs to the next run (python: BOUNDARY_RTOL)
constexpr double BOUNDARY_RTOL = 1e-12;

using EventSet = std::unordered_set<EventId, EventIdHash>;
using EventList = std::vector<std::pair<int32_t, int32_t>>;       // (kind, element) of the events a recorder is told

// What an interval is handed where it starts (python: instant.Carry)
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

// What a transition out of a configuration adds to the jump allowance of the configurations it may enter: the relative
// rounding of the constraint rows of the configuration left (cons.rounding), and the change of the state across the bracket
// of a located event (null: none).  python: instant.Allowance
struct Allowance {
    double rounding = 0.0;
    const double* bracket_lo = nullptr;
    const double* bracket_hi = nullptr;
};

// How the configuration at one instant is decided (integrate.hpp RunContext::resolve)
struct Decision {
    bool jump = false;                     // the instantaneous solver decides state jumps (a run start, a source step)
    bool exact = false;                    // the state is exact (a run start: the pairs are decided with the arithmetic
                                           // bound, a crossing ahead of the start is a later instant)
    const PairState* precise_z = nullptr;
    bool precise_crossing = false;         // precise_z is a located crossing (else a scheduled instant)
    const std::vector<int32_t>* root_diodes = nullptr;
    const ConfigKey* contact_key = nullptr;               // incoming configuration of a bracketed single guard
    const std::vector<int32_t>* banded_pairs = nullptr;   // pairs that keep the banded binary64 verdicts
    const PairState* field_z = nullptr;    // the pair state of a crossing on tables from the exact stamps
    Allowance allowance = {};
};

// ---- constraints and sensitivity
std::string constraint_label(const Alg& a, int32_t i, const char* loop, const char* cut, const char* other);

// enforce the algebraic constraints of configuration a on the state and the sensitivity of the run.  strict: a violation
// beyond rounding (and the allowance of the transition) means that the configuration change would need a state jump:
// refused (python: instant.project_state)
void project_state(Run& run, const Alg& a, bool strict, const Allowance& allowance = {});

// a matrix with one more column
void append_column(Matrix& J, const std::vector<double>& column);

// ---- the triggers that fired
// the triggers that fired at an instant wait for their function to come back to zero, all but those that the instant left
// armed again (armed: the arming of the guards of the configuration a it ends in; python: suppress_fired)
void suppress_fired(std::unordered_set<EventId, EventIdHash>& suppress, const std::vector<EventId>& fired,
                    const std::vector<uint8_t>& armed, const Alg& a);

// drop from the suppressed triggers those whose function in configuration a is back at zero (within its event tolerance)
// and does not rise at z (field: the state's rate where it is not the configuration's own): its next rise is a new
// crossing.  One that turned above zero has not come back: it stays suppressed until it does (python: release_turned)
void release_turned(std::unordered_set<EventId, EventIdHash>& suppress, const Alg& a, const double* z,
                    const double* viq, const double* field = nullptr);

// the triggers whose function in configuration a stands above the unarmed band at z: a run that starts there has their
// crossing behind it, and they wait for their function to come back to zero like one that fired in the run (python:
// instant.standing_above)
std::vector<EventId> standing_above(const Alg& a, const double* z, const double* viq);

// the suppressed triggers a run that starts at z in configuration a has to be told: not those whose function has risen
// well above the unarmed band (a trigger that fired unarmed stands at its edge), which it finds by itself.  The
// discrete state of an orbit holds this set, at both ends of the period (python: instant.stated_suppression)
template <class Events>
std::vector<EventId> stated_suppression(const Events& suppress, const Alg& a, const double* z, const double* viq) {
    std::vector<EventId> out;
    for (const EventId& id : suppress) {
        if (id.kind != EV_TRIG) continue;
        const auto row = a.ev_row.find(id);
        if (row != a.ev_row.end()) {
            const auto [value, tolerance] = read_guard(a, row->second, z, viq);
            if (value > 2.0 * UNARMED_THRESHOLD_FACTOR * tolerance) continue;
        }
        out.push_back(id);
    }
    return out;
}

// ---- sensed gates
// the trigger whose guard in configuration a is the function of trigger id with the opposite sign, up to a hysteresis the
// event loop cannot resolve: thresholds (constant coordinates: rows of M zero) closer than the unarmed band are one
// surface.  Of several (two comparators on one input) the one that writes the gate of id back, which makes the
// alternation, then the one with the nearest threshold, then the first (python: instant.trigger_partner)
std::optional<EventId> trigger_partner(const Alg& a, const EventId& id, const double* z, const double* viq,
                                       const std::vector<TriggerDef>& triggers);

// the comparator bits of a gate vector given with a start state, at the left limit z of the start: a bit its input
// contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
// solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start; key follows the
// bits (python: instant.correct_comparators)
void correct_comparators(Run& run, ConfigKey& key, const double* z, std::vector<int32_t>& gv);

// what the sensed gates settled on: the configuration, the triggers that fired and the arming of its guards
struct Settled {
    ConfigKey key;
    std::vector<EventId> fired;
    std::vector<uint8_t> armed;
};

// directed jumps of sensed outputs at the state of the run, from configuration before_in to key_in on (python:
// instant.settle_sensed_gates).  gv, schedule: the gates and the actions ahead that the triggers and the logic network
// (null: no discrete layer) write, those of the run or of a trial.
// armed: the arming of the guards of 'before' at the left limit from the propagation (empty: no history, the rule of an
// interval start applies); the one returned is that of the configuration settled on (empty where it was and nothing
// changed).  allowance: that of the transition the instant makes.
// z_left: the state before a scheduled jump of z itself (a source event); the left values are the guards of 'before' at
// z_left and the jump is judged also when the configuration does not change.  gv_start: the bits before the instant, its edges
// and actions, on which the logic network has acted (null: those at the call); gv_left: the same bits where the logic network
// has not acted on the changes yet (already in gv): its first settlement acts on them together with the comparators judged
// across the jump
Settled settle_sensed_gates(
    Run& run, const std::shared_ptr<const Alg>& before_in, const ConfigKey& key_in, std::vector<int32_t>& gv,
    std::vector<uint8_t> armed, Schedule& schedule, LogicHook* logic, const std::vector<double>* delay_grad_or_null,
    const Allowance& allowance, const double* z_left_or_null = nullptr, const std::vector<int32_t>* gv_left = nullptr,
    const std::vector<int32_t>* gv_start = nullptr);

// ---- the changes of an instant
// the generators of the time-varying sources take their states in z, at the time of the run: in its state and increments and
// in its unrounded states (an empty one: none) (python: instant.set_generators)
void set_generators(Run& run, const std::vector<double>& z, std::initializer_list<PairState*> unrounded = {});

// a gradient that moves the time (python: gradient is not None and np.any(gradient))
bool moves_time(const std::vector<double>* gradient);

// the writes that change a gate (or share their gate with another write of the instant)
std::vector<PendingAction> effective_writes(const std::vector<PendingAction>& writes, const std::vector<int32_t>& gv_old);

// apply the clock edges and delayed actions due at the time of the run to its gates (Schedule::take_gates, whose writes it
// returns); an action without a time gradient marks the sensitivity (python: instant.collect_due_gates)
std::vector<PendingAction> collect_due_gates(Run& run);

struct Saltation {                       // of a jump at a time that moves (input_jump)
    std::vector<double> before;          // R f-
    std::vector<double> gradient;
};

// a jump of the input part of the state at a fixed instant (a source step, a register write), in configuration a, z_left the
// state before it: project the constraints of configuration a, re-resolve as an impulsive input, fire the armed triggers
// whose guards jumped across zero, enforce a new configuration's constraints.  armed: the arming of the guards of a at the
// left limit (empty: no history); returns that of the guards of the new configuration.  saltation: the jump happens at a
// time with this gradient g (a register write at a crossing): Jz += (R f- - f+) g with R f- carried through the projections
// as an extra column.  gradient: that of the delayed actions the instant starts.  gv_left: the bits before the scheduled bit
// changes of the instant (already in run.gv).  rec: what records the event.  pair: the unrounded state (python:
// instant.input_jump)
std::vector<uint8_t> input_jump(Run& run, const std::shared_ptr<const Alg>& a, const std::vector<double>& z_left,
                                std::vector<uint8_t> armed, const Saltation* saltation, const std::vector<double>* gradient,
                                RecorderSink* rec, bool record_jump = false, const std::vector<int32_t>* gv_left = nullptr,
                                const PairState* pair = nullptr);

// the register writes of the blocks the settlements of the instant clocked, round by round: a write is a jump of its own
// (input_jump), after which the logic network may clock others.  gradient: that of the time of the instant (null: not known,
// or a fixed time); armed: the arming of the guards of the configuration at the instant (empty: no history), carried through
// the writes and returned; rec: what records the events (python: instant.flush)
std::vector<uint8_t> flush(Run& run, const std::vector<double>* gradient, std::vector<uint8_t> armed, RecorderSink* rec);

// ---- a state event
// a state event at a source corner (a knot due within the time tolerance whose re-anchoring leaves every guard value of the
// configuration unchanged to rounding: the source law's derivative changes, its value does not): the generators take their
// right-limit law first (set_generators), so that the derivative ladder of the instantaneous solver decides the configuration
// with the law that follows the corner.  A value step keeps its order (the source event follows with its projection and
// trigger jump crossing).  end: the interval with the event, whose unrounded states take them too (python:
// instant.anchor_source_corner)
void anchor_source_corner(Run& run, const Alg& a, IntervalResult& end);

// the actions of the guards `rows` of configuration a that crossed: the modes they change in the key returned, the gate
// writes of the triggers (in run.gv) or their delayed actions (python: instant.apply_state_actions)
ConfigKey apply_state_actions(Run& run, const Alg& a, const std::vector<int32_t>& rows);

// the time gradient of the state event ev with the guards `rows` of configuration a, for the delayed actions and the register
// writes that start there: that of the earliest crossing, none where it defines no time (or without a sensitivity) (python:
// instant.event_time_gradient)
std::optional<std::vector<double>> event_time_gradient(const Run& run, const Alg& a, const EventCrossing& ev,
                                                       const std::vector<int32_t>& rows);

// the configuration change of the state event end.ev in configuration a: newkey, the key with the modes its guards `rows`
// change; gv_old, the gates before the event; writes, the scheduled gate changes of the same instant (both in run.gv
// already); gradient, that of the time of the event for the delayed actions that the sensed gates start (null: none).  The
// configuration is resolved and the sensed gates settle, the sensitivity passes the change, the state is projected onto the
// constraints of the new configuration (python: instant.project_event_transition)
Settled project_event_transition(Run& run, const std::shared_ptr<const Alg>& a, const IntervalResult& end,
                                 const std::vector<int32_t>& rows, const ConfigKey& newkey, const std::vector<int32_t>& gv_old,
                                 const std::vector<PendingAction>& writes, const std::vector<double>* gradient);

// the run ends at its section, in configuration a: the sensitivity is projected onto it.  An action of the section
// trigger without delay belongs to the section instant: its gate write and, with a discrete layer, the settlement of the
// logic network and the register writes it clocks (an integrator reset by the section comparator); the projected state
// carries the section's time dependence, so the writes and the actions they schedule have no further time gradient (python:
// instant.section_instant)
void section_instant(Run& run, const Alg& a);

// ---- a scheduled instant
struct InstantOutcome {
    std::vector<uint8_t> armed;                     // the arming of the guards of the resulting configuration
    std::optional<std::vector<double>> gradient;    // of the time of the instant (none: not known)
    bool same_flow = false;                         // nothing changed but the anchors of the generators
};

// whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge /
// delayed write that clocks a sampled block (python: instant.instant_jumps)
bool instant_jumps(const Run& run, double t);

// the scheduled changes of an instant at the end of an interval in configuration a, applied together before any comparator or
// logic node acts on them (source events, edges, delayed actions, the register writes they clock), then once the projection,
// resolution, jump-crossing of the guards from the left limit of the instant and the logic network on all bit changes; writes
// of blocks clocked by logic outputs follow in flush.  end: the interval, whose unrounded state takes the source events too
// (python: instant.apply_instant)
InstantOutcome apply_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end);

// ---- the start of a continued run
// the state with the generators at their left limits at the start of the run where they differ (t0 is a source knot that the
// run before left to this one), else empty (python: instant.left_sources)
std::vector<double> left_sources(const Run& run);

// one step of a simultaneous transition: the guards `rows` of one common time, or the gate writes of one time gradient
struct TransitionStep {
    bool is_guard = false;
    std::vector<int32_t> rows = {};
    std::vector<std::pair<int32_t, int32_t>> writes = {};
    bool has_grad = false;
    std::vector<double> grad = {};
};

// The instant a continued run starts at (key0 given): the left limit and the changes scheduled there (python:
// instant.StartInstant).
// Left limit: key, gv, a (its configuration, looked up when it is needed), z (the given state, generator states at their left
// limits where t0 is a source knot).  A gate stood where its switch stands in key0, whatever the schedule says (a trigger may
// have switched it before): one that the given gates hold at the other level changes at t0, with or without a scheduled edge.
// A gate that drives no switch stood at the other level where it has an edge.  The bits of the discrete layer stand as given,
// the comparators where their inputs are at this limit; where these bits move a switch away from key0 its diodes are resolved
// for them.
// Changes: the gates after them and the delayed actions due at t0 are left in run.gv; bits (they differ), clocked (the sampled
// blocks these edges clock), jump (z jumps: a source event or a register write), steps (the effective writes, one per time
// gradient), gradient() (that of the only step; zeros where everything is at the fixed time t0) and timed (it is not zero).
// z_given, Jz_given: the given state with the generators as the run before it left them, and its sensitivity.
struct StartInstant {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::shared_ptr<const Alg> a;
    std::vector<double> z, z_given;
    Matrix Jz_given;
    bool bits = false, jump = false, timed = false;
    std::vector<int32_t> clocked;
    std::vector<TransitionStep> steps;

    StartInstant(Run& run, const ConfigKey& key0);
    const std::vector<double>* gradient(const Run& run) const;
    const std::shared_ptr<const Alg>& configuration(const Run& run);
    bool changed() const { return bits || jump; }
};

// The instant a continued run starts at, from its left limit (start) to the configuration and the state that consistent_start
// resolved after the scheduled changes: the register writes of the blocks they clock, which read the left limit after the
// source events, then the guards judged across the instant, the logic network and the comparators (the rule of an instant
// inside a run; the left limit has the arming of a point), and the constraints of the configuration they lead to.  Where the
// start itself moved the state (a constraint the given state violates) the left value of a guard is the one before that move.
// rec: what holds its event.  Returns the arming of the guards (python: instant.start_transition)
std::vector<uint8_t> start_transition(Run& run, StartInstant& start, RecorderSink* rec);

} // namespace pwlsim
