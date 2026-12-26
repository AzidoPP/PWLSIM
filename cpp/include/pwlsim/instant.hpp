#pragma once
// An instant of a run (python: pwlsim.instant): a time at which gates, registers or source generators change, or guards cross,
// and the configuration, the comparators, the logic network and the constraints have to agree again.  A state event, a
// scheduled instant and the start of a continued run (StartInstant, start_transition) state what changes (Instant);
// resolve_instant treats them alike: the network, the comparators and the logic network answer in this order, with the sensed gates
// (settle_sensed_gates), the triggers that wait for their function to come back (release_turned,
// suppress_fired), the sensitivity and the constraints (project_state).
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

struct DiscreteNet;
struct Run;
struct RunContext;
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
    PairState pair = {};           // the end of the interval before it, unrounded (empty: binary64 stepping)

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

// How the configuration at one instant is decided (integrate.hpp RunContext::resolve; python: instant.Decision)
struct Decision {
    bool jump = false;                     // the instantaneous solver decides state jumps (a run start, a source step)
    bool exact = false;                    // the state is exact (a run start: the pairs are decided with the arithmetic
                                           // bound, a crossing ahead of the start is a later instant)
    const PairState* precise_z = nullptr;
    bool precise_crossing = false;         // precise_z is a located crossing (else a scheduled instant)
    std::vector<int32_t> roots = {};       // the diodes whose guards located it
    const ConfigKey* contact_key = nullptr;               // incoming configuration of a bracketed single guard
    std::vector<int32_t> banded = {};      // pairs that keep the banded binary64 verdicts
    const PairState* field_z = nullptr;    // the pair state of a crossing on tables from the exact stamps
    Allowance allowance = {};
};

// a gradient that moves the time (null: not known, or no sensitivity) (python: instant.moves_time)
bool moves_time(const std::vector<double>* gradient);

// one step of a simultaneous change: the guards `rows` of one common time, or the gate writes of one time gradient
struct TransitionStep {
    bool is_guard = false;
    std::vector<int32_t> rows = {};
    std::vector<std::pair<int32_t, int32_t>> writes = {};
    bool has_grad = false;
    std::vector<double> grad = {};
};

// sampled blocks clocked at an instant, each with the configuration it reads the state in
using ClockedBlocks = std::vector<std::pair<int32_t, std::shared_ptr<const Alg>>>;

// What changes at one time and what stood before it (python: instant.Instant)
struct Instant {
    // left limit: the configuration, the gates, the arming of its guards (empty: no history, that of a point)
    std::shared_ptr<const Alg> a;
    std::vector<int32_t> gv = {};
    std::vector<uint8_t> armed = {};
    // of the time of the instant, for the delayed actions it starts (none: not known, or no sensitivity)
    std::optional<std::vector<double>> gradient = {};
    // the state before a jump of the source generators (none: they do not jump)
    std::optional<std::vector<double>> z_left = {};
    // changes: the configuration the crossed guards lead to (none: that left), the located event with its guards that crossed, the
    // gate writes, the sampled blocks that write their registers here beside those that the changed gates clock
    std::optional<ConfigKey> key = {};
    const EventCrossing* crossing = nullptr;
    std::vector<int32_t> rows = {};
    std::vector<TransitionStep> steps = {};
    ClockedBlocks clocked = {};
    PairState* pair = nullptr;                         // the unrounded state (null or empty: binary64 stepping)

    const std::vector<double>* time() const { return gradient ? &*gradient : nullptr; }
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
// bits; the sampled blocks they clock are appended to clocked (python: instant.correct_comparators)
void correct_comparators(Run& run, ConfigKey& key, const double* z, std::vector<int32_t>& gv, ClockedBlocks& clocked);

// what the sensed gates settled on: the configuration, the triggers that fired, the arming of its guards (empty where that of the
// instant was and nothing changed), and the sampled blocks that the comparators and the logic network clocked, each with the
// configuration that stood when they did: a block reads the left limit of its clock edge
struct Settled {
    ConfigKey key;
    std::vector<EventId> fired;
    std::vector<uint8_t> armed;
    ClockedBlocks clocked;
};

// the configuration after the changes of an instant at a fixed storage state, that of the run, with the directed jumps of sensed
// outputs (python: instant.settle_sensed_gates).  gv, schedule: the gates after the edges, the actions and the crossed triggers, and
// the actions ahead, which the triggers and the logic network write, those of the run or of a trial.  Where the state itself jumps
// the left values are the guards at instant.z_left and the jump is judged also when the configuration does not change.
// disc: the discrete layer (null: none, or a trial without it).  The combinational nodes without delay are part of the bits they
// read.  A switch is answered by the network, at once: it has no delay of its own; then the comparators read the network, and only
// where no switch and no comparator is left to be answered do the nodes with a state or a delay act, on all the changes since they
// acted last: a flip-flop clocked by an edge sees the reset that a comparator gives after that edge, whether a source, a
// register or a switch moved its input.  Where the network has no configuration before they act nothing stands between: they
// act with the switches.
// decision: how the configurations of the instant are decided, all of them at its one state
Settled settle_sensed_gates(Run& run, const Instant& instant, std::vector<int32_t>& gv, Schedule& schedule, const DiscreteNet* disc,
                            Decision decision);

// ---- the changes of an instant
// the generators of the time-varying sources take their states in z, at the time of the run: in its state and increments and
// in its unrounded states (an empty one: none) (python: instant.set_generators)
void set_generators(Run& run, const std::vector<double>& z, std::initializer_list<PairState*> unrounded = {});

// the writes that change a gate (or share their gate with another write of the instant)
std::vector<PendingAction> effective_writes(const std::vector<PendingAction>& writes, const std::vector<int32_t>& gv_old);

// gate writes grouped by their time gradient: one step per independent time (python: instant.write_steps)
std::vector<TransitionStep> write_steps(const std::vector<PendingAction>& writes);

// apply the clock edges and delayed actions due at the time of the run to its gates (Schedule::take_gates, whose writes it
// returns); an action without a time gradient marks the sensitivity (python: instant.collect_due_gates)
std::vector<PendingAction> collect_due_gates(Run& run);

// the run passes an instant.  run.gv: the gates after the edges, the actions and the triggers that crossed.
// Round by round: the inputs of the network jump (the generators have done so, the sampled blocks write their registers), the
// network, the comparators and the logic network answer (settle_sensed_gates), the triggers that fired wait for their function to
// come back, the sensitivity passes the change, the state is projected onto the constraints of the new configuration (strictly
// where it does not jump) and rec records the event.  The next round starts with the register writes of the blocks that
// comparators and logic nodes clocked.  What the interval after the instant is handed goes to run.carry: the arming of the guards is
// carried through all rounds, a guard that a jump left on zero, falling, still crosses at a later one (python:
// instant.resolve_instant)
void resolve_instant(Run& run, Instant instant, RecorderSink* rec);

// the time gradient of an instant with these write steps: that of the only one, that of a fixed time without any, none where there
// are several or it is not known (python: instant.instant_gradient)
std::optional<std::vector<double>> instant_gradient(const Run& run, const std::vector<TransitionStep>& steps);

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

// the run ends at its section, in configuration a: the sensitivity is projected onto it.  An action of the section
// trigger without delay belongs to the section instant: its gate write and, with a discrete layer, the answers to it (an
// integrator reset by the section comparator); the projected state carries the section's time dependence, so the writes and the
// actions they schedule have no further time gradient (python: instant.section_instant)
void section_instant(Run& run, const std::shared_ptr<const Alg>& a);

// ---- a scheduled instant
// whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge /
// delayed write that clocks a sampled block (python: instant.instant_jumps)
bool instant_jumps(const Run& run, double t);

// ---- the start of a continued run
// the state with the generators at their left limits at the start of the run where they differ (t0 is a source knot that the
// run before left to this one), else empty (python: instant.left_sources)
std::vector<double> left_sources(const Run& run);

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
// gradient), gradient (that of the only step; zeros where everything is at the fixed time t0) and timed (it is not zero).
// z_given, Jz_given: the given state with the generators as the run before it left them, and its sensitivity.
struct StartInstant {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::shared_ptr<const Alg> a;
    std::vector<double> z, z_given;
    Matrix Jz_given;
    bool bits = false, jump = false, timed = false;
    ClockedBlocks clocked, corrected;
    std::vector<TransitionStep> steps;
    std::optional<std::vector<double>> gradient;

    StartInstant(Run& run, const ConfigKey& key0);
    const std::shared_ptr<const Alg>& configuration(const Run& run);
    bool changed() const { return bits || jump; }
};

// The instant a continued run starts at, from its left limit (start) to the configuration and the state that consistent_start
// resolved after the scheduled changes: the register writes of the blocks they clock, which read the left limit after the
// source events, then the guards judged across the instant, the logic network and the comparators (the rule of an instant
// inside a run; the left limit has the arming of a point), and the constraints of the configuration they lead to.  Where the
// start itself moved the state (a constraint the given state violates) the left value of a guard is the one before that move.
// rec: what holds its event.  Returns the arming of the guards; the sampled blocks clocked are appended to clocked
// (python: instant.start_transition)
std::vector<uint8_t> start_transition(Run& run, StartInstant& start, ClockedBlocks& clocked, RecorderSink* rec);

} // namespace pwlsim
