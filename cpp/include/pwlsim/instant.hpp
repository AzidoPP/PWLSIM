#pragma once
// An instant of a run (python: pwlsim.instant): a time at which gates, registers or source generators change, or guards cross,
// and the configuration, the comparators, the logic network and the constraints have to agree again.  A state event, a
// scheduled instant and the start of a run (start_instant) state what changes (Instant); resolve_instant treats them alike:
// the network, the comparators and the logic network answer in this order, with the sensed gates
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

// The states that bracket a located event (null: none), whose difference widens the jump allowance of the configurations the
// transition may enter (RunContext::jump_allowance)
struct Bracket {
    const double* lo = nullptr;
    const double* hi = nullptr;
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
    Bracket bracket = {};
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
    std::shared_ptr<const Alg> a = {};
    std::vector<int32_t> gv = {};
    std::vector<uint8_t> armed = {};
    // of the time of the instant, for the delayed actions it starts (none: not known, or no sensitivity)
    std::optional<std::vector<double>> gradient = {};
    // the state before a jump of the source generators (none: they do not jump)
    std::optional<std::vector<double>> z_left = {};
    // changes: the configuration the crossed guards lead to (none: that left), the located event with its guards that crossed,
    // the gate writes, the sampled blocks that write their registers here beside those that the changed gates clock
    std::optional<ConfigKey> key = {};
    const EventCrossing* crossing = nullptr;
    std::vector<int32_t> rows = {};
    std::vector<TransitionStep> steps = {};
    ClockedBlocks clocked = {};
    PairState* pair = nullptr;                         // the unrounded state (null or empty: binary64 stepping)
    // a run starts here: its state is an initial value, exact, and moved onto the constraints of the configuration the changes
    // lead to where it violates them (consistent_start)
    bool start = false;

    const std::vector<double>* time() const { return gradient ? &*gradient : nullptr; }
};

// ---- constraints and sensitivity
// enforce the algebraic constraints of configuration a on the state and the sensitivity of the run.  strict: a violation
// beyond rounding (and the change across the bracket of the event) means that the configuration change would need a state jump:
// refused (python: instant.project_state)
// reached: the pair state that the solver went on to at the instant from the pair state stood, which lies on these constraints
// and takes the place of the projection
void project_state(Run& run, const Alg& a, bool strict, const Bracket& bracket = {}, const PairState* reached = nullptr,
                   const PairState* stood = nullptr);

// ---- the triggers that fired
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
// network, the comparators and the logic network answer (settle_sensed_gates), the triggers that fired wait for their function
// to come back, the sensitivity passes the change, the state is projected onto the constraints of the new configuration
// (strictly where it does not jump) and rec records the event.  The next round starts with the register writes of the blocks
// that comparators and logic nodes clocked, and with the jump of an initial value onto its constraints.  What the interval
// after the instant is handed goes to run.carry: the arming of the guards is carried through all rounds, a guard that a jump
// left on zero, falling, still crosses at a later one (python: instant.resolve_instant)
void resolve_instant(Run& run, Instant instant, RecorderSink* rec);

// the time gradient of an instant with these write steps: that of the only one, that of a fixed time without any, none where
// there are several or it is not known (python: instant.instant_gradient)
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
// integrator reset by the section comparator); the projected state carries the section's time dependence, so the writes and
// the actions they schedule have no further time gradient (python: instant.section_instant)
void section_instant(Run& run, const std::shared_ptr<const Alg>& a);

// ---- a scheduled instant
// whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge /
// delayed write that clocks a sampled block (python: instant.instant_jumps)
bool instant_jumps(const Run& run, double t);

// ---- the start of a run
// the state with the generators at their left limits at the start of the run where they differ (t0 is a source knot that the
// run before left to this one), else none (python: instant.left_sources)
std::optional<std::vector<double>> left_sources(const Run& run);

// the key at the left limit of the start of a run whose switches stood at these gates, resolved at the given state with the
// sources at their left limits; none where the state has no network there (a current that only the edges at the start give a
// path) (python: instant.network_before)
std::optional<ConfigKey> network_before(const Run& run, const std::vector<int32_t>& gates);

// the instant a run starts at that continues from the configuration key0: the left limit, and the changes scheduled there,
// which the gates of the run take (python: instant.start_instant).
// Left limit: the given state, with the generator states at their left limits where t0 is a source knot.  The gates given
// are those of the left limit (left) or those after the changes.  From the latter a gate stood where its switch stands in
// key0, whatever the schedule says (a trigger may have switched it before): one that the given gates hold at the other level
// changes at t0, with or without a scheduled edge.  A gate that drives no switch (a clock, a logic input) stood at the other
// level where it has an edge.  The bits of the discrete layer stand as given, the comparators where their inputs are at this
// limit (correct_comparators); where these bits move a switch away from key0 its diodes and modes are resolved for them.
// The arming is that of a point; where the gates of the left limit are given, so are all triggers that fired: another one
// that stands on its zero, rising, has its crossing due here
Instant start_instant(Run& run, const ConfigKey& key0, bool left);

// the initial value of a run (python: instant.consistent_start).  The configuration at the start state is the instantaneous
// solver's decision, jumps included: it enters a configuration whose loop / cut-set constraints the start state violates only
// where the ideal pairs carry their impulses forward.  This projects onto the constraints of the chosen configuration and
// re-solves at the projected state until the configuration is stable.  A jump into a configuration the solver entered by
// changing pair modes is reported in start_jumps (the pairs, resistive energy), a jump of the ordinary start projection in
// start_projections; both in start_energy with the threshold loss V_F dQ.  exact: the start state carries no event-location
// error (a section start is a located crossing: not exact).  entered: the key from which the instant of the start led to that
// of the run, decided at its state (null: that of the run is still to be decided), bracket: that of the event it was left
// at.  The run counts its increments from the state projected (x_start, in the configuration key_start), those of the registers
// from the values given: their writes at the start are increments
void consistent_start(Run& run, bool exact, const ConfigKey* entered = nullptr, const Bracket& bracket = {});

} // namespace pwlsim
