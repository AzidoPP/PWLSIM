#pragma once
// Sliding in a run (python: pwlsim.sliding_watch): the watch that recognises comparators that chatter on their thresholds, the
// choice of the surfaces, the segment and its exit.  The motion itself is SlidingMode's (sliding.hpp).
#include "pwlsim/instant.hpp"
#include "pwlsim/integrate.hpp"
#include "pwlsim/sliding.hpp"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

constexpr int32_t SLIDING_ENTRY = 2;
constexpr int32_t SLIDING_ALTERNATIONS = 16;
constexpr double SLIDING_STATE_FRACTION = 1e-6;
constexpr double SLIDING_FIRST_DWELLS = 4.0;     // the crossing before the still run starts the alternation

struct SlidingFlip {
    std::vector<std::array<int32_t, 3>> k, g;   // (position, before, after) of the key and of the gate vector
    bool operator==(const SlidingFlip& o) const { return k == o.k && g == o.g; }
    SlidingFlip reversed() const {
        SlidingFlip r;
        for (const auto& e : k) r.k.push_back({e[0], e[2], e[1]});
        for (const auto& e : g) r.g.push_back({e[0], e[2], e[1]});
        return r;
    }
    bool empty() const { return k.empty() && g.empty(); }
};

struct SlidingStep {
    ConfigKey key_before, key_after;
    std::vector<int32_t> gv_before, gv;
    std::unordered_set<EventId, EventIdHash> suppress;
    bool has_id = false;
    EventId id{};
    bool has_J = false;
    Matrix Jz;
    std::vector<double> z;
    double t = 0.0;
    std::vector<double> rate;            // the rate the state came with (SlidingWatch::push)
    SlidingFlip flip;                    // from before to after
    void set_flip() {
        for (size_t i = 0; i < key_after.size(); ++i)
            if (key_before[i] != key_after[i]) flip.k.push_back({static_cast<int32_t>(i), key_before[i], key_after[i]});
        for (size_t i = 0; i < gv.size(); ++i)
            if (gv_before[i] != gv[i]) flip.g.push_back({static_cast<int32_t>(i), gv_before[i], gv[i]});
    }
    int32_t group = -1;
    bool carried = false;                // a surface kept across a segment exit (SlidingWatch::carry)
    bool has_since = false;
    double since = 0.0;                  // ... and the time since which it is held
};

struct SlidingGroup {
    EventId a{}, b{};                    // the pair (a: the trigger seen first)
    int32_t count = 0;
    std::vector<std::shared_ptr<SlidingStep>> alt;
    bool has(const EventId& e) const { return e == a || e == b; }
};

// python sliding_watch.SlidingWatch: event steps of one trigger firing each, grouped by surface (a trigger and its partner,
// whose guard is the same function with the opposite sign); a group's steps alternate when each reverses the
// switching of the one before, still when every state is within SLIDING_STATE_FRACTION of its scale of the group's
// previous step and its rate times the dwell within the same fraction.  After SLIDING_ENTRY still alternations of a
// group a Filippov sliding segment is entered on it and on every other surface chattering in the same stretch
// (enter_sliding); where none can be formed the alternation goes on and after SLIDING_ALTERNATIONS it is refused
// (ChatteringError naming the reason).  Any other event step starts the watch afresh.
struct SlidingWatch {
    const RunContext& context;
    explicit SlidingWatch(const RunContext& context_) : context(context_) {}

    std::vector<SlidingGroup> groups;
    std::shared_ptr<SlidingStep> last;
    bool last_pseudo = false;
    std::string reason;                          // why the last refused entry formed no segment

    void reset() {
        groups.clear();
        last.reset();
        last_pseudo = false;
    }

    const std::string& name(const EventId& id) const { return context.triggers[static_cast<size_t>(id.el)].name; }

    // the scales the stillness of an alternation is judged in: those of the states the switching drives, zero for the
    // generator states, which move with time alone (not judged)
    static std::vector<double> scale(const RunContext& context);

    static bool still(const SlidingStep& s0, const SlidingStep& s1, const std::vector<double>& scale);

    // the event step just completed (a: the configuration before it; scale: as given by scale()).  The rate
    // the state came with is that of a, or the mean motion of the segment that ended at the event
    void push(const std::shared_ptr<SlidingStep>& st, const Alg& a, const std::vector<double>& scale);

    // whether z lies on the surface of a group: its guards in configuration a within the band an alternation moves in
    // (python: SlidingWatch.on_surface)
    static bool on_surface(const SlidingGroup& g, const Alg& a, const double* z, const double* viq);

    std::string pair_names(const SlidingGroup& g) const;

    // a scheduled instant at t left the state z in configuration a: a surface whose segment ended there and on which the
    // state still lies holds at the state after it (the time sources' generators re-anchored; a reference that stepped
    // has moved the surface away); an alternation from before the instant is forgotten (python: SlidingWatch.instant)
    void instant(double t, const std::vector<double>& z, const Alg& a, const double* viq);

    bool ready() const {
        return last && !last_pseudo && last->group >= 0 && groups[last->group].count >= SLIDING_ENTRY - 1;
    }

    struct Surface {
        SlidingGroup pair;
        std::shared_ptr<SlidingStep> step, entry;
    };
    // the ready group first, then every group whose last step is still with respect to the last step; the entry
    // step of each: the first crossing of its alternation (python SlidingWatch.surfaces)
    std::vector<Surface> surfaces(const std::vector<double>& scale) const;

    // the surfaces that a segment ended at t (within the time tolerance width) left held, with the time since which each is
    // held (python SlidingWatch.held)
    std::vector<std::pair<SlidingGroup, double>> held(double t, double width) const;

    // after a segment on the surfaces `pairs`: those of them that still hold (keep) stay known at the exit state, and so
    // does the alternation of the other groups (python SlidingWatch.carry)
    void carry(const std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>>& keep,
               const std::vector<SlidingGroup>& pairs, double t, const std::vector<double>& z,
               const std::vector<double>& rate, const ConfigKey& key, const std::vector<int32_t>& gv);
};

// a surface of a sliding segment: its trigger pair, the trigger of rising direction, whose row it is, and the elements and
// gates its switching sets on side A, which that trigger fires from, and on side B
struct SurfaceSides {
    SlidingGroup pair;
    double since = 0.0;              // the time since which the surface is held
    EventId fid;
    EventList kA, kB, gA, gB;        // (position, value) of the key and of the gate vector
    std::shared_ptr<SlidingStep> entry, last;
};

// a sliding segment that can be entered (sliding_segment)
struct SlidingSegment {
    SlidingMode mode;
    double t = 0.0;                  // where it starts
    std::vector<double> z;
    Matrix Jz;
    std::vector<SurfaceSides> surf;
    // the 2^k configurations, bit i of the index: surface i on its side B
    std::vector<ConfigKey> keys;
    std::vector<std::vector<int32_t>> gvs;
    std::vector<std::shared_ptr<const Alg>> configs;
    // the functions watched along the segment: rows, offsets, the function one arms (-1: none) and the guard of each
    std::vector<std::vector<double>> rows;
    std::vector<double> offsets;
    std::vector<int32_t> arms;
    std::vector<EventId> watched;
    std::vector<EventId> pair_ids;
    EventSet suppress;
};

// the trigger that stands for the guards `rows` of configuration a that fired in one step: the first of them where they are
// triggers on one function of the state, their thresholds closer than the event loop resolves (two comparators on one
// input); none otherwise (python: sliding_watch.one_crossing)
std::optional<EventId> one_crossing(const Alg& a, const std::vector<int32_t>& rows, const double* z,
                                           const double* viq);

// the sliding segment of the chattering surfaces of the watch: the ready surface with every other surface that chatters in
// the same stretch, then alone; none where neither can be formed, the watch then holds the reason (python:
// sliding_watch.enter_sliding)
std::optional<SlidingSegment> enter_sliding(Run& run, const std::vector<double>& scale);

// the segment that goes on after an event at the end of one, on the surfaces it left held.  What the switching of a
// surface changes is read by firing the trigger of its pair whose gate does not hold the trigger's value yet: the logic
// network settles and the configuration is resolved at the state, which does not move.  None where a surface is not on
// zero any more, where its switching changes nothing, starts a delayed action or clocks a register, or where no segment
// is formed: the alternation of the comparators then decides (python: sliding_watch.resume_sliding)
std::optional<SlidingSegment> resume_sliding(Run& run, const std::vector<std::pair<SlidingGroup, double>>& held);

// propagate the sliding segment seg, which replaces the alternation after its entry and the interval that opened there, to
// its exit, at most the next stop of the schedule; record it.  All sides of a surface that holds stand for the same motion,
// so the state alone chooses them, and one that returns after a period has the same bits: lam_i = 1 leaves surface i into
// its side B, a guard goes on from the first sides on which its function rises (it rises along their mean), every other
// surface is on its side A.  The surfaces' triggers are not suppressed at the exit; those of a surface left at lam_i = 0 / 1
// are armed.  A guard that ended the segment is the event there (located_event) (python: sliding_watch.slide_segment)
void slide_segment(Run& run, SlidingSegment& seg);

} // namespace pwlsim
