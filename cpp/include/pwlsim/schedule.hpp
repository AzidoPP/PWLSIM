#pragma once

#include "pwlsim/generators.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace pwlsim {

struct GateEdge {
    double t = 0.0;
    std::vector<std::pair<int32_t, int32_t>> updates;
};

// a gate write at the time t; dtdx: d t / d (the columns of the run's sensitivity), has_dtdx false where it is not known
struct PendingAction {
    double t = 0.0;
    int32_t gate = 0;
    int32_t value = 0;
    bool has_dtdx = false;
    std::vector<double> dtdx;
};

// What a run has ahead of it: the gate edges of the period schedule and the clocks, the delayed actions still to come and
// the events of the time-varying sources.  A change is due at an instant t when it lies at most width (the timing
// tolerance) after it, so that a delayed write a rounding step after a clock edge acts at the edge's instant (python:
// schedule.Schedule).
struct Schedule {
    std::vector<GateEdge> edges;             // in time order
    size_t next_edge = 0;
    std::vector<PendingAction> pending;      // in the order of their times, those of one time in the order they were added
    SourceCursor source;                     // has_source: the run has time-varying sources
    bool has_source = false;
    double width = 0.0;
    double end = 0.0;                        // of the run
    double own_end = 0.0;                    // the changes from there on are the start of the next run, also those
                                             // before the end
    std::vector<std::pair<double, double>> log;     // (fired, due) of every delayed action

    // where the interval that starts at t ends: the next change, or the end of the run.  A source event within width before
    // a gate change is applied at the change; the end of a run is no change: an event before it ends the interval
    double next_stop(double t) const;

    bool edge_due(double t) const { return next_edge < edges.size() && edges[next_edge].t <= t + width; }
    bool gates_due(double t) const { return edge_due(t) || (!pending.empty() && pending.front().t <= t + width); }
    bool source_due(double t) const { return has_source && source.next_time() <= t + width; }
    // apply the edges and the actions due at t to the gates gv; returns the writes, an edge with the time gradient `fixed` of
    // a fixed time (null: none)
    std::vector<PendingAction> take_gates(double t, std::vector<int32_t>& gv, const std::vector<double>* fixed);
    // the actions due at t alone, appended to writes
    void take_actions(double t, std::vector<int32_t>& gv, std::vector<PendingAction>& writes);
    // the gates after the edges and actions due at t, which stay ahead
    std::vector<int32_t> preview_gates(double t, std::vector<int32_t> gv) const;

    void insert(PendingAction action);
    // a write of value to gate the delay after t, fired at a time with this gradient (null: not known)
    void add(double t, double delay, int32_t gate, int32_t value, const std::vector<double>* gradient);
    // whether an action on gate (that writes value) is still to come
    bool waits(int32_t gate) const;
    bool waits(int32_t gate, int32_t value) const;
    // the value the actions still to come leave on gate
    int32_t final_value(int32_t gate, const std::vector<int32_t>& gv) const;
    void drop(int32_t gate);
    // drop the actions on gate at the instant t; restore gives them back as long as the instant lasts
    void cancel(double t, int32_t gate);
    // put back an action that writes value to gate and was cancelled at this instant t; whether there was one
    bool restore(double t, int32_t gate, int32_t value);

private:
    std::vector<std::pair<double, PendingAction>> withdrawn_;    // (t, action) of the actions cancelled at the instant t
};

} // namespace pwlsim