#include "pwlsim/schedule.hpp"

#include <algorithm>

namespace pwlsim {

double Schedule::next_stop(double t) const {
    double stop = end;
    if (next_edge < edges.size()) stop = std::min(stop, edges[next_edge].t);
    if (!pending.empty() && pending.front().t < std::min(stop, own_end)) stop = std::max(pending.front().t, t);
    if (has_source) {
        const double event = source.next_time();
        if (event < std::min(stop, own_end) && (stop == end || event < stop - width)) stop = std::max(event, t);
    }
    return stop;
}

std::vector<PendingAction> Schedule::take_gates(double t, std::vector<int32_t>& gv, const std::vector<double>* fixed) {
    std::vector<PendingAction> writes;
    for (; edge_due(t); ++next_edge)
        for (const auto& [gate, value] : edges[next_edge].updates) {
            gv[gate] = value;
            writes.push_back({t, gate, value, fixed != nullptr, fixed ? *fixed : std::vector<double>{}});
        }
    take_actions(t, gv, writes);
    return writes;
}

void Schedule::take_actions(double t, std::vector<int32_t>& gv, std::vector<PendingAction>& writes) {
    auto last = pending.begin();
    for (; last != pending.end() && last->t <= t + width; ++last) {
        gv[last->gate] = last->value;
        writes.push_back(std::move(*last));
    }
    pending.erase(pending.begin(), last);
}

std::vector<int32_t> Schedule::preview_gates(double t, std::vector<int32_t> gv) const {
    for (size_t k = next_edge; k < edges.size() && edges[k].t <= t + width; ++k)
        for (const auto& [gate, value] : edges[k].updates) gv[gate] = value;
    for (const auto& p : pending) {
        if (p.t > t + width) break;
        gv[p.gate] = p.value;
    }
    return gv;
}

void Schedule::insert(PendingAction action) {
    const auto place = std::upper_bound(pending.begin(), pending.end(), action.t,
                                        [](double t, const PendingAction& p) { return t < p.t; });
    pending.insert(place, std::move(action));
}

void Schedule::add(double t, double delay, int32_t gate, int32_t value, const std::vector<double>* gradient) {
    insert({t + delay, gate, value, gradient != nullptr, gradient ? *gradient : std::vector<double>{}});
    log.emplace_back(t, t + delay);
}

bool Schedule::waits(int32_t gate) const {
    return std::any_of(pending.begin(), pending.end(), [&](const PendingAction& p) { return p.gate == gate; });
}

bool Schedule::waits(int32_t gate, int32_t value) const {
    return std::any_of(pending.begin(), pending.end(),
                       [&](const PendingAction& p) { return p.gate == gate && p.value == value; });
}

int32_t Schedule::final_value(int32_t gate, const std::vector<int32_t>& gv) const {
    for (auto p = pending.rbegin(); p != pending.rend(); ++p)
        if (p->gate == gate) return p->value;
    return gv[gate] ? 1 : 0;
}

void Schedule::drop(int32_t gate) {
    std::erase_if(pending, [&](const PendingAction& p) { return p.gate == gate; });
}

void Schedule::cancel(double t, int32_t gate) {
    std::erase_if(withdrawn_, [&](const auto& w) { return w.first != t; });
    for (const auto& p : pending)
        if (p.gate == gate) withdrawn_.emplace_back(t, p);
    drop(gate);
}

bool Schedule::restore(double t, int32_t gate, int32_t value) {
    for (auto w = withdrawn_.begin(); w != withdrawn_.end(); ++w) {
        if (w->first != t || w->second.gate != gate || w->second.value != value) continue;
        insert(std::move(w->second));
        withdrawn_.erase(w);
        return true;
    }
    return false;
}

} // namespace pwlsim