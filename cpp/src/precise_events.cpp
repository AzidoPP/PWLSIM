#include "pwlsim/events.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pwlsim {

PreciseGuardSearch::PreciseGuardSearch(const CompiledNet& net, const Alg& alg, const Dyn& dyn,
                       const std::vector<TriggerDef>& triggers,
                                       const double* tolc, const double* cap)
    : dyn_(dyn), guards_(alg.Cev.rows, net.N), slopes_(alg.Cev.rows, net.N), tolc_(tolc), cap_(cap) {
    current_guard_.resize(guards_.rows);
#if defined(__SIZEOF_FLOAT128__) && !defined(_MSC_VER)
    constexpr int digits = __FLT128_MANT_DIG__;
#else
    constexpr int digits = std::numeric_limits<qreal>::digits;
#endif
    guard_roundoff_ = std::ldexp(static_cast<double>(guards_.cols), 1 - digits) *
                      std::max({1., dyn_.normM * dyn_.h, static_cast<double>(dyn_.L)});
    for (int32_t i = 0; i < guards_.rows; ++i) {
        const int32_t kind = alg.ev_kind[i], el = alg.ev_el[i];
        current_guard_[i] = kind == EV_DOFF || kind == EV_IRR;
        auto* row = guards_.row(i);
        std::copy_n(alg.Cev.row(i), net.N, row);
        if (kind == EV_TRIG) {
            const auto& trigger = triggers[el];
            std::fill_n(row, net.N, qreal(0));
            row[net.n + net.ic] = trigger.cnst;
            for (int32_t k = 0; k < static_cast<int32_t>(trigger.coef.size()); ++k) {
                if (trigger.coef[k] == 0) continue;
                for (int32_t c = 0; c < net.N; ++c) row[c] += qreal(trigger.coef[k]) * (*dyn.precise_Y)(k, c);
            }
            if (alg.ev_id[i].sign < 0)
                for (int32_t c = 0; c < net.N; ++c) row[c] = -row[c];
        } else if (kind == EV_DON) {
            std::copy_n(dyn.precise_Y->row(net.swl_vrow[net.nsw + el]), net.N, row);
            row[net.n + net.ic] -= qreal(net.d_vf[el]);
        } else if (kind == EV_DOFF || kind == EV_IRR) {
            const auto* current = dyn.precise_Y->row(net.swl_irow[net.nsw + el]);
            for (int32_t c = 0; c < net.N; ++c) row[c] = -current[c];
        }
        for (int32_t k = 0; k < net.n; ++k) {
            if (row[k] == 0) continue;
            for (int32_t c = 0; c < net.N; ++c) slopes_(i, c) += row[k] * (*dyn.precise_M)(k, c);
        }
    }
}

PreciseGuardPoint PreciseGuardSearch::point(std::vector<qreal> z) const {
    PreciseGuardPoint p;
    p.z = std::move(z);
    p.value.resize(guards_.rows);
    p.slope.resize(guards_.rows);
    p.scale.resize(guards_.rows);
    p.tolerance.resize(guards_.rows);
    for (int32_t i = 0; i < guards_.rows; ++i) {
        qreal value = 0, slope = 0, scale = 0;
        for (int32_t c = 0; c < guards_.cols; ++c) {
            const qreal term = guards_(i, c) * p.z[c];
            value += term;
            scale += qabs(term);
            slope += slopes_(i, c) * p.z[c];
        }
        p.value[i] = static_cast<double>(value);
        p.slope[i] = static_cast<double>(slope);
        p.scale[i] = static_cast<double>(scale);
    }
    if (tolc_) compute_event_tolerance(guards_.rows, p.scale.data(), tolc_, cap_, p.tolerance.data());
    return p;
}

PreciseGuardPoint PreciseGuardSearch::advance(const PreciseGuardPoint& left, int32_t level) const {
    const auto& e = dyn_.precise_E[level];
    auto z = left.z;
    for (int32_t i = 0; i < e.rows; ++i) {
        qreal inc = 0;
        for (int32_t c = 0; c < e.cols; ++c) inc += e(i, c) * left.z[c];
        z[i] += inc;
    }
    return point(std::move(z));
}

void PreciseGuardSearch::unresolved(const EventCrossing& event, double limit,
                                    std::vector<int32_t>& contacts) const {
    contacts.clear();
    auto root = point(event.precise_z);
    for (int32_t i = 0; i < guards_.rows; ++i) {
        const double uncertainty = guard_roundoff_ * root.scale[i];
        if (!event.crossed[i] || root.value[i] > uncertainty) continue;
        if (root.slope[i] <= 0) {
            auto before = point(event.precise_zlo);
            if (before.value[i] + std::max(0., before.slope[i]) * std::ldexp(dyn_.h, -dyn_.L) <= uncertainty)
                contacts.push_back(i);
            continue;
        }
        auto left = root;
        double elapsed = 0;
        for (int32_t j = dyn_.L + 1; j > 0; --j) {
            const int32_t level = std::min(j, dyn_.L);
            const double step = std::ldexp(dyn_.h, -level);
            if (elapsed + step > limit) break;
            auto right = advance(left, level);
            if (right.value[i] > uncertainty) break;
            if (right.slope[i] <= 0) {
                bool resolved = false;
                for (int32_t mid = level + 1; mid <= dyn_.L; ++mid) {
                    auto probe = advance(left, mid);
                    if (probe.value[i] > uncertainty) { resolved = true; break; }
                    if (probe.slope[i] > 0) left = std::move(probe);
                }
                if (!resolved) contacts.push_back(i);
                break;
            }
            left = std::move(right);
            elapsed += step;
        }
    }
}

bool PreciseGuardSearch::interval(int32_t level, bool scan_left, bool hump, const uint8_t* suppressed,
                                  std::vector<uint8_t>& armed, PreciseGuardPoint& left,
                                  std::vector<int32_t>& path, EventCrossing& event) const {
    auto right = advance(left, level);
    std::vector<uint8_t> crossed(armed.size());
    bool hit = false, extremum = false;
    for (int32_t i = 0; i < guards_.rows; ++i) {
        if (current_guard_[i] && left.value[i] < -guard_roundoff_ * left.scale[i]) armed[i] = 1;
        crossed[i] = armed[i] ? right.value[i] >= 0.0 :
            ((!suppressed || !suppressed[i]) && right.value[i] > UNARMED_THRESHOLD_FACTOR * right.tolerance[i]);
        hit |= crossed[i] != 0;
        extremum |= hump && (armed[i] || !suppressed || !suppressed[i]) &&
                    left.slope[i] > 0 && right.slope[i] < 0;
    }
    if (level < dyn_.L && (scan_left || hit || extremum)) {
        const auto before = path.size();
        if (interval(level + 1, scan_left, hump, suppressed, armed, left, path, event)) return true;
        if (interval(level + 1, false, hump, suppressed, armed, left, path, event)) return true;
        path.resize(before);
    } else if (hit) {
        path.push_back(level);
        event.armed = armed;
        if (std::count(crossed.begin(), crossed.end(), uint8_t(1)) == 1) {
            const auto row = static_cast<int32_t>(std::find(crossed.begin(), crossed.end(), uint8_t(1)) - crossed.begin());
            if (left.value[row] <= 0.0 && right.value[row] >= 0.0) event.bracketed_guard = row;
        }
        event.crossed = std::move(crossed);
        event.zlo.assign(left.z.begin(), left.z.end());
        event.z.assign(right.z.begin(), right.z.end());
        event.precise_z = right.z;
        event.precise_zlo = left.z;
        event.path_hi = path;
        left = std::move(right);
        return true;
    } else {
        for (int32_t i = 0; i < guards_.rows; ++i) {
            if (right.value[i] < -right.tolerance[i] ||
                (current_guard_[i] && right.value[i] < -guard_roundoff_ * right.scale[i])) armed[i] = 1;
        }
    }
    path.push_back(level);
    left = std::move(right);
    return false;
}

} // namespace pwlsim
