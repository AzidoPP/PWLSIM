#include "pwlsim/events.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pwlsim {

PreciseGuardSearch::PreciseGuardSearch(const CompiledNet& net, const Alg& alg, const Dyn& dyn,
                                       const std::vector<TriggerDef>& triggers, bool near_ideal,
                                       const double* tolc, const double* cap)
    : dyn_(dyn), guards_(alg.Cev.rows, net.N), slopes_(alg.Cev.rows, net.N), tolc_(tolc), cap_(cap) {
    current_guard_.resize(guards_.rows);
    guard_columns_.resize(guards_.rows);
    slope_columns_.resize(guards_.rows);
#if defined(__SIZEOF_FLOAT128__) && !defined(_MSC_VER)
    constexpr int digits = __FLT128_MANT_DIG__;
#else
    constexpr int digits = std::numeric_limits<qreal>::digits;
#endif
    arithmetic_unit_ = std::ldexp(1., 1 - digits);
    guard_roundoff_ = guards_.cols * arithmetic_unit_ *
                      std::max({1., dyn_.normM * dyn_.h, static_cast<double>(dyn_.L)});
    for (int32_t i = 0; i < guards_.rows; ++i) {
        const int32_t kind = alg.ev_kind[i], el = alg.ev_el[i];
        current_guard_[i] = near_ideal && (kind == EV_DOFF || kind == EV_IRR);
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
        for (int32_t c = 0; c < net.N; ++c) {
            if (row[c] != 0) guard_columns_[i].push_back(c);
            if (slopes_(i, c) != 0) slope_columns_[i].push_back(c);
        }
    }
}

PreciseGuardPoint PreciseGuardSearch::opening_point(std::vector<qreal> z) const {
    const auto& map = dyn_.proj;
    if (!map.valid) return point(std::move(z));
    // The continuous flow starts on the constraint manifold. Its stored
    // increments and the recording retain the incoming state as their origin.
    auto projected = z;
    for (int32_t r = 0; r < map.K.rows; ++r) {
        qreal residual = 0;
        for (int32_t j = 0; j < map.K.cols; ++j) residual += map.K(r, j) * z[j];
        for (int32_t i = 0; i < map.P.rows; ++i) projected[i] -= map.P(i, r) * residual;
    }
    auto opening = point(std::move(projected));
    opening.z = std::move(z);
    return opening;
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
        for (int32_t c : guard_columns_[i]) {
            const qreal term = guards_(i, c) * p.z[c];
            value += term;
            scale += qabs(term);
        }
        for (int32_t c : slope_columns_[i]) slope += slopes_(i, c) * p.z[c];
        p.value[i] = static_cast<double>(value);
        p.slope[i] = static_cast<double>(slope);
        p.scale[i] = static_cast<double>(scale);
    }
    if (tolc_) compute_event_tolerance(guards_.rows, p.scale.data(), tolc_, cap_, p.tolerance.data());
    return p;
}

PreciseGuardPoint PreciseGuardSearch::advance(const std::vector<qreal>& state, int32_t level) const {
    const auto& e = dyn_.precise_E[level];
    auto z = state;
    for (int32_t i = 0; i < e.rows; ++i) {
        qreal inc = 0;
        for (int32_t c = 0; c < e.cols; ++c) inc += e(i, c) * state[c];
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
            auto right = advance(left.z, level);
            if (right.value[i] > uncertainty) break;
            if (right.slope[i] <= 0) {
                bool resolved = false;
                for (int32_t mid = level + 1; mid <= dyn_.L; ++mid) {
                    auto probe = advance(left.z, mid);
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

void PreciseGuardSearch::prepare_flow_bounds() const {
    if (!flow_bound_.empty()) return;
    const int32_t n = guards_.cols;
    const double inflation = 1. + (n + 2) * MACHINE_EPSILON;
    const auto& m = *dyn_.precise_M;
    for (int32_t c = 0; c < n; ++c) {
        double col = 0.;
        for (int32_t r = 0; r < m.rows; ++r) col += static_cast<double>(qabs(m(r, c)));
        generator_norm_ = std::max(generator_norm_, col * inflation);
    }
    flow_bound_.resize(dyn_.L + 1);
    flow_bound_.back() = std::exp(std::ldexp(generator_norm_ * dyn_.h, -dyn_.L));
    // Each finer dyadic step is optional in the expansion of the local time.
    for (int32_t j = dyn_.L; j > 0; --j) {
        const auto& e = dyn_.precise_E[j];
        double norm = 1.;
        for (int32_t c = 0; c < n; ++c) {
            double col = c >= e.rows ? 1. : 0.;
            for (int32_t r = 0; r < e.rows; ++r)
                col += static_cast<double>(qabs(e(r, c) + (r == c ? qreal(1) : qreal(0))));
            norm = std::max(norm, col * inflation);
        }
        flow_bound_[j - 1] = flow_bound_[j] * norm * inflation;
    }
}

bool PreciseGuardSearch::maximum_can_cross(const PreciseGuardPoint& left, const PreciseGuardPoint& right,
                                            int32_t level, const uint8_t* suppressed,
                                            const std::vector<uint8_t>& armed) const {
    prepare_flow_bounds();
    const auto& m = *dyn_.precise_M;
    const int32_t n = m.cols;
    std::vector<qreal> field(n, 0);
    double magnitude = 0.;
    for (int32_t i = 0; i < n; ++i) magnitude += static_cast<double>(qabs(left.z[i]));
    for (int32_t i = 0; i < m.rows; ++i)
        for (int32_t j = 0; j < n; ++j) field[i] += m(i, j) * left.z[j];
    double curvature = 0.;
    for (int32_t i = 0; i < m.rows; ++i) {
        qreal component = 0;
        for (int32_t j = 0; j < n; ++j) component += m(i, j) * field[j];
        curvature += static_cast<double>(qabs(component));
    }
    const double arithmetic = (2 * n + 2) * arithmetic_unit_;
    const double norm = generator_norm_;
    curvature += arithmetic * norm * norm * magnitude;
    const double dt = std::ldexp(dyn_.h, -level);
    for (int32_t i = 0; i < guards_.rows; ++i) {
        if (left.slope[i] <= 0 || right.slope[i] >= 0 || (!armed[i] && suppressed && suppressed[i])) continue;
        double row_norm = 0.;
        for (int32_t j = 0; j < n; ++j) row_norm = std::max(row_norm, static_cast<double>(qabs(guards_(i, j))));
        const double slope_error = arithmetic * row_norm * norm * magnitude;
        // z''(t) = exp(M t) M^2 z(0) bounds the scalar Taylor remainder.
        const double upper = left.value[i] + guard_roundoff_ * left.scale[i] +
            dt * (std::max(0., left.slope[i] + slope_error) + .5 * dt * flow_bound_[level] * curvature * row_norm);
        if (!(upper < 0.)) return true;
    }
    return false;
}

bool PreciseGuardSearch::interval(int32_t level, bool scan_left, bool hump, const uint8_t* suppressed,
                                  std::vector<uint8_t>& armed, PreciseGuardPoint& left,
                                  std::vector<int32_t>& path, EventCrossing& event) const {
    if (scan_left && level < dyn_.L) {
        // The opening scan visits both children unconditionally. Its parent's endpoint is
        // needed only when neither child fires.
        const auto origin = left.z;
        const auto before = path.size();
        if (interval(level + 1, true, hump, suppressed, armed, left, path, event)) return true;
        if (interval(level + 1, false, hump, suppressed, armed, left, path, event)) return true;
        left = advance(origin, level);
        path.resize(before);
        path.push_back(level);
        return false;
    }
    auto right = advance(left.z, level);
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
    if (extremum && !hit) extremum = maximum_can_cross(left, right, level, suppressed, armed);
    if (level < dyn_.L && (hit || extremum)) {
        const auto before = path.size();
        if (interval(level + 1, false, hump, suppressed, armed, left, path, event)) return true;
        if (interval(level + 1, false, hump, suppressed, armed, left, path, event)) return true;
        path.resize(before);
    } else if (hit) {
        path.push_back(level);
        event.armed = armed;
        event.bracketed_guard = -1;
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
