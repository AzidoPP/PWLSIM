#include "pwlsim/border.hpp"

#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/small_linalg.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <map>
#include <set>

namespace pwlsim {

namespace {

constexpr double BORDER_PROBE_TOLERANCES = 64.0;
constexpr double BORDER_INNER_RATIO = 16.0;
constexpr double BORDER_FD_RATIO = 256.0;      // one-sided differences: step = the probe's offset / this
constexpr double BORDER_SINGULAR_GROWTH = 2.0;
constexpr double BORDER_EQUAL_RTOL = 1e-6;

// ============================================================================
// The borders near an orbit
// ============================================================================
constexpr int32_t BORDER_SAMPLES = 16;
constexpr double BORDER_REACH = 2.0;
constexpr int BORDER_MAX_ITER = 40;
constexpr double BORDER_SCREEN = 4.0;
constexpr double BORDER_END_SCREEN = 1e3;

// a border near the orbit: distance (margin over the 1-norm of g), g the scaled gradient of its quantity; raw: a guard
// the start rests on, probed along g as it is
struct BorderCandidate {
    double dist = 0.0;
    std::vector<double> g;
    bool raw = false;
};

// grad t of a state event entry of the border log (that of its first crossed row that defines a time), none for any other
// entry
std::optional<std::vector<double>> event_time_gradient(const BorderEntry* ev) {
    if (!ev || ev->kind != BorderEntry::Event) return std::nullopt;
    const std::vector<double> f = flow_rate(*ev->a, ev->z.data());
    for (int32_t r : ev->rows)
        if (auto g = crossing_time_gradient(ev->a->Cev.row(r), f, ev->Jz)) return g;
    return std::nullopt;
}

// the entry before the k-th of the record that is no contact (null: none)
const BorderEntry* entry_before(const std::vector<BorderEntry>& log, size_t k) {
    while (k-- > 0)
        if (log[k].kind != BorderEntry::Contact) return &log[k];
    return nullptr;
}

// the borders near an orbit from the record of one run along it: every guard approach inside an interval, tangent contact,
// coincident or simultaneous events and event near a scheduled instant within rho, nearest first
std::vector<BorderCandidate> border_candidates(
        const std::vector<BorderEntry>& log, int32_t n, const std::vector<double>& sc, double rho,
        double t_end) {
    timers::Scoped tm_(timers::SS_BORDER_CANDS);
    std::vector<BorderCandidate> out;
    auto add = [&](double margin, const std::vector<double>& g) {
        std::vector<double> gs(static_cast<size_t>(n), 0.0);
        double w = 0.0;
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(g.size()); ++i) {
            gs[i] = g[i] * sc[i];
            w += std::abs(gs[i]);
        }
        if (w > 0.0 && margin <= rho * w) out.push_back({margin / w, std::move(gs), false});
    };
    // g: the gradient of a time or of the difference of two.  One that moves the states, at their largest scaled rate
    // (speed), by less than their rounding belongs to a fixed time (guards held on zero up to an edge): no border
    auto add_time = [&](double margin, const std::vector<double>& g, double speed) {
        double w = 0.0;
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(g.size()); ++i) w += std::abs(g[i] * sc[i]);
        if (speed * w > 4.0 * (n + 1) * MACHINE_EPSILON) add(margin, g);
    };
    auto full_M = [](const Alg& a, int32_t N) {
        Matrix M(N, N, 0.0);
        for (int32_t i = 0; i < a.M_top.rows; ++i)
            for (int32_t j = 0; j < N; ++j) M(i, j) = a.M_top(i, j);
        return M;
    };
    auto expm_full = [](const Matrix& M, double tau) {
        timers::Scoped tm_e(timers::SS_BORDER_EXPM);
        Matrix R = expm_e_top(M, M.rows, tau)[0];
        for (int32_t i = 0; i < R.rows; ++i) R(i, i) += 1.0;
        return R;
    };
    auto matvec = [](const Matrix& A, const std::vector<double>& x) {
        std::vector<double> y(static_cast<size_t>(A.rows), 0.0);
        for (int32_t i = 0; i < A.rows; ++i) {
            double acc = 0.0;
            for (int32_t j = 0; j < A.cols; ++j) acc += A(i, j) * x[j];
            y[i] = acc;
        }
        return y;
    };
    std::vector<double> instants;
    for (const auto& e : log) if (e.kind == BorderEntry::Instant) instants.push_back(e.t);
    if (!log.empty() && log[0].kind == BorderEntry::Interval) instants.push_back(log[0].t);
    instants.push_back(t_end);
    struct EventTime {
        double t;
        std::vector<double> gradient;
        double speed;                       // the largest scaled rate of the states there
    };
    std::vector<EventTime> times;
    for (size_t k = 0; k < log.size(); ++k) {
        const auto& e = log[k];
        if (e.kind == BorderEntry::Contact) {
            for (int32_t r_ : e.rows) add(0.0, row_times(e.a->Cev.row(r_), e.Jz));
        } else if (e.kind == BorderEntry::Event) {
            const std::vector<double> f = flow_rate(*e.a, e.z.data());
            double speed = 0.0;
            for (int32_t i = 0; i < n; ++i)
                if (sc[i] > 0.0) speed = std::max(speed, std::abs(f[i]) / sc[i]);
            std::vector<std::vector<double>> grads;
            for (int32_t r_ : e.rows)
                if (auto g = crossing_time_gradient(e.a->Cev.row(r_), f, e.Jz)) grads.push_back(std::move(*g));
            for (size_t i = 0; i < grads.size(); ++i)
                for (size_t j = i + 1; j < grads.size(); ++j) {
                    std::vector<double> d(grads[i].size());
                    for (size_t q = 0; q < d.size(); ++q) d[q] = grads[j][q] - grads[i][q];
                    add_time(0.0, d, speed);
                }
            if (!grads.empty()) times.push_back({e.t, grads[0], speed});
        } else if (e.kind == BorderEntry::Interval) {
            double tb = t_end;
            const BorderEntry* nxt_ent = nullptr;
            for (size_t q = k + 1; q < log.size(); ++q) {
                if (log[q].kind == BorderEntry::Contact) continue;
                tb = log[q].t;
                nxt_ent = &log[q];
                break;
            }
            const double tau = tb - e.t;
            const Alg& a = *e.a;
            if (!(tau > 0.0) || a.Cev.rows == 0) continue;
            // the interval opens at the run start, a scheduled instant or a state event; at a state event the crossed
            // guards and their partners sit on zero by construction
            const BorderEntry* prev_ent = entry_before(log, k);
            const bool start_after_instant = !prev_ent || ((prev_ent->kind == BorderEntry::Instant || prev_ent->kind == BorderEntry::Event) && prev_ent->t == e.t);
            std::vector<const double*> crossed_rows;
            if (prev_ent && prev_ent->kind == BorderEntry::Event) {
                for (int32_t r_ : prev_ent->rows) {
                    const EventId& fid_ = prev_ent->a->ev_id[static_cast<size_t>(r_)];
                    for (size_t q = 0; q < a.ev_id.size(); ++q)
                        if (a.ev_id[q] == fid_) crossed_rows.push_back(a.Cev.row(static_cast<int32_t>(q)));
                }
            }
            const int32_t N = a.Cev.cols;
            const Matrix M = full_M(a, N);
            const double h = tau / BORDER_SAMPLES;
            const Matrix E = expm_full(M, h);
            std::vector<std::vector<double>> Z(1, e.z);
            for (int32_t s = 0; s < BORDER_SAMPLES; ++s) Z.push_back(matvec(E, Z.back()));
            auto row_behind = [&](const double* c, size_t samples) {        // c E^samples
                std::vector<double> row(c, c + N);
                for (; samples > 0; --samples) row = row_times(row.data(), E);
                return row;
            };
            for (int32_t j = 0; j < a.Cev.rows; ++j) {
                const double* c = a.Cev.row(j);
                std::vector<double> g(Z.size());
                for (size_t s = 0; s < Z.size(); ++s) g[s] = dot_n(N, c, Z[s].data());
                // a value at the start within the resolution band of zero that falls at once
                // is a touch there, not a crossing
                double s0 = 0.0;
                for (int32_t q = 0; q < N; ++q) s0 += std::abs(c[q]) * std::abs(Z[0][q]);
                const double tol0 = RESOLUTION_RELATIVE_TOLERANCE * s0;
                const bool touch0 = std::abs(g[0]) <= tol0 && g[1] < 0.0;
                auto sgn = [](double x) { return (x > 0.0) - (x < 0.0); };
                bool crosses = false;
                for (size_t s = 2; s < g.size() && !crosses; ++s)
                    if (sgn(g[s]) != sgn(g[s - 1])) crosses = true;
                if (!crosses && sgn(g[1]) != sgn(g[0]) && !touch0) crosses = true;
                if (crosses) continue;
                size_t kmax = 0;
                for (size_t s = 1; s < g.size(); ++s) if (g[s] > g[kmax]) kmax = s;
                std::vector<double> cM(static_cast<size_t>(N), 0.0), cMM(static_cast<size_t>(N), 0.0);
                for (int32_t i = 0; i < N; ++i) {
                    if (c[i] == 0.0) continue;
                    for (int32_t q = 0; q < N; ++q) cM[q] += c[i] * M(i, q);
                }
                const size_t first = kmax == 0 ? 0 : kmax - 1;
                const size_t last = std::min(kmax + 1, g.size() - 1);
                const double d_lo = dot_n(N, cM.data(), Z[first].data()), d_hi = dot_n(N, cM.data(), Z[last].data());
                bool inside = false;
                if ((kmax == 0 || kmax == g.size() - 1) && d_lo > 0. && d_hi < 0.) {
                    // gamma(2N) |c| |M| |z| for the two dot products of c M z.
                    double left = 0., right = 0.;
                    for (int32_t i = 0; i < N; ++i) {
                        if (!c[i]) continue;
                        for (int32_t q = 0; q < N; ++q) {
                            const double term = std::abs(c[i] * M(i,q));
                            left += term * std::abs(Z[first][q]);
                            right += term * std::abs(Z[last][q]);
                        }
                    }
                    const double nu = N * MACHINE_EPSILON;
                    const double gamma = nu / (1. - nu);
                    inside = d_lo > gamma * left && -d_hi > gamma * right;
                }
                if (!inside && kmax == g.size() - 1 && g.back() < 0.0) {
                    // the largest value at the interval's end (a scheduled instant or
                    // another guard's event): margin -g(t_b), gradient c Phi(tau) Jz_a plus g' grad t_b at an event
                    const double sg = abs_dot_n(N, c, Z.back().data());
                    if (-g.back() > BORDER_END_SCREEN * rho * sg) continue;
                    std::vector<double> grad = row_times(row_behind(c, BORDER_SAMPLES).data(), e.Jz);
                    if (const auto timing = event_time_gradient(nxt_ent)) {
                        const std::vector<double>& tg = *timing;
                        const std::vector<double> fb = matvec(M, Z.back());
                        const double gd = dot_n(N, c, fb.data());
                        for (size_t q = 0; q < grad.size() && q < tg.size(); ++q) grad[q] += gd * tg[q];
                    }
                    add(-g.back(), grad);
                    continue;
                }
                bool own_crossing = false;
                for (const double* cr : crossed_rows) {
                    bool same = true, opp = true;
                    for (int32_t q = 0; q < N && (same || opp); ++q) {
                        if (c[q] != cr[q]) same = false;
                        if (c[q] != -cr[q]) opp = false;
                    }
                    if (same || opp) own_crossing = true;
                }
                if (!inside && kmax == 0 && (g[0] < 0.0 || touch0) && start_after_instant && !own_crossing) {
                    // the largest value at the start of an interval a scheduled instant (or
                    // the run start) opens: margin -g(t_a), gradient c Jz_a
                    if (-g[0] > BORDER_END_SCREEN * rho * s0) continue;
                    add(std::max(-g[0], 0.0), row_times(c, e.Jz));
                    continue;
                }
                if (!inside && (kmax == 0 || kmax == g.size() - 1)) continue;
                // the interior maximum of a guard: Newton on g' = c M w(t) inside the bracket of the neighbouring
                // samples (bisection where a step leaves it), golden section on g without a sign change of g'
                {
                    // screen: margin bound -g(kmax) - h max |g'| (three samples) beyond
                    // BORDER_SCREEN times the reach (gradient c E^kmax Jz at the sample): no candidate, no search
                    double slope = 0.0;
                    for (size_t s_ = first; s_ <= last; ++s_)
                        slope = std::max(slope, std::abs(dot_n(N, cM.data(), Z[s_].data())));
                    const std::vector<double> gr_ = row_times(row_behind(c, kmax).data(), e.Jz);
                    double reach = 0.0;
                    for (int32_t i = 0; i < n && i < static_cast<int32_t>(gr_.size()); ++i) reach += std::abs(gr_[i] * sc[i]);
                    if (-g[kmax] - h * slope > BORDER_SCREEN * rho * reach) continue;
                }
                timers::Scoped tm_s(timers::SS_BORDER_SEARCH);
                double lo = static_cast<double>(first) * h, hi = static_cast<double>(last) * h;
                for (int32_t i = 0; i < N; ++i) {
                    if (cM[i] == 0.0) continue;
                    for (int32_t q = 0; q < N; ++q) cMM[q] += cM[i] * M(i, q);
                }
                double ts;
                if (d_lo > 0.0 && 0.0 > d_hi) {
                    const double tk = static_cast<double>(kmax) * h;
                    double t = tk;
                    std::vector<double> w = Z[kmax];
                    bool done = false;
                    for (int it = 0; it < BORDER_MAX_ITER && !done; ++it) {
                        const double d1 = dot_n(N, cM.data(), w.data()), d2 = dot_n(N, cMM.data(), w.data());
                        if (d1 > 0.0) lo = t;
                        else if (d1 < 0.0) hi = t;
                        else { done = true; break; }
                        double t_new = d2 < 0.0 ? t - d1 / d2 : 0.5 * (lo + hi);
                        if (!(lo < t_new && t_new < hi)) t_new = 0.5 * (lo + hi);
                        if (std::abs(t_new - t) <= 1e-13 * h || hi - lo <= 1e-13 * h) {
                            t = t_new;
                            done = true;
                            break;
                        }
                        t = t_new;
                        w = matvec(expm_full(M, t - tk), Z[kmax]);
                    }
                    ts = t;
                } else {
                    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
                    auto gt = [&](double x) { return dot_n(N, c, matvec(expm_full(M, x), e.z).data()); };
                    double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
                    double f1 = gt(x1), f2 = gt(x2);
                    for (int it = 0; it < BORDER_MAX_ITER; ++it) {
                        if (f1 > f2) {
                            hi = x2; x2 = x1; f2 = f1;
                            x1 = hi - gr * (hi - lo);
                            f1 = gt(x1);
                        } else {
                            lo = x1; x1 = x2; f1 = f2;
                            x2 = lo + gr * (hi - lo);
                            f2 = gt(x2);
                        }
                    }
                    ts = 0.5 * (lo + hi);
                }
                const Matrix Et = expm_full(M, ts);
                const double gm = dot_n(N, c, matvec(Et, e.z).data());
                // c Et Jz; a maximum at or above zero between samples that do not change sign: a touch (margin 0)
                std::vector<double> cE(static_cast<size_t>(N), 0.0);
                for (int32_t i = 0; i < N; ++i)
                    for (int32_t q = 0; q < N; ++q) cE[q] += c[i] * Et(i, q);
                add(std::max(-gm, 0.0), row_times(cE.data(), e.Jz));
            }
        }
    }
    std::sort(times.begin(), times.end(), [](const auto& p, const auto& q) { return p.t < q.t; });
    for (size_t i = 1; i < times.size(); ++i) {
        std::vector<double> d(times[i].gradient.size());
        for (size_t q = 0; q < d.size(); ++q) d[q] = times[i].gradient[q] - times[i - 1].gradient[q];
        add_time(times[i].t - times[i - 1].t, d, std::max(times[i - 1].speed, times[i].speed));
    }
    for (const auto& e : times)
        for (double ts : instants) add_time(std::abs(e.t - ts), e.gradient, e.speed);
    std::stable_sort(out.begin(), out.end(), [](const auto& p, const auto& q) { return p.dist < q.dist; });
    return out;
}

// the guards of the start configuration that rest at zero at the start state z (value, row over the states); the states that
// enter one are added to fixed
void resting_guards(const Alg& a, const std::vector<double>& z, int32_t n, std::vector<char>& fixed,
                    std::vector<std::pair<double, std::vector<double>>>& guards) {
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        const double* c = a.Cev.row(i);
        const double* ca = a.Cabs.row(i);
        double g = 0.0, s = 0.0;
        for (int32_t j = 0; j < a.Cev.cols; ++j) {
            g += c[j] * z[j];
            s += ca[j] * std::abs(z[j]);
        }
        if (std::abs(g) <= RESOLUTION_RELATIVE_TOLERANCE * s) {
            for (int32_t j = 0; j < n; ++j) if (c[j] != 0.0) fixed[j] = 1;
            guards.emplace_back(g, std::vector<double>(c, c + n));
        }
    }
}

// per rate limiter tracking its input at the start, (margin, row over the states) of
// its position check x - u against the band of the instant (segments.cpp departures): beyond it the start slews
void tracking_margins(const CompiledNet& net, const Alg& a, const std::vector<double>& z, int32_t n, double time_tol,
                      std::vector<std::pair<double, std::vector<double>>>& out) {
    const int32_t N = a.Cev.cols;
    const int32_t moff = net.moff();
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const ModeBlock& sb = net.seg[j];
        if (sb.kind != MODE_RATE || a.key[moff + j] != 0) continue;
        const double* u = a.seg_u.row(j);
        double uz = 0.0, uabs = 0.0, rate = 0.0;
        const double* mr = a.M_top.row(sb.x);
        for (int32_t q = 0; q < N; ++q) {
            uz += u[q] * z[q];
            uabs += std::abs(u[q]) * std::abs(z[q]);
            rate += mr[q] * z[q];
        }
        const double d = z[sb.x] - uz;
        const double band = RESOLUTION_RELATIVE_TOLERANCE * (std::abs(z[sb.x]) + uabs) +
                            (std::max(sb.p[0], sb.p[1]) + std::abs(rate)) * time_tol;
        std::vector<double> row(static_cast<size_t>(n), 0.0);
        for (int32_t q = 0; q < n; ++q) row[q] = -u[q];
        row[sb.x] += 1.0;
        out.emplace_back(std::max(band - std::abs(d), 0.0), std::move(row));
    }
}

// the guards the start rests on, probed along their own rows
std::vector<BorderCandidate> border_candidates_at_start(const std::vector<std::pair<double, std::vector<double>>>& guards,
                                                        int32_t n, const std::vector<double>& sc,
                                                        const std::vector<char>& generators) {
    std::vector<BorderCandidate> out;
    for (const auto& [val, row] : guards) {
        std::vector<double> gs(static_cast<size_t>(n), 0.0);
        double w = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            if (generators[i]) continue;
            gs[i] = row[i] * sc[i];
            w += std::abs(gs[i]);
        }
        if (w > 0.0) out.push_back({std::abs(val) / w, std::move(gs), true});
    }
    return out;
}

// leaves out the record's candidates at the start of an interval (opened by a
// state event, a scheduled instant or the run start) whose total gradient (c Jz_a, plus the event-time term
// (c f_a) grad t_e at a state event) moves the guard over the probe radius by less than its margin or its zero band (the
// run's resolution at the opening: the relative band of its terms plus the floor of its event tolerance); returns the
// number left out
int32_t screen_border_candidates(const std::vector<BorderEntry>& log, std::vector<BorderCandidate>& cands,
                                 int32_t n, const std::vector<double>& sc, double rho) {
    auto bytes = [](const std::vector<double>& v) {                   // exact key of a scaled gradient
        return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(double));
    };
    std::map<std::string, std::pair<double, double>> total;           // scaled c Jz_a -> (reach, zero band)
    for (size_t k = 0; k < log.size(); ++k) {
        const auto& e = log[k];
        if (e.kind != BorderEntry::Interval) continue;
        const BorderEntry* prev = entry_before(log, k);
        // opened at a fixed time (the run start, a scheduled instant): no event-time term
        const bool fixed_time = !prev || (prev->kind == BorderEntry::Instant && prev->t == e.t);
        if (!fixed_time && (prev->kind != BorderEntry::Event || prev->t != e.t)) continue;
        std::vector<double> tg;
        if (!fixed_time) {
            const auto timing = event_time_gradient(prev);
            if (!timing) continue;
            tg = *timing;
        }
        const Alg& a = *e.a;
        const std::vector<double> f = flow_rate(a, e.z.data());
        for (int32_t j = 0; j < a.Cev.rows; ++j) {
            const double* c = a.Cev.row(j);
            const std::vector<double> g = row_times(c, e.Jz);
            std::vector<double> raw(static_cast<size_t>(n), 0.0);
            for (int32_t i = 0; i < n && i < static_cast<int32_t>(g.size()); ++i) raw[i] = g[i] * sc[i];
            const double cf = dot_n(a.Cev.cols, c, f.data());
            double w = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double t_i = i < static_cast<int32_t>(tg.size()) ? tg[i] * sc[i] : 0.0;
                w += std::abs(raw[i] + cf * t_i);
            }
            const double s0 = abs_dot_n(a.Cev.cols, c, e.z.data());
            const double reach = BORDER_REACH * rho * w;
            const double band = RESOLUTION_RELATIVE_TOLERANCE * s0 +
                                (j < static_cast<int32_t>(e.floor.size()) ? e.floor[j] : 0.0);
            const std::string key = bytes(raw);
            auto it = total.find(key);
            if (it == total.end()) total.emplace(key, std::make_pair(reach, band));
            else it->second = {std::max(it->second.first, reach), std::min(it->second.second, band)};
        }
    }
    std::vector<BorderCandidate> kept;
    kept.reserve(cands.size());
    for (auto& c_ : cands) {
        if (!c_.raw) {
            auto it = total.find(bytes(c_.g));
            if (it != total.end()) {
                double w = 0.0;
                for (double x : c_.g) w += std::abs(x);
                if (it->second.first < std::max(c_.dist * w, it->second.second)) continue;
            }
        }
        kept.push_back(std::move(c_));
    }
    const int32_t dropped = static_cast<int32_t>(cands.size() - kept.size());
    cands = std::move(kept);
    return dropped;
}

// ============================================================================
// The probes
// ============================================================================
// What a probe keeps: the rows over the states (constraints of the start configuration, guards of the section, held
// quantities) and the fixed states
struct ProbeSpace {
    const std::vector<double>& sc;
    Matrix rows;
    std::vector<char> fixed;

    // a scaled direction with the rows removed and the fixed states zeroed, max norm 1 (zero when nothing is left)
    std::vector<double> onto(std::vector<double> v) const {
        const int32_t n = static_cast<int32_t>(fixed.size());
        auto zero_fixed = [&]() {
            for (int32_t i = 0; i < n; ++i) if (fixed[i]) v[i] = 0.0;
        };
        zero_fixed();
        if (rows.rows > 0 && n > 0) {
            Matrix scaled(rows.rows, n), U, Vt;
            for (int32_t k = 0; k < rows.rows; ++k)
                for (int32_t j = 0; j < n; ++j) scaled(k, j) = rows(k, j) * sc[j];
            std::vector<double> sv;
            if (BlasLapack::instance().svd(scaled, true, false, &U, &sv, &Vt)) {
                const double cut = (sv.empty() ? 0.0 : sv[0]) * 1e-12;
                for (size_t k = 0; k < sv.size(); ++k) {
                    if (!(sv[k] > cut)) continue;
                    const double* row = Vt.row(static_cast<int32_t>(k));
                    const double along = dot_n(n, row, v.data());
                    for (int32_t j = 0; j < n; ++j) v[j] -= along * row[j];
                }
            }
            zero_fixed();
        }
        double largest = 0.0;
        for (double x : v) largest = std::max(largest, std::abs(x));
        for (double& x : v) x = largest > 0.0 ? x / largest : 0.0;
        return v;
    }

    // a fixed pseudo-random direction
    std::vector<double> any() const {
        std::vector<double> v(fixed.size());
        uint64_t state = 0x2545F4914F6CDD1DULL;
        for (double& x : v) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            x = (static_cast<double>(state >> 11) * 0x1.0p-53) * 2.0 - 1.0;
        }
        return onto(std::move(v));
    }

    // the directions of the candidates whose border a probe of radius rho reaches to first order (BORDER_REACH), each once.  A
    // guard the start rests on (raw) is probed along its own row as it is
    std::vector<std::vector<double>> towards(const std::vector<BorderCandidate>& candidates, double rho) const {
        std::vector<std::vector<double>> out;
        for (const BorderCandidate& border : candidates) {
            std::vector<double> w;
            if (border.raw) {
                double largest = 0.0;
                for (double x : border.g) largest = std::max(largest, std::abs(x));
                w = border.g;
                for (double& x : w) x = largest > 0.0 ? x / largest : 0.0;
            } else {
                w = onto(border.g);
            }
            if (std::all_of(w.begin(), w.end(), [](double x) { return x == 0.0; })) continue;
            double norm = 0.0, moved = 0.0;
            for (size_t i = 0; i < w.size(); ++i) {
                norm += std::abs(border.g[i]);
                moved += border.g[i] * w[i];
            }
            if (border.dist * norm > BORDER_REACH * rho * std::abs(moved)) continue;
            const bool known = std::any_of(out.begin(), out.end(), [&](const std::vector<double>& other) {
                bool same = true, opposite = true;
                for (size_t i = 0; i < w.size(); ++i) {
                    const double tolerance = 1e-8 + 1e-5 * std::abs(other[i]);
                    if (std::abs(w[i] - other[i]) > tolerance) same = false;
                    if (std::abs(w[i] + other[i]) > tolerance) opposite = false;
                }
                return same || opposite;
            });
            if (!known) out.push_back(std::move(w));
        }
        return out;
    }
};

// the stability of an orbit from its monodromy J (multipliers: the eigenvalues over the Newton unknowns; half_wave: those of G^2),
// against the rounding bound products x eps x max |J_s| of the scaled J
Floquet multipliers(const Matrix& J, const ConvergedOrbit& o) {
    Floquet f;
    const int32_t N = J.rows;
    if (N == 0) {
        f.stability = "stable";
        return f;
    }
    if (!J.all_finite()) {
        throw PwlException(PWL_ERR_CONVERGENCE,
                           "steady state: the monodromy at the solution is not finite: its stability is undetermined");
    }
    Matrix Js(N, N);
    double largest = 1.0;
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j < N; ++j) {
            Js(i, j) = J(i, j) * (o.sc[j] / o.sc[i]);
            largest = std::max(largest, std::abs(Js(i, j)));
        }
    if (o.held && o.held->C.rows > 0) {
        f.held = o.held->C.rows;
        Matrix Q;
        Js = deflate_held(Js, o.held->C, o.sc, Q);
    }
    std::vector<std::complex<double>> eigenvalues;
    std::vector<double> moduli;
    if (BlasLapack::instance().eigvals(Js, eigenvalues))
        for (const auto& v : eigenvalues) moduli.push_back(o.half_wave ? std::norm(v) : std::abs(v));
    if (Js.rows > 0 && moduli.empty())
        throw PwlException(PWL_ERR_CONVERGENCE, "steady state: eigenvalues of the monodromy failed");
    std::sort(moduli.begin(), moduli.end(), std::greater<double>());
    f.mu_max = moduli.empty() ? 0.0 : moduli[0];
    f.bound = static_cast<double>(o.products) * MACHINE_EPSILON * largest;
    f.stability = f.mu_max > 1.0 + f.bound ? "unstable" : (f.mu_max >= 1.0 - f.bound ? "neutral" : "stable");
    f.mu_top.assign(moduli.begin(), moduli.begin() + std::min<size_t>(moduli.size(), 4));
    return f;
}

// the largest entry of A - B (B null: of A) between scaled unknowns
double largest_scaled(const Matrix& A, const Matrix* B, const std::vector<double>& sc) {
    double m = 0.0;
    for (int32_t i = 0; i < A.rows; ++i)
        for (int32_t j = 0; j < A.cols; ++j)
            m = std::max(m, std::abs((B ? A(i, j) - (*B)(i, j) : A(i, j)) * (sc[j] / sc[i])));
    return m;
}

// ca A + cb B
Matrix combined(double ca, const Matrix& A, double cb, const Matrix& B, double divisor) {
    Matrix out(A.rows, A.cols);
    for (size_t k = 0; k < out.data.size(); ++k) out.data[k] = (ca * A.data[k] + cb * B.data[k]) / divisor;
    return out;
}

// The orbit seen from the starts x + side d, side = +1 or -1
struct OneSided {
    Floquet::Side report{};
    std::optional<Matrix> J{};       // its monodromy at the orbit
    double resolution = INF;         // of J
};

// The derivative at the start x inside a side by central differences with steps h, h / 2 (rho: the radius of the probe there),
// none where one leaves the pattern of that start
std::optional<Matrix> side_differences(const ConvergedOrbit& o, const std::vector<double>& x, const MapSignature& pattern,
                                       double rho, double& resolution) {
    const int32_t N = static_cast<int32_t>(x.size());
    Matrix J[2];
    for (int32_t k = 0; k < 2; ++k) {
        J[k] = Matrix(N, N);
        for (int32_t j = 0; j < N; ++j) {
            const double h = rho * std::abs(o.sc[j]) / (k == 0 ? BORDER_FD_RATIO : 2.0 * BORDER_FD_RATIO);
            std::vector<double> above = x, below = x;
            above[j] += h;
            below[j] -= h;
            const MapProbe p = o.probe(above, false), m = o.probe(below, false);
            if (!p.ok || !m.ok || !(p.signature == pattern) || !(m.signature == pattern) || !p.image || !m.image)
                return std::nullopt;
            for (int32_t i = 0; i < N; ++i) J[k](i, j) = ((*p.image)[i] - (*m.image)[i]) / (2.0 * h);
        }
    }
    resolution = largest_scaled(J[1], &J[0], o.sc);
    return combined(4.0, J[1], -1.0, J[0], 3.0);
}

// by_record: the border was found along a candidate of the orbit's record
OneSided one_side(const ConvergedOrbit& o, const std::vector<double>& d, int32_t side, double rho, bool by_record) {
    auto at = [&](double f) {
        std::vector<double> x = o.x;
        for (size_t i = 0; i < x.size(); ++i) x[i] += f * d[i];
        return x;
    };
    OneSided out;
    out.report.side = side;
    auto without = [&](const char* why) {
        out.report.stability = why;
        out.report.mu_max = std::numeric_limits<double>::quiet_NaN();
        return out;
    };
    const MapProbe outer = o.probe(at(side), true), inner = o.probe(at(side / BORDER_INNER_RATIO), true);
    // no admissible start lies on this side: it does not enter the classification
    if (!outer.ok && !inner.ok) return without("inadmissible");
    const bool realized = inner.ok && inner.signature == o.signature;
    if (realized && !inner.J && o.exact) {
        out.J = o.J;                              // the realized side: its exact monodromy at the orbit
        out.resolution = 0.0;
    } else if (!outer.J || !inner.J) {
        const bool use_inner = inner.ok && (!outer.ok || (!(inner.signature == outer.signature) && !(realized && by_record)));
        const double f = use_inner ? 1.0 / BORDER_INNER_RATIO : 1.0;
        out.J = side_differences(o, at(side * f), (use_inner ? inner : outer).signature, f * rho, out.resolution);
        if (!out.J) return without("undetermined");
    } else if (outer.signature == inner.signature) {
        if (largest_scaled(*inner.J, nullptr, o.sc) >
            BORDER_SINGULAR_GROWTH * std::max(largest_scaled(*outer.J, nullptr, o.sc), 1.0)) {
            out.report.stability = "unstable";
            out.report.mu_max = INF;
            out.report.mu_top = {INF};
            out.report.singular = true;
            return out;
        }
        const double r = std::sqrt(BORDER_INNER_RATIO);
        out.J = combined(r, *inner.J, -1.0, *outer.J, r - 1.0);
        out.resolution = largest_scaled(*out.J, &*inner.J, o.sc);
    } else if (realized && by_record) {
        // the inner probe did not cross the border (the band of the instant moves the crossing out, or the border lies between
        // the probes): the side beyond it is the outer probe's
        out.J = outer.J;
        out.resolution = 0.0;
    } else {
        out.J = inner.J;                          // the outer probe crossed a further border: the inner one alone
        out.resolution = largest_scaled(*inner.J, &*outer.J, o.sc);
    }
    const Floquet f = multipliers(*out.J, o);
    out.report.stability = f.stability;
    out.report.mu_max = f.mu_max;
    out.report.mu_top = f.mu_top;
    return out;
}

// the class of an orbit on a border from its two sides
Floquet two_sided(const ConvergedOrbit& o, const OneSided (&sides)[2], double rho) {
    const OneSided* worst = nullptr;
    std::set<std::string> classes;                // of the admissible sides
    for (const OneSided& side : sides) {
        if (side.report.stability == "inadmissible") continue;
        classes.insert(side.report.stability);
        if (side.report.stability == "undetermined") continue;
        if (!worst || side.report.mu_max > worst->report.mu_max) worst = &side;
    }
    if (!worst) return multipliers(o.J, o);
    Floquet out;
    const auto &a = sides[0], &b = sides[1];
    if (a.J && b.J && largest_scaled(*a.J, &*b.J, o.sc) <=
                          a.resolution + b.resolution + BORDER_EQUAL_RTOL * std::max(1.0, largest_scaled(*a.J, nullptr, o.sc))) {
        // the sides agree within the resolution of the one-sided derivatives and the rounding floor: one smooth orbit, whose
        // report carries the sides
        out = multipliers(o.exact ? o.J : combined(0.5, *a.J, 0.5, *b.J, 1.0), o);
    } else {
        if (worst->J) out = multipliers(*worst->J, o);
        out.growing = worst->J;
        out.mu_max = worst->report.mu_max;
        out.mu_top = worst->report.mu_top;
        out.stability = classes.size() == 1 ? *classes.begin() : "grazing";
    }
    out.sides = {a.report, b.report};
    out.probe = rho;
    return out;
}

} // namespace

bool orbit_acceptable(const Floquet& f) {
    if (f.stability != "grazing") return f.stability != "unstable";
    // an undetermined side gives no evidence: not acceptable
    return std::all_of(f.sides.begin(), f.sides.end(), [](const Floquet::Side& side) {
        return side.stability == "stable" || side.stability == "neutral" || side.stability == "inadmissible";
    });
}

Floquet orbit_stability(const ConvergedOrbit& o, int64_t& candidates, int64_t& screened) {
    const CompiledNet& net = *o.cache.net();
    const int32_t n = net.n;
    const double rho = BORDER_PROBE_TOLERANCES * o.tol;
    const auto a = o.cache.lookup(o.key);
    std::vector<double> z(o.z);
    std::copy_n(o.x.begin(), n, z.begin());
    std::vector<char> generators(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n; ++i) generators[i] = net.x_kind_code[i] == 6;

    ProbeSpace space{o.sc, Matrix(0, n), generators};
    auto keep = [&](const double* row) {
        space.rows.data.insert(space.rows.data.end(), row, row + n);
        ++space.rows.rows;
    };
    std::vector<std::pair<double, std::vector<double>>> resting;
    resting_guards(*a, z, n, space.fixed, resting);
    if (a->cons.any()) for (int32_t k = 0; k < a->cons.x.rows; ++k) keep(a->cons.x.row(k));
    for (const EventId& guard : o.surface) {
        const auto row = a->ev_row.find(guard);
        if (row != a->ev_row.end()) keep(a->Cev.row(row->second));
    }
    if (o.held) for (int32_t k = 0; k < o.held->C.rows; ++k) keep(o.held->C.row(k));

    double t_end = -INF;
    if (o.record) for (const auto& e : *o.record) if (e.kind == BorderEntry::Instant) t_end = std::max(t_end, e.t);
    const bool by_record = t_end > -INF;
    std::vector<std::vector<double>> directions;
    if (by_record) {
        tracking_margins(net, *a, z, n, o.time_tolerance, resting);
        std::vector<BorderCandidate> borders = border_candidates_at_start(resting, n, o.sc, generators);
        for (auto& border : border_candidates(*o.record, n, o.sc, rho, t_end)) borders.push_back(std::move(border));
        std::stable_sort(borders.begin(), borders.end(),
                         [](const BorderCandidate& p, const BorderCandidate& q) { return p.dist < q.dist; });
        candidates += static_cast<int64_t>(borders.size());
        screened += screen_border_candidates(*o.record, borders, n, o.sc, rho);
        directions = space.towards(borders, rho);
    } else {
        directions.push_back(space.any());
    }
    std::vector<double> d(o.x.size(), 0.0);
    auto differs = [&](double f) {               // a probe whose run fails gives no evidence of a border
        std::vector<double> x = o.x;
        for (size_t i = 0; i < x.size(); ++i) x[i] += f * d[i];
        const MapProbe probe = o.probe(x, false);
        return probe.ok && !(probe.signature == o.signature);
    };
    bool found = false;
    auto aim = [&](const std::vector<double>& u) {
        for (int32_t i = 0; i < n; ++i) d[i] = rho * o.sc[i] * u[i];
    };
    for (const auto& u : directions) {
        aim(u);
        const bool above = differs(1.0), below = differs(-1.0);
        if ((found = above || below)) break;
    }
    if (!found) {
        if (!o.nonsmooth) return multipliers(o.J, o);
        aim(directions.empty() ? space.any() : directions[0]);
    }
    const OneSided sides[2] = {one_side(o, d, 1, rho, found && by_record), one_side(o, d, -1, rho, found && by_record)};
    return two_sided(o, sides, rho);
}

} // namespace pwlsim
