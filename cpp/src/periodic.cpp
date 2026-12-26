#include "pwlsim/periodic.hpp"
#include "pwlsim/pyfmt.hpp"
#include <complex>
#include <functional>
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/segments.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <sstream>

namespace pwlsim {

void register_residual(std::vector<double>& F, const std::vector<double>& rr, int32_t n);

struct FloquetSummary {
    double mu_max = 0.0;
    std::string stability;
    std::vector<double> mu_top;
    double bound = 0.0;
    int32_t held = 0;             // multipliers of held conserved quantities left out (1 by construction)
    std::vector<PeriodicInfo::FloquetSideInfo> sides;   // stability 'grazing': the one-sided reports
    double probe = 0.0;
    bool has_J_worst = false;     // 'grazing': the one-sided Jacobian of the side with the largest multiplier
    Matrix J_worst;
};
FloquetSummary floquet_summary(const Matrix& J, const std::vector<double>& sc, int32_t products, bool half_wave,
                               const HeldQuantities* held = nullptr);
Matrix deflate_held(const Matrix& Js, const Matrix& C, const std::vector<double>& s, Matrix& Q);
void floquet_report(const FloquetSummary& f, PeriodicInfo& info);

// python periodic: the border test of an orbit (classify_orbit)
constexpr double BORDER_PROBE_TOLERANCES = 64.0;
constexpr double BORDER_INNER_RATIO = 16.0;
constexpr double BORDER_FD_RATIO = 256.0;      // one-sided differences: step = the probe's offset / this
constexpr double BORDER_SINGULAR_GROWTH = 2.0;
constexpr double BORDER_EQUAL_RTOL = 1e-6;

// python periodic.probe_direction
std::vector<double> probe_direction(int32_t n, const std::vector<double>& sc, const Matrix* cons_x,
                                    const Matrix* held, const std::vector<char>& fixed) {
    std::vector<double> v(static_cast<size_t>(n));
    uint64_t st = 0x2545F4914F6CDD1DULL;
    for (int32_t i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        v[i] = (static_cast<double>(st >> 11) * 0x1.0p-53) * 2.0 - 1.0;
    }
    auto zero_fixed = [&]() {
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(fixed.size()); ++i) if (fixed[i]) v[i] = 0.0;
    };
    zero_fixed();
    int32_t m = 0;
    for (const Matrix* C : {cons_x, held}) if (C && C->rows > 0) m += C->rows;
    if (m > 0 && n > 0) {
        Matrix Cs(m, n, 0.0);
        int32_t r0 = 0;
        for (const Matrix* C : {cons_x, held}) {
            if (!C || C->rows == 0) continue;
            for (int32_t k = 0; k < C->rows; ++k) {
                for (int32_t j = 0; j < n && j < C->cols; ++j) Cs(r0 + k, j) = (*C)(k, j) * sc[j];
            }
            r0 += C->rows;
        }
        Matrix U, Vt;
        std::vector<double> sv;
        if (BlasLapack::instance().svd(Cs, true, false, &U, &sv, &Vt)) {
            const double cut = (sv.empty() ? 0.0 : sv[0]) * 1e-12;
            for (size_t k = 0; k < sv.size(); ++k) {
                if (!(sv[k] > cut)) continue;
                double dot = 0.0;
                for (int32_t j = 0; j < n; ++j) dot += Vt(static_cast<int32_t>(k), j) * v[j];
                for (int32_t j = 0; j < n; ++j) v[j] -= dot * Vt(static_cast<int32_t>(k), j);
            }
        }
        zero_fixed();
    }
    double mx = 0.0;
    for (double x : v) mx = std::max(mx, std::abs(x));
    if (mx > 0.0) for (double& x : v) x /= mx;
    return v;
}

// python periodic.project_direction: a scaled direction with the constraint rows and held quantities removed and the
// fixed states zeroed, max norm 1 (zero when nothing is left)
std::vector<double> project_direction(std::vector<double> v, int32_t n, const std::vector<double>& sc,
                                      const Matrix* cons_x, const Matrix* held, const std::vector<char>& fixed) {
    v.resize(static_cast<size_t>(n), 0.0);
    auto zero_fixed = [&]() {
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(fixed.size()); ++i) if (fixed[i]) v[i] = 0.0;
    };
    zero_fixed();
    int32_t m = 0;
    for (const Matrix* C : {cons_x, held}) if (C && C->rows > 0) m += C->rows;
    if (m > 0 && n > 0) {
        Matrix Cs(m, n, 0.0);
        int32_t r0 = 0;
        for (const Matrix* C : {cons_x, held}) {
            if (!C || C->rows == 0) continue;
            for (int32_t k = 0; k < C->rows; ++k)
                for (int32_t j = 0; j < n && j < C->cols; ++j) Cs(r0 + k, j) = (*C)(k, j) * sc[j];
            r0 += C->rows;
        }
        Matrix U, Vt;
        std::vector<double> sv;
        if (BlasLapack::instance().svd(Cs, true, false, &U, &sv, &Vt)) {
            const double cut = (sv.empty() ? 0.0 : sv[0]) * 1e-12;
            for (size_t k = 0; k < sv.size(); ++k) {
                if (!(sv[k] > cut)) continue;
                double dot = 0.0;
                for (int32_t j = 0; j < n; ++j) dot += Vt(static_cast<int32_t>(k), j) * v[j];
                for (int32_t j = 0; j < n; ++j) v[j] -= dot * Vt(static_cast<int32_t>(k), j);
            }
        }
        zero_fixed();
    }
    double mx = 0.0;
    for (double x : v) mx = std::max(mx, std::abs(x));
    for (double& x : v) x = mx > 0.0 ? x / mx : 0.0;
    return v;
}

// python periodic.border_candidates: the borders near an orbit from the record of one run along it: (distance,
// scaled gradient) of every guard approach inside an interval, tangent contact, coincident / simultaneous events and
// event near a scheduled instant within rho, nearest first
constexpr int32_t BORDER_SAMPLES = 16;
constexpr double BORDER_REACH = 2.0;
constexpr int BORDER_MAX_ITER = 40;
constexpr double BORDER_SCREEN = 4.0;
constexpr double BORDER_END_SCREEN = 1e3;

// a border near the orbit: distance (margin over the 1-norm of g), g the scaled gradient of its quantity; raw: a guard
// the start rests on, probed along g as it is (python: the third tuple entry)
struct BorderCandidate {
    double dist = 0.0;
    std::vector<double> g;
    bool raw = false;
};

std::vector<BorderCandidate> border_candidates(
        const std::vector<RunState::BorderEntry>& log, int32_t n, const std::vector<double>& sc, double rho,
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
    auto row_times = [](const double* c, const Matrix& J) {           // c J (row of length J.cols)
        std::vector<double> r(static_cast<size_t>(J.cols), 0.0);
        for (int32_t i = 0; i < J.rows; ++i) {
            if (c[i] == 0.0) continue;
            const double* jr = J.row(i);
            for (int32_t q = 0; q < J.cols; ++q) r[q] += c[i] * jr[q];
        }
        return r;
    };
    auto dotv = [](const double* c, const std::vector<double>& z) {
        double acc = 0.0;
        for (size_t j = 0; j < z.size(); ++j) acc += c[j] * z[j];
        return acc;
    };
    // grad t of a state event entry (its first crossed row with a nonzero rate); false for anything else
    auto time_gradient = [&](const RunState::BorderEntry* ev, std::vector<double>& out_g) {
        if (!ev || ev->kind != 1) return false;
        const int32_t N = ev->a->Cev.cols;
        const std::vector<double> f = matvec(full_M(*ev->a, N), ev->z);
        for (int32_t r_ : ev->rows) {
            const double* c = ev->a->Cev.row(r_);
            const double den = dotv(c, f);
            if (den == 0.0) continue;
            out_g = row_times(c, ev->Jz);
            for (double& x : out_g) x = -x / den;
            return true;
        }
        return false;
    };
    std::vector<double> instants;
    for (const auto& e : log) if (e.kind == 3) instants.push_back(e.t);
    if (!log.empty() && log[0].kind == 0) instants.push_back(log[0].t);
    instants.push_back(t_end);
    struct EventTime {
        double t;
        std::vector<double> gradient;
        double speed;                       // the largest scaled rate of the states there
    };
    std::vector<EventTime> times;
    for (size_t k = 0; k < log.size(); ++k) {
        const auto& e = log[k];
        if (e.kind == 2) {
            for (int32_t r_ : e.rows) add(0.0, row_times(e.a->Cev.row(r_), e.Jz));
        } else if (e.kind == 1) {
            const int32_t N = e.a->Cev.cols;
            const std::vector<double> f = matvec(full_M(*e.a, N), e.z);
            double speed = 0.0;
            for (int32_t i = 0; i < n; ++i)
                if (sc[i] > 0.0) speed = std::max(speed, std::abs(f[i]) / sc[i]);
            std::vector<std::vector<double>> grads;
            for (int32_t r_ : e.rows) {
                const double* c = e.a->Cev.row(r_);
                const double den = dotv(c, f);
                if (den == 0.0) continue;
                std::vector<double> g = row_times(c, e.Jz);
                for (double& x : g) x = -x / den;
                grads.push_back(std::move(g));
            }
            for (size_t i = 0; i < grads.size(); ++i)
                for (size_t j = i + 1; j < grads.size(); ++j) {
                    std::vector<double> d(grads[i].size());
                    for (size_t q = 0; q < d.size(); ++q) d[q] = grads[j][q] - grads[i][q];
                    add_time(0.0, d, speed);
                }
            if (!grads.empty()) times.push_back({e.t, grads[0], speed});
        } else if (e.kind == 0) {
            double tb = t_end;
            const RunState::BorderEntry* nxt_ent = nullptr;
            for (size_t q = k + 1; q < log.size(); ++q) {
                if (log[q].kind == 2) continue;
                tb = log[q].t;
                nxt_ent = &log[q];
                break;
            }
            const double tau = tb - e.t;
            const Alg& a = *e.a;
            if (!(tau > 0.0) || a.Cev.rows == 0) continue;
            // the interval opens at the run start, a scheduled instant or a state event; at a state event the crossed
            // guards and their partners sit on zero by construction (python border_candidates)
            const RunState::BorderEntry* prev_ent = nullptr;
            for (size_t q = k; q-- > 0;) {
                if (log[q].kind == 2) continue;
                prev_ent = &log[q];
                break;
            }
            const bool start_after_instant = !prev_ent || ((prev_ent->kind == 3 || prev_ent->kind == 1) && prev_ent->t == e.t);
            std::vector<const double*> crossed_rows;
            if (prev_ent && prev_ent->kind == 1) {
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
            for (int32_t j = 0; j < a.Cev.rows; ++j) {
                const double* c = a.Cev.row(j);
                std::vector<double> g(Z.size());
                for (size_t s = 0; s < Z.size(); ++s) g[s] = dotv(c, Z[s]);
                // python border_candidates: a value at the start within the resolution band of zero that falls at once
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
                const double d_lo = dotv(cM.data(), Z[first]), d_hi = dotv(cM.data(), Z[last]);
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
                    // python border_candidates: the largest value at the interval's end (a scheduled instant or
                    // another guard's event): margin -g(t_b), gradient c Phi(tau) Jz_a plus g' grad t_b at an event
                    double sg = 0.0;
                    for (int32_t q = 0; q < N; ++q) sg += std::abs(c[q]) * std::abs(Z.back()[q]);
                    if (-g.back() > BORDER_END_SCREEN * rho * sg) continue;
                    std::vector<double> row(c, c + N), nxr(static_cast<size_t>(N));
                    for (int32_t s_ = 0; s_ < BORDER_SAMPLES; ++s_) {
                        std::fill(nxr.begin(), nxr.end(), 0.0);
                        for (int32_t i = 0; i < N; ++i) {
                            if (row[i] == 0.0) continue;
                            const double* er = E.row(i);
                            for (int32_t q = 0; q < N; ++q) nxr[q] += row[i] * er[q];
                        }
                        row.swap(nxr);
                    }
                    std::vector<double> grad = row_times(row.data(), e.Jz);
                    std::vector<double> tg;
                    if (time_gradient(nxt_ent, tg)) {
                        const std::vector<double> fb = matvec(M, Z.back());
                        const double gd = dotv(c, fb);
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
                    // python border_candidates: the largest value at the start of an interval a scheduled instant (or
                    // the run start) opens: margin -g(t_a), gradient c Jz_a
                    if (-g[0] > BORDER_END_SCREEN * rho * s0) continue;
                    add(std::max(-g[0], 0.0), row_times(c, e.Jz));
                    continue;
                }
                if (!inside && (kmax == 0 || kmax == g.size() - 1)) continue;
                // python periodic.interior_maximum: Newton on g' = c M w(t) inside the bracket of the neighbouring
                // samples (bisection where a step leaves it), golden section on g without a sign change of g'
                {
                    // python border_candidates screen: margin bound -g(kmax) - h max |g'| (three samples) beyond
                    // BORDER_SCREEN times the reach (gradient c E^kmax Jz at the sample): no candidate, no search
                    double slope = 0.0;
                    for (size_t s_ = first; s_ <= last; ++s_) slope = std::max(slope, std::abs(dotv(cM.data(), Z[s_])));
                    std::vector<double> row(c, c + N), nxt(static_cast<size_t>(N));
                    for (size_t s_ = 0; s_ < kmax; ++s_) {
                        std::fill(nxt.begin(), nxt.end(), 0.0);
                        for (int32_t i = 0; i < N; ++i) {
                            if (row[i] == 0.0) continue;
                            const double* er = E.row(i);
                            for (int32_t q = 0; q < N; ++q) nxt[q] += row[i] * er[q];
                        }
                        row.swap(nxt);
                    }
                    const std::vector<double> gr_ = row_times(row.data(), e.Jz);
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
                        const double d1 = dotv(cM.data(), w), d2 = dotv(cMM.data(), w);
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
                    auto gt = [&](double x) { return dotv(c, matvec(expm_full(M, x), e.z)); };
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
                const double gm = dotv(c, matvec(Et, e.z));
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

// python periodic.start_rows: the constraint rows of the start configuration (null without), the states that enter
// one of its guards resting at zero at the start state z (added to fixed) and those guards (value, row over the
// states) when guards is given
const Matrix* start_rows(const Alg& a, const std::vector<double>& z, int32_t n, std::vector<char>& fixed,
                         std::vector<std::pair<double, std::vector<double>>>* guards = nullptr) {
    const int32_t ne = a.Cev.rows;
    for (int32_t i = 0; i < ne; ++i) {
        const double* c = a.Cev.row(i);
        const double* ca = a.Cabs.row(i);
        double g = 0.0, s = 0.0;
        for (int32_t j = 0; j < a.Cev.cols; ++j) {
            g += c[j] * z[j];
            s += ca[j] * std::abs(z[j]);
        }
        if (std::abs(g) <= RESOLUTION_RELATIVE_TOLERANCE * s) {
            for (int32_t j = 0; j < n; ++j) if (c[j] != 0.0) fixed[j] = 1;
            if (guards) guards->emplace_back(g, std::vector<double>(c, c + n));
        }
    }
    return (a.cons.valid && a.cons.x.rows > 0) ? &a.cons.x : nullptr;
}

// python periodic.tracking_margins: per rate limiter tracking its input at the start, (margin, row over the states) of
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

// python periodic.border_candidates_at_start: the guards the start rests on, probed along their own rows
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

// python periodic.screen_border_candidates: leaves out the record's candidates at the start of an interval (opened by a
// state event, a scheduled instant or the run start) whose total gradient (c Jz_a, plus the event-time term
// (c f_a) grad t_e at a state event) moves the guard over the probe radius by less than its margin or its zero band (the
// run's resolution at the opening: the relative band of its terms plus the floor of its event tolerance); returns the
// number left out
int32_t screen_border_candidates(const std::vector<RunState::BorderEntry>& log, std::vector<BorderCandidate>& cands,
                                 int32_t n, const std::vector<double>& sc, double rho) {
    auto row_times = [](const double* c, const Matrix& J) {
        std::vector<double> r(static_cast<size_t>(J.cols), 0.0);
        for (int32_t i = 0; i < J.rows; ++i) {
            if (c[i] == 0.0) continue;
            const double* jr = J.row(i);
            for (int32_t q = 0; q < J.cols; ++q) r[q] += c[i] * jr[q];
        }
        return r;
    };
    auto rate = [](const Alg& a, const std::vector<double>& z) {      // M z (rows beyond M_top are zero)
        std::vector<double> f(z.size(), 0.0);
        for (int32_t i = 0; i < a.M_top.rows; ++i) {
            double acc = 0.0;
            for (int32_t j = 0; j < a.M_top.cols && j < static_cast<int32_t>(z.size()); ++j) acc += a.M_top(i, j) * z[j];
            f[i] = acc;
        }
        return f;
    };
    auto dotv = [](const double* c, const std::vector<double>& z) {
        double acc = 0.0;
        for (size_t j = 0; j < z.size(); ++j) acc += c[j] * z[j];
        return acc;
    };
    auto bytes = [](const std::vector<double>& v) {                   // exact key of a scaled gradient
        return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(double));
    };
    std::map<std::string, std::pair<double, double>> total;           // scaled c Jz_a -> (reach, zero band)
    for (size_t k = 0; k < log.size(); ++k) {
        const auto& e = log[k];
        if (e.kind != 0) continue;
        const RunState::BorderEntry* prev = nullptr;
        for (size_t q = k; q-- > 0;) {
            if (log[q].kind == 2) continue;
            prev = &log[q];
            break;
        }
        // opened at a fixed time (the run start, a scheduled instant): no event-time term
        const bool fixed_time = !prev || (prev->kind == 3 && prev->t == e.t);
        if (!fixed_time && (prev->kind != 1 || prev->t != e.t)) continue;
        // grad t of the event (python event_time_gradient)
        std::vector<double> tg;
        if (!fixed_time) {
            const std::vector<double> fp = rate(*prev->a, prev->z);
            for (int32_t r_ : prev->rows) {
                const double* c = prev->a->Cev.row(r_);
                const double den = dotv(c, fp);
                if (den == 0.0) continue;
                tg = row_times(c, prev->Jz);
                for (double& x : tg) x = -x / den;
                break;
            }
            if (tg.empty()) continue;
        }
        const Alg& a = *e.a;
        const std::vector<double> f = rate(a, e.z);
        for (int32_t j = 0; j < a.Cev.rows; ++j) {
            const double* c = a.Cev.row(j);
            const std::vector<double> g = row_times(c, e.Jz);
            std::vector<double> raw(static_cast<size_t>(n), 0.0);
            for (int32_t i = 0; i < n && i < static_cast<int32_t>(g.size()); ++i) raw[i] = g[i] * sc[i];
            const double cf = dotv(c, f);
            double w = 0.0, s0 = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double t_i = i < static_cast<int32_t>(tg.size()) ? tg[i] * sc[i] : 0.0;
                w += std::abs(raw[i] + cf * t_i);
            }
            for (int32_t q = 0; q < a.Cev.cols; ++q) s0 += std::abs(c[q]) * std::abs(e.z[q]);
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

// python periodic.orbit_acceptable
bool orbit_acceptable(const FloquetSummary& f) {
    if (f.stability == "grazing") {
        for (const auto& s_ : f.sides) {
            // an undetermined side (no one-sided derivative even by differences) gives no evidence: not acceptable
            if (s_.stability != "stable" && s_.stability != "neutral" && s_.stability != "inadmissible") return false;
        }
        return true;
    }
    return f.stability != "unstable";
}

// python periodic.note_grazing
constexpr size_t GRAZING_ORBITS_LISTED = 8;
void note_grazing(std::vector<std::vector<double>>& seen, const FloquetSummary& f) {
    std::vector<double> v;
    for (const auto& s_ : f.sides) v.push_back(s_.mu_max);
    std::sort(v.begin(), v.end(), [](double a, double b) {
        const double a_ = a != a ? -INF : a, b_ = b != b ? -INF : b;
        return a_ > b_;
    });
    for (const auto& w : seen) {
        if (w.size() != v.size()) continue;
        bool same = true;
        for (size_t k = 0; k < v.size() && same; ++k) {
            same = (w[k] == v[k]) || std::abs(w[k] - v[k]) <= 1e-6 * std::max(1.0, std::abs(w[k]));
        }
        if (same) return;
    }
    if (seen.size() < GRAZING_ORBITS_LISTED) seen.push_back(std::move(v));
}

// a probe of the map (python classify_orbit's probe): signature, and the Jacobian when asked and defined
template <class Sig>
struct BorderProbe {
    bool ok = false;
    Sig sig;
    bool has_J = false;
    Matrix J;
    bool has_G = false;           // the image of the probed point under the map (side_difference_jacobian)
    std::vector<double> G;
};

// python periodic.classify_orbit
template <class Sig, class Report, class Probe>
FloquetSummary classify_orbit(const Matrix& J0, bool exact, bool nonsmooth, const Sig& sig0,
                              const std::vector<double>& X, int32_t n, const std::vector<double>& sc, double tol,
                              Report report, Probe probe, const Matrix* cons_x, const Matrix* held,
                              const std::vector<char>& fixed,
                              const std::vector<BorderCandidate>* candidates = nullptr) {
    const int32_t N_ = static_cast<int32_t>(X.size());
    const double rho = BORDER_PROBE_TOLERANCES * tol;
    // python classify_orbit: the borders of the orbit's own record (nearest first) or, without a record, the fixed
    // pseudo-random direction
    std::vector<std::vector<double>> dirs;
    std::vector<double> reach;           // per direction: its candidate's distance (empty: the fixed direction)
    if (!candidates) {
        dirs.push_back(probe_direction(n, sc, cons_x, held, fixed));
    } else {
        // a candidate is probed only when the probe along its direction reaches its border to first order (python
        // classify_orbit, BORDER_REACH)
        // A guard the start rests on (raw) is probed along its own row as it is.
        for (const auto& cv : *candidates) {
            std::vector<double> w;
            if (cv.raw) {
                double m_ = 0.0;
                for (int32_t i = 0; i < n; ++i) m_ = std::max(m_, std::abs(cv.g[i]));
                w.assign(static_cast<size_t>(n), 0.0);
                if (m_ > 0.0) for (int32_t i = 0; i < n; ++i) w[i] = cv.g[i] / m_;
            } else {
                w = project_direction(cv.g, n, sc, cons_x, held, fixed);
            }
            bool any = false;
            for (double x : w) if (x != 0.0) { any = true; break; }
            if (!any) continue;
            double g1 = 0.0, gw = 0.0;
            for (int32_t i = 0; i < n && i < static_cast<int32_t>(cv.g.size()); ++i) {
                g1 += std::abs(cv.g[i]);
                gw += cv.g[i] * w[i];
            }
            if (cv.dist * g1 > BORDER_REACH * rho * std::abs(gw)) continue;
            bool dup = false;
            for (const auto& w0 : dirs) {
                bool same = true, opp = true;
                for (int32_t i = 0; i < n; ++i) {
                    const double tolv = 1e-8 + 1e-5 * std::abs(w0[i]);
                    if (std::abs(w[i] - w0[i]) > tolv) same = false;
                    if (std::abs(w[i] + w0[i]) > tolv) opp = false;
                }
                if (same || opp) { dup = true; break; }
            }
            if (!dup) {
                dirs.push_back(std::move(w));
                reach.push_back(cv.dist);
            }
        }
    }
    std::vector<double> d(static_cast<size_t>(N_), 0.0);
    auto shifted = [&](double f_) {
        std::vector<double> Y = X;
        for (int32_t i = 0; i < N_; ++i) Y[i] += f_ * d[i];
        return Y;
    };
    bool found = false;
    bool by_record = false;              // the border found along a candidate of the orbit's record
    for (size_t k_ = 0; k_ < dirs.size(); ++k_) {
        const auto& u = dirs[k_];
        std::fill(d.begin(), d.end(), 0.0);
        for (int32_t i = 0; i < n; ++i) d[i] = rho * sc[i] * u[i];
        const BorderProbe<Sig> plus = probe(shifted(1.0), false), minus = probe(shifted(-1.0), false);
        // a probe whose run fails gives no evidence of a border
        if ((plus.ok && !(plus.sig == sig0)) || (minus.ok && !(minus.sig == sig0))) {
            found = true;
            by_record = k_ < reach.size();
            break;
        }
    }
    if (!found) {
        if (!nonsmooth) return report(J0);
        const std::vector<double> u = dirs.empty() ? probe_direction(n, sc, cons_x, held, fixed) : dirs[0];
        std::fill(d.begin(), d.end(), 0.0);
        for (int32_t i = 0; i < n; ++i) d[i] = rho * sc[i] * u[i];
    }
    auto scaled_max = [&](const Matrix& J) {
        double m = 0.0;
        for (int32_t i = 0; i < J.rows; ++i) {
            for (int32_t j = 0; j < J.cols; ++j) m = std::max(m, std::abs(J(i, j) * (sc[j] / sc[i])));
        }
        return m;
    };
    std::vector<PeriodicInfo::FloquetSideInfo> sides;
    std::vector<Matrix> Js(2);
    std::vector<bool> hasJ(2, false);
    std::vector<double> res(2, INF);         // resolution of each one-sided derivative (python classify_orbit res)
    auto scaled_diff = [&](const Matrix& A, const Matrix& B) {
        double m = 0.0;
        for (int32_t i = 0; i < A.rows; ++i)
            for (int32_t j = 0; j < A.cols; ++j) m = std::max(m, std::abs((A(i, j) - B(i, j)) * (sc[j] / sc[i])));
        return m;
    };
    for (int32_t k = 0; k < 2; ++k) {
        const int32_t side = k == 0 ? 1 : -1;
        const BorderProbe<Sig> outer = probe(shifted(side), true);
        const BorderProbe<Sig> inner = probe(shifted(side / BORDER_INNER_RATIO), true);
        PeriodicInfo::FloquetSideInfo si;
        si.side = side;
        Matrix J;
        if (!outer.ok && !inner.ok) {
            // both runs of this side raise an engine error: no admissible start lies there; the side does not enter
            // the classification (python classify_orbit)
            si.stability = "inadmissible";
            si.mu_max = std::numeric_limits<double>::quiet_NaN();
            sides.push_back(si);
            continue;
        }
        if (inner.ok && !inner.has_J && exact && inner.sig == sig0) {
            J = J0;                          // the realized side: its exact monodromy at the orbit
            res[k] = 0.0;
        } else if (!outer.ok || !inner.ok || !outer.has_J || !inner.has_J) {
            // no exact Jacobian on this side: the one-sided derivative by central differences around a probe inside
            // the side (python classify_orbit, side_difference_jacobian); 'undetermined' when no difference stays in
            // the side's pattern
            const bool use_inner = inner.ok && (!outer.ok ||
                (!(inner.sig == outer.sig) && !(inner.sig == sig0 && by_record)));
            const double f_ = use_inner ? 1.0 / BORDER_INNER_RATIO : 1.0;
            const Sig& sig_b = use_inner ? inner.sig : outer.sig;
            const std::vector<double> Xb = shifted(side * f_);
            Matrix Jh[2];
            bool fd_ok = true;
            for (int32_t s_ = 0; s_ < 2 && fd_ok; ++s_) {
                const double div = s_ == 0 ? BORDER_FD_RATIO : 2.0 * BORDER_FD_RATIO;
                Jh[s_] = Matrix(N_, N_, 0.0);
                for (int32_t j = 0; j < N_ && fd_ok; ++j) {
                    const double h = f_ * rho * std::abs(sc[j]) / div;
                    std::vector<double> Xp = Xb, Xm = Xb;
                    Xp[j] += h;
                    Xm[j] -= h;
                    const BorderProbe<Sig> p = probe(Xp, false), m = probe(Xm, false);
                    if (!p.ok || !m.ok || !(p.sig == sig_b) || !(m.sig == sig_b) || !p.has_G || !m.has_G) {
                        fd_ok = false;
                        break;
                    }
                    for (int32_t i = 0; i < N_; ++i) Jh[s_](i, j) = (p.G[i] - m.G[i]) / (2.0 * h);
                }
            }
            if (!fd_ok) {
                si.stability = "undetermined";
                si.mu_max = std::numeric_limits<double>::quiet_NaN();
                sides.push_back(si);
                continue;
            }
            J = Matrix(N_, N_, 0.0);
            for (int32_t i = 0; i < N_; ++i)
                for (int32_t j = 0; j < N_; ++j) J(i, j) = (4.0 * Jh[1](i, j) - Jh[0](i, j)) / 3.0;
            res[k] = scaled_diff(Jh[1], Jh[0]);
        } else if (outer.sig == inner.sig) {
            const double go = scaled_max(outer.J), gi = scaled_max(inner.J);
            if (gi > BORDER_SINGULAR_GROWTH * std::max(go, 1.0)) {
                si.stability = "unstable";
                si.mu_max = INF;
                si.mu_top = {INF};
                si.singular = true;
                sides.push_back(si);
                continue;
            }
            const double r_ = std::sqrt(BORDER_INNER_RATIO);
            J.resize(inner.J.rows, inner.J.cols);
            for (int32_t i = 0; i < J.rows; ++i) {
                for (int32_t j = 0; j < J.cols; ++j) J(i, j) = (r_ * inner.J(i, j) - outer.J(i, j)) / (r_ - 1.0);
            }
            res[k] = scaled_diff(J, inner.J);
        } else if (inner.sig == sig0 && by_record) {
            // a border from the orbit's record that the inner probe did not cross (the band of the instant moves the
            // crossing out, or the border lies between the probes): the side beyond it is the outer probe's (python
            // classify_orbit)
            J = outer.J;
            res[k] = 0.0;
        } else {
            J = inner.J;                     // the outer probe crossed a further border: the inner one alone
            res[k] = scaled_diff(inner.J, outer.J);
        }
        const FloquetSummary f_ = report(J);
        si.stability = f_.stability;
        si.mu_max = f_.mu_max;
        si.mu_top = f_.mu_top;
        sides.push_back(si);
        Js[k] = std::move(J);
        hasJ[k] = true;
    }
    std::vector<int32_t> determined;
    for (int32_t k = 0; k < 2; ++k) {
        if (sides[k].stability != "undetermined" && sides[k].stability != "inadmissible") determined.push_back(k);
    }
    if (determined.empty()) return report(J0);
    if (hasJ[0] && hasJ[1]) {
        double diff = 0.0;
        for (int32_t i = 0; i < Js[0].rows; ++i) {
            for (int32_t j = 0; j < Js[0].cols; ++j) {
                diff = std::max(diff, std::abs((Js[0](i, j) - Js[1](i, j)) * (sc[j] / sc[i])));
            }
        }
        // the sides agree within the resolution of the one-sided derivatives and the rounding floor: one smooth
        // orbit, whose report carries the sides
        if (diff <= res[0] + res[1] + BORDER_EQUAL_RTOL * std::max(1.0, scaled_max(Js[0]))) {
            FloquetSummary fs;
            if (exact) {
                fs = report(J0);
            } else {
                Matrix Jm(Js[0].rows, Js[0].cols);
                for (int32_t i = 0; i < Jm.rows; ++i) {
                    for (int32_t j = 0; j < Jm.cols; ++j) Jm(i, j) = 0.5 * (Js[0](i, j) + Js[1](i, j));
                }
                fs = report(Jm);
            }
            fs.sides = sides;
            fs.probe = rho;
            return fs;
        }
    }
    int32_t worst = determined[0];
    for (int32_t k : determined) if (sides[k].mu_max > sides[worst].mu_max) worst = k;
    FloquetSummary fl;
    if (hasJ[worst]) {
        fl = report(Js[worst]);
        fl.has_J_worst = true;
        fl.J_worst = Js[worst];
    } else {
        fl.mu_top = sides[worst].mu_top;
    }
    fl.mu_max = sides[worst].mu_max;
    // python classify_orbit: the admissible sides' common class when they are determined and agree, else 'grazing'
    std::set<std::string> classes;
    for (const auto& s_ : sides) if (s_.stability != "inadmissible") classes.insert(s_.stability);
    const bool agree = classes.size() == 1 && *classes.begin() != "undetermined";
    fl.stability = agree ? *classes.begin() : std::string("grazing");
    fl.sides = std::move(sides);
    fl.probe = rho;
    return fl;
}

namespace {

// ---- globalisation measure (python periodic: measure_scales, wnorm, NEWTON_LAMBDA_MIN ...): every decision of the
// iteration is taken in the RMS of the unknowns in the circuit scale of their class (StateScales::kind_scale_vector,
// the period for pending-action times), without floors; the floored shooting scales serve the convergence test only
constexpr double NEWTON_LAMBDA_MIN = 0.0078125;    // 2^-7: smallest damping factor of a Newton step
constexpr int32_t NEWTON_TRIALS = 8;               // trial evaluations of one damped Newton step at most
constexpr double LOCAL_CONTRACTION = 0.5;          // local Newton: every full step contracts the correction so
constexpr double ESCAPE_DISPLACEMENT = 1e-3;       // leaving an unstable orbit: displacement in the measure
constexpr int32_t EVOLVE_BLOCK = 25;               // evolution: plain periods between two local Newton attempts
// the class scales ms of an iterate, where 0 the largest |v_i| over those unknowns (0 when that is 0 too)
std::vector<double> measure_scales(const std::vector<double>& ms, const std::vector<double>& v) {
    std::vector<double> s = ms;
    double vmax = -1.0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!(s[i] > 0.0)) {
            if (vmax < 0.0) {
                vmax = 0.0;
                for (size_t j = 0; j < s.size() && j < v.size(); ++j) {
                    if (!(ms[j] > 0.0)) vmax = std::max(vmax, std::abs(v[j]));
                }
            }
            s[i] = vmax;
        }
    }
    return s;
}

// RMS of v_i / s_i over the unknowns (those with s_i = 0 enter with 0)
double wnorm(const std::vector<double>& v, const std::vector<double>& s) {
    if (v.empty()) return 0.0;
    double acc = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (s[i] > 0.0) {
            const double q = v[i] / s[i];
            acc += q * q;
        }
    }
    return std::sqrt(acc / static_cast<double>(v.size()));
}

double wnorm_diff(const std::vector<double>& a, double ca, const std::vector<double>& b, double cb,
                  const std::vector<double>& s) {
    std::vector<double> d(a.size());
    for (size_t i = 0; i < a.size(); ++i) d[i] = ca * a[i] + cb * b[i];
    return wnorm(d, s);
}

inline double now_s() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double wrap_mod(double x, double period) noexcept {
    if (period <= 0.0) return x;
    double r = std::fmod(x, period);
    if (r < 0.0) r += period;
    return r;
}

std::string fmt_e(double v, int prec = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    return buf;
}

std::string fmt_g(double v, int prec = 6) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
    return buf;
}

// python periodic.HELD_DIRECTION_FLOOR / HELD_ROUNDING_FACTOR
constexpr double HELD_DIRECTION_FLOOR = 1e-6;
constexpr double HELD_ROUNDING_FACTOR = 30.0;

// python periodic.check_conserved_residual: the part of F removed from r (held_residual) must be
// rounding, r_held <= max(tol, HELD_ROUNDING_FACTOR x eps |lambda|max T of the solution's period map, the run's
// stiffness_span); else a held quantity is not conserved by the orbit and the converged state would not be periodic:
// ConvergenceError
void check_conserved_residual(double r_held, double span, double tol,
                              const std::map<std::string, double>& held, const char* what) {
    if (held.empty() || !(r_held > tol)) return;
    const double bound = std::max(tol, HELD_ROUNDING_FACTOR * span);
    if (r_held <= bound) return;
    std::string names;
    for (const auto& [k, v] : held) {
        (void)v;
        if (!names.empty()) names += ", ";
        names += k;
    }
    throw PwlException(
        PWL_ERR_CONVERGENCE,
        std::string(what) + ": the residual along the held conserved quantities (" + names + ") is " +
            fmt_e(r_held, 2) + ", above rounding (bound " + fmt_e(bound, 2) + " = max(tol, " +
            fmt_g(HELD_ROUNDING_FACTOR) + " x eps |lambda|max T = " + fmt_e(span, 2) +
            ")): a held quantity is not conserved by this orbit (a conduction path the conservation graph does not "
            "contain, or an orbit outside the configurations it was found for) -- the converged state would not be "
            "periodic");
}

void write_json_s(std::ostringstream& os, const std::string& s) {
    os << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') os << '\\' << static_cast<char>(c);
        else if (c == '\n') os << "\\n";
        else if (c == '\r') os << "\\r";
        else if (c == '\t') os << "\\t";
        else os << static_cast<char>(c);
    }
    os << '"';
}

struct DiscreteSig {
    std::vector<std::pair<int32_t, int32_t>> pss;
    std::vector<int32_t> gv;
    std::vector<EventId> sp; // sorted unique

    bool operator==(const DiscreteSig& o) const noexcept {
        return pss == o.pss && gv == o.gv && sp == o.sp;
    }
};

std::vector<EventId> canon_suppressed(std::vector<EventId> sp) {
    std::sort(sp.begin(), sp.end());
    sp.erase(std::unique(sp.begin(), sp.end()), sp.end());
    return sp;
}

std::string describe_discrete_readable(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const DiscreteSig& ds) {
    std::ostringstream os;
    os << "gates {";
    for (size_t i = 0; i < net.gate_names.size() && i < ds.gv.size(); ++i) {
        if (i > 0) os << ", ";
        os << "'" << net.gate_names[i] << "': " << ds.gv[i];
    }
    os << "}, pending [";
    for (size_t i = 0; i < ds.pss.size(); ++i) {
        if (i > 0) os << ", ";
        os << "('" << net.gate_names[ds.pss[i].first] << "', " << ds.pss[i].second << ")";
    }
    os << "], suppressed [";
    std::set<std::string> sset;
    for (const auto& f : ds.sp) {
        if (f.el >= 0 && f.el < static_cast<int32_t>(triggers.size())) sset.insert(triggers[f.el].name);
    }
    bool first = true;
    for (const auto& sn : sset) {
        if (!first) os << ", ";
        os << "'" << sn << "'";
        first = false;
    }
    os << "]";
    return os.str();
}

std::string build_structures_json(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const std::vector<DiscreteSig>& seq) {
    std::ostringstream os;
    os << "[";
    for (size_t k = 0; k < seq.size(); ++k) {
        if (k > 0) os << ",";
        const auto& ds = seq[k];
        os << "{\"gates\":{";
        for (size_t i = 0; i < net.gate_names.size() && i < ds.gv.size(); ++i) {
            if (i > 0) os << ",";
            write_json_s(os, net.gate_names[i]);
            os << ":" << ds.gv[i];
        }
        os << "},\"pending\":[";
        for (size_t i = 0; i < ds.pss.size(); ++i) {
            if (i > 0) os << ",";
            os << "[";
            write_json_s(os, net.gate_names[ds.pss[i].first]);
            os << "," << ds.pss[i].second << "]";
        }
        os << "],\"suppress\":[";
        std::set<std::string> sset;
        for (const auto& f : ds.sp) {
            if (f.el >= 0 && f.el < static_cast<int32_t>(triggers.size())) sset.insert(triggers[f.el].name);
        }
        bool first = true;
        for (const auto& sn : sset) {
            if (!first) os << ",";
            write_json_s(os, sn);
            first = false;
        }
        os << "]}";
    }
    os << "]";
    return os.str();
}

int32_t detect_cycle_period(const std::vector<DiscreteSig>& seq, int32_t pmax = 8) {
    for (int32_t p = 1; p <= pmax; ++p) {
        if (seq.size() >= static_cast<size_t>(2 * p)) {
            bool ok = true;
            for (int32_t i = 0; i < p; ++i) {
                if (!(seq[seq.size() - 1 - i] == seq[seq.size() - 1 - i - p])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return p;
        }
    }
    return -1;
}

ErrorInfo make_structure_error(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    double period, const char* what,
    const std::vector<DiscreteSig>& seq, int32_t n_per,
    bool has_origin, double origin_val) {
    int32_t p = detect_cycle_period(seq, 8);
    std::ostringstream os;
    if (has_origin) os << "the shooting origin s = " << fmt_g(origin_val / period, 6) << " T";
    else os << "the Poincare section";
    std::string where = os.str();

    std::ostringstream how;
    if (p >= 2) {
        how << "it cycles with period " << p << " (";
        for (int32_t i = 0; i < p; ++i) {
            if (i > 0) how << "; ";
            how << describe_discrete_readable(net, triggers, seq[seq.size() - p + i]);
        }
        how << "): the physical iteration is attracted by a period-" << p
            << " pattern, so a period-1 orbit -- if one exists -- is unstable or has a different structure";
    } else {
        how << "it does not repeat (irregular pattern, last: ";
        size_t s0 = (seq.size() > 3) ? (seq.size() - 3) : 0;
        for (size_t i = s0; i < seq.size(); ++i) {
            if (i > s0) how << "; ";
            how << describe_discrete_readable(net, triggers, seq[i]);
        }
        how << ")";
    }

    ErrorInfo err;
    err.status = PWL_ERR_STRUCTURE;
    std::ostringstream msg;
    msg << "the discrete structure " << what << " (gates, pending delayed trigger actions, "
        << "suppressed triggers at " << where << ") does not settle in " << n_per << " periods: "
        << how.str() << " -- start from a nearby orbit (x0 with its gv0 / pending0 / suppress0) "
        << "or use continuation() / homotopy= in a parameter (e.g. the trigger delay with a setter) "
        << "from a value at which the solve converges";
    err.message = msg.str();
    err.cycle = p;
    err.structures_json = build_structures_json(net, triggers, seq);
    return err;
}

const char* status_type_name(PwlStatus st) noexcept {
    switch (st) {
        case PWL_ERR_SINGULAR: return "SingularConfigError";
        case PWL_ERR_CHATTERING: return "ChatteringError";
        case PWL_ERR_EVENT_DENSITY: return "EventDensityError";
        case PWL_ERR_INPUT: return "InputError";
        case PWL_ERR_CONVERGENCE: return "ConvergenceError";
        case PWL_ERR_STRUCTURE: return "StructureError";
        case PWL_ERR_SYMMETRY: return "SymmetryError";
        case PWL_ERR_CONSISTENCY: return "ConsistencyError";
        case PWL_ERR_NONUNIQUE: return "NonUniqueConfigError";
        default: return "PWLError";
    }
}

void build_audit_warning(const AuditResult& au, std::vector<WarningItem>& out) {
    if (au.ok) return;
    std::ostringstream os;
    os << "steady state: diode complementarity violated on the recorded period ("
       << au.v_diode << " v_ak - vf = " << fmt_g(au.v_excess, 3) << " V at t = ";
    if (au.has_v_t) os << au.v_t; else os << "None";
    os << "; " << au.i_diode << " i = " << fmt_g(-au.i_negative, 3) << " A at t = ";
    if (au.has_i_t) os << au.i_t; else os << "None";
    if (au.reverse_charge > 1e-6) {
        os << "; " << au.reverse_diode << " conducts " << fmt_e(au.reverse_charge, 2)
           << " of its forward charge in the reverse direction";
    }
    os << ") -- a state event was missed";
    out.push_back({"UserWarning", os.str()});
}

// python: integrate.warn_stiff (the same rule and text)
void build_stiff_warning(const char* what, double s, int32_t precision, std::vector<WarningItem>& out) {
    std::ostringstream os;
    if (precision == PRECISION_FAST && s > EVENT_RELATIVE_TOLERANCE) {
        os << what << ": stiff configurations, propagation error per base step = " << fmt_e(s, 1)
           << " in binary64 (precision='fast'), above the event tolerance " << fmt_e(EVENT_RELATIVE_TOLERANCE, 0)
           << ": event times and the switching sequence may be wrong; precision='required' propagates these "
              "configurations in the arithmetic they need (docs/reference.md, info['stiffness'])";
    } else if (s > STIFFNESS_WARNING_THRESHOLD) {
        os << what << ": stiff configurations, propagation error per base step = " << fmt_e(s, 1)
           << ": the relative error of the propagated state per base step in the arithmetic used (pwlsim.config: "
              "binary64 tables, tables from the exact resistor stamps or the precise flow; docs/reference.md, "
              "info['stiffness'])";
    } else {
        return;
    }
    out.push_back({"UserWarning", os.str()});
}

// ============================================================================
// Driven Orbit Internal State
// ============================================================================
std::shared_ptr<HeldQuantities> held_quantities(
    const ConservationGraph& graph, const std::vector<double>& x, const std::vector<double>& x_user, int32_t n,
    std::map<std::string, double>& report, std::vector<std::pair<std::string, std::vector<double>>>& fixed,
    bool& fixed_ready, bool at_value, const SymmetrySpec* sym,
    const std::vector<std::pair<std::string, std::vector<double>>>* orbit);

// the switching pattern of one map: its configurations in the order visited and the discrete state it starts
// from (python: periodic.pattern_signature)
struct PatternSig {
    std::vector<ConfigKey> pattern;
    std::vector<std::pair<int32_t, int32_t>> pss;
    std::vector<int32_t> gv;
    std::vector<EventId> sp;
    bool operator==(const PatternSig& o) const {
        return pattern == o.pattern && pss == o.pss && gv == o.gv && sp == o.sp;
    }
};

struct DrivenEval {
    RunOutput oo;
    std::vector<double> X_start; // n + npd
    std::vector<double> F;       // n + npd
    std::vector<double> X_end;   // n + npd
    std::vector<std::pair<int32_t, int32_t>> pss;
    std::vector<int32_t> gv0;
    ConfigKey key_next;
    std::vector<int32_t> gv_next;
    std::vector<PendingAction> pend_end; // shifted times (tp - (s + Tm)), optionally sym-permuted
    std::vector<EventId> sp0;
    std::vector<EventId> sp_next;
    std::vector<double> sc;      // n + npd (convergence test)
    std::vector<double> ms;      // n + npd: class scales of the globalisation measure
    std::vector<double> xm;      // tracked max n
    double r = 0.0;
    double r_held = 0.0;                    // residual component along the held quantities (not in r)
    bool has_J = false;
    Matrix J;
    std::shared_ptr<HeldQuantities> hold;   // conserved quantities held in the Newton steps of this orbit
    bool has_floquet = false;               // classify_orbit of this evaluation (once)
    FloquetSummary floquet;
    // the border log of the evaluated run (python oo['border_log']; the last evaluation keeps it)
    std::shared_ptr<std::vector<RunState::BorderEntry>> blog;
};

// the signature of one map for the border test (python: pattern, key, gates and pending actions at its end)
struct BorderSig {
    std::vector<ConfigKey> pattern;
    ConfigKey key;
    std::vector<int32_t> gv;
    std::vector<std::pair<int32_t, int32_t>> psn;
    bool operator==(const BorderSig& o) const {
        return pattern == o.pattern && key == o.key && gv == o.gv && psn == o.psn;
    }
};

struct DrivenCtx {
    const CompiledNet& net;
    ConfigurationCache& cache;
    const std::vector<TriggerDef>& triggers;
    const GateTiming& timing;
    const RunOptions& run_opts;
    const double* u_vec;
    StateScales& scales;
    RunState& run_state;
    IntervalState& interval_state;
    IntegrateStats& stats;
    const SymmetrySpec* sym = nullptr;
    const PeriodicOptions& popts;

    int32_t n = 0;
    double T = 0.0;
    double Tp = 0.0;
    double Tm = 0.0;
    bool use_exact = true;

    double s = 0.0;
    bool auto_origin = true;
    int32_t shifts = 0;

    int32_t cnt_fd = 0;
    int32_t cnt_ptc = 0;
    int32_t cnt_picard = 0;
    int32_t cnt_newton = 0;
    int32_t cnt_newton_fail = 0;
    int32_t cnt_transient = 0;
    int32_t cnt_struct = 0;

    int32_t eng_n = 0;
    std::string eng_last{};

    // conserved quantities (python periodic.solve_driven_orbit hold): value in the user's initial state
    std::vector<double> x_user{};
    std::map<std::string, double> held_vals{};

    std::vector<std::pair<std::string, std::vector<double>>> fixed_q{};
    bool fixed_ready = false;

    std::shared_ptr<HeldQuantities> make_hold(const RunOutput& oo, bool at_value) {
        return held_quantities(net.cgraph, oo.x_start, x_user, n, held_vals, fixed_q, fixed_ready, at_value, sym,
                               settled_on ? &orbit_q : nullptr);
    }

    // python periodic.solve_driven_orbit rehold: the held quantities of an evaluation and r of the
    // equations the bordered system solves (held_residual)
    void rehold(DrivenEval& ev) {
        ev.hold = make_hold(ev.oo, true);
        auto [r_, rh_] = held_residual(net, cache, ev.F, ev.sc, ev.hold.get(), ev.oo.key_start);
        ev.r = r_;
        ev.r_held = rh_;
    }

    // python periodic.global_residual: the period residual in the globalisation measure (scales s), held components
    // removed: RMS, or the largest distance of a held quantity if larger
    double global_residual(const DrivenEval& ev, const std::vector<double>& s) {
        if (ev.F.empty()) return 0.0;
        std::vector<double> Fr, Fp;
        double rg = 0.0;
        held_projection(net, cache, ev.F, s, ev.hold.get(), ev.oo.key_start, Fr, rg, Fp);
        double acc = 0.0;
        for (double v : Fr) acc += v * v;
        return std::max(std::sqrt(acc / static_cast<double>(Fr.size())), rg);
    }

    // class scales (python solve_driven_orbit classes): StateScales::kind_scale_vector, with half-wave symmetry
    // max(cs, |S| cs)
    std::vector<double> class_scales_sym() const {
        std::vector<double> cs;
        scales.kind_scale_vector(net, cs);
        if (sym && sym->active && n > 0) {
            std::vector<double> Scs(n, 0.0);
            for (int32_t i = 0; i < n; ++i) {
                const double* srow = sym->S.row(i);
                double acc = 0.0;
                for (int32_t j = 0; j < n; ++j) acc += std::abs(srow[j]) * cs[j];
                Scs[i] = std::max(cs[i], acc);
            }
            return Scs;
        }
        return cs;
    }

    // Newton from a settled switching pattern (python: periodic.SettledPattern)
    bool settle_mode = false;        // popts.settle
    bool gave_up = false;            // a settling phase ended without a repeat: no pattern control for this solve
    bool has_sig = false;            // the settled pattern is known
    PatternSig sig_settled{};
    bool settled_on = false;         // its quantities are held (orbit_q)
    std::vector<std::pair<std::string, std::vector<double>>> orbit_q{};
    int32_t cnt_settle = 0, cnt_resettle = 0;

    static PatternSig signature(const RunOutput& oo, const std::vector<std::pair<int32_t, int32_t>>& pss,
                                const std::vector<int32_t>& gv, const std::vector<EventId>& sp) {
        return PatternSig{oo.pattern, pss, gv, canon_suppressed(sp)};
    }

    void mark(const PatternSig& s_) {
        sig_settled = s_;
        has_sig = true;
        std::vector<ConfigKey> cfg = s_.pattern;
        std::sort(cfg.begin(), cfg.end(), [](const ConfigKey& a, const ConfigKey& b) { return a.vals < b.vals; });
        cfg.erase(std::unique(cfg.begin(), cfg.end()), cfg.end());
        orbit_q = conserved_quantities(net.cgraph, cfg, n, false);
        settled_on = true;
    }

    void unmark() {
        has_sig = false;
        settled_on = false;
        orbit_q.clear();
    }

    // plain maps until two consecutive ones have the same signature (prev: that of the map that ended in XX), at least
    // at_least, at most max(n_settle, at_least) and budget; returns the maps run
    int32_t settle(std::vector<double>& XX, bool& has_k, ConfigKey& kk, std::vector<int32_t>& gg,
                   std::vector<std::pair<int32_t, int32_t>>& pss, std::vector<EventId>& sp,
                   const PatternSig* prev_in, int32_t at_least, int32_t budget) {
        int32_t limit = std::max(popts.n_settle, at_least);
        if (budget >= 0) limit = std::min(limit, budget);
        bool has_prev = prev_in != nullptr;
        PatternSig prev = has_prev ? *prev_in : PatternSig{};
        int32_t k = 0;
        while (k < limit) {
            RunOutput oo;
            std::vector<double> Xs, Fx, Ft, Xe;
            bool has_Ft = false;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<PendingAction> pe;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<EventId> spn;
            run_map(XX, has_k ? &kk : nullptr, gg, pss, false, sp, oo, Xs, Fx, has_Ft, Ft, Xe, kn, gn, pe, psn, spn);
            ++cnt_settle;
            ++k;
            PatternSig sg = signature(oo, pss, gg, oo.suppress_start);
            XX = std::move(Xe);
            kk = std::move(kn);
            has_k = true;
            gg = std::move(gn);
            pss = std::move(psn);
            sp = canon_suppressed(std::move(spn));
            if (has_prev && sg == prev && k >= at_least) {
                mark(sg);
                break;
            }
            prev = std::move(sg);
            has_prev = true;
        }
        return k;
    }

    std::vector<double> shooting_scales_sym() const {
        auto sc = shooting_scales(net, scales, T);
        if (sym && sym->active && n > 0) {
            std::vector<double> Ssc(n, 0.0);
            for (int32_t i = 0; i < n; ++i) {
                const double* srow = sym->S.row(i);
                double acc = 0.0;
                for (int32_t j = 0; j < n; ++j) acc += std::abs(srow[j]) * sc[j];
                Ssc[i] = std::max(sc[i], acc);
            }
            return Ssc;
        }
        return sc;
    }

    void record_err(const PwlException& err) {
        if (err.info.status == PWL_ERR_EVENT_DENSITY) throw err;
        ++eng_n;
        eng_last = std::string(status_type_name(err.info.status)) + ": " + err.info.message.substr(0, 240);
    }

    std::tuple<ConfigKey, std::vector<int32_t>, std::vector<PendingAction>,
               std::vector<std::pair<int32_t, int32_t>>, std::vector<EventId>>
    advance(const RunOutput& oo) const {
        const double t_end = s + Tm;
        std::vector<int32_t> gvn = oo.gv;
        for (const auto& [gi, val] : timing.edges_at(t_end)) {
            if (gi >= 0 && gi < static_cast<int32_t>(gvn.size())) gvn[gi] = val;
        }
        std::vector<PendingAction> pe = oo.pending;
        for (auto& pa : pe) pa.t -= t_end;
        ConfigKey kk = oo.key;
        if (sym && sym->active) {
            std::vector<int32_t> gperm_v(gvn.size(), 0);
            for (size_t i = 0; i < sym->gperm.size() && i < gvn.size(); ++i) {
                gperm_v[i] = gvn[sym->gperm[i]];
            }
            gvn.swap(gperm_v);
            for (auto& pa : pe) pa.gate = sym->ginv[pa.gate];
            kk = sym->permute_key(net, kk);
        }
        std::vector<std::pair<int32_t, int32_t>> psn;
        psn.reserve(pe.size());
        for (const auto& pa : pe) psn.emplace_back(pa.gate, pa.value);
        return {std::move(kk), std::move(gvn), std::move(pe), std::move(psn),
                canon_suppressed(oo.suppress)};
    }

    // the switch positions of the configuration kk before the changes at the shooting origin: the part of the discrete state
    // there that the gate vector after them does not hold and that the triggers judged across them depend on (empty without
    // triggers; python: periodic.solve_driven_orbit left_levels)
    std::vector<int32_t> left_levels(const ConfigKey& kk) const {
        if (triggers.empty()) return {};
        return {kk.vals.begin(), kk.vals.begin() + net.nsw};
    }

    void run_map(const std::vector<double>& XX, const ConfigKey* kk_or_null,
                 const std::vector<int32_t>& gg, const std::vector<std::pair<int32_t, int32_t>>& pss,
                 bool jac_, const std::vector<EventId>& sp,
                 RunOutput& oo, std::vector<double>& Xs, std::vector<double>& Fx,
                 bool& has_Ft, std::vector<double>& Ft, std::vector<double>& Xe,
                 ConfigKey& kn, std::vector<int32_t>& gn, std::vector<PendingAction>& pe,
                 std::vector<std::pair<int32_t, int32_t>>& psn, std::vector<EventId>& spn) {
        std::vector<PendingAction> p0;
        p0.reserve(pss.size());
        for (size_t k = 0; k < pss.size(); ++k) {
            PendingAction pa;
            pa.t = s + XX[n + k];
            pa.gate = pss[k].first;
            pa.value = pss[k].second;
            p0.push_back(std::move(pa));
        }
        auto sp_sorted = canon_suppressed(sp);
        oo = run_core(net, cache, triggers, timing, run_opts, u_vec,
                      scales, run_state, interval_state, stats,
                      XX.data(), s, s + Tm, kk_or_null, jac_, nullptr,
                      gg.empty() ? nullptr : gg.data(), -1,
                      p0.empty() ? nullptr : &p0,
                      sp_sorted.empty() ? nullptr : &sp_sorted);
        std::tie(kn, gn, pe, psn, spn) = advance(oo);

        Fx.resize(n);
        if (!sym || !sym->active) {
            Fx = oo.dx;
        } else {
            const auto& bl = BlasLapack::instance();
            std::vector<double> Sdx(n, 0.0), Sxs(n, 0.0);
            if (n > 0) {
                bl.gemv(false, n, n, 1.0, sym->St.ptr(), oo.dx.data(), 0.0, Sdx.data());
                bl.gemv(false, n, n, 1.0, sym->St.ptr(), oo.x_start.data(), 0.0, Sxs.data());
            }
            for (int32_t i = 0; i < n; ++i) Fx[i] = Sdx[i] + (Sxs[i] - oo.x_start[i]);
        }

        Xs.resize(XX.size());
        std::copy(oo.x_start.begin(), oo.x_start.end(), Xs.begin());
        std::copy(XX.begin() + n, XX.end(), Xs.begin() + n);

        Xe.resize(n + pe.size());
        for (int32_t i = 0; i < n; ++i) Xe[i] = oo.x_start[i] + Fx[i];
        for (size_t k = 0; k < pe.size(); ++k) Xe[n + k] = pe[k].t;
        register_residual(Fx, oo.register_rounding, n);

        if (psn == pss && spn == canon_suppressed(oo.suppress_start) && gn == gg &&
            (!kk_or_null || left_levels(kn) == left_levels(*kk_or_null))) {
            has_Ft = true;
            Ft.resize(pe.size());
            for (size_t k = 0; k < pe.size(); ++k) Ft[k] = pe[k].t - XX[n + k];
        } else {
            has_Ft = false;
            Ft.clear();
        }
    }

    void plain_step(std::vector<double>& XX, bool& has_k, ConfigKey& kk,
                    std::vector<int32_t>& gg, std::vector<std::pair<int32_t, int32_t>>& pss,
                    std::vector<EventId>& sp) {
        RunOutput oo;
        std::vector<double> Xs, Fx, Ft, Xe;
        bool has_Ft = false;
        ConfigKey kn;
        std::vector<int32_t> gn;
        std::vector<PendingAction> pe;
        std::vector<std::pair<int32_t, int32_t>> psn;
        std::vector<EventId> spn;
        run_map(XX, has_k ? &kk : nullptr, gg, pss, false, sp,
                oo, Xs, Fx, has_Ft, Ft, Xe, kn, gn, pe, psn, spn);
        XX = std::move(Xe);
        kk = std::move(kn);
        has_k = true;
        gg = std::move(gn);
        pss = std::move(psn);
        sp = canon_suppressed(std::move(spn));
    }

    bool choose_origin(std::vector<double>& XX, bool& has_k, ConfigKey& kk,
                       std::vector<int32_t>& gg, std::vector<std::pair<int32_t, int32_t>>& pss,
                       std::vector<EventId>& sp) {
        double s0 = s;
        std::vector<PendingAction> p0;
        for (size_t k = 0; k < pss.size(); ++k) {
            p0.push_back({s0 + XX[n + k], pss[k].first, pss[k].second, false, {}});
        }
        double span = Tm;
        auto sp_sorted = canon_suppressed(sp);
        auto oo = run_core(net, cache, triggers, timing, run_opts, u_vec,
                           scales, run_state, interval_state, stats,
                           XX.data(), s0, s0 + 2.0 * span, has_k ? &kk : nullptr, false, nullptr,
                           gg.empty() ? nullptr : gg.data(), -1,
                           p0.empty() ? nullptr : &p0,
                           sp_sorted.empty() ? nullptr : &sp_sorted);
        std::vector<std::pair<double, double>> busy;
        for (const auto& [tf, tdue] : oo.delayed) {
            if (tdue - tf >= span) return false;
            double a_ = wrap_mod(tf - s0, span);
            double b_ = wrap_mod(tdue - s0, span);
            if (b_ >= a_) busy.emplace_back(a_, b_);
            else {
                busy.emplace_back(a_, span);
                busy.emplace_back(0.0, b_);
            }
        }
        std::sort(busy.begin(), busy.end());
        std::vector<std::pair<double, double>> merged;
        for (const auto& [a_, b_] : busy) {
            if (!merged.empty() && a_ <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, b_);
            } else {
                merged.emplace_back(a_, b_);
            }
        }
        auto dist_fn = [&](double t_) -> double {
            if (merged.empty()) return span;
            double d_ = INF;
            for (const auto& [a_, b_] : merged) {
                if (a_ <= t_ && t_ <= b_) return -1.0;
                d_ = std::min({d_, wrap_mod(a_ - t_, span), wrap_mod(t_ - b_, span)});
            }
            return d_;
        };
        std::set<int32_t> tg;
        for (const auto& tr : triggers) tg.insert(tr.gate);
        std::set<double> cand_set;
        for (const auto& ed : timing.edges) {
            if (tg.count(ed.gate)) cand_set.insert(wrap_mod(ed.t - s0, span));
        }
        for (const auto& [gi, _v] : timing.edges_at(0.0)) {
            if (tg.count(gi)) { cand_set.insert(wrap_mod(-s0, span)); break; }
        }
        double best_rel = -1.0, best_d = -1.0;
        for (double c_ : cand_set) {
            double d_ = dist_fn(c_);
            if (d_ > 4.0 * timing.tolerance && d_ > best_d) {
                best_d = d_;
                best_rel = c_;
            }
        }
        double rel = 0.0;
        if (best_d > 0.0) {
            rel = best_rel;
        } else if (!merged.empty()) {
            double best_gap = -1.0, best_ga = 0.0, best_gb = 0.0;
            for (size_t k = 0; k + 1 < merged.size(); ++k) {
                double gl = merged[k + 1].first - merged[k].second;
                if (gl > best_gap) { best_gap = gl; best_ga = merged[k].second; best_gb = merged[k + 1].first; }
            }
            double wrap_gap = merged[0].first + span - merged.back().second;
            if (wrap_gap > best_gap) { best_gap = wrap_gap; best_ga = merged.back().second; best_gb = merged[0].first + span; }
            if (best_gap <= 4.0 * timing.tolerance) return false;
            rel = wrap_mod(0.5 * (best_ga + best_gb), span);
        } else {
            return false;
        }
        if (rel == 0.0) return false;

        double s_new = s0 + rel;
        auto o2 = run_core(net, cache, triggers, timing, run_opts, u_vec,
                           scales, run_state, interval_state, stats,
                           XX.data(), s0, s_new, has_k ? &kk : nullptr, false, nullptr,
                           gg.empty() ? nullptr : gg.data(), -1,
                           p0.empty() ? nullptr : &p0,
                           sp_sorted.empty() ? nullptr : &sp_sorted);
        std::vector<int32_t> gvn = o2.gv;
        for (const auto& [gi, val] : timing.edges_at(s_new)) {
            if (gi >= 0 && gi < static_cast<int32_t>(gvn.size())) gvn[gi] = val;
        }
        std::vector<std::pair<int32_t, int32_t>> new_pss;
        XX = o2.x;
        for (const auto& pa : o2.pending) {
            XX.push_back(pa.t - s_new);
            new_pss.emplace_back(pa.gate, pa.value);
        }
        s = wrap_mod(s_new, Tp);
        ++shifts;
        kk = std::move(o2.key);
        has_k = true;
        gg = std::move(gvn);
        pss = std::move(new_pss);
        sp = canon_suppressed(std::move(o2.suppress));
        return true;
    }

    DrivenEval evaluate(std::vector<double> XX, bool has_k, ConfigKey kk,
                        std::vector<int32_t> gg, std::vector<std::pair<int32_t, int32_t>> pss,
                        std::vector<EventId> sp) {
        std::vector<DiscreteSig> seq;
        DrivenEval ev;
        for (int32_t step_i = 0; step_i < 40; ++step_i) {
            if (step_i == 8 && auto_origin && shifts < 4) {
                if (choose_origin(XX, has_k, kk, gg, pss, sp)) seq.clear();
            }
            scales.maximum.resize(n);
            for (int32_t i = 0; i < n; ++i) scales.maximum[i] = std::abs(XX[i]);

            RunOutput oo;
            std::vector<double> Xs, Fx, Ft, Xe;
            bool has_Ft = false;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<PendingAction> pe;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<EventId> spn;
            // python evaluate_driven_return: with exact sensitivities the evaluated run records its border log
            std::shared_ptr<std::vector<RunState::BorderEntry>> log;
            if (use_exact) {
                log = std::make_shared<std::vector<RunState::BorderEntry>>();
                run_state.border_log = log.get();
            }
            try {
                run_map(XX, has_k ? &kk : nullptr, gg, pss, use_exact, sp,
                        oo, Xs, Fx, has_Ft, Ft, Xe, kn, gn, pe, psn, spn);
            } catch (...) {
                run_state.border_log = nullptr;
                throw;
            }
            run_state.border_log = nullptr;
            sp = canon_suppressed(oo.suppress_start);
            if (!has_k && !triggers.empty() && !timing.edges_at(s).empty()) {
                // a start without the configuration before the edges at the origin: the end of the run gives it, the state
                // being kept (python: evaluate_driven_return)
                kk = std::move(kn);
                has_k = true;
                continue;
            }
            if (has_Ft) {
                if (log && !log->empty()) {
                    // one evaluation at a time keeps its log
                    if (auto last = logged_.lock()) std::vector<RunState::BorderEntry>().swap(*last);
                    logged_ = log;
                    ev.blog = std::move(log);
                }
                for (int32_t i = 0; i < n; ++i) {
                    scales.maximum[i] = std::max(scales.maximum[i], std::abs(oo.x[i]));
                }
                ev.oo = std::move(oo);
                ev.X_start = std::move(Xs);
                ev.F.reserve(n + Ft.size());
                ev.F.insert(ev.F.end(), Fx.begin(), Fx.end());
                ev.F.insert(ev.F.end(), Ft.begin(), Ft.end());
                ev.X_end = std::move(Xe);
                ev.pss = std::move(pss);
                ev.gv0 = std::move(gg);
                ev.key_next = std::move(kn);
                ev.gv_next = std::move(gn);
                ev.pend_end = std::move(pe);
                ev.sp0 = canon_suppressed(std::move(sp));
                ev.sp_next = std::move(spn);
                ev.sc = shooting_scales_sym();
                for (size_t k = 0; k < ev.pss.size(); ++k) ev.sc.push_back(T);
                ev.ms = class_scales_sym();
                for (size_t k = 0; k < ev.pss.size(); ++k) ev.ms.push_back(T);
                ev.xm = scales.maximum;
                ev.has_J = false;
                rehold(ev);
                return ev;
            }
            ++cnt_struct;
            seq.push_back({pss, gg, canon_suppressed(sp)});
            XX = std::move(Xe);
            kk = std::move(kn);
            has_k = true;
            gg = std::move(gn);
            pss = std::move(psn);
            sp = canon_suppressed(std::move(spn));
        }
        seq.push_back({pss, gg, canon_suppressed(sp)});
        auto err = make_structure_error(net, triggers, T, "at the end of the period", seq, 40, true, s);
        if ((!sym || !sym->active) && err.cycle >= 2) {
            err.subharmonic = err.cycle * popts.nper;
            err.message += "; the attracting period-" + std::to_string(err.subharmonic) +
                           " pattern itself: steady_state(nper=" + std::to_string(err.subharmonic) + ")";
        }
        throw PwlException(std::move(err));
    }

    // the configuration before the edges at the origin the run oo was given: every further run of its evaluation starts
    // from it
    static const ConfigKey* given_key(const RunOutput& oo) { return oo.has_key0 ? &oo.key0 : nullptr; }

    Matrix fd_jac(const DrivenEval& oo) {
        const auto& XX = oo.X_start;
        const int32_t N_ = static_cast<int32_t>(XX.size());
        Matrix J = Matrix::eye(N_);
        scales.maximum = oo.xm;
        for (int32_t j = 0; j < N_; ++j) {
            double dxj = 1e-7 * oo.sc[j];
            auto Xp = XX;
            Xp[j] += dxj;
            RunOutput op;
            std::vector<double> Xs, Fx, Ft, Xe;
            bool has_Ft = false;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<PendingAction> pe;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<EventId> spn;
            run_map(Xp, given_key(oo.oo), oo.gv0, oo.pss, false, oo.sp0,
                    op, Xs, Fx, has_Ft, Ft, Xe, kn, gn, pe, psn, spn);
            if (!has_Ft) Ft.assign(N_ - n, 0.0);
            for (int32_t i = 0; i < n; ++i) {
                double Fpi = Fx[i] + (op.x_start[i] - Xp[i]);
                J(i, j) += (Fpi - oo.F[i]) / dxj;
            }
            for (int32_t i = n; i < N_; ++i) {
                J(i, j) += (Ft[i - n] - oo.F[i]) / dxj;
            }
        }
        return J;
    }

    const Matrix& ensure_jac(DrivenEval& oo) {
        if (oo.has_J) return oo.J;
        const int32_t npd = static_cast<int32_t>(oo.pss.size());
        bool pend_grad_ok = true;
        for (const auto& pa : oo.pend_end) {
            if (!pa.has_dtdx || static_cast<int32_t>(pa.dtdx.size()) != n + npd) {
                pend_grad_ok = false;
                break;
            }
        }
        // a kink (jac_nonsmooth: simultaneous transitions whose orders disagree) keeps the exact sensitivity
        // of the realized order (python: periodic.driven_map_jacobian); differences only where none exists (jac_bad)
        bool good = use_exact && !oo.oo.jac_bad && pend_grad_ok;
        if (good) {
            const int32_t N_ = n + npd;
            oo.J.resize(N_, N_);
            if (sym && sym->active) {
                if (n > 0) {
                    const auto& bl = BlasLapack::instance();
                    // St (n x n) @ Jz[:n, :N_] (n x N_)
                    bl.gemm(false, false, n, N_, n, 1.0, sym->St.ptr(), n,
                            oo.oo.Jz.ptr(), oo.oo.Jz.cols, 0.0, oo.J.ptr(), N_);
                }
            } else {
                for (int32_t r = 0; r < n; ++r) {
                    std::memcpy(oo.J.row(r), oo.oo.Jz.row(r), static_cast<size_t>(N_) * sizeof(double));
                }
            }
            for (int32_t k = 0; k < npd; ++k) {
                std::memcpy(oo.J.row(n + k), oo.pend_end[k].dtdx.data(), static_cast<size_t>(N_) * sizeof(double));
            }
        } else {
            oo.J = fd_jac(oo);
            ++cnt_fd;
        }
        oo.has_J = true;
        return oo.J;
    }

    // T max_config |M| max_t |z| measures the drive of each continuous state over the period.
    std::vector<double> motion_scales(const DrivenEval& ev) const {
        auto sc = ev.sc;
        std::vector<double> peak(ev.oo.z), drive(n, 0.0);
        for (auto& x : peak) x = std::abs(x);
        for (int i = 0; i < n; ++i) peak[i] = std::max(peak[i], ev.xm[i]);
        for (const auto& key : ev.oo.pattern) {
            auto a = cache.lookup(key);
            for (int i = 0; i < n; ++i) {
                double rate = 0.;
                for (int k = 0; k < net.N; ++k) rate += std::abs(a->M_top(i,k)) * peak[k];
                drive[i] = std::max(drive[i], rate);
            }
        }
        for (int i = 0; i < n; ++i)
            if (drive[i] > 0.) sc[i] = std::min(sc[i], Tm * drive[i]);
        return sc;
    }

    bool motion_closed(const DrivenEval& ev) const {
        return held_residual(net, cache, ev.F, motion_scales(ev), ev.hold.get(), ev.oo.key_start).first <= popts.tol;
    }

    // at: the trial whose residual F is (simplified correction of the line search): its conserved values
    // the neutral drift of oo's own residual (at null) beyond rounding goes to *drift_out (python correction)
    std::pair<std::vector<double>, double> correction(const DrivenEval& oo, const Matrix& J, const std::vector<double>& F,
                                                      const DrivenEval* at = nullptr, double* drift_out = nullptr) const {
        double drift = 0.0;
        const int32_t products = std::max<int32_t>(1, static_cast<int32_t>(std::lround(timing.period / cache.options().h_base)));
        std::vector<double> components;
        auto dxn = newton_correction(net, cache, J, F, oo.oo.key_start, false, 0.0, oo.sc,
                                     (at ? at : &oo)->hold.get(), products, &drift, &components);
        if (drift_out) {
            if (drift > 0.) {
                const auto scale = motion_scales(oo);
                for (size_t i = 0; i < components.size(); ++i)
                    drift = std::max(drift, std::abs(components[i]) * (oo.sc[i] / scale[i]));
            }
            const double bound = std::max(HELD_ROUNDING_FACTOR * oo.oo.stiffness_span,
                                          static_cast<double>(products) * std::numeric_limits<double>::epsilon());
            *drift_out = drift > bound ? drift : 0.0;
        }
        double mx = 0.0;
        for (size_t i = 0; i < dxn.size(); ++i) mx = std::max(mx, std::abs(dxn[i]) / oo.sc[i]);
        return {std::move(dxn), mx};
    }

    struct SubharmRes {
        bool found = false;
        int32_t p = 0;
        double residual = 0.0;
        int32_t len = 0;
    };

    // period-end states of plain maps: state, pending actions, gates (python: seq entries)
    struct PatternEntry {
        std::vector<double> x;
        std::vector<std::pair<int32_t, int32_t>> pss;
        std::vector<int32_t> gv;
    };

    // python periodic.steady_drift: the period-end states of an evolution block advance by one increment per period
    // (every scaled increment within 1/10 of the last one's largest component, same gates, at least two increments)
    bool steady_drift(const std::vector<PatternEntry>& seq, const std::vector<double>& sc_) const {
        if (seq.size() < 3) return false;
        for (const auto& s : seq) {
            if (s.gv != seq.back().gv) return false;
        }
        const size_t m = seq.back().x.size();
        std::vector<double> last(m);
        double big = 0.0;
        for (size_t i = 0; i < m; ++i) {
            last[i] = (seq.back().x[i] - seq[seq.size() - 2].x[i]) / sc_[i];
            big = std::max(big, std::abs(last[i]));
        }
        if (!(big > 0.0)) return false;
        for (size_t k = 1; k < seq.size(); ++k) {
            for (size_t i = 0; i < m; ++i) {
                if (std::abs((seq[k].x[i] - seq[k - 1].x[i]) / sc_[i] - last[i]) > 0.1 * big) return false;
            }
        }
        return true;
    }

    // python periodic.pattern_distance
    double pattern_distance(const std::vector<PatternEntry>& seq, int32_t pp, const std::vector<double>& sc_,
                            bool whole = false) const {
        if (static_cast<size_t>(2 * pp) > seq.size()) return INF;
        const int32_t count = whole ? static_cast<int32_t>(seq.size()) - pp : pp;
        double d_ = 0.0;
        for (int32_t i = 0; i < count; ++i) {
            const auto& A = seq[seq.size() - 1 - i];
            const auto& B = seq[seq.size() - 1 - i - pp];
            if (A.pss != B.pss || A.gv != B.gv) return INF;
            for (int32_t c = 0; c < n; ++c) d_ = std::max(d_, std::abs(A.x[c] - B.x[c]) / sc_[c]);
        }
        return d_;
    }

    // python periodic.period_pattern: the period-p pattern (p = 2..8 maps) the sequence has settled to
    SubharmRes period_pattern(const std::vector<PatternEntry>& seq, const std::vector<double>& sc_,
                             bool evolving = false) const {
        const double d1 = pattern_distance(seq, 1, sc_);
        for (int32_t pp = 2; pp <= 8; ++pp) {
            if (static_cast<size_t>(2 * pp) > seq.size()) break;
            // Closure on the last cycle, phase separation over the full block during evolution.
            const double dp = pattern_distance(seq, pp, sc_);
            // python periodic.pattern_resolution: tol, at least the rounding of the composed map
            const double res_ = std::max(popts.tol, static_cast<double>(products()) *
                                                        std::numeric_limits<double>::epsilon());
            if (dp <= std::max(1e3 * popts.tol, 1e-4)) {
                const double spread = evolving ? pattern_distance(seq, pp, sc_, true) : dp;
                if (d1 > 100.0 * std::max(spread, res_))
                    return {true, pp, dp, static_cast<int32_t>(seq.size())};
            }
        }
        return {};
    }

    SubharmRes diagnose_subharmonic(const DrivenEval* oo_or_null) {
        if (!popts.diagnose_subharmonics || (sym && sym->active)) return {};
        std::vector<PatternEntry> seq;
        std::vector<double> sc_;
        try {
            std::vector<double> XX;
            bool has_k = false;
            ConfigKey kk;
            std::vector<int32_t> gg;
            std::vector<std::pair<int32_t, int32_t>> pss;
            std::vector<EventId> sp;
            if (!oo_or_null) {
                XX = net.x0_default;
                for (const auto& p : popts.pending0) { XX.push_back(p.t); pss.emplace_back(p.gate, p.value); }
                has_k = popts.has_key0;
                if (has_k) kk = popts.key0;
                gg = popts.has_gv0 ? popts.gv0 : ((s != 0.0) ? timing.gates_at(s) : timing.initial);
                sp = canon_suppressed(popts.suppress0);
                sc_ = shooting_scales_sym();
            } else {
                XX = oo_or_null->X_end;
                has_k = true;
                kk = oo_or_null->key_next;
                gg = oo_or_null->gv_next;
                for (const auto& pa : oo_or_null->pend_end) pss.emplace_back(pa.gate, pa.value);
                sp = oo_or_null->sp_next;
                sc_.assign(oo_or_null->sc.begin(), oo_or_null->sc.begin() + n);
            }
            for (int32_t j = 0; j < 48; ++j) {
                plain_step(XX, has_k, kk, gg, pss, sp);
                seq.push_back({std::vector<double>(XX.begin(), XX.begin() + n), pss, gg});
                if (j == 23) {
                    double md = INF;
                    for (int32_t pp = 2; pp <= 8; ++pp) md = std::min(md, pattern_distance(seq, pp, sc_));
                    if (md > 1e-2) return {};
                }
            }
            auto sc2 = shooting_scales_sym();
            for (int32_t i = 0; i < n; ++i) sc_[i] = std::max(sc_[i], sc2[i]);
            auto pp = period_pattern(seq, sc_);
            if (pp.found) pp.p *= popts.nper;
            return pp;
        } catch (const PwlException&) {
            return {};
        }
        return {};
    }

    int32_t products() const {
        return std::max<int32_t>(1, static_cast<int32_t>(std::lround(timing.period / cache.options().h_base)));
    }

    // python solve_driven_orbit probe: signature and Jacobian of the map at XX from the discrete start of oo; the run
    // does not move the running state maxima of the solve
    BorderProbe<BorderSig> probe_map(const DrivenEval& oo, const std::vector<double>& XX, bool jac_) {
        timers::Scoped tm_(timers::SS_BORDER_PROBE);
        BorderProbe<BorderSig> out;
        const std::vector<double> saved = scales.maximum;
        RunOutput op;
        std::vector<double> Xs, Fx, Ft, Xe;
        bool has_Ft = false;
        ConfigKey kn;
        std::vector<int32_t> gn;
        std::vector<PendingAction> pe;
        std::vector<std::pair<int32_t, int32_t>> psn;
        std::vector<EventId> spn;
        try {
            run_map(XX, given_key(oo.oo), oo.gv0, oo.pss, jac_, oo.sp0, op, Xs, Fx, has_Ft, Ft, Xe, kn, gn, pe, psn,
                    spn);
        } catch (const PwlException& err) {
            scales.maximum = saved;
            if (err.info.status == PWL_ERR_EVENT_DENSITY) throw;
            return out;
        }
        scales.maximum = saved;
        out.ok = true;
        out.sig = BorderSig{op.pattern, kn, gn, psn};
        {
            // the image of XX under the map (its residual added back, as fd_jac)
            const size_t NX = XX.size();
            out.G = XX;
            for (int32_t i = 0; i < n; ++i) out.G[i] += Fx[i] + (op.x_start[i] - XX[i]);
            for (size_t i = static_cast<size_t>(n); i < NX; ++i) out.G[i] += has_Ft ? Ft[i - n] : 0.0;
            out.has_G = true;
        }
        bool grads = true;
        for (const auto& pa : pe) {
            if (!pa.has_dtdx || pa.dtdx.size() != XX.size()) grads = false;
        }
        if (!jac_ || op.jac_bad || !has_Ft || !grads) return out;
        const int32_t N_ = static_cast<int32_t>(XX.size());
        out.J.resize(N_, N_);
        if (sym && sym->active) {
            if (n > 0) {
                BlasLapack::instance().gemm(false, false, n, N_, n, 1.0, sym->St.ptr(), n, op.Jz.ptr(), op.Jz.cols, 0.0,
                                            out.J.ptr(), N_);
            }
        } else {
            for (int32_t r = 0; r < n; ++r) std::memcpy(out.J.row(r), op.Jz.row(r), static_cast<size_t>(N_) * sizeof(double));
        }
        for (size_t k = 0; k < pe.size(); ++k) {
            std::memcpy(out.J.row(n + static_cast<int32_t>(k)), pe[k].dtdx.data(), static_cast<size_t>(N_) * sizeof(double));
        }
        out.has_J = true;
        return out;
    }

    // python solve_driven_orbit stability: classify_orbit of the evaluation (once per evaluation)
    FloquetSummary stability(DrivenEval& oo) {
        if (oo.has_floquet) return oo.floquet;
        timers::Scoped tm_(timers::SS_CLASSIFY);
        const int64_t runs0 = stats.n_runs;
        const bool half = sym && sym->active;
        auto report = [&](const Matrix& J_) {
            return floquet_summary(J_, oo.sc, products(), half, oo.hold.get());
        };
        bool exact = use_exact && !oo.oo.jac_bad;
        for (const auto& pa : oo.pend_end) {
            if (!pa.has_dtdx || static_cast<int32_t>(pa.dtdx.size()) != n + static_cast<int32_t>(oo.pss.size())) {
                exact = false;
            }
        }
        const Matrix& J0 = ensure_jac(oo);
        std::vector<std::pair<int32_t, int32_t>> ps0;
        for (const auto& pa : oo.pend_end) ps0.emplace_back(pa.gate, pa.value);
        const BorderSig sig0{oo.oo.pattern, oo.key_next, oo.gv_next, ps0};
        auto a = cache.lookup(oo.oo.key_start);
        std::vector<double> z0(oo.oo.z);
        for (int32_t i = 0; i < n; ++i) z0[i] = oo.X_start[i];
        std::vector<char> fixed(static_cast<size_t>(n), 0);
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(net.x_kind_code.size()); ++i) {
            fixed[i] = net.x_kind_code[i] == 6 ? 1 : 0;      // generator states
        }
        const std::vector<char> generators = fixed;
        std::vector<std::pair<double, std::vector<double>>> rest_guards;
        const Matrix* cons = start_rows(*a, z0, n, fixed, &rest_guards);
        tracking_margins(net, *a, z0, n, timing.tolerance, rest_guards);
        const Matrix* held = (oo.hold && oo.hold->C.rows > 0) ? &oo.hold->C : nullptr;
        // python stability: the borders near the orbit from its own record: the evaluated run's border log, else one
        // run with it
        std::vector<RunState::BorderEntry> blog;
        bool have_log = false;
        if (oo.blog && !oo.blog->empty()) {
            blog.swap(*oo.blog);
            oo.blog.reset();
            have_log = true;
        } else {
            timers::Scoped tm_b(timers::SS_BORDER_LOG);
            const std::vector<double> saved = scales.maximum;
            run_state.border_log = &blog;
            try {
                RunOutput op;
                std::vector<double> Xs, Fx, Ft, Xe;
                bool has_Ft = false;
                ConfigKey kn;
                std::vector<int32_t> gn;
                std::vector<PendingAction> pe;
                std::vector<std::pair<int32_t, int32_t>> psn;
                std::vector<EventId> spn;
                run_map(oo.X_start, given_key(oo.oo), oo.gv0, oo.pss, true, oo.sp0, op, Xs, Fx, has_Ft, Ft, Xe, kn, gn,
                        pe, psn, spn);
                have_log = true;
            } catch (const PwlException& err) {
                run_state.border_log = nullptr;
                scales.maximum = saved;
                if (err.info.status == PWL_ERR_EVENT_DENSITY) throw;
            }
            run_state.border_log = nullptr;
            scales.maximum = saved;
        }
        std::vector<BorderCandidate> cands;
        bool use_cands = false;
        if (have_log && !blog.empty()) {
            double t_end = -INF;
            for (const auto& e : blog) if (e.kind == 3) t_end = std::max(t_end, e.t);
            if (t_end > -INF) {
                cands = border_candidates_at_start(rest_guards, n, oo.sc, generators);
                std::vector<BorderCandidate> rec = border_candidates(blog, n, oo.sc, BORDER_PROBE_TOLERANCES * popts.tol,
                                                                     t_end);
                for (auto& c_ : rec) cands.push_back(std::move(c_));
                std::stable_sort(cands.begin(), cands.end(),
                                 [](const BorderCandidate& p, const BorderCandidate& q) { return p.dist < q.dist; });
                cnt_border_candidates += static_cast<int64_t>(cands.size());
                cnt_border_screened += screen_border_candidates(blog, cands, n, oo.sc, BORDER_PROBE_TOLERANCES * popts.tol);
                use_cands = true;
            }
        }
        oo.floquet = classify_orbit(J0, exact, oo.oo.jac_nonsmooth, sig0, oo.X_start, n, oo.sc, popts.tol, report,
                                    [&](const std::vector<double>& XX, bool j_) { return probe_map(oo, XX, j_); },
                                    cons, held, fixed, use_cands ? &cands : nullptr);
        oo.has_floquet = true;
        cnt_classify_runs += stats.n_runs - runs0;
        return oo.floquet;
    }

    // ---- the orbit search (python periodic: driven_newton_trial, polish_step, local_newton, escape_start,
    // evolve_orbit)
    std::weak_ptr<std::vector<RunState::BorderEntry>> logged_;   // the evaluation log kept (evaluate)
    int32_t cnt_evolve = 0, cnt_local = 0, cnt_local_steps = 0, search_met = 0, search_grazing = 0;
    int64_t cnt_classify_runs = 0, cnt_border_candidates = 0, cnt_border_screened = 0;
    std::vector<std::vector<double>> search_grazing_orbits{};

    struct TrialOut {
        double lam = 1.0;
        bool ok = false;
        DrivenEval acc;
        std::vector<double> dxbar;
    };

    // one Newton step with affine covariant damping (restricted monotonicity theta <= 1 - lam / 4 of the simplified
    // correction in the measure s; lam -> min(lam / 2, 1 / h)); local: the full step only, theta <= 1/2
    TrialOut newton_trial(DrivenEval& o, const std::vector<double>& X, const std::vector<double>& dxN,
                          const std::vector<double>& s, double lam0, bool local) {
        TrialOut out;
        const double nN = wnorm(dxN, s);
        // a null correction (J - I singular with the residual outside its range) cannot reduce the residual
        if (!(nN > 0.0)) return out;
        const Matrix& J = ensure_jac(o);
        double lam = local ? 1.0 : std::max(std::min(1.0, lam0), NEWTON_LAMBDA_MIN);
        const int32_t trials = local ? 1 : NEWTON_TRIALS;
        for (int32_t t = 0; t < trials; ++t) {
            DrivenEval ot;
            try {
                auto Xtry = X;
                for (size_t i = 0; i < Xtry.size(); ++i) Xtry[i] += lam * dxN[i];
                ot = evaluate(Xtry, true, o.key_next, o.gv0, o.pss, o.sp0);
                if (ot.F.size() != o.F.size()) throw PwlException(PWL_ERR_PWL, "structure change");
            } catch (const PwlException& err) {
                record_err(err);
                lam *= 0.5;
                if (lam < NEWTON_LAMBDA_MIN) break;
                continue;
            }
            auto cr = correction(o, J, ot.F, &ot);
            std::vector<double>& dxs = cr.first;
            const double theta = wnorm(dxs, s) / nN;
            if (theta <= (local ? LOCAL_CONTRACTION : 1.0 - 0.25 * lam)) {
                out.lam = lam;
                out.ok = true;
                out.acc = std::move(ot);
                out.dxbar = std::move(dxs);
                return out;
            }
            const double h = 2.0 * wnorm_diff(dxs, 1.0, dxN, -(1.0 - lam), s) / (lam * lam * nN);
            lam = (h > 0.0) ? std::min(0.5 * lam, 1.0 / h) : 0.5 * lam;
            if (lam < NEWTON_LAMBDA_MIN) break;
        }
        out.lam = lam;
        return out;
    }

    // one more full Newton step from a converged iterate when the correction is above 1e-3 tol: taken when the new
    // iterate passes the convergence test and its correction is not larger in the measure (scales s); with held
    // pattern quantities not when its switching pattern differs from that of the iterate it polishes
    void polish_step(std::vector<double>& X, DrivenEval& o, const std::vector<double>& dxN, double& eN,
                     const std::vector<double>& s, std::vector<double>& hist, std::vector<double>& ehist,
                     std::vector<std::string>& modes) {
        if (!(eN > 1e-3 * popts.tol)) return;
        // the trial keeps its own border log beside the iterate's: a rejected trial leaves the iterate its log
        logged_.reset();
        struct KeepLog {
            DrivenCtx& c;
            DrivenEval& o;
            ~KeepLog() {
                if (o.blog) c.logged_ = o.blog;
            }
        } keep{*this, o};
        try {
            auto Xtry = X;
            for (size_t i = 0; i < Xtry.size(); ++i) Xtry[i] += dxN[i];
            auto ot = evaluate(Xtry, true, o.key_next, o.gv0, o.pss, o.sp0);
            const Matrix& Jt = ensure_jac(ot);
            double drift_t = 0.0;
            auto [dxt, et] = correction(ot, Jt, ot.F, nullptr, &drift_t);
            const bool same = !settled_on ||
                              signature(ot.oo, ot.pss, ot.gv0, ot.sp0) == signature(o.oo, o.pss, o.gv0, o.sp0);
            if (ot.F.size() == o.F.size() && ot.r <= popts.tol && et <= popts.tol && !(drift_t > 0.0) &&
                wnorm(dxt, s) <= wnorm(dxN, s) && same) {
                X = ot.X_start;
                o = std::move(ot);
                hist.push_back(o.r);
                ehist.push_back(et);
                modes.push_back("polish");
                eN = et;
            }
        } catch (const PwlException& err) {
            record_err(err);
        }
    }

    // Newton from the evaluated iterate with full steps only, each contracting the correction by LOCAL_CONTRACTION;
    // the convergence test and polish of the main iteration; false when a step does not contract, raises, changes
    // the structure, or the residual drifts along a neutral direction
    bool local_newton(DrivenEval o, std::vector<double>& X_out, DrivenEval& o_out, double& eN_out,
                      std::vector<double>& hist, std::vector<double>& ehist, std::vector<std::string>& modes) {
        ++cnt_local;
        timers::Scoped tm_(timers::SS_LOCAL);
        std::vector<double> X = o.X_start;
        for (int32_t k = 0; k < std::max(1, popts.max_iter); ++k) {
            const Matrix& J = ensure_jac(o);
            double drift = 0.0;
            auto [dxN, eN] = correction(o, J, o.F, nullptr, &drift);
            hist.push_back(o.r);
            ehist.push_back(eN);
            modes.push_back("local");
            if (drift > 0.0) return false;
            const auto s = measure_scales(o.ms, dxN);
            if (o.r <= popts.tol && eN <= popts.tol) {
                double e_ = eN;
                polish_step(X, o, dxN, e_, s, hist, ehist, modes);
                X_out = X;
                o_out = std::move(o);
                eN_out = e_;
                return true;
            }
            auto tr = newton_trial(o, X, dxN, s, 1.0, true);
            if (!tr.ok) {
                // python local_newton: the residual meets tol and the full step no longer contracts: the iterate is the
                // orbit to the resolution of the map
                if (o.r <= popts.tol && motion_closed(o)) {
                    X_out = X;
                    o_out = std::move(o);
                    eN_out = eN;
                    return true;
                }
                return false;
            }
            ++cnt_local_steps;
            X = tr.acc.X_start;
            o = std::move(tr.acc);
        }
        return false;
    }

    // python periodic.escape_start: X + side ESCAPE_DISPLACEMENT d, d the unstable direction (eigenvector of the
    // largest multiplier, real part after the phase that makes its largest measure component real positive), unit in
    // the measure; side towards X_seed (+1 when orthogonal)
    std::vector<double> escape_start(DrivenEval& o, const std::vector<double>& X, const std::vector<double>& X_seed,
                                     int32_t& side, const Matrix* J_side = nullptr) {
        const Matrix& J = J_side ? *J_side : ensure_jac(o);
        const int32_t N_ = J.rows;
        std::vector<double> s = o.ms;
        for (auto& v : s) if (!(v > 0.0)) v = 1.0;
        Matrix Jm(N_, N_);
        for (int32_t i = 0; i < N_; ++i) {
            for (int32_t c = 0; c < N_; ++c) Jm(i, c) = J(i, c) * (s[c] / s[i]);
        }
        Matrix Q;
        const bool defl = o.hold && o.hold->C.rows > 0;
        if (defl) Jm = deflate_held(Jm, o.hold->C, s, Q);
        const int32_t m = Jm.rows;
        std::vector<std::complex<double>> mu;
        Matrix VR;
        if (!BlasLapack::instance().eig(Jm, mu, VR)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "steady state: eigen-decomposition of the monodromy failed");
        }
        int32_t k = 0;
        for (int32_t i = 1; i < m; ++i) if (std::abs(mu[i]) > std::abs(mu[k])) k = i;
        std::vector<std::complex<double>> w(m);
        for (int32_t i = 0; i < m; ++i) {
            if (mu[k].imag() > 0.0) w[i] = {VR(i, k), VR(i, k + 1)};
            else if (mu[k].imag() < 0.0) w[i] = {VR(i, k - 1), -VR(i, k)};
            else w[i] = {VR(i, k), 0.0};
        }
        std::vector<std::complex<double>> u(N_, {0.0, 0.0});
        for (int32_t i = 0; i < N_; ++i) {
            if (defl) {
                for (int32_t c = 0; c < m; ++c) u[i] += Q(i, c) * w[c];
            } else {
                u[i] = w[i];
            }
        }
        int32_t j = 0;
        for (int32_t i = 1; i < N_; ++i) if (std::abs(u[i]) > std::abs(u[j])) j = i;
        const std::complex<double> ph = std::conj(u[j]) / std::abs(u[j]);
        std::vector<double> du(N_);
        double nrm = 0.0, dot = 0.0;
        for (int32_t i = 0; i < N_; ++i) {
            du[i] = (u[i] * ph).real();
            nrm += du[i] * du[i];
        }
        nrm = std::sqrt(nrm / static_cast<double>(N_));
        for (int32_t i = 0; i < N_; ++i) {
            du[i] /= nrm;
            dot += (X_seed[i] - X[i]) / s[i] * du[i];
        }
        side = (dot < 0.0) ? -1 : 1;
        std::vector<double> Xd(X);
        for (int32_t i = 0; i < N_; ++i) Xd[i] += side * ESCAPE_DISPLACEMENT * s[i] * du[i];
        return Xd;
    }

    // python periodic.aperiodic_note: (kind 'drift' | 'aperiodic', text) the evidence of an evolution that settles on
    // no periodic pattern within its budget
    std::pair<std::string, std::string> aperiodic_note(const std::vector<PatternEntry>& seq,
                                                       const DrivenEval* last) const {
        if (seq.size() < 4 || last == nullptr || n == 0) return {"aperiodic", ""};
        const size_t L = seq.size();
        if (steady_drift(seq, last->sc)) {
            std::vector<double> d(n);
            for (int32_t i = 0; i < n; ++i) d[i] = (seq[L - 1].x[i] - seq[L - 2].x[i]) / last->sc[i];
            std::vector<int32_t> ord(n);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(),
                             [&](int32_t a, int32_t b) { return std::abs(d[a]) > std::abs(d[b]); });
            if (ord.size() > 4) ord.resize(4);
            std::ostringstream os;
            os << "; nearly constant drift over the final block, largest scaled increments: ";
            for (size_t k = 0; k < ord.size(); ++k) os << (k ? ", " : "") << net.x_names[ord[k]] << " " << fmt_e(d[ord[k]], 2);
            return {"drift", os.str()};
        }
        double spread = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            double lo = INF, hi = -INF;
            for (const auto& s : seq) {
                lo = std::min(lo, s.x[i] / last->sc[i]);
                hi = std::max(hi, s.x[i] / last->sc[i]);
            }
            spread = std::max(spread, hi - lo);
        }
        int32_t kb = 1;
        double db = INF, d1 = INF;
        for (int32_t k = 1; k <= 8 && static_cast<size_t>(2 * k) <= L; ++k) {
            double d = 0.0;
            for (size_t j = static_cast<size_t>(k); j < L; ++j) {
                for (int32_t i = 0; i < n; ++i) d = std::max(d, std::abs(seq[j].x[i] - seq[j - k].x[i]) / last->sc[i]);
            }
            if (k == 1) d1 = d;
            if (d < db) {
                db = d;
                kb = k;
            }
        }
        std::ostringstream os;
        os << "; no periodic pattern: the period-end states of the last " << L << " periods spread over "
           << fmt_e(spread, 2) << " of their scale, the closest k-period repetition is k = " << kb << " with "
           << fmt_e(db, 2) << " (k = 1: " << fmt_e(d1, 2) << "), none within the pattern tolerance for k = 2..8 (a "
           << "non-periodic attractor, a periodic one beyond 8 periods, or an approach slower than the budget): "
              "transient() shows it";
        return {"aperiodic", os.str()};
    }

    [[noreturn]] void raise_unstable(const PeriodicInfo& search, int32_t used, const SubharmRes& sub,
                                     const std::pair<std::string, std::string>& note = {}) {
        std::ostringstream os;
        os << "steady state: no stable or neutral orbit reached by " << used << " periods of time evolution ";
        if (!search.search_left.empty()) {
            os << "from the unstable orbit left along its unstable direction (largest multiplier "
               << fmt_g(search.search_left[0].mu_max, 6) << ")";
        } else {
            os << "from the start state";
        }
        if (search_met > 0) {
            os << "; unstable orbits met on the way: " << search_met;
            if (search_grazing > 0) {
                os << " (" << search_grazing << " of them grazing: on a border of the period map with a growing or undetermined side; "
                   << "one-sided largest multipliers of the distinct ones: ";
                auto listed = search_grazing_orbits;
                std::sort(listed.begin(), listed.end());
                for (size_t q = 0; q < listed.size(); ++q) {
                    os << (q ? "; " : "");
                    for (size_t k = 0; k < listed[q].size(); ++k) os << (k ? " / " : "") << fmt_g(listed[q][k], 6);
                }
                os << ")";
            }
        }
        os << " -- steady_state(orbit='any') returns the orbit Newton reaches whatever its stability";
        if (sub.found) {
            os << "; the transient approaches a period-" << sub.p << " pattern (" << sub.p << "-period residual "
               << fmt_e(sub.residual, 1) << " after " << sub.len << " periods): steady_state(nper=" << sub.p << ")";
        } else {
            os << note.second;
        }
        raise_unstable_msg(search, used, os.str(), sub.found ? sub.p : -1, sub.found ? "" : note.first);
    }

    [[noreturn]] void raise_unstable_msg(const PeriodicInfo& search, int32_t used, const std::string& msg,
                                         int32_t subharmonic = -1, const std::string& attractor = "") {
        ErrorInfo err;
        err.attractor = attractor;
        err.status = PWL_ERR_CONVERGENCE;
        err.message = msg;
        std::ostringstream js;
        // JSON numbers (an unbounded one-sided multiplier of a grazing orbit is inf)
        auto jnum = [](double v) -> std::string {
            if (std::isinf(v)) return v > 0 ? "1e309" : "-1e309";
            if (std::isnan(v)) return "null";
            return pyfmt::repr(v);
        };
        js << "[";
        for (size_t q = 0; q < search.search_left.size(); ++q) {
            const auto& L = search.search_left[q];
            if (q) js << ",";
            js << "{\"mu_max\":" << jnum(L.mu_max) << ",\"mu_top\":[";
            for (size_t i = 0; i < L.mu_top.size(); ++i) js << (i ? "," : "") << jnum(L.mu_top[i]);
            js << "],\"origin\":" << pyfmt::repr(L.origin) << ",\"x0\":[";
            for (size_t i = 0; i < L.x0.size(); ++i) js << (i ? "," : "") << pyfmt::repr(L.x0[i]);
            js << "],\"iterations\":" << L.iterations << ",\"stability\":\"" << L.stability << "\"}";
        }
        js << "]";
        err.unstable_json = js.str();
        err.periods = static_cast<double>(used);
        err.subharmonic = subharmonic;
        err.engine_errors = eng_n;
        err.last_engine_error = eng_last;
        throw PwlException(std::move(err));
    }

    // python periodic.evolve_orbit: plain periods from the state, a local Newton attempt before each block of
    // EVOLVE_BLOCK (first_block: after the first block); the first stable or neutral orbit (any orbit with
    // orbit_any) is the result; an unstable one met is passed by; the budget spent or a period-k pattern (k >= 2)
    // settled: UnstableOrbitError
    void evolve(std::vector<double> X, bool has_k, ConfigKey key, std::vector<int32_t> gv,
                std::vector<std::pair<int32_t, int32_t>> pss, std::vector<EventId> sp, int32_t budget,
                bool first_block, const PeriodicInfo& search, std::vector<double>& X_out, DrivenEval& o_out,
                double& eN_out, std::vector<double>& hist, std::vector<double>& ehist,
                std::vector<std::string>& modes) {
        int32_t used = 0;
        bool has_last = false;
        DrivenEval last;
        std::vector<PatternEntry> seq;
        bool attempt = !first_block;
        while (true) {
            if (attempt) {
                bool ok = false;
                DrivenEval o;
                try {
                    o = evaluate(X, has_k, key, gv, pss, sp);
                    ok = true;
                } catch (const PwlException& err) {
                    record_err(err);
                }
                if (ok) {
                    ++used;
                    last = o;
                    has_last = true;
                    std::vector<double> Xr;
                    DrivenEval orr;
                    double er = 0.0;
                    // python evolve local(): the attempt holds the quantities conserved along the evaluated period's
                    // switching pattern at the iterate's value (the time evolution keeps them), whatever the start
                    // mode; the previous pattern state is restored afterwards
                    const bool sv_has = has_sig, sv_on = settled_on;
                    const PatternSig sv_sig = sig_settled;
                    const auto sv_q = orbit_q;
                    mark(signature(o.oo, o.pss, o.gv0, o.sp0));
                    rehold(o);
                    bool converged = false;
                    try {
                        converged = local_newton(o, Xr, orr, er, hist, ehist, modes);
                    } catch (...) {
                        has_sig = sv_has;
                        settled_on = sv_on;
                        sig_settled = sv_sig;
                        orbit_q = sv_q;
                        throw;
                    }
                    has_sig = sv_has;
                    settled_on = sv_on;
                    sig_settled = sv_sig;
                    orbit_q = sv_q;
                    if (converged) {
                        const auto fl = stability(orr);
                        if (popts.orbit_any || orbit_acceptable(fl)) {
                            cnt_evolve += used;
                            X_out = std::move(Xr);
                            o_out = std::move(orr);
                            eN_out = er;
                            return;
                        }
                        ++search_met;
                        if (fl.stability == "grazing") {
                            ++search_grazing;
                            note_grazing(search_grazing_orbits, fl);
                        }
                    }
                    X = o.X_end;
                    key = o.key_next;
                    gv = o.gv_next;
                    sp = o.sp_next;
                    pss.clear();
                    for (const auto& pa : o.pend_end) pss.emplace_back(pa.gate, pa.value);
                }
            }
            attempt = true;
            SubharmRes sub;
            if (seq.size() >= 16) {
                std::vector<double> sc_ = has_last ? std::vector<double>(last.sc.begin(), last.sc.begin() + n)
                                                   : shooting_scales_sym();
                sub = period_pattern(seq, sc_, true);
                if (sub.found) sub.p *= popts.nper;
            }
            if (used >= budget || sub.found) {
                cnt_evolve += used;
                if (!sub.found && popts.diagnose_subharmonics) sub = diagnose_subharmonic(has_last ? &last : nullptr);
                raise_unstable(search, used, sub,
                               sub.found ? std::pair<std::string, std::string>{}
                                         : aperiodic_note(seq, has_last ? &last : nullptr));
            }
            seq.clear();
            const int32_t blk = std::min(EVOLVE_BLOCK, budget - used);
            for (int32_t b = 0; b < blk; ++b) {
                try {
                    plain_step(X, has_k, key, gv, pss, sp);
                } catch (const PwlException& err) {
                    if (err.info.status == PWL_ERR_EVENT_DENSITY) throw;
                    record_err(err);
                    cnt_evolve += used;
                    // python evolve_orbit: the circuit's own transient from the start fails: its error
                    if (search.search_left.empty()) throw;
                    std::ostringstream os;
                    os << "steady state: no stable or neutral orbit reached: the time evolution ";
                    if (!search.search_left.empty()) {
                        os << "from the unstable orbit left along its unstable direction (largest multiplier "
                           << fmt_g(search.search_left[0].mu_max, 6) << ")";
                    } else {
                        os << "from the start state";
                    }
                    os << " raised " << status_type_name(err.info.status) << " after " << used << " periods: "
                       << err.info.message;
                    raise_unstable_msg(search, used, os.str());
                }
                ++used;
                seq.push_back({std::vector<double>(X.begin(), X.begin() + n), pss, gv});
            }
            modes.push_back("evolve");
        }
    }
};

} // namespace

// ============================================================================
// Public Layer 5 Implementations
// ============================================================================
ConfigKey SymmetrySpec::permute_key(const CompiledNet& net, const ConfigKey& k) const {
    ConfigKey out = k;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    for (int32_t j = 0; j < nsw; ++j) out.vals[sw[j]] = k[j];
    for (int32_t j = 0; j < nd; ++j) {
        const bool flip = !d_flip.empty() && d_flip[j] != 0;
        out.vals[nsw + d[j]] = flip ? 1 - k[nsw + j] : k[nsw + j];
    }
    for (int32_t c = 0; c < net.ncq; ++c) out.vals[nsw + nd + cq[c]] = k[nsw + nd + c];
    return out;
}

std::vector<double> sample_times(double period, double t0, double t1, double nsamp, double T_override) {
    if (nsamp <= 0.0 || t1 <= t0) return {};
    double Tu = (T_override > 0.0) ? T_override : period;
    if (Tu <= 0.0) return {};
    double dt = Tu / nsamp;
    int64_t k0 = static_cast<int64_t>(std::ceil(t0 / dt - 1e-9));
    int64_t k1 = static_cast<int64_t>(std::ceil(t1 / dt - 1e-9));
    std::vector<double> ts;
    if (k1 > k0) ts.reserve(static_cast<size_t>(k1 - k0));
    for (int64_t k = k0; k < k1; ++k) {
        double t = static_cast<double>(k) * dt;
        if (t >= t0 && t < t1) ts.push_back(t);
    }
    return ts;
}

// python periodic.shooting_scales: the running maximum of each state floored at 1e-3 of the circuit scale of its
// class (viq: V for capacitor voltages and generator states, A for inductor currents, C for charges; the signal
// scale for block states and registers)
std::vector<double> shooting_scales(const CompiledNet& net, const StateScales& scales, double period) {
    const int32_t n = net.n;
    std::vector<double> sc(n, 0.0);
    if (n == 0) return sc;

    std::array<double, 7> kind_max{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int32_t i = 0; i < n; ++i) {
        double xm = (i < static_cast<int32_t>(scales.maximum.size())) ? scales.maximum[i] : 0.0;
        int32_t kc = net.x_kind_code[i];
        kind_max[kc] = std::max(kind_max[kc], xm);
    }
    const int32_t k_viq[4] = {0, 2, 1, 2};
    for (int32_t i = 0; i < n; ++i) {
        double xm = (i < static_cast<int32_t>(scales.maximum.size())) ? scales.maximum[i] : 0.0;
        int32_t kc = net.x_kind_code[i];
        double fl;
        if (!scales.has_viq) {
            fl = SHOOTING_SCALE_FLOOR * kind_max[kc];
        } else {
            fl = SHOOTING_SCALE_FLOOR *
                 ((kc == 4 || kc == 5) ? scales.signal : (kc == 6 ? scales.viq[0] : scales.viq[k_viq[kc]]));
        }
        sc[i] = std::max(xm, std::max(fl, 1e-300));
    }
    if (scales.has_viq && scales.viq[0] > 0.0) {
        for (int32_t i = 0; i < n; ++i) {
            if (net.x_kind_code[i] == 2 && net.w_diag[i] > 0.0) {
                sc[i] = std::max(sc[i], 1e-6 * scales.viq[0] * period / net.w_diag[i]);
            }
        }
    }
    return sc;
}

namespace {

struct UnionFind {
    std::vector<int32_t> p;
    explicit UnionFind(int32_t n) : p(static_cast<size_t>(n)) { std::iota(p.begin(), p.end(), 0); }
    int32_t find(int32_t i) {
        while (p[i] != i) {
            p[i] = p[p[i]];
            i = p[i];
        }
        return i;
    }
    bool join(int32_t i, int32_t j) {
        int32_t ri = find(i), rj = find(j);
        if (ri == rj) return false;
        if (rj < ri) std::swap(ri, rj);
        p[rj] = ri;                     // the root is the lowest index of the set
        return true;
    }
};

// states (0 / 1) that switching element j takes in the configurations
std::pair<bool, bool> visited_states(const std::vector<ConfigKey>& configs, int32_t j) {
    bool s0 = false, s1 = false;
    for (const auto& k : configs) {
        if (k[j]) s1 = true; else s0 = true;
    }
    return {s0, s1};
}

} // namespace

// python periodic.floquet_report: the stability of a converged orbit from its monodromy J (multipliers = eigenvalues
// of J over the Newton unknowns; half_wave: those of G^2), against the rounding bound products x eps x max |J_s| of the
// scaled J
// python periodic.floquet_report / escape_start: Js restricted to the invariant subspace C v = 0 of the held
// quantities (scaled rows C diag(s)): Q (N x (N - p)) an orthonormal basis of their null space, returns Q^T Js Q
Matrix deflate_held(const Matrix& Js, const Matrix& C, const std::vector<double>& s, Matrix& Q) {
    const int32_t N_ = Js.rows, p = C.rows;
    Matrix Cs(p, N_, 0.0);
    for (int32_t k = 0; k < p; ++k) {
        for (int32_t j = 0; j < C.cols && j < N_; ++j) Cs(k, j) = C(k, j) * s[j];
    }
    Matrix U, Vt;
    std::vector<double> sv;
    if (!BlasLapack::instance().svd(Cs, true, true, &U, &sv, &Vt)) {
        throw PwlException(PWL_ERR_CONVERGENCE, "steady state: SVD of the held quantities failed");
    }
    const int32_t m = N_ - p;
    Q.resize(N_, m);
    for (int32_t i = 0; i < N_; ++i) {
        for (int32_t c = 0; c < m; ++c) Q(i, c) = Vt(p + c, i);
    }
    Matrix JQ(N_, m, 0.0), B(m, m, 0.0);
    const auto& bl = BlasLapack::instance();
    if (m > 0) {
        bl.gemm(false, false, N_, m, N_, 1.0, Js.ptr(), N_, Q.ptr(), m, 0.0, JQ.ptr(), m);
        bl.gemm(true, false, m, m, N_, 1.0, Q.ptr(), m, JQ.ptr(), m, 0.0, B.ptr(), m);
    }
    return B;
}

FloquetSummary floquet_summary(const Matrix& J, const std::vector<double>& sc, int32_t products, bool half_wave,
                               const HeldQuantities* held) {
    FloquetSummary f;
    const int32_t N_ = J.rows;
    if (N_ == 0) {
        f.mu_max = 0.0;
        f.stability = "stable";
        f.bound = 0.0;
        return f;
    }
    if (!J.all_finite()) {
        throw PwlException(PWL_ERR_CONVERGENCE,
                           "steady state: the monodromy at the solution is not finite: its stability is undetermined");
    }
    Matrix Js(N_, N_, 0.0);
    double amax = 1.0;
    for (int32_t i = 0; i < N_; ++i) {
        for (int32_t j = 0; j < N_; ++j) {
            Js(i, j) = J(i, j) * (sc[j] / sc[i]);
            amax = std::max(amax, std::abs(Js(i, j)));
        }
    }
    if (held && held->C.rows > 0) {
        f.held = held->C.rows;
        Matrix Q;
        Js = deflate_held(Js, held->C, sc, Q);
    }
    std::vector<std::complex<double>> ev;
    std::vector<double> mod;
    if (BlasLapack::instance().eigvals(Js, ev)) {
        for (const auto& v : ev) mod.push_back(half_wave ? std::norm(v) : std::abs(v));
    }
    std::sort(mod.begin(), mod.end(), std::greater<double>());
    const double bound = static_cast<double>(std::max(products, 1)) * MACHINE_EPSILON * amax;
    if (Js.rows > 0 && mod.empty()) {
        throw PwlException(PWL_ERR_CONVERGENCE, "steady state: eigenvalues of the monodromy failed");
    }
    const double mu = mod.empty() ? 0.0 : mod[0];
    f.mu_max = mu;
    f.bound = bound;
    f.stability = mu > 1.0 + bound ? "unstable" : (mu >= 1.0 - bound ? "neutral" : "stable");
    for (size_t k = 0; k < mod.size() && k < 4; ++k) f.mu_top.push_back(mod[k]);
    return f;
}

void floquet_report(const FloquetSummary& f, PeriodicInfo& info) {
    info.has_floquet = true;
    info.floquet_mu_max = f.mu_max;
    info.floquet_stability = f.stability;
    info.floquet_mu_top = f.mu_top;
    info.floquet_bound = f.bound;
    info.floquet_held = f.held;
    info.floquet_sides = f.sides;
    info.floquet_probe = f.probe;
}

// python periodic.register_residual: the entries of the registers whose period residual is within the arithmetic
// rounding of their own map set to 0 (a held register is a fixed point of its discrete map to that rounding)
void register_residual(std::vector<double>& F, const std::vector<double>& rr, int32_t n) {
    const size_t k = std::min({F.size(), rr.size(), static_cast<size_t>(n)});
    for (size_t i = 0; i < k; ++i) {
        if (rr[i] > 0.0 && std::abs(F[i]) <= rr[i]) F[i] = 0.0;
    }
}

std::vector<std::pair<std::string, std::vector<double>>> conserved_quantities(
    const ConservationGraph& g, const std::vector<ConfigKey>& configs, int32_t n, bool every_state) {
    std::vector<std::pair<std::string, std::vector<double>>> out;
    if (!g.valid) return out;
    const int32_t ground = g.ground;
    auto states = [&](int32_t j) {
        return every_state ? std::pair<bool, bool>{true, true} : visited_states(configs, j);
    };
    auto any_state = [&](int32_t j, int32_t mask) {
        auto [s0, s1] = states(j);
        return (s0 && (mask & 1)) || (s1 && (mask & 2));
    };
    auto all_states = [&](int32_t j, int32_t mask) {
        auto [s0, s1] = states(j);
        return (!s0 || (mask & 1)) && (!s1 || (mask & 2));
    };
    // ---- charges of isolated node groups
    UnionFind u(ground + 1);
    for (size_t e = 0; e < g.ce_a.size(); ++e) {
        if (g.ce_sw[e] < 0 || any_state(g.ce_sw[e], g.ce_mask[e])) u.join(g.ce_a[e], g.ce_b[e]);
    }
    const int32_t groot = u.find(ground);
    std::set<int32_t> root_set;
    for (int32_t i = 0; i < ground; ++i) root_set.insert(u.find(i));
    root_set.erase(groot);
    std::vector<int32_t> roots(root_set.begin(), root_set.end());
    std::unordered_map<int32_t, std::vector<double>> vec;
    for (int32_t r : roots) vec[r].assign(static_cast<size_t>(n), 0.0);
    UnionFind isl(ground + 1);
    for (size_t e = 0; e < g.cap_a.size(); ++e) {
        int32_t ra = u.find(g.cap_a[e]), rb = u.find(g.cap_b[e]);
        if (ra == rb) continue;
        if (ra != groot) vec[ra][g.cap_x[e]] += g.cap_coef[e];
        if (rb != groot) vec[rb][g.cap_x[e]] -= g.cap_coef[e];
        isl.join(ra, rb);
    }
    std::unordered_map<int32_t, int32_t> first;
    for (int32_t r : roots) first.emplace(isl.find(r), r);
    const int32_t gisl = isl.find(groot);
    for (int32_t r : roots) {
        const int32_t island = isl.find(r);
        if (island != gisl && first[island] == r) continue;
        const auto& c = vec[r];
        if (std::none_of(c.begin(), c.end(), [](double v) { return v != 0.0; })) continue;
        std::string lab = "charge of node group [";
        bool fst = true;
        for (int32_t i = 0; i < ground; ++i) {
            if (u.find(i) != r) continue;
            if (!fst) lab += ", ";
            lab += g.nodes[i];
            fst = false;
        }
        out.emplace_back(lab + "]", c);
    }
    // ---- fluxes of loops of inductors and shorts
    UnionFind t(ground + 1);
    std::unordered_map<int32_t, std::vector<std::tuple<int32_t, int32_t, int32_t>>> adj;
    auto add_row = [&](std::vector<double>& c, int32_t k, double sgn) {
        for (int32_t q = g.fe_ofs[k]; q < g.fe_ofs[k + 1]; ++q) c[g.fe_lx[q]] += sgn * g.fe_lc[q];
    };
    for (int32_t k = 0; k < static_cast<int32_t>(g.fe_a.size()); ++k) {
        if (g.fe_sw[k] >= 0 && !all_states(g.fe_sw[k], g.fe_mask[k])) continue;
        const int32_t a = g.fe_a[k], b = g.fe_b[k];
        if (t.join(a, b)) {
            adj[a].emplace_back(b, k, 1);
            adj[b].emplace_back(a, k, -1);
            continue;
        }
        // loop: edge k from a to b, then the forest path from b back to a (breadth first, adjacency order)
        std::unordered_map<int32_t, std::tuple<int32_t, int32_t, int32_t>> prev;   // node -> (from, edge, sign)
        std::set<int32_t> seen{b};
        std::vector<int32_t> queue{b};
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            int32_t v = queue[qi];
            if (v == a) break;
            auto it = adj.find(v);
            if (it == adj.end()) continue;
            for (const auto& [w, k2, sg] : it->second) {
                if (seen.insert(w).second) {
                    prev[w] = {v, k2, sg};
                    queue.push_back(w);
                }
            }
        }
        std::vector<std::pair<int32_t, int32_t>> path;
        for (int32_t v = a; v != b;) {
            auto [pv, k2, sg] = prev.at(v);
            path.emplace_back(k2, sg);
            v = pv;
        }
        std::reverse(path.begin(), path.end());
        std::vector<double> c(static_cast<size_t>(n), 0.0);
        add_row(c, k, 1.0);
        std::string lab = "flux of loop [" + g.fe_name[k];
        for (const auto& [k2, sg] : path) {
            add_row(c, k2, static_cast<double>(sg));
            lab += ", " + g.fe_name[k2];
        }
        if (std::any_of(c.begin(), c.end(), [](double v) { return v != 0.0; })) out.emplace_back(lab + "]", c);
    }
    // circulating registers: kept by every configuration (python: conserved.conserved_quantities)
    for (size_t k = 0; k < g.reg_x.size(); ++k) {
        std::vector<double> c(static_cast<size_t>(n), 0.0);
        c[g.reg_x[k]] = 1.0;
        out.emplace_back("register " + g.reg_name[k], c);
    }
    return out;
}

namespace {

// python conserved.held_quantities: (C, g) of a Newton step at the orbit start x: the quantities conserved
// in every configuration, held at the user's value (g = C x_user - C x; at_value false: g = 0).  Quantities conserved
// only along one orbit's configurations are not held (the visited set of a Newton iterate is not the solution's).
// orbit: the quantities conserved along a settled switching pattern (conserved_quantities with its
// configurations), or null.  They span the structural ones (python: conserved.held_quantities): held are the orbit's,
// a structural one (same label) at the user's value, the others at the iterate's value (g = 0, labels
// '... (along the orbit)'); a structural quantity split into orbit parts is reported and held through them.
std::shared_ptr<HeldQuantities> held_quantities(
    const ConservationGraph& graph, const std::vector<double>& x, const std::vector<double>& x_user, int32_t n,
    std::map<std::string, double>& report, std::vector<std::pair<std::string, std::vector<double>>>& fixed,
    bool& fixed_ready, bool at_value, const SymmetrySpec* sym,
    const std::vector<std::pair<std::string, std::vector<double>>>* orbit) {
    if (!fixed_ready) {
        fixed = conserved_quantities(graph, {}, n, true);
        fixed_ready = true;
    }
    auto kept = [&](const std::vector<double>& c) -> bool {
        if (!(sym && sym->active)) return true;
        // only the quantities the symmetry map keeps (c S = c, exact: S is a signed permutation)
        for (int32_t j = 0; j < n; ++j) {
            double v = 0.0;
            for (int32_t i = 0; i < n; ++i) v += c[i] * sym->S(i, j);
            if (v != c[j]) return false;
        }
        return true;
    };
    struct Item { std::string label; const std::vector<double>* c; bool structural; };
    std::vector<Item> q;
    if (!orbit) {
        for (const auto& item : fixed) q.push_back({item.first, &item.second, true});
    } else {
        std::set<std::string> flab, olab;
        for (const auto& item : fixed) flab.insert(item.first);
        for (const auto& item : *orbit) {
            olab.insert(item.first);
            const bool st = flab.count(item.first) > 0;
            q.push_back({st ? item.first : item.first + " (along the orbit)", &item.second, st});
        }
        for (const auto& item : fixed) {
            if (olab.count(item.first) || !kept(item.second)) continue;
            double vu = 0.0;
            for (int32_t i = 0; i < n; ++i) vu += item.second[i] * x_user[i];
            report[item.first] = vu;                 // reported, held through its parts
        }
    }
    std::vector<const Item*> qk;
    for (const auto& it : q) {
        if (kept(*it.c)) qk.push_back(&it);
    }
    if (qk.empty()) return nullptr;
    auto h = std::make_shared<HeldQuantities>();
    const int32_t pq = static_cast<int32_t>(qk.size());
    h->C.resize(pq, n);
    h->g.assign(static_cast<size_t>(pq), 0.0);
    for (int32_t k = 0; k < pq; ++k) {
        const auto& c = *qk[k]->c;
        std::memcpy(h->C.row(k), c.data(), static_cast<size_t>(n) * sizeof(double));
        double vu = 0.0, vx = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            vu += c[i] * x_user[i];
            vx += c[i] * x[i];
        }
        if (qk[k]->structural) {
            report[qk[k]->label] = vu;
            if (at_value) h->g[k] = vu - vx;
        } else {
            report[qk[k]->label] = vx;
        }
    }
    return h;
}

} // namespace

std::vector<double> newton_correction(
    const CompiledNet& net, ConfigurationCache& cache,
    const Matrix& J, const std::vector<double>& F,
    const ConfigKey& key_start, bool has_delta, double delta,
    const std::vector<double>& sc, const HeldQuantities* held, int32_t products, double* drift, std::vector<double>* drift_components) {
    const int32_t N_ = static_cast<int32_t>(F.size());
    if (drift) *drift = 0.0;
    if (N_ == 0) return {};
    if (!J.all_finite()) {
        throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: non-finite Jacobian or residual");
    }
    for (double f : F) {
        if (!std::isfinite(f)) throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: non-finite Jacobian or residual");
    }
    // held conserved quantities: bordered system [[A, w], [w^T, 0]] [y; mu] = [b; g], w = (C sc)^T
    // (python periodic.newton_correction)
    const int32_t p = (held && held->C.rows > 0) ? held->C.rows : 0;
    const int32_t M_ = N_ + p;
    const int32_t n = net.n;

    Matrix Am(N_, N_);
    std::vector<double> b(N_);
    if (!has_delta) {
        for (int32_t i = 0; i < N_; ++i) {
            const double* jr = J.row(i);
            double* ar = Am.row(i);
            for (int32_t j = 0; j < N_; ++j) ar[j] = jr[j] - ((i == j) ? 1.0 : 0.0);
            b[i] = -F[i];
        }
    } else {
        const double inv_d = 1.0 / delta;
        for (int32_t i = 0; i < N_; ++i) {
            const double* jr = J.row(i);
            double* ar = Am.row(i);
            for (int32_t j = 0; j < N_; ++j) ar[j] = ((i == j) ? inv_d : 0.0) - (jr[j] - ((i == j) ? 1.0 : 0.0));
            b[i] = F[i];
        }
    }

    Matrix As(M_, M_, 0.0);
    Matrix bs(M_, 1, 0.0);
    for (int32_t i = 0; i < N_; ++i) {
        double si = sc.empty() ? 1.0 : sc[i];
        const double* ar = Am.row(i);
        double* asr = As.row(i);
        for (int32_t j = 0; j < N_; ++j) {
            double sj = sc.empty() ? 1.0 : sc[j];
            asr[j] = ar[j] * (sj / si);
        }
        bs(i, 0) = b[i] / si;
    }
    // each border row normalised, w_k = C_k sc / |C_k sc|, g_k / |C_k sc| (python): the same equations; C_k sc
    // is a charge / flux in circuit units (1e-8 C) against the O(1) scaled A, and the solve traded the held row away
    for (int32_t q = 0; q < p; ++q) {
        const double* cr = held->C.row(q);
        double nw2 = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            const double w = cr[j] * (sc.empty() ? 1.0 : sc[j]);
            nw2 += w * w;
        }
        double nw = std::sqrt(nw2);
        if (nw == 0.0) nw = 1.0;
        for (int32_t j = 0; j < n; ++j) {
            double w = cr[j] * (sc.empty() ? 1.0 : sc[j]) / nw;
            As(N_ + q, j) = w;
            As(j, N_ + q) = w;
        }
        bs(N_ + q, 0) = held->g[q] / nw;
    }

    const auto& bl = BlasLapack::instance();
    auto a = cache.lookup(key_start);
    const bool cons = a->cons.valid && a->cons.x.rows > 0;
    Matrix Nn, AN;
    int32_t nul = M_;
    if (cons) {
        const int32_t r = a->cons.x.rows;
        Matrix Cs_T(M_, r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            const double* cx = a->cons.x.row(i);
            for (int32_t j = 0; j < n; ++j) {
                double sj = sc.empty() ? 1.0 : sc[j];
                Cs_T(j, i) = cx[j] * sj;
            }
        }
        Matrix Q, R;
        if (!bl.qr_full(Cs_T, Q, R)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: QR null-space failed");
        }
        nul = std::max<int32_t>(0, M_ - r);
        if (nul == 0) return std::vector<double>(N_, 0.0);
        Nn.resize(M_, nul);
        for (int32_t i = 0; i < M_; ++i) {
            std::memcpy(Nn.row(i), Q.row(i) + r, static_cast<size_t>(nul) * sizeof(double));
        }
        AN.resize(M_, nul);
        bl.gemm(false, false, M_, nul, M_, 1.0, As.ptr(), M_, Nn.ptr(), nul, 0.0, AN.ptr(), nul);
    }
    if (products > 0 && !has_delta) {
        // neutral directions: singular values below the rounding floor of J (python newton_correction)
        const Matrix& A_ = cons ? AN : As;
        double jmax = 1.0;
        for (int32_t i = 0; i < N_; ++i) {
            for (int32_t j = 0; j < N_; ++j) jmax = std::max(jmax, std::abs(As(i, j) + ((i == j) ? 1.0 : 0.0)));
        }
        const double floor_ = static_cast<double>(products) * std::numeric_limits<double>::epsilon() * jmax;
        Matrix U, Vt;
        std::vector<double> sv;
        if (!bl.svd(A_, true, false, &U, &sv, &Vt)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: SVD failed");
        }
        const int32_t kk = static_cast<int32_t>(sv.size());
        bool weak_any = false;
        for (double v : sv) if (v <= floor_) { weak_any = true; break; }
        if (weak_any) {
            std::vector<double> c(kk, 0.0);
            for (int32_t q = 0; q < kk; ++q) {
                double acc = 0.0;
                for (int32_t i = 0; i < M_; ++i) acc += U(i, q) * bs(i, 0);
                c[q] = acc;
            }
            std::vector<double> y(cons ? nul : M_, 0.0);
            double dmax = 0.0;
            std::vector<double> dvec(N_, 0.0);
            for (int32_t q = 0; q < kk; ++q) {
                if (sv[q] > floor_) {
                    const double w = c[q] / sv[q];
                    for (size_t j = 0; j < y.size(); ++j) y[j] += Vt(q, static_cast<int32_t>(j)) * w;
                } else {
                    for (int32_t i = 0; i < N_; ++i) dvec[i] += U(i, q) * c[q];
                }
            }
            for (int32_t i = 0; i < N_; ++i) dmax = std::max(dmax, std::abs(dvec[i]));
            if (drift) *drift = dmax;
            if (drift_components) *drift_components = std::move(dvec);
            std::vector<double> out(N_, 0.0);
            if (cons) {
                std::vector<double> full(M_, 0.0);
                bl.gemv(false, M_, nul, 1.0, Nn.ptr(), y.data(), 0.0, full.data());
                for (int32_t i = 0; i < N_; ++i) out[i] = (sc.empty() ? 1.0 : sc[i]) * full[i];
            } else {
                for (int32_t i = 0; i < N_; ++i) out[i] = (sc.empty() ? 1.0 : sc[i]) * y[i];
            }
            return out;
        }
    }
    if (cons) {
        Matrix u_sol;
        if (!bl.lstsq(AN, bs, u_sol)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: least-squares solve failed");
        }
        std::vector<double> y(M_, 0.0);
        bl.gemv(false, M_, nul, 1.0, Nn.ptr(), u_sol.ptr(), 0.0, y.data());
        y.resize(N_);
        for (int32_t i = 0; i < N_; ++i) y[i] *= (sc.empty() ? 1.0 : sc[i]);
        return y;
    }

    // Try direct LU solve (matching numpy.linalg.solve), falling back to
    // minimum-norm lstsq only if LU fails or produces non-finite entries.
    // Line search's baseline-scale guard (r_base) rejects inflated null-space steps
    // so singular problems transition cleanly into pseudo-transient continuation.
    {
        std::vector<double> colA(static_cast<size_t>(M_) * M_);
        for (int32_t j = 0; j < M_; ++j) {
            for (int32_t i = 0; i < M_; ++i) {
                colA[static_cast<size_t>(j) * M_ + i] = As(i, j);
            }
        }
        std::vector<double> colB(M_);
        for (int32_t i = 0; i < M_; ++i) colB[i] = bs(i, 0);
        std::vector<int64_t> ipiv;
        if (bl.dgetrf_col(M_, M_, colA.data(), M_, ipiv) == 0 &&
            bl.dgetrs_col('N', M_, 1, colA.data(), M_, ipiv, colB.data(), M_) == 0) {
            bool ok_lu = true;
            for (int32_t i = 0; i < M_; ++i) {
                if (!std::isfinite(colB[i])) { ok_lu = false; break; }
            }
            if (ok_lu) {
                std::vector<double> out(N_);
                for (int32_t i = 0; i < N_; ++i) out[i] = (sc.empty() ? 1.0 : sc[i]) * colB[i];
                return out;
            }
        }
    }
    Matrix y;
    if (!bl.lstsq(As, bs, y)) {
        throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: least-squares solve failed");
    }
    std::vector<double> out(N_);
    for (int32_t i = 0; i < N_; ++i) out[i] = (sc.empty() ? 1.0 : sc[i]) * y(i, 0);
    return out;
}

std::pair<double, double> held_residual(
    const CompiledNet& net, ConfigurationCache& cache, const std::vector<double>& F, const std::vector<double>& sc,
    const HeldQuantities* held, const ConfigKey& key_start) {
    if (F.empty()) return {0.0, 0.0};
    std::vector<double> Fr, Fp;
    double rg = 0.0;
    held_projection(net, cache, F, sc, held, key_start, Fr, rg, Fp);
    double rr = 0.0, rh = 0.0;
    for (double v : Fr) rr = std::max(rr, std::abs(v));
    for (double v : Fp) rh = std::max(rh, std::abs(v));
    return {std::max(rr, rg), rh};
}

void held_projection(
    const CompiledNet& net, ConfigurationCache& cache, const std::vector<double>& F, const std::vector<double>& sc,
    const HeldQuantities* held, const ConfigKey& key_start, std::vector<double>& Fr, double& rg,
    std::vector<double>& Fp) {
    const int32_t N_ = static_cast<int32_t>(F.size());
    std::vector<double> Fs(static_cast<size_t>(N_), 0.0);
    for (int32_t i = 0; i < N_; ++i) {
        if (sc[i] > 0.0) Fs[i] = F[i] / sc[i];
    }
    rg = 0.0;
    Fp.clear();
    if (!held || held->C.rows == 0 || N_ == 0) {
        Fr = std::move(Fs);
        return;
    }
    const int32_t n = net.n;
    const int32_t p = held->C.rows;
    // orthonormal basis of the scaled constraint normals of the start configuration (python: numpy qr, reduced)
    Matrix Qn;
    int32_t r = 0;
    auto a = cache.lookup(key_start);
    if (a->cons.valid && a->cons.x.rows > 0) {
        r = a->cons.x.rows;
        Matrix Cs_T(N_, r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            const double* cx = a->cons.x.row(i);
            for (int32_t j = 0; j < n; ++j) Cs_T(j, i) = cx[j] * sc[j];
        }
        Matrix R;
        if (!BlasLapack::instance().qr_full(Cs_T, Qn, R)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "held residual: QR of the constraint normals failed");
        }
    }
    std::vector<std::vector<double>> basis;
    for (int32_t k = 0; k < p; ++k) {
        const double* cr = held->C.row(k);
        std::vector<double> w(static_cast<size_t>(N_), 0.0);
        double nw2 = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            w[j] = cr[j] * sc[j];
            nw2 += w[j] * w[j];
        }
        const double nw = std::sqrt(nw2);
        if (nw == 0.0) continue;
        rg = std::max(rg, std::abs(held->g[k]) / nw);
        for (auto& v : w) v /= nw;
        if (r > 0) {
            std::vector<double> c(static_cast<size_t>(r), 0.0);
            for (int32_t m = 0; m < r; ++m) {
                double s_ = 0.0;
                for (int32_t i = 0; i < N_; ++i) s_ += Qn(i, m) * w[i];
                c[m] = s_;
            }
            for (int32_t i = 0; i < N_; ++i) {
                double s_ = 0.0;
                for (int32_t m = 0; m < r; ++m) s_ += Qn(i, m) * c[m];
                w[i] -= s_;
            }
        }
        for (const auto& q : basis) {           // modified Gram-Schmidt over the held directions
            double d = 0.0;
            for (int32_t i = 0; i < N_; ++i) d += q[i] * w[i];
            for (int32_t i = 0; i < N_; ++i) w[i] -= d * q[i];
        }
        double nq2 = 0.0;
        for (double v : w) nq2 += v * v;
        const double nq = std::sqrt(nq2);
        // python: a row in the span of the normals / earlier rows (to rounding) adds no direction
        if (nq > HELD_DIRECTION_FLOOR) {
            for (auto& v : w) v /= nq;
            basis.push_back(std::move(w));
        }
    }
    Fp.assign(static_cast<size_t>(N_), 0.0);
    for (const auto& q : basis) {
        double d = 0.0;
        for (int32_t i = 0; i < N_; ++i) d += q[i] * Fs[i];
        for (int32_t i = 0; i < N_; ++i) Fp[i] += d * q[i];
    }
    Fr.resize(static_cast<size_t>(N_));
    for (int32_t i = 0; i < N_; ++i) Fr[i] = Fs[i] - Fp[i];
}

void check_half_schedule(const GateTiming& timing, const std::vector<std::string>& gate_names,
                         const SymmetrySpec& sym) {
    const double T = timing.period;
    std::vector<double> ts{0.0, 0.5 * T, T};
    for (const auto& ed : timing.edges) {
        ts.push_back(ed.t);
        ts.push_back(wrap_mod(ed.t + 0.5 * T, T));
    }
    std::sort(ts.begin(), ts.end());
    for (size_t i = 0; i + 1 < ts.size(); ++i) {
        double ta = ts[i], tb = ts[i + 1];
        if (tb - ta <= 1e-12 * T) continue;
        double tm = 0.5 * (ta + tb);
        auto g1 = timing.gates_at(tm);
        auto g2 = timing.gates_at(tm + 0.5 * T);
        bool eq = true;
        for (size_t j = 0; j < g1.size(); ++j) {
            if (g2[sym.gperm[j]] != g1[j]) { eq = false; break; }
        }
        if (!eq) {
            std::ostringstream os;
            os << "set_symmetry: the gate schedule is not half-period symmetric under the gate map at t = "
               << fmt_g(tm, 6) << " s (gates {";
            for (size_t j = 0; j < gate_names.size(); ++j) {
                if (j > 0) os << ", ";
                os << "'" << gate_names[j] << "': " << g1[j];
            }
            os << "})";
            throw PwlException(PWL_ERR_INPUT, os.str());
        }
    }
}

double check_half_trajectory(
    const CompiledNet& net, ConfigurationCache& cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    const SymmetrySpec& sym, IntegrateStats& stats,
    std::string& worst_desc_out, const double* x_or_null, int32_t nper) {
    const int32_t n = net.n;
    if (n == 0) return 0.0;
    const double T = timing.period;
    const auto& bl = BlasLapack::instance();
    StateScales scales;
    RunState rstate;
    IntervalState istate;

    std::vector<double> x = x_or_null
                                ? std::vector<double>(x_or_null, x_or_null + n)
                                : net.x0_default;
    if (!x_or_null) {
        for (int32_t i = 0; i < nper; ++i) {
            auto oo = run_core(net, cache, triggers, timing, run_opts, u_vec, scales, rstate, istate, stats,
                               x.data(), 0.0, T);
            x = std::move(oo.x);
        }
    }
    auto o1 = run_core(net, cache, triggers, timing, run_opts, u_vec, scales, rstate, istate, stats,
                       x.data(), 0.0, 0.5 * T);
    std::vector<double> Sx(n);
    bl.gemv(false, n, n, 1.0, sym.S.ptr(), x.data(), 0.0, Sx.data());
    auto o2 = run_core(net, cache, triggers, timing, run_opts, u_vec, scales, rstate, istate, stats,
                       Sx.data(), 0.5 * T, T);
    std::vector<double> Sx1(n);
    bl.gemv(false, n, n, 1.0, sym.S.ptr(), o1.x.data(), 0.0, Sx1.data());

    std::vector<double> svec;
    scales.state_scale_vector(net, svec);
    std::vector<double> sc(n);
    std::array<double, 7> kmax{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int32_t i = 0; i < n; ++i) {
        double sv = std::max({std::abs(o1.x[i]), std::abs(o2.x[i]), std::abs(x[i]), svec[i]});
        sc[i] = sv;
        int32_t kc = net.x_kind_code[i];
        kmax[kc] = std::max(kmax[kc], sv);
    }
    double max_e = 0.0;
    int32_t worst_i = 0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t kc = net.x_kind_code[i];
        sc[i] = std::max(sc[i], 1e-6 * kmax[kc] + 1e-300);
        double e = std::abs(o2.x[i] - Sx1[i]) / sc[i];
        if (e > max_e) { max_e = e; worst_i = i; }
    }
    std::ostringstream os;
    os << net.x_names[worst_i] << ": " << fmt_g(o2.x[worst_i], 6)
       << " (mirrored run) vs " << fmt_g(Sx1[worst_i], 6) << " (S x(T/2))";
    worst_desc_out = os.str();
    return max_e;
}

// ============================================================================
// solve_driven_orbit
// ============================================================================
PeriodicOutput solve_driven_orbit(
    const CompiledNet& net, std::shared_ptr<ConfigurationCache> cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, const SymmetrySpec* sym_or_null,
    const PeriodicOptions& popts) {
    if (popts.nper < 1) {
        throw PwlException(PWL_ERR_INPUT, "steady_state: nper must be a positive integer");
    }
    const SymmetrySpec* sym = (popts.symmetry_mode > 0) ? sym_or_null : nullptr;
    if (popts.symmetry_mode > 0) {
        if (!sym || !sym->active) {
            throw PwlException(PWL_ERR_INPUT, "steady_state(symmetry=True) needs set_symmetry() first");
        }
        if (!triggers.empty()) {
            throw PwlException(PWL_ERR_INPUT, "the half-period symmetry does not support state-triggered gating");
        }
        check_half_schedule(timing, net.gate_names, *sym);
        if (popts.nper > 1) {
            throw PwlException(PWL_ERR_INPUT, "steady_state: nper > 1 cannot be combined with symmetry");
        }
    }

    const int32_t n = net.n;
    const double T = timing.period;
    const double Tp = static_cast<double>(popts.nper) * T;
    const double Tm = (sym && sym->active) ? (0.5 * T) : Tp;
    const double t_start = now_s();
    const int64_t sj0 = stats.start_jumps;

    DrivenCtx ctx{net, *cache, triggers, timing, run_opts, u_vec, scales, run_state, interval_state, stats, sym, popts};
    ctx.n = n;
    ctx.T = T;
    ctx.Tp = Tp;
    ctx.Tm = Tm;
    ctx.use_exact = popts.jacobian_exact;
    if (popts.origin_mode == 0) {
        ctx.s = 0.0;
        ctx.auto_origin = true;
    } else if (popts.origin_mode == 2) {
        ctx.s = wrap_mod(popts.origin_s, Tp);
        ctx.auto_origin = true;
    } else {
        ctx.s = wrap_mod(popts.origin_s, Tp);
        ctx.auto_origin = false;
    }

    // Seed orbit
    std::vector<int32_t> gv = popts.has_gv0 ? popts.gv0 : timing.gates_at(ctx.s);
    std::vector<PendingAction> pend = popts.pending0;
    std::stable_sort(pend.begin(), pend.end(), [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
    std::vector<std::pair<int32_t, int32_t>> pss;
    for (const auto& pa : pend) pss.emplace_back(pa.gate, pa.value);
    std::vector<EventId> sp = canon_suppressed(popts.suppress0);

    std::vector<double> X;
    bool has_k = false;
    ConfigKey key;
    ctx.x_user = popts.has_x0 ? popts.x0 : net.x0_default;
    ctx.x_user.resize(static_cast<size_t>(n));
    ctx.settle_mode = popts.settle;
    if (!popts.has_x0) {
        X = net.x0_default;
        for (const auto& pa : pend) X.push_back(pa.t);
        if (popts.has_key0) { has_k = true; key = popts.key0; }
        if (ctx.settle_mode) {
            // the n_init initial periods continue until the switching pattern repeats (n_settle at most)
            ctx.settle(X, has_k, key, gv, pss, sp, nullptr, popts.n_init, -1);
            ctx.gave_up = !ctx.has_sig;
        } else {
            for (int32_t i = 0; i < popts.n_init; ++i) {
                ctx.plain_step(X, has_k, key, gv, pss, sp);
            }
        }
    } else {
        X = popts.x0;
        for (const auto& pa : pend) X.push_back(pa.t);
        if (popts.has_key0) { has_k = true; key = popts.key0; }
    }
    if (!pss.empty() && ctx.auto_origin) {
        ctx.choose_origin(X, has_k, key, gv, pss, sp);
    }

    scales.tracking = true;
    struct ClearTrack { bool& f; ~ClearTrack() { f = false; } } clr_trk{scales.tracking};

    std::vector<double> hist, ehist;
    std::vector<std::string> modes;
    PeriodicInfo search;                 // the orbit search (python info['orbit_search'])
    const std::vector<double> X_seed = X;
    DrivenEval o;
    bool has_eN = false;
    double eN = std::numeric_limits<double>::quiet_NaN();
    if (popts.route_evolve) {
        ctx.evolve(X, has_k, key, gv, pss, sp, popts.max_transient, false, search, X, o, eN, hist, ehist, modes);
        has_eN = true;
    } else {
    o = ctx.evaluate(X, has_k, key, gv, pss, sp);
    X = o.X_start;

    std::string mode = "newton";
    double g_retry = INF;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> pic;
    double pic_best = INF;
    int32_t pic_stall = 0;
    double ptc_best = INF;
    int32_t ptc_stall = 0;
    double delta = 1.0;
    int32_t weak = 0;
    int32_t refine = 0;
    int32_t it = 0;
    double best_g = INF, best_e = INF;   // in the globalisation measure
    DrivenEval o_best = o;
    int32_t best_it = 0;
    double drift_last = 0.0;    // the neutral drift of the last iterate with a Newton correction
    bool polish = true;
    std::string fallback = "ptc";
    int32_t tr_left = popts.max_transient;
    bool tr_fail = false;
    // (dx, dxbar, lam) of the last accepted Newton step (python newton_damping_start)
    bool has_pred = false;
    std::vector<double> pred_dx, pred_dxbar;
    double pred_lam = 1.0;
    bool has_prev_sig = ctx.has_sig;                 // settled by the seed periods
    PatternSig prev_sig = ctx.sig_settled;

    while (true) {
        if (ctx.settle_mode && !ctx.gave_up && mode != "transient") {
            // python: periodic.iterate_driven_orbit -- the pattern of the accepted iterate against that of
            // the one before: the same -> settled (its own conserved quantities held); changed -> plain maps from it
            // until the pattern repeats (at most n_settle; no repeat ends the pattern control for this solve)
            PatternSig sg = DrivenCtx::signature(o.oo, o.pss, o.gv0, o.sp0);
            if (has_prev_sig && !(sg == prev_sig)) {
                ctx.unmark();
                ++ctx.cnt_resettle;
                if (tr_left > 0) {
                    auto XX = o.X_end;
                    bool hk = true;
                    ConfigKey kk = o.key_next;
                    auto gg = o.gv_next;
                    std::vector<std::pair<int32_t, int32_t>> ps_;
                    for (const auto& pa : o.pend_end) ps_.emplace_back(pa.gate, pa.value);
                    auto sp_ = o.sp_next;
                    try {
                        const int32_t k = ctx.settle(XX, hk, kk, gg, ps_, sp_, &sg, 0, tr_left);
                        tr_left -= k;
                        if (!ctx.has_sig) ctx.gave_up = true;
                        o = ctx.evaluate(XX, hk, kk, gg, ps_, sp_);
                        X = o.X_start;
                        sg = DrivenCtx::signature(o.oo, o.pss, o.gv0, o.sp0);
                        if (ctx.has_sig && !(sg == ctx.sig_settled)) ctx.unmark();
                    } catch (const PwlException& err) {
                        ctx.record_err(err);
                        ctx.unmark();
                        ctx.gave_up = true;
                    }
                } else {
                    ctx.gave_up = true;
                }
            } else if (!ctx.has_sig) {
                ctx.mark(sg);
            }
            ctx.rehold(o);
            prev_sig = std::move(sg);
            has_prev_sig = true;
        }
        double r = o.r;
        std::vector<double> dxN;
        // a residual along a direction of multiplier 1 (newton_correction) beyond rounding: no orbit within the
        // current pattern, whatever r says against the state's own scale (python iterate_driven_orbit)
        double drift = 0.0;
        if (!X.empty() && (mode == "newton" || r <= popts.tol)) {
            const Matrix& J = ctx.ensure_jac(o);
            auto [dx, ee] = ctx.correction(o, J, o.F, nullptr, &drift);
            dxN = std::move(dx);
            eN = ee;
            has_eN = true;
            drift_last = drift;
        } else {
            has_eN = false;
            eN = std::numeric_limits<double>::quiet_NaN();
        }
        hist.push_back(r);
        ehist.push_back(eN);
        modes.push_back(mode);

        // the iterate in the globalisation measure: residual g, correction eW (python iterate_driven_orbit)
        std::vector<double> s_g = measure_scales(o.ms, o.F);
        double g = ctx.global_residual(o, s_g);
        std::vector<double> s_k;
        double eW = INF;
        if (has_eN) {
            s_k = measure_scales(o.ms, dxN);
            eW = wnorm(dxN, s_k);
        }
        if (g < 0.5 * best_g || (has_eN && eW < 0.5 * best_e)) best_it = it;
        if (g < best_g) o_best = o;
        best_g = std::min(best_g, g);
        if (has_eN) best_e = std::min(best_e, eW);

        const bool drifting = drift > 0.0;
        if (r <= popts.tol && (!has_eN || eN <= popts.tol) && !drifting) {
            if (has_eN && refine < 8 && polish) {
                polish = false;
                ctx.polish_step(X, o, dxN, eN, s_k, hist, ehist, modes);
            }
            break;
        }
        if (r <= popts.tol && refine >= 6 && !drifting && ctx.motion_closed(o)) break;

        // stagnation: no halving of r or e in 60 iterations; the physical transient of the fallback (plain periods,
        // which follow a constant drift per period to the orbit it ends in) is bounded by max_transient instead
        // A drift along a neutral direction goes to the transient at once: Newton has no step along it and a
        // pseudo-transient step would extrapolate it
        bool stag = (it - best_it) > 60 && fallback != "transient";
        if ((stag || (drifting && mode != "transient")) && fallback != "transient" && popts.max_transient > 0) {
            fallback = "transient";
            mode = "transient";
            best_it = it;
            stag = false;
        }
        if (drifting && fallback == "transient" && mode != "transient" && tr_left > 0) mode = "transient";
        if (it >= popts.max_iter || stag || (mode == "transient" && tr_left <= 0)) {
            auto sc_e = o.sc;
            std::vector<int32_t> ord(n);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                return std::abs(o.F[a]) / sc_e[a] > std::abs(o.F[b]) / sc_e[b];
            });
            if (ord.size() > 4) ord.resize(4);

            auto sub = ctx.diagnose_subharmonic(&o_best);
            if (!sub.found && (&o != &o_best)) sub = ctx.diagnose_subharmonic(&o);
            if (!sub.found) sub = ctx.diagnose_subharmonic(nullptr);

            ErrorInfo err;
            err.status = PWL_ERR_CONVERGENCE;
            std::ostringstream os;
            const char* reason = stag ? "stagnation"
                                      : ((it >= popts.max_iter) ? "iteration limit"
                                                                : (tr_fail ? "engine error in the transient fallback"
                                                                           : "transient budget"));
            os << "steady state not converged after " << it << " iterations and " << ctx.cnt_transient
               << " transient periods (" << reason << "), residual history [";
            size_t hs0 = (hist.size() > 15) ? (hist.size() - 15) : 0;
            for (size_t k = hs0; k < hist.size(); ++k) {
                if (k > hs0) os << ", ";
                os << "'" << fmt_e(hist[k], 2) << "'";
            }
            os << "]; largest scaled residuals: ";
            for (size_t k = 0; k < ord.size(); ++k) {
                if (k > 0) os << ", ";
                os << net.x_names[ord[k]] << " " << fmt_e(std::abs(o.F[ord[k]]) / sc_e[ord[k]], 2);
            }
            os << "; modes ";
            size_t ms0 = (modes.size() > 15) ? (modes.size() - 15) : 0;
            for (size_t k = ms0; k < modes.size(); ++k) {
                if (k > ms0) os << " ";
                os << modes[k];
            }
            os << " -- far from the orbit with very slow modes (e.g. a voltage multiplier at very light load from rest): "
               << "start from a nearby solution, e.g. continuation(sim, <load element>, <value>) / sim.steady_state_continuation(...), "
               << "or steady_state(x0=res.x0, key0=res.key_start)";
            if (ctx.eng_n > 0) {
                os << "; " << ctx.eng_n << " trial runs raised engine errors, last: " << ctx.eng_last;
            }
            if (sub.found) {
                os << "; the transient approaches a period-" << sub.p << " pattern (" << sub.p
                   << "-period residual " << fmt_e(sub.residual, 1) << " after " << sub.len
                   << " periods): no period-1 orbit attracts here -- its period-" << sub.p
                   << " orbit: steady_state(nper=" << sub.p << ")";
            }
            if (drift_last > 0.0) {
                os << "; the period map has a direction of multiplier 1 (J - I singular to rounding) along which the "
                   << "state drifts by " << fmt_e(drift_last, 2)
                   << " of its scale per period: no periodic orbit within this switching pattern";
            }
            err.message = os.str();
            err.engine_errors = ctx.eng_n;
            err.last_engine_error = ctx.eng_last;
            err.subharmonic = sub.found ? sub.p : -1;
            throw PwlException(std::move(err));
        }

        ++it;
        if (mode == "transient") {
            int32_t blk = std::min(25, tr_left);
            auto XX = o.X_end;
            bool hk = true;
            ConfigKey kk = o.key_next;
            auto gg = o.gv_next;
            std::vector<std::pair<int32_t, int32_t>> ps_;
            for (const auto& pa : o.pend_end) ps_.emplace_back(pa.gate, pa.value);
            auto sp_ = o.sp_next;
            try {
                for (int32_t j = 0; j < blk; ++j) {
                    ctx.plain_step(XX, hk, kk, gg, ps_, sp_);
                    ++ctx.cnt_transient;
                }
                tr_left -= blk;
                o = ctx.evaluate(XX, hk, kk, gg, ps_, sp_);
            } catch (const PwlException& err) {
                ctx.record_err(err);
                tr_left = 0;
                tr_fail = true;
                continue;
            }
            X = o.X_start;
            mode = "newton";
            has_prev_sig = false;              // the pattern is compared from this iterate on
            continue;
        }

        if (mode == "newton") {
            // first damping factor: Deuflhard's predictor from the previous accepted step (python
            // newton_damping_start)
            double lam0 = 1.0;
            if (has_pred && has_eN && pred_dx.size() == dxN.size()) {
                const double den = wnorm_diff(pred_dxbar, 1.0, dxN, -1.0, s_k) * wnorm(dxN, s_k);
                if (den > 0.0) lam0 = std::min(1.0, pred_lam * wnorm(pred_dx, s_k) * wnorm(pred_dxbar, s_k) / den);
            }
            DrivenCtx::TrialOut tr;
            if (has_eN) tr = ctx.newton_trial(o, X, dxN, s_k, lam0, false);
            if (tr.ok) {
                ++ctx.cnt_newton;
                has_pred = true;
                pred_dx = dxN;
                pred_dxbar = std::move(tr.dxbar);
                pred_lam = tr.lam;
                weak = (tr.lam < 0.25) ? (weak + 1) : 0;
                if (r <= popts.tol) ++refine;
                X = tr.acc.X_start;
                o = std::move(tr.acc);
                if (weak < 3) continue;
            }
            has_pred = false;
            if (r <= popts.tol && !tr.ok && !drifting && ctx.motion_closed(o)) break;
            ++ctx.cnt_newton_fail;
            weak = 0;
            s_g = measure_scales(o.ms, o.F);
            g = ctx.global_residual(o, s_g);
            g_retry = 0.1 * g;
            mode = fallback;
            delta = 1.0;
            ptc_best = g;
            ptc_stall = 0;
            continue;
        }
        has_pred = false;

        if (mode == "picard") {
            ++ctx.cnt_picard;
            if (!pic.empty() && pic.back().first.size() != X.size()) pic.clear();
            pic.emplace_back(X, o.F);
            if (pic.size() > 6) pic.erase(pic.begin());
            std::vector<double> sc(s_g.size());
            for (size_t i = 0; i < sc.size(); ++i) sc[i] = (s_g[i] > 0.0) ? s_g[i] : 1.0;
            const int32_t N_ = static_cast<int32_t>(X.size());
            std::vector<std::vector<double>> cands;
            if (pic.size() >= 2 && N_ > 0) {
                const int32_t nh = static_cast<int32_t>(pic.size());
                Matrix dF(N_, nh - 1), rhsF(N_, 1);
                for (int32_t i = 0; i < N_; ++i) {
                    rhsF(i, 0) = pic.back().second[i] / sc[i];
                    for (int32_t j = 0; j < nh - 1; ++j) {
                        dF(i, j) = (pic[j + 1].second[i] - pic[j].second[i]) / sc[i];
                    }
                }
                Matrix gm;
                if (BlasLapack::instance().lstsq(dF, rhsF, gm)) {
                    std::vector<double> xc(N_);
                    for (int32_t i = 0; i < N_; ++i) {
                        double v = pic.back().first[i] + pic.back().second[i];
                        for (int32_t j = 0; j < nh - 1; ++j) {
                            double dXij = (pic[j + 1].first[i] + pic[j + 1].second[i]) -
                                          (pic[j].first[i] + pic[j].second[i]);
                            v -= dXij * gm(j, 0);
                        }
                        xc[i] = v;
                    }
                    cands.push_back(std::move(xc));
                }
            }
            bool use_plain = false;
            DrivenEval acc;
            bool has_acc = false;
            const size_t n_try = cands.size() + 1;
            for (size_t ic = 0; ic < n_try; ++ic) {
                try {
                    DrivenEval ot;
                    if (ic < cands.size()) {
                        ot = ctx.evaluate(cands[ic], true, o.key_next, o.gv0, o.pss, o.sp0);
                    } else {
                        std::vector<std::pair<int32_t, int32_t>> ps_;
                        for (const auto& pa : o.pend_end) ps_.emplace_back(pa.gate, pa.value);
                        ot = ctx.evaluate(o.X_end, true, o.key_next, o.gv_next, ps_, o.sp_next);
                        use_plain = true;
                    }
                    if (ctx.global_residual(ot, s_g) < 2.0 * pic_best || ic + 1 == n_try) {
                        acc = std::move(ot);
                        has_acc = true;
                        break;
                    }
                } catch (const PwlException& err) {
                    ctx.record_err(err);
                }
                (void)use_plain;
            }
            if (!has_acc) {
                mode = "ptc";
                delta = 1.0;
                ptc_best = g;
                ptc_stall = 0;
                continue;
            }
            X = acc.X_start;
            o = std::move(acc);
            const double ga = ctx.global_residual(o, s_g);
            if (ga < 0.9 * pic_best) { pic_best = ga; pic_stall = 0; }
            else ++pic_stall;
            if (ga <= g_retry || o.r <= popts.tol) mode = "newton";
            else if (pic_stall >= 15) {
                mode = "ptc";
                delta = 1.0;
                ptc_best = ga;
                ptc_stall = 0;
            }
            continue;
        }

        // PTC
        ++ctx.cnt_ptc;
        const Matrix& Jp = ctx.ensure_jac(o);
        auto dx = newton_correction(net, *cache, Jp, o.F, o.oo.key_start, true, delta, o.sc, o.hold.get());
        bool has_ot = false;
        DrivenEval ot;
        try {
            auto Xtry = X;
            for (size_t i = 0; i < Xtry.size(); ++i) Xtry[i] += dx[i];
            ot = ctx.evaluate(Xtry, true, o.key_next, o.gv0, o.pss, o.sp0);
            if (ot.F.size() != o.F.size()) throw PwlException(PWL_ERR_PWL, "structure change");
            has_ot = true;
        } catch (const PwlException& err) {
            ctx.record_err(err);
        }
        // delta follows the ratio of the period residuals in the globalisation measure (python driven_ptc_trial)
        bool to_picard = false;
        const double gt = has_ot ? ctx.global_residual(ot, s_g) : INF;
        if (!has_ot || (gt > 2.0 * g && delta > 1e-3)) {
            delta *= 0.25;
            to_picard = (delta < 1e-3);
        } else {
            double q = g / std::max(gt, 1e-300);
            delta = delta * ((q >= 1.0) ? std::clamp(q, 2.0, 10.0) : std::max(q, 0.5));
            delta = std::clamp(delta, 1e-2, 1e15);
            X = ot.X_start;
            o = std::move(ot);
            if (gt < 0.9 * ptc_best) { ptc_best = gt; ptc_stall = 0; }
            else ++ptc_stall;
            if (delta > 1e8 || gt <= g_retry) mode = "newton";
            to_picard = (ptc_stall >= 20);
        }
        if (to_picard) {
            const double gp = ctx.global_residual(o, s_g);
            mode = "picard";
            pic_best = gp;
            pic_stall = 0;
            g_retry = std::min(g_retry, 0.1 * gp);
        }
    }

    // the orbit Newton reached is unstable and orbit='stable': leave it along its unstable direction on the side of
    // the start state, then time evolution with local Newton attempts (python solve_driven_orbit)
    if (!popts.orbit_any) {
        const auto fl = ctx.stability(o);
        if (!orbit_acceptable(fl)) {
            PeriodicInfo::LeftOrbit L;
            L.mu_max = fl.mu_max;
            L.mu_top = fl.mu_top;
            L.origin = ctx.s;
            L.x0.assign(X.begin(), X.begin() + n);
            L.iterations = static_cast<int32_t>(hist.size()) - 1;
            L.stability = fl.stability;
            search.search_left.push_back(std::move(L));
            if (ctx.settle_mode) {
                ctx.unmark();
                ctx.gave_up = true;
            }
            int32_t side = 0;
            // a grazing orbit is left along the growing direction of its worst side
            auto Xd = ctx.escape_start(o, X, X_seed, side, fl.has_J_worst ? &fl.J_worst : nullptr);
            search.search_side = side;
            DrivenEval o_ = o;
            ctx.evolve(Xd, true, o_.key_next, o_.gv0, o_.pss, o_.sp0, popts.max_transient - ctx.cnt_transient, true,
                       search, X, o, eN, hist, ehist, modes);
            has_eN = true;
        }
    }
    }   // route 'newton'

    // python periodic.solve_driven_orbit: an orbit reached by the time evolution holds the quantities of its own
    // switching pattern (info pattern_settled keeps the settling phase's verdict)
    const bool pattern_settled = ctx.settled_on;
    if (popts.route_evolve || !search.search_left.empty()) {
        ctx.mark(DrivenCtx::signature(o.oo, o.pss, o.gv0, o.sp0));
    }

    // python periodic.solve_driven_orbit: a solution reached where the pattern is not compared
    // (a transient block) may have left the settled pattern; the quantities held along it are then not conserved on
    // the solution's orbit: hold the structural ones only, and the solution stands only if r stays <= tol
    if (ctx.settled_on && !(DrivenCtx::signature(o.oo, o.pss, o.gv0, o.sp0) == ctx.sig_settled)) {
        ctx.unmark();
        ctx.rehold(o);
        if (o.r > popts.tol) {
            throw PwlException(PWL_ERR_CONVERGENCE,
                               "steady state: the solution left the settled switching pattern and its residual "
                               "without the quantities held along that pattern is " + fmt_e(o.r, 2) + " > tol");
        }
        hist.back() = std::max(hist.back(), o.r);
    }

    scales.tracking = false;

    PeriodicOutput res_out;
    PeriodicInfo& info = res_out.info;
    info.iterations = static_cast<int32_t>(hist.size()) - 1;
    info.residual = hist.back();
    info.history = std::move(hist);
    info.has_error_estimate = has_eN;
    info.error_estimate = eN;
    info.error_history = std::move(ehist);
    info.modes = std::move(modes);
    info.fd_jacobians = ctx.cnt_fd;
    info.ptc_steps = ctx.cnt_ptc;
    info.picard_steps = ctx.cnt_picard;
    info.newton_steps = ctx.cnt_newton;
    info.newton_failures = ctx.cnt_newton_fail;
    info.transient_periods = ctx.cnt_transient;
    info.structure_changes = ctx.cnt_struct;
    info.tol_event_core = timing.tolerance;   // (compatibility) the event tolerance the core used
    info.settle_periods = ctx.cnt_settle;
    info.pattern_changes = ctx.cnt_resettle;
    info.settle_mode = ctx.settle_mode;
    info.pattern_settled = pattern_settled;
    ctx.held_vals.clear();                       // only the quantities held at the solution
    ctx.make_hold(o.oo, true);
    info.conserved.assign(ctx.held_vals.begin(), ctx.held_vals.end());
    info.conserved_residual = o.r_held;          // not part of r (held_residual)
    // ... and it must be rounding (else ConvergenceError); its rounding scale
    info.conserved_rounding = o.oo.stiffness_span;
    check_conserved_residual(o.r_held, info.conserved_rounding, popts.tol, ctx.held_vals, "steady state");
    info.start_jumps = stats.start_jumps - sj0;
    info.cpu_s = now_s() - t_start;
    info.configs = static_cast<int64_t>(cache->config_count());
    info.events_per_period = (sym && sym->active) ? (2 * o.oo.n_ev) : o.oo.n_ev;
    for (size_t k = 0; k < o.pss.size(); ++k) {
        info.pending.push_back({X[n + k], o.pss[k].first, o.pss[k].second, false, {}});
    }
    info.gv0 = o.gv0;
    info.symmetry = (sym && sym->active);
    info.nper = popts.nper;
    if (has_eN && eN > std::max(1e3 * popts.tol, 1e-6)) {
        info.warnings.push_back({"UserWarning", "steady state: residual " + fmt_e(info.residual, 2) +
                                                " converged but the Newton error estimate is " + fmt_e(eN, 2) +
                                                " (non-smooth period map)"});
    }

    floquet_report(ctx.stability(o), info);
    info.has_search = true;
    info.search_left = std::move(search.search_left);
    info.search_met = ctx.search_met;
    info.search_grazing = ctx.search_grazing;
    info.search_grazing_orbits = ctx.search_grazing_orbits;
    info.search_side = search.search_side;
    info.search_evolve_periods = ctx.cnt_evolve;
    info.search_local_attempts = ctx.cnt_local;
    info.search_local_steps = ctx.cnt_local_steps;
    info.search_classify_runs = ctx.cnt_classify_runs;
    info.search_border_candidates = ctx.cnt_border_candidates;
    info.search_border_screened = ctx.cnt_border_screened;

    const double t1 = now_s();
    std::vector<double> x_org(X.begin(), X.begin() + n);

    auto sym_verdict = [&](const std::vector<double>& Ff) -> std::vector<double> {
        std::vector<double> sc_(o.sc.begin(), o.sc.begin() + n);
        const Matrix& J_ = ctx.ensure_jac(o);
        Matrix JT(n, n, 0.0);
        if (n > 0) {
            Matrix JG(n, n);
            for (int32_t r = 0; r < n; ++r) std::memcpy(JG.row(r), J_.row(r), static_cast<size_t>(n) * sizeof(double));
            BlasLapack::instance().gemm(false, false, n, n, n, 1.0, JG.ptr(), n, JG.ptr(), n, 0.0, JT.ptr(), n);
        }
        auto hold_f = ctx.make_hold(o.oo, false);
        auto dxf = newton_correction(net, *cache, JT, Ff, o.oo.key_start, false, 0.0, sc_, hold_f.get());
        double sr = 0.0, se = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            sr = std::max(sr, std::abs(Ff[i]) / sc_[i]);
            se = std::max(se, std::abs(dxf[i]) / sc_[i]);
        }
        info.has_sym_metrics = true;
        info.symmetry_residual = sr;
        info.symmetry_error = se;
        return dxf;
    };

    auto sym_reject = [&](const std::vector<double>& dxf, bool& triggered_fb, PeriodicOutput& fb_out) -> bool {
        double es = info.symmetry_error, rs_ = info.symmetry_residual;
        if (es <= std::max(1e3 * popts.tol, 1e-6)) {
            if (es > std::max(1e2 * popts.tol, 1e-7)) {
                info.warnings.push_back({"UserWarning",
                    "steady state with half-period symmetry: the symmetric solution is " + fmt_e(es, 2) +
                    " of the state scales from the periodic orbit (full-period residual " + fmt_e(rs_, 2) +
                    "): the declared map holds only approximately at this operating point"});
            }
            triggered_fb = false;
            return false;
        }
        std::string msg = "the declared half-period symmetry does not hold at this operating point: "
                          "the symmetric solution is " + fmt_e(es, 2) +
                          " of the state scales from the periodic orbit (full-period residual " + fmt_e(rs_, 2) +
                          "), e.g. a source or element changed after set_symmetry() or an asymmetric parasitic";
        if (popts.symmetry_mode != 2) {
            throw PwlException(PWL_ERR_SYMMETRY, msg + "; solve without symmetry or with symmetry='fallback'");
        }
        PeriodicOptions fb_opts = popts;
        fb_opts.symmetry_mode = 0;
        fb_opts.has_x0 = true;
        fb_opts.x0.resize(n);
        for (int32_t i = 0; i < n; ++i) fb_opts.x0[i] = x_org[i] + dxf[i];
        fb_opts.has_key0 = true;
        fb_opts.key0 = o.key_next;
        fb_opts.has_gv0 = true;
        fb_opts.gv0 = o.gv0;
        fb_opts.origin_mode = (ctx.s == 0.0) ? 0 : (ctx.auto_origin ? 2 : 1);
        fb_opts.origin_s = ctx.s;
        fb_out = solve_driven_orbit(net, cache, triggers, timing, run_opts, u_vec,
                                    scales, run_state, interval_state, stats, nullptr, fb_opts);
        fb_out.info.warnings.push_back({"UserWarning", "steady state: " + msg + " -- solved over the full period"});
        fb_out.info.has_sym_fallback = true;
        fb_out.info.sym_fb_error = es;
        fb_out.info.sym_fb_residual = rs_;
        fb_out.info.sym_fb_iters = info.iterations;
        fb_out.info.sym_fb_cpu_s = info.cpu_s;
        triggered_fb = true;
        return true;
    };

    if (sym && sym->active && (!popts.record || ctx.s != 0.0)) {
        auto of_ = run_core(net, *cache, triggers, timing, run_opts, u_vec,
                            scales, run_state, interval_state, stats,
                            x_org.data(), ctx.s, ctx.s + T, &o.key_next, false, nullptr,
                            o.gv0.empty() ? nullptr : o.gv0.data());
        bool fb = false;
        PeriodicOutput fb_out;
        if (sym_reject(sym_verdict(of_.dx), fb, fb_out)) return fb_out;
    }

    info.origin = ctx.s;
    info.has_origin_state = true;
    info.origin_state.x0 = x_org;
    info.origin_state.key0 = o.key_next;
    info.origin_state.gv0 = o.gv0;
    info.origin_state.pending0 = info.pending;
    for (const auto& f : o.sp0) info.origin_state.suppress_trig_indices.push_back(f.el);

    std::vector<double> x = x_org;
    ConfigKey kr = o.key_next;
    std::vector<int32_t> gr = o.gv0;
    std::vector<PendingAction> p0 = info.pending;
    std::vector<EventId> spr = o.sp0;
    if (ctx.s != 0.0) {
        double s0 = ctx.s;
        std::vector<PendingAction> p0_abs = p0;
        for (auto& pa : p0_abs) pa.t += s0;
        auto spr_s = canon_suppressed(spr);
        auto o2 = run_core(net, *cache, triggers, timing, run_opts, u_vec,
                           scales, run_state, interval_state, stats,
                           x.data(), s0, Tp, &kr, false, nullptr,
                           gr.empty() ? nullptr : gr.data(), -1,
                           p0_abs.empty() ? nullptr : &p0_abs,
                           spr_s.empty() ? nullptr : &spr_s);
        x = std::move(o2.x);
        kr = std::move(o2.key);
        gr = std::move(o2.gv);
        for (const auto& [gi, val] : timing.edges_at(Tp)) {
            if (gi >= 0 && gi < static_cast<int32_t>(gr.size())) gr[gi] = val;
        }
        p0 = std::move(o2.pending);
        for (auto& pa : p0) pa.t -= Tp;
        spr = std::move(o2.suppress);
        info.pending = p0;
        info.gv0 = gr;
        info.cpu_transfer_s = now_s() - t1;
    }
    for (const auto& f : canon_suppressed(spr)) info.suppress_trig_indices.push_back(f.el);
    info.stiffness = o.oo.stiffness;

    if (!popts.record) {
        build_stiff_warning("steady state", info.stiffness, cache->options().precision, info.warnings);
        res_out.x0 = std::move(x);
        res_out.key = std::move(kr);
        return res_out;
    }

    auto ts = sample_times(T, 0.0, Tp, static_cast<double>(popts.nsamp), 0.0);
    Recorder rec(cache->net(), cache, triggers, std::move(ts));
    auto spr_s = canon_suppressed(spr);
    timers::Scoped tm_rec(timers::SS_RECORD_RUN);
    auto ofin = run_core(net, *cache, triggers, timing, run_opts, u_vec,
                         scales, run_state, interval_state, stats,
                         x.data(), 0.0, Tp, &kr, false, &rec,
                         gr.empty() ? nullptr : gr.data(), -1,
                         p0.empty() ? nullptr : &p0,
                         spr_s.empty() ? nullptr : &spr_s);
    rec.set_audit_info({scales.viq.begin(), scales.viq.end()}, scales.has_viq, run_opts.near_ideal);

    info.cpu_record_s = now_s() - t1;
    info.cpu_total_s = now_s() - t_start;
    double pr = 0.0;
    for (int32_t i = 0; i < n; ++i) pr = std::max(pr, std::abs(ofin.dx[i]) / o.sc[i]);
    info.period_residual = pr;
    info.stiffness = ofin.stiffness;
    build_stiff_warning("steady state", info.stiffness, cache->options().precision, info.warnings);

    if (sym && sym->active && ctx.s == 0.0) {
        bool fb = false;
        PeriodicOutput fb_out;
        if (sym_reject(sym_verdict(ofin.dx), fb, fb_out)) return fb_out;
    }

    timers::Scoped tm_build(timers::SS_RESULT_BUILD);
    auto sim_res = std::make_shared<SimResult>(std::move(rec), T, "steady_state");
    AuditResult au = sim_res->audit(1e-6);
    info.has_complementarity = true;
    info.complementarity = au;
    build_audit_warning(au, info.warnings);

    res_out.result = std::move(sim_res);
    res_out.x0 = std::move(x);
    res_out.key = std::move(kr);
    return res_out;
}

// ============================================================================
// solve_section_orbit (Autonomous Poincare Shooting)
// ============================================================================
namespace {

PeriodicOutput solve_section_core(
    const CompiledNet& net, const std::shared_ptr<ConfigurationCache>& cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, int32_t section_idx, const std::string& section_name,
    const PeriodicOptions& popts) {
    if (popts.nper < 1) {
        throw PwlException(PWL_ERR_INPUT, "steady_state_autonomous: nper must be a positive integer");
    }
    const int32_t n = net.n;
    const double t_max = ((popts.t_max > 0.0) ? popts.t_max : (10.0 * timing.period)) *
                         static_cast<double>(popts.nper);
    const double t_start = now_s();
    const int64_t sj0 = stats.start_jumps;

    std::vector<int32_t> gv = popts.has_gv0 ? popts.gv0 : timing.initial;
    std::vector<PendingAction> pend = popts.pending0;
    std::stable_sort(pend.begin(), pend.end(), [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
    std::vector<std::pair<int32_t, int32_t>> pss;
    for (const auto& pa : pend) pss.emplace_back(pa.gate, pa.value);
    std::vector<EventId> sp = canon_suppressed(popts.suppress0);

    bool has_k = popts.has_key0;
    ConfigKey key = popts.has_key0 ? popts.key0 : ConfigKey{};

    int32_t cnt_struct = 0, cnt_picard = 0, cnt_fd = 0, cnt_newton = 0, cnt_newton_fail = 0;

    auto run_sec = [&](const std::vector<double>& XX, bool hk, const ConfigKey& kk,
                       const std::vector<int32_t>& gg,
                       const std::vector<std::pair<int32_t, int32_t>>& ps_,
                       bool jac_, const std::vector<EventId>& sp_in,
                       RunOutput& oo, std::vector<double>& Xe, ConfigKey& kn,
                       std::vector<int32_t>& gn, std::vector<std::pair<int32_t, int32_t>>& psn,
                       std::vector<PendingAction>& pe, std::vector<EventId>& spn) {
        std::vector<PendingAction> p0;
        for (size_t k = 0; k < ps_.size(); ++k) {
            p0.push_back({XX[n + k], ps_[k].first, ps_[k].second, false, {}});
        }
        auto sp_s = canon_suppressed(sp_in);
        oo = run_core(net, *cache, triggers, timing, run_opts, u_vec,
                      scales, run_state, interval_state, stats,
                      XX.data(), 0.0, t_max, hk ? &kk : nullptr, jac_, nullptr,
                      gg.empty() ? nullptr : gg.data(), section_idx,
                      p0.empty() ? nullptr : &p0,
                      sp_s.empty() ? nullptr : &sp_s,
                      popts.nper);
        if (!oo.has_sec_hit) {
            throw PwlException(PWL_ERR_PWL, "section trigger '" + section_name +
                                            "' did not fire within t_max = " + fmt_g(t_max, 6) + " s");
        }
        double ts_v = oo.t;
        gn = oo.gv;            // the section's own action is applied by the run at the section
        pe = oo.pending;
        for (auto& pa : pe) pa.t -= ts_v;
        psn.clear();
        for (const auto& pa : pe) psn.emplace_back(pa.gate, pa.value);
        Xe = oo.x;
        for (const auto& pa : pe) Xe.push_back(pa.t);
        kn = oo.key;
        spn = canon_suppressed(oo.suppress);
    };

    std::vector<double> X = popts.has_x0 ? popts.x0 : net.x0_default;
    for (const auto& pa : pend) X.push_back(pa.t);

    for (int32_t i = 0; i < popts.n_init; ++i) {
        RunOutput oo;
        std::vector<double> Xe;
        ConfigKey kn;
        std::vector<int32_t> gn;
        std::vector<std::pair<int32_t, int32_t>> psn;
        std::vector<PendingAction> pe;
        std::vector<EventId> spn;
        run_sec(X, has_k, key, gv, pss, false, sp, oo, Xe, kn, gn, psn, pe, spn);
        X = std::move(Xe);
        key = std::move(kn);
        has_k = true;
        gv = std::move(gn);
        pss = std::move(psn);
        sp = std::move(spn);
    }

    struct SecEval {
        RunOutput oo;
        std::vector<double> X_start;
        std::vector<double> X_end;
        std::vector<double> F;
        std::vector<std::pair<int32_t, int32_t>> pss;
        std::vector<int32_t> gv0;
        std::vector<PendingAction> pe;
        std::vector<EventId> sp0;
        ConfigKey key;
        std::vector<double> sc;
        double r = 0.0;
        double r_held = 0.0;                    // residual component along the held quantities
        std::shared_ptr<HeldQuantities> hold;   // held quantities of this evaluation
        bool has_J = false;
        Matrix J;
    };

    // conserved quantities held at their value in the seed (the user's state after transient periods,
    // which conserve them); python periodic.iterate_section_orbit hold
    const std::vector<double> x_user_sec(X.begin(), X.begin() + n);
    std::map<std::string, double> held_sec;
    std::vector<std::pair<std::string, std::vector<double>>> fixed_sec;
    bool fixed_sec_ready = false;
    auto make_hold_sec = [&](const RunOutput& oo) -> std::shared_ptr<HeldQuantities> {
        return held_quantities(net.cgraph, oo.x_start, x_user_sec, n, held_sec, fixed_sec, fixed_sec_ready, true,
                               nullptr, nullptr);
    };

    scales.tracking = true;
    struct ClearTrack { bool& f; ~ClearTrack() { f = false; } } clr_trk{scales.tracking};

    auto ev_sec = [&](std::vector<double> XX, bool hk, ConfigKey kk,
                      std::vector<int32_t> gg, std::vector<std::pair<int32_t, int32_t>> ps_,
                      std::vector<EventId> sp_) -> SecEval {
        std::vector<DiscreteSig> seq;
        for (int32_t s_ = 0; s_ < 40; ++s_) {
            scales.maximum.resize(n);
            for (int32_t i = 0; i < n; ++i) scales.maximum[i] = std::abs(XX[i]);
            RunOutput oo;
            std::vector<double> Xe;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<PendingAction> pe;
            std::vector<EventId> spn;
            run_sec(XX, hk, kk, gg, ps_, true, sp_, oo, Xe, kn, gn, psn, pe, spn);
            auto sp_sorted = canon_suppressed(oo.suppress_start);
            sp_ = sp_sorted;
            if (psn == ps_ && gn == gg && spn == sp_sorted) {
                for (int32_t i = 0; i < n; ++i) {
                    scales.maximum[i] = std::max(scales.maximum[i], std::abs(oo.x[i]));
                }
                SecEval se;
                se.X_start.reserve(n + XX.size() - n);
                se.X_start.insert(se.X_start.end(), oo.x_start.begin(), oo.x_start.end());
                se.X_start.insert(se.X_start.end(), XX.begin() + n, XX.end());
                se.X_end = std::move(Xe);
                const size_t N_ = se.X_start.size();
                se.F.resize(N_);
                for (size_t i = 0; i < N_; ++i) se.F[i] = se.X_end[i] - se.X_start[i];
                register_residual(se.F, oo.register_rounding, n);
                se.pss = std::move(ps_);
                se.gv0 = std::move(gg);
                se.pe = std::move(pe);
                se.sp0 = std::move(sp_sorted);
                se.key = std::move(kn);
                se.sc = shooting_scales(net, scales, timing.period);
                double ts_safe = std::max(oo.t, 1e-300);
                for (size_t k = 0; k < se.pss.size(); ++k) se.sc.push_back(ts_safe);
                // r of the equations the bordered system solves (held_residual)
                se.hold = make_hold_sec(oo);
                std::tie(se.r, se.r_held) = held_residual(net, *cache, se.F, se.sc, se.hold.get(), oo.key_start);

                bool pend_ok = true;
                for (const auto& pa : se.pe) {
                    if (!pa.has_dtdx || pa.dtdx.size() != N_) { pend_ok = false; break; }
                }
                if (!oo.jac_bad && pend_ok) {       // a kink keeps the realized order's sensitivity
                    se.J.resize(static_cast<int32_t>(N_), static_cast<int32_t>(N_));
                    for (int32_t r = 0; r < n; ++r) {
                        std::memcpy(se.J.row(r), oo.Jz.row(r), N_ * sizeof(double));
                    }
                    for (size_t k = 0; k < se.pe.size(); ++k) {
                        std::memcpy(se.J.row(n + static_cast<int32_t>(k)), se.pe[k].dtdx.data(), N_ * sizeof(double));
                    }
                    se.has_J = true;
                }
                se.oo = std::move(oo);
                return se;
            }
            ++cnt_struct;
            seq.push_back({ps_, gg, canon_suppressed(sp_)});
            XX = std::move(Xe);
            kk = std::move(kn);
            hk = true;
            gg = std::move(gn);
            ps_ = std::move(psn);
            sp_ = std::move(spn);
        }
        seq.push_back({ps_, gg, canon_suppressed(sp_)});
        auto err = make_structure_error(net, triggers, timing.period, "at the section", seq, 40, false, 0.0);
        if (err.cycle >= 2) {
            err.subharmonic = err.cycle * popts.nper;
            err.message += "; its period-" + std::to_string(err.subharmonic) +
                           " orbit: steady_state_autonomous(section, nper=" + std::to_string(err.subharmonic) + ")";
        }
        throw PwlException(std::move(err));
    };

    auto ensure_sec_jac = [&](SecEval& oo) -> const Matrix& {
        if (oo.has_J) return oo.J;
        const int32_t N_ = static_cast<int32_t>(oo.X_start.size());
        Matrix J(N_, N_, 0.0);
        for (int32_t j = 0; j < N_; ++j) {
            double dxj = 1e-7 * oo.sc[j];
            auto Xp = oo.X_start;
            Xp[j] += dxj;
            RunOutput op;
            std::vector<double> Xe;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<PendingAction> pe;
            std::vector<EventId> spn;
            run_sec(Xp, oo.oo.has_key0, oo.oo.key0, oo.gv0, oo.pss, false, oo.sp0,
                    op, Xe, kn, gn, psn, pe, spn);
            if (psn != oo.pss) {
                throw PwlException(PWL_ERR_PWL, "structure change in the finite-difference Jacobian");
            }
            for (int32_t i = 0; i < N_; ++i) J(i, j) = (Xe[i] - oo.X_end[i]) / dxj;
        }
        oo.J = std::move(J);
        oo.has_J = true;
        ++cnt_fd;
        return oo.J;
    };

    auto corr_sec = [&](const SecEval& oo, const Matrix& J, const std::vector<double>& F,
                        const SecEval* at = nullptr) -> std::pair<std::vector<double>, double> {
        auto dx = newton_correction(net, *cache, J, F, oo.oo.key_start, false, 0.0, oo.sc,
                                    (at ? at : &oo)->hold.get());
        double e = 0.0;
        for (size_t i = 0; i < dx.size(); ++i) e = std::max(e, std::abs(dx[i]) / oo.sc[i]);
        return {std::move(dx), e};
    };

    int32_t eng_n = 0;
    std::string eng_last{};
    auto rec_err = [&](const PwlException& err) {
        if (err.info.status == PWL_ERR_EVENT_DENSITY) throw err;
        ++eng_n;
        eng_last = std::string(status_type_name(err.info.status)) + ": " + err.info.message.substr(0, 240);
    };

    std::vector<double> hist, ehist;
    SecEval o = ev_sec(X, has_k, key, gv, pss, sp);
    SecEval o_best = o;
    bool has_o_phys = false;
    SecEval o_phys;
    const SecEval o_start = o;
    bool moved = false;           // o is a Newton point, not on the transient from the start state
    X = o.X_start;
    int32_t it = 0, refine = 0, weak = 0;
    bool polish = true;
    int32_t tr_left = popts.max_transient, blk = 25;
    double e = std::numeric_limits<double>::quiet_NaN();

    auto raise_sec_err = [&](const char* what) -> void {
        struct SubRes { bool found = false; int32_t p = 0; double res = 0.0; int32_t len = 0; } sub;
        if (popts.diagnose_subharmonics) {
            std::vector<const SecEval*> cands;
            if (has_o_phys) cands.push_back(&o_phys);
            cands.push_back(&o_best);
            if (&o != &o_best) cands.push_back(&o);
            for (const SecEval* oo_p : cands) {
                auto XX = oo_p->X_end;
                ConfigKey kk = oo_p->key;
                auto gg = oo_p->gv0;
                auto ps_ = oo_p->pss;
                auto sp_ = oo_p->sp0;
                std::vector<double> sc_(oo_p->sc.begin(), oo_p->sc.begin() + n);
                struct Entry { std::vector<double> x; DiscreteSig sig; };
                std::vector<Entry> seq;
                auto dist_p = [&](int32_t pp) -> double {
                    bool same = true;
                    double d_ = 0.0;
                    for (int32_t i = 0; i < pp; ++i) {
                        const auto& A = seq[seq.size() - 1 - i];
                        const auto& B = seq[seq.size() - 1 - i - pp];
                        if (!(A.sig == B.sig)) { same = false; break; }
                        for (int32_t c = 0; c < n; ++c) d_ = std::max(d_, std::abs(A.x[c] - B.x[c]) / sc_[c]);
                    }
                    return same ? d_ : INF;
                };
                // python periodic.pattern_resolution: tol, at least the rounding of the composed map
                const double res_ = std::max(popts.tol, static_cast<double>(std::max<int32_t>(
                    1, static_cast<int32_t>(std::lround(timing.period / cache->options().h_base)))) *
                    std::numeric_limits<double>::epsilon());
                auto found_fn = [&](int32_t& emerging_out) -> bool {
                    double d1 = dist_p(1);
                    emerging_out = 0;
                    for (int32_t pp = 2; pp <= 8; ++pp) {
                        if (static_cast<size_t>(2 * pp) > seq.size()) break;
                        double dp = dist_p(pp);
                        if (d1 > 100.0 * std::max(dp, res_)) {
                            if (dp <= std::max(1e3 * popts.tol, 1e-4)) {
                                sub = {true, pp * popts.nper, dp, static_cast<int32_t>(seq.size())};
                                return true;
                            }
                            if (!emerging_out) emerging_out = pp;
                        }
                    }
                    return false;
                };
                bool hit = false;
                int32_t emerging = 0;
                try {
                    for (int32_t j = 0; j < 192; ++j) {
                        RunOutput oo_;
                        std::vector<double> Xe;
                        ConfigKey kn;
                        std::vector<int32_t> gn;
                        std::vector<std::pair<int32_t, int32_t>> psn;
                        std::vector<PendingAction> pe;
                        std::vector<EventId> spn;
                        run_sec(XX, true, kk, gg, ps_, false, sp_, oo_, Xe, kn, gn, psn, pe, spn);
                        XX = std::move(Xe);
                        kk = std::move(kn);
                        gg = std::move(gn);
                        ps_ = std::move(psn);
                        sp_ = std::move(spn);
                        seq.push_back({std::vector<double>(XX.begin(), XX.begin() + n), {ps_, gg, sp_}});
                        if (j == 23) {
                            double md = INF;
                            for (int32_t pp = 2; pp <= 8; ++pp) md = std::min(md, dist_p(pp));
                            if (md > 1e-2) break;
                        }
                        if (j >= 47 && ((j + 1) % 16 == 0)) {
                            hit = found_fn(emerging);
                            if (hit || !emerging) break;
                        }
                    }
                } catch (const PwlException&) {
                    continue;
                }
                if (seq.size() < 4) continue;
                if (!hit) hit = found_fn(emerging);
                if (hit || emerging) break;
            }
        }
        ErrorInfo err;
        err.status = PWL_ERR_CONVERGENCE;
        std::ostringstream extra;
        bool has_extra = false;
        if (eng_n > 0) {
            extra << eng_n << " trial runs raised engine errors (attribute last_engine_error)";
            has_extra = true;
        }
        if (sub.found) {
            if (has_extra) extra << "; ";
            extra << "the transient approaches a period-" << sub.p << " pattern of the section map ("
                  << sub.p << "-map residual " << fmt_e(sub.res, 1) << " after " << sub.len
                  << " maps): no period-" << popts.nper << " orbit attracts here, its period-" << sub.p
                  << " orbit: steady_state_autonomous(section, nper=" << sub.p << ")";
            has_extra = true;
        }
        std::ostringstream os;
        if (has_extra) {
            os << "autonomous steady state (" << what << "; " << extra.str() << ") not converged [";
        } else {
            os << "autonomous steady state not converged [";
        }
        for (size_t k = 0; k < hist.size(); ++k) {
            if (k > 0) os << ", ";
            os << pyfmt::repr(hist[k]);           // '%s' % hist: repr of the Python floats
        }
        os << "]";
        err.message = os.str();
        err.engine_errors = eng_n;
        err.last_engine_error = eng_last;
        err.subharmonic = sub.found ? sub.p : -1;
        throw PwlException(std::move(err));
    };

    while (true) {
        double r = o.r;
        if (r < o_best.r) o_best = o;
        bool has_dx = false;
        std::vector<double> dx;
        const Matrix* J_ptr = nullptr;
        try {
            J_ptr = &ensure_sec_jac(o);
            auto [d, ee] = corr_sec(o, *J_ptr, o.F);
            dx = std::move(d);
            e = ee;
            has_dx = true;
        } catch (const PwlException& err) {
            rec_err(err);
            J_ptr = nullptr;
            has_dx = false;
            e = std::numeric_limits<double>::quiet_NaN();
        }
        hist.push_back(r);
        ehist.push_back(e);

        if (r <= popts.tol && (!has_dx || e <= popts.tol)) {
            if (has_dx && e > 1e-3 * popts.tol && polish && refine < 8) {
                polish = false;
                try {
                    auto Xtry = X;
                    for (size_t i = 0; i < Xtry.size(); ++i) Xtry[i] += dx[i];
                    auto ot = ev_sec(Xtry, true, o.key, o.gv0, o.pss, o.sp0);
                    if (ot.F.size() == o.F.size()) {
                        const Matrix& Jt = ensure_sec_jac(ot);
                        auto [_d, et] = corr_sec(ot, Jt, ot.F);
                        if (ot.r <= r && et <= e) {
                            o = std::move(ot);
                            X = o.X_start;
                            e = et;
                            hist.push_back(o.r);
                            ehist.push_back(et);
                        }
                    }
                } catch (const PwlException& err) {
                    rec_err(err);
                }
            }
            break;
        }
        if (r <= popts.tol && refine >= 6) break;
        if (it >= popts.max_iter) raise_sec_err("iteration limit");
        ++it;

        double lam = 1.0;
        bool has_acc = false;
        SecEval acc;
        if (has_dx && J_ptr) {
            bool has_best = false;
            SecEval best;
            double best_lam = 1.0;
            for (int ls = 0; ls < 12; ++ls) {
                try {
                    auto Xtry = X;
                    for (size_t i = 0; i < Xtry.size(); ++i) Xtry[i] += lam * dx[i];
                    auto ot = ev_sec(Xtry, true, o.key, o.gv0, o.pss, o.sp0);
                    if (ot.F.size() != o.F.size()) throw PwlException(PWL_ERR_PWL, "structure change");
                    // held_residual
                    const double r_base = held_residual(net, *cache, ot.F, o.sc, ot.hold.get(), ot.oo.key_start).first;
                    auto [_d, es] = corr_sec(o, *J_ptr, ot.F, &ot);
                    bool allow_big = (lam * e <= 10.0 || (r_base <= 0.5 * r && es <= (1.0 - 0.25 * lam) * e));
                    if (allow_big && (!has_best || ot.r < best.r)) { best = ot; best_lam = lam; has_best = true; }
                    bool res_ok = (ot.r <= (1.0 - 0.5 * lam) * r) && allow_big;
                    bool mono_ok = (es <= (1.0 - 0.25 * lam) * e) &&
                                   (lam * e <= 1.0 || (ot.r <= 2.0 * r && r_base <= 2.0 * r));
                    if (res_ok || mono_ok) {
                        acc = std::move(ot);
                        has_acc = true;
                        break;
                    }
                } catch (const PwlException& err) {
                    rec_err(err);
                }
                lam *= 0.5;
            }
            if (!has_acc && has_best && best.r < r) {
                acc = std::move(best);
                lam = best_lam;
                has_acc = true;
            }
        }
        if (has_acc) {
            ++cnt_newton;
            weak = (lam < 0.25) ? (weak + 1) : 0;
            if (r <= popts.tol) ++refine;
            o = std::move(acc);
            moved = true;
            X = o.X_start;
            if (weak < 3) continue;
            if (o.r <= popts.tol) {
                try {
                    const Matrix& Jf = ensure_sec_jac(o);
                    auto [_d, ef] = corr_sec(o, Jf, o.F);
                    e = ef;
                } catch (const PwlException&) {
                    e = std::numeric_limits<double>::quiet_NaN();
                }
                hist.push_back(o.r);
                ehist.push_back(e);
                break;
            }
        } else if (r <= popts.tol) {
            break;
        }
        ++cnt_newton_fail;
        weak = 0;
        if (tr_left <= 0) raise_sec_err("transient budget");
        int32_t nb = std::min(blk, tr_left);
        // nb plain periods from an evaluation, and the evaluation after them (python: section_transient_recovery)
        auto plain_periods = [&](const SecEval& from) {
            auto XX = from.X_end;
            ConfigKey kk = from.key;
            auto gg = from.gv0;
            auto ps_ = from.pss;
            auto sp_ = from.sp0;
            for (int32_t j = 0; j < nb; ++j) {
                RunOutput oo_;
                std::vector<double> Xe;
                ConfigKey kn;
                std::vector<int32_t> gn;
                std::vector<std::pair<int32_t, int32_t>> psn;
                std::vector<PendingAction> pe;
                std::vector<EventId> spn;
                run_sec(XX, true, kk, gg, ps_, false, sp_, oo_, Xe, kn, gn, psn, pe, spn);
                XX = std::move(Xe);
                kk = std::move(kn);
                gg = std::move(gn);
                ps_ = std::move(psn);
                sp_ = std::move(spn);
                ++cnt_picard;
            }
            return ev_sec(XX, true, kk, gg, ps_, sp_);
        };
        try {
            o = plain_periods(o);
        } catch (const PwlException& err) {
            if (!moved) throw;
            // a Newton point from which the circuit does not come back to the section: the transient from the start state
            // goes on instead
            rec_err(err);
            o = plain_periods(has_o_phys ? o_phys : o_start);
        }
        moved = false;
        tr_left -= nb;
        blk *= 2;
        o_phys = o;
        has_o_phys = true;
        X = o.X_start;
    }

    scales.tracking = false;

    const double Tp = o.oo.t;
    PeriodicOutput res_out;
    PeriodicInfo& info = res_out.info;
    info.iterations = static_cast<int32_t>(hist.size()) - 1;
    info.residual = hist.back();
    info.history = std::move(hist);
    info.period = Tp;
    info.has_error_estimate = std::isfinite(e);
    info.error_estimate = e;
    info.error_history = std::move(ehist);
    info.cpu_s = now_s() - t_start;
    info.configs = static_cast<int64_t>(cache->config_count());
    for (size_t k = 0; k < o.pss.size(); ++k) {
        info.pending.push_back({X[n + k], o.pss[k].first, o.pss[k].second, false, {}});
    }
    info.gv0 = o.gv0;
    info.structure_changes = cnt_struct;
    info.tol_event_core = timing.tolerance;   // (compatibility) the event tolerance the core used
    info.conserved.assign(held_sec.begin(), held_sec.end());
    info.conserved_residual = o.r_held;          // not part of r (held_residual)
    // ... and it must be rounding (else ConvergenceError); its rounding scale
    info.conserved_rounding = o.oo.stiffness_span;
    check_conserved_residual(o.r_held, info.conserved_rounding, popts.tol, held_sec, "autonomous steady state");
    info.picard_periods = cnt_picard;
    info.fd_jacobians = cnt_fd;
    info.newton_steps = cnt_newton;
    info.newton_failures = cnt_newton_fail;
    info.key = o.key;
    for (const auto& f : canon_suppressed(o.sp0)) info.suppress_trig_indices.push_back(f.el);
    info.start_jumps = stats.start_jumps - sj0;
    info.nper = popts.nper;
    info.stiffness = o.oo.stiffness;
    if (std::isfinite(e) && e > std::max(1e3 * popts.tol, 1e-6)) {
        info.warnings.push_back({"UserWarning", "autonomous steady state: residual " + fmt_e(info.residual, 2) +
                                                " converged but the Newton error estimate is " + fmt_e(e, 2) +
                                                " (non-smooth Poincare map)"});
    }
    bool exact_sec = !o.oo.jac_bad;
    for (const auto& pa : o.pe) if (!pa.has_dtdx || pa.dtdx.size() != o.X_start.size()) exact_sec = false;
    const Matrix* J0_sec = nullptr;
    try {
        J0_sec = &ensure_sec_jac(o);
    } catch (const PwlException& err) {
        if (err.info.status == PWL_ERR_EVENT_DENSITY) throw;
    }
    if (J0_sec) {
        // the Poincare map's monodromy (the phase direction is projected out by the section), with the border test
        // (python periodic.solve_section_orbit)
        const int32_t products = std::max<int32_t>(1, static_cast<int32_t>(std::lround(timing.period / cache->options().h_base)));
        auto report = [&](const Matrix& J_) { return floquet_summary(J_, o.sc, products, false); };
        auto probe = [&](const std::vector<double>& XX, bool jac_) {
            BorderProbe<BorderSig> out;
            const std::vector<double> saved = scales.maximum;
            RunOutput op;
            std::vector<double> Xe;
            ConfigKey kn;
            std::vector<int32_t> gn;
            std::vector<std::pair<int32_t, int32_t>> psn;
            std::vector<PendingAction> pe;
            std::vector<EventId> spn;
            try {
                run_sec(XX, o.oo.has_key0, o.oo.key0, o.gv0, o.pss, jac_, o.sp0, op, Xe, kn, gn, psn, pe, spn);
            } catch (const PwlException& err) {
                scales.maximum = saved;
                if (err.info.status == PWL_ERR_EVENT_DENSITY) throw;
                return out;
            }
            scales.maximum = saved;
            out.ok = true;
            out.sig = BorderSig{op.pattern, kn, gn, psn};
            if (psn == o.pss) {
                out.G = Xe;
                out.has_G = true;
            }
            bool grads = true;
            for (const auto& pa : pe) if (!pa.has_dtdx || pa.dtdx.size() != XX.size()) grads = false;
            if (!jac_ || op.jac_bad || psn != o.pss || !grads) return out;
            const int32_t N_ = static_cast<int32_t>(XX.size());
            out.J.resize(N_, N_);
            for (int32_t r = 0; r < n; ++r) std::memcpy(out.J.row(r), op.Jz.row(r), static_cast<size_t>(N_) * sizeof(double));
            for (size_t k = 0; k < pe.size(); ++k) {
                std::memcpy(out.J.row(n + static_cast<int32_t>(k)), pe[k].dtdx.data(), static_cast<size_t>(N_) * sizeof(double));
            }
            out.has_J = true;
            return out;
        };
        std::vector<std::pair<int32_t, int32_t>> ps0;
        for (const auto& pa : o.pe) ps0.emplace_back(pa.gate, pa.value);
        const BorderSig sig0{o.oo.pattern, o.key, o.oo.gv, ps0};
        auto a0 = cache->lookup(o.oo.key_start);
        std::vector<double> z0(o.oo.z);
        for (int32_t i = 0; i < n; ++i) z0[i] = o.X_start[i];
        std::vector<char> fixed(static_cast<size_t>(n), 0);
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(net.x_kind_code.size()); ++i) {
            fixed[i] = net.x_kind_code[i] == 6 ? 1 : 0;      // generator states
        }
        const Matrix* cons = start_rows(*a0, z0, n, fixed);
        // the Poincare map is defined on the section: its guard rows join the constraints a probe direction keeps
        // (python periodic.solve_section_orbit)
        std::vector<const double*> sec_rows;
        for (int32_t d_ : {1, -1}) {
            const auto it = a0->ev_row.find(EventId{EV_TRIG, section_idx, d_});
            if (it != a0->ev_row.end()) sec_rows.push_back(a0->Cev.row(it->second));
        }
        Matrix cons_sec;
        if (!sec_rows.empty()) {
            const int32_t r0 = cons ? cons->rows : 0;
            cons_sec = Matrix(r0 + static_cast<int32_t>(sec_rows.size()), n, 0.0);
            for (int32_t r = 0; r < r0; ++r)
                for (int32_t j = 0; j < n; ++j) cons_sec(r, j) = (*cons)(r, j);
            for (size_t k = 0; k < sec_rows.size(); ++k)
                for (int32_t j = 0; j < n; ++j) cons_sec(r0 + static_cast<int32_t>(k), j) = sec_rows[k][j];
            cons = &cons_sec;
        }
        const auto fl = classify_orbit(*J0_sec, exact_sec, o.oo.jac_nonsmooth, sig0, o.X_start, n, o.sc, popts.tol,
                                       report, probe, cons, nullptr, fixed);
        floquet_report(fl, info);
        if (!popts.orbit_any && !orbit_acceptable(fl)) {
            // python periodic.record_section_solution: refused, the orbit carried by the error
            ErrorInfo err;
            err.status = PWL_ERR_CONVERGENCE;
            err.message = "autonomous steady state: the orbit Newton reached is " +
                          std::string(fl.stability == "unstable" ? "unstable"
                                      : "grazing (on a border of the Poincare map) with a growing or undetermined side") +
                          " (largest Floquet multiplier "
                          "|mu| = " + fmt_g(fl.mu_max, 6) + "): a solution of the periodic equations that a transient "
                          "leaves -- steady_state_autonomous(orbit='any') returns it; a transient from the start "
                          "state shows where the circuit goes";
            auto jnum = [](double v) -> std::string {
                if (std::isinf(v)) return v > 0 ? "1e309" : "-1e309";
                if (std::isnan(v)) return "null";
                return pyfmt::repr(v);
            };
            std::ostringstream js;
            js << "[{\"mu_max\":" << jnum(fl.mu_max) << ",\"mu_top\":[";
            for (size_t i = 0; i < fl.mu_top.size(); ++i) js << (i ? "," : "") << jnum(fl.mu_top[i]);
            js << "],\"x0\":[";
            for (int32_t i = 0; i < n; ++i) js << (i ? "," : "") << pyfmt::repr(X[i]);
            js << "],\"period\":" << pyfmt::repr(Tp) << "}]";
            err.unstable_json = js.str();
            throw PwlException(std::move(err));
        }
    }

    if (!popts.record) {
        res_out.x0.assign(X.begin(), X.begin() + n);
        res_out.period = Tp;
        res_out.key = o.key;
        return res_out;
    }

    auto ts = sample_times(timing.period, 0.0, Tp, static_cast<double>(popts.nsamp), Tp);
    Recorder rec(cache->net(), cache, triggers, std::move(ts));
    std::vector<PendingAction> p0 = info.pending;
    auto sp0_s = canon_suppressed(o.sp0);
    auto ofin = run_core(net, *cache, triggers, timing, run_opts, u_vec,
                         scales, run_state, interval_state, stats,
                         X.data(), 0.0, t_max, &o.key, false, &rec,
                         o.gv0.empty() ? nullptr : o.gv0.data(), section_idx,
                         p0.empty() ? nullptr : &p0,
                         sp0_s.empty() ? nullptr : &sp0_s,
                         popts.nper);
    rec.set_audit_info({scales.viq.begin(), scales.viq.end()}, scales.has_viq, run_opts.near_ideal);
    info.stiffness = ofin.stiffness;
    build_stiff_warning("autonomous steady state", info.stiffness, cache->options().precision, info.warnings);

    auto sim_res = std::make_shared<SimResult>(std::move(rec), Tp, "autonomous");
    res_out.result = std::move(sim_res);
    res_out.x0.assign(X.begin(), X.begin() + n);
    res_out.period = Tp;
    res_out.key = ofin.key_start;
    return res_out;
}

} // namespace

PeriodicOutput solve_section_orbit(
    const CompiledNet& net, std::shared_ptr<ConfigurationCache> cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, int32_t section_idx, const std::string& section_name,
    const PeriodicOptions& popts) {
    if (section_idx < 0 || section_idx >= static_cast<int32_t>(triggers.size())) {
        throw PwlException(PWL_ERR_INPUT, "unknown trigger '" + section_name + "'");
    }
    try {
        return solve_section_core(net, cache, triggers, timing, run_opts, u_vec,
                                  scales, run_state, interval_state, stats, section_idx, section_name, popts);
    } catch (const PwlException& err) {
        if (err.info.status == PWL_ERR_INPUT || err.info.status == PWL_ERR_EVENT_DENSITY ||
            err.info.status == PWL_ERR_SYMMETRY || !popts.has_x0 || popts.n_init == 0) {
            throw;
        }
        PeriodicOptions retry_opts = popts;
        retry_opts.n_init = 0;
        try {
            PeriodicOutput out = solve_section_core(net, cache, triggers, timing, run_opts, u_vec,
                                                    scales, run_state, interval_state, stats,
                                                    section_idx, section_name, retry_opts);
            out.info.n_init_retry = std::string(status_type_name(err.info.status)) + ": " +
                                    err.info.message.substr(0, 240);
            return out;
        } catch (const PwlException& err2) {
            ErrorInfo ecopy = err.info;
            ecopy.n_init_retry_error = std::string(status_type_name(err2.info.status)) + ": " +
                                       err2.info.message.substr(0, 240);
            throw PwlException(std::move(ecopy));
        }
    }
}

} // namespace pwlsim
