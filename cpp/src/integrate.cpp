#include "pwlsim/integrate.hpp"
#include "pwlsim/sliding.hpp"
#include "pwlsim/discrete.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace pwlsim {

// (diag) a constraint residual above this relative size at a source step is reported as a source jump
// (python: integrate.SOURCE_JUMP_REPORT_RTOL)
static constexpr double SOURCE_JUMP_REPORT_RTOL = 1e-12;
// of the period: a scheduled change this near the end of a run belongs to the next run (python: BOUNDARY_RTOL)
static constexpr double BOUNDARY_RTOL = 1e-12;

namespace {

inline double dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline double abs_dot_n(int32_t len, const double* aabs, const double* x) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += aabs[i] * std::abs(x[i]);
    return s;
}

inline void apply_E_top_vec(const BlasLapack& bl, int32_t n, int32_t N,
                            const double* E_top, const double* z_in, double* inc_buf, double* z_out) {
    if (n > 0) {
        bl.gemv(false, n, N, 1.0, E_top, z_in, 0.0, inc_buf);
        for (int32_t i = 0; i < n; ++i) z_out[i] = z_in[i] + inc_buf[i];
        if (z_out != z_in) {
            for (int32_t i = n; i < N; ++i) z_out[i] = z_in[i];
        }
    } else if (z_out != z_in) {
        std::memcpy(z_out, z_in, static_cast<size_t>(N) * sizeof(double));
    }
}

inline void apply_E_top_jac(const BlasLapack& bl, int32_t n, int32_t N,
                            const double* E_top, Matrix& Jz) {
    if (n <= 0 || Jz.rows == 0 || Jz.cols == 0) return;
    const int32_t jcols = Jz.cols;
    Matrix inc(n, jcols, 0.0);
    bl.gemm(false, false, n, jcols, N, 1.0, E_top, N, Jz.ptr(), jcols, 0.0, inc.ptr(), jcols);
    for (int32_t i = 0; i < n; ++i) {
        double* dst = Jz.row(i);
        const double* src = inc.row(i);
        for (int32_t c = 0; c < jcols; ++c) dst[c] += src[c];
    }
}

// Size of the first chunk of standard steps of an interval, in multiply-adds (propagate_interval).
constexpr double CHUNK_RAMP_MACS = 16384.0;

struct IntegratorWorkspace {
    std::vector<double> inc;
    std::vector<double> Z;
    std::vector<double> Z_abs;
    std::vector<double> G;
    std::vector<double> S;
    std::vector<double> TOL;
    std::vector<double> Dz;
    std::vector<double> Gr;
    std::vector<double> Rd;
    std::vector<double> Rz;
    std::vector<double> Tr;
    std::vector<double> f_top;
    std::vector<double> tolc;
    std::vector<double> evcap;
    std::vector<uint8_t> supp;
    std::vector<uint8_t> armed;
    std::vector<uint8_t> armed_next;
    std::vector<double> g_prev;
    std::vector<double> d_prev;
    std::vector<double> state_scale;
    std::vector<double> grid_store; // flat (rows * N) when needed
    // propagate_interval per-call buffers (start values, start-of-interval scan)
    std::vector<double> pi_g0, pi_S0, pi_t0, pi_dZs, pi_Zs, pi_G, pi_Zabs, pi_S, pi_TOL;
    // Taylor jet of the fine scan levels
    TaylorJet jet;
    std::vector<double> jet_us, jet_wg, jet_ws;
    std::vector<uint8_t> pi_above;
    std::vector<int32_t> pi_lv;
};

static ConfigKey make_scheduled_key(const CompiledNet& net, const ConfigKey& key, const int32_t* gv) {
    ConfigKey k = key;
    for (int32_t i = 0; i < net.nsw; ++i) {
        k.vals[i] = gv[net.sw_gate[i]] ? 1 : 0;
    }
    return k;
}

static ConfigKey make_initial_key(const CompiledNet& net, const double* z, const int32_t* gv) {
    ConfigKey k;
    k.vals.assign(static_cast<size_t>(net.key_len()), 0);
    for (int32_t c = 0; c < net.ncq; ++c) {
        k.vals[net.nsw + net.nd + c] = net.cq_els[c].segment(z[net.cq_els[c].x_idx]);
    }
    return make_scheduled_key(net, k, gv);
}

// the configuration a transition leaves: its constraint rows' rounding enters the jump allowance of the configurations
// the transition may enter (python: IntervalState.left_rounding set around the transition)
struct LeftRounding {
    double& r;
    LeftRounding(double& target, double value) : r(target) { r = value; }
    ~LeftRounding() { r = 0.0; }
};

static void jump_allowance(const CompiledNet& net, const StateScales& scales,
                           const IntervalState& interval_state, const Alg& alg,
                           const double* x, const double* u,
                           std::vector<double>& allow_out, std::vector<double>& sc_out) {
    const int32_t r = alg.cons.x.rows;
    const int32_t n = net.n;
    const int32_t m = net.m;
    allow_out.resize(r);
    sc_out.resize(r);
    if (r == 0) return;

    std::vector<double> esc, ksc;
    scales.energy_scale_vector(net, esc);
    if (scales.has_viq) scales.kind_scale_vector(net, ksc);

    std::vector<double> xm(n);
    for (int32_t i = 0; i < n; ++i) {
        double v = std::abs(x[i]);
        if (!scales.maximum.empty()) v = std::max(v, scales.maximum[i]);
        v = std::max(v, esc[i]);
        xm[i] = v;
    }

    for (int32_t i = 0; i < r; ++i) {
        const double* cx = alg.cons.x.row(i);
        const double* cu = alg.cons.u.row(i);
        double s = 0.0;
        double fl = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            double ac = std::abs(cx[j]);
            s += ac * xm[j];
            if (scales.has_viq) fl += ac * ksc[j];
        }
        for (int32_t j = 0; j < m; ++j) s += std::abs(cu[j]) * std::abs(u[j]);
        sc_out[i] = s;
        double al = 1e-8 * s + 1e-300 + CIRCUIT_SCALE_FLOOR * fl;
        if (interval_state.has_bracket) {
            double br_diff = 0.0;
            for (int32_t j = 0; j < n; ++j) {
                br_diff += cx[j] * (interval_state.bracket_hi[j] - interval_state.bracket_lo[j]);
            }
            al += 2.0 * std::abs(br_diff);
        }
        // the rounding of the constraint rows of this configuration and of the one a transition leaves
        // (python integrate.jump_allowance)
        const double rounding = alg.cons.rounding + interval_state.left_rounding;
        if (rounding != 0.0) al += rounding * s;
        allow_out[i] = al;
    }
}

static void project_state(const CompiledNet& net, const RunOptions& opts,
                          const StateScales& scales, const IntervalState& interval_state,
                          RunState& run_state, IntegrateStats& stats,
                          const Alg& alg, double* z, Matrix* Jz,
                          bool strict, double t = 0.0) {
    if (!alg.cons.valid || alg.cons.x.rows == 0) return;
    const int32_t n = net.n;
    const int32_t m = net.m;
    const int32_t r = alg.cons.x.rows;
    const auto& bl = BlasLapack::instance();

    std::vector<double> v(r, 0.0);
    for (int32_t i = 0; i < r; ++i) {
        const double* cx = alg.cons.x.row(i);
        const double* cu = alg.cons.u.row(i);
        v[i] = dot_n(n, cx, z) + dot_n(m, cu, z + n);
    }

    if (strict) {
        std::vector<double> allow, sc;
        jump_allowance(net, scales, interval_state, alg, z, z + n, allow, sc);
        bool any_exceed = false;
        for (int32_t i = 0; i < r; ++i) {
            if (std::abs(v[i]) > allow[i]) { any_exceed = true; break; }
        }
        if (any_exceed && opts.loop_jump_rtol > 0.0) {
            bool all_ok = true;
            for (int32_t i = 0; i < r; ++i) {
                double av = std::abs(v[i]);
                if (av > allow[i]) {
                    double rel = av / (sc[i] + 1e-300);
                    if (alg.cons.kinds[i] != 0 || !(rel <= opts.loop_jump_rtol)) {
                        all_ok = false;
                        break;
                    }
                }
            }
            if (all_ok) {
                for (int32_t i = 0; i < r; ++i) allow[i] = std::max(allow[i], std::abs(v[i]));
                any_exceed = false;
            }
        }
        if (any_exceed) {
            int32_t worst = 0;
            double worst_ratio = -1.0;
            for (int32_t i = 0; i < r; ++i) {
                double ratio = std::abs(v[i]) / allow[i];
                if (ratio > worst_ratio) { worst_ratio = ratio; worst = i; }
            }
            std::ostringstream os;
            const char* kstr = (alg.cons.kinds[worst] == 0) ? "capacitor-loop"
                             : ((alg.cons.kinds[worst] == 1) ? "inductor cut-set" : "loop / cut-set");
            os << "configuration [" << net.describe_key(alg.key) << "] at t = " << pyfmt::repr(t)
               << " requires a state jump: " << kstr << " constraint on [";
            for (size_t k = 0; k < alg.cons.names[worst].size(); ++k) {
                if (k > 0) os << ", ";
                os << "'" << alg.cons.names[worst][k] << "'";
            }
            os << "] is violated (jump energy " << pyfmt::g(0.5 * v[worst] * v[worst], 3)
               << " J, relative " << pyfmt::e(std::abs(v[worst]) / (sc[worst] + 1e-300), 2)
               << ") -- an inductor current would be interrupted or capacitors with different voltages "
                  "connected without resistance; add resistance (finite roff / nonzero ron / ESR)";
            throw PwlException(PWL_ERR_SINGULAR, os.str());
        }
    }

    bool any_nz = false;
    for (double val : v) if (val != 0.0) { any_nz = true; break; }
    if (any_nz && n > 0) {
        std::vector<double> d1(n, 0.0), xtmp(n), v2(r, 0.0), d2(n, 0.0);
        bl.gemv(false, n, r, 1.0, alg.cons.P.ptr(), v.data(), 0.0, d1.data());
        for (int32_t i = 0; i < n; ++i) xtmp[i] = z[i] - d1[i];
        for (int32_t i = 0; i < r; ++i) {
            v2[i] = dot_n(n, alg.cons.x.row(i), xtmp.data()) + dot_n(m, alg.cons.u.row(i), z + n);
        }
        bl.gemv(false, n, r, 1.0, alg.cons.P.ptr(), v2.data(), 0.0, d2.data());
        for (int32_t i = 0; i < n; ++i) {
            double dp = -(d1[i] + d2[i]);
            z[i] += dp;
            if (run_state.track_increments) run_state.increments[i] += dp;
        }
    }

    if (Jz && Jz->cols > 0 && n > 0) {
        const int32_t jcols = Jz->cols;
        Matrix cxJ(r, jcols, 0.0);
        bl.gemm(false, false, r, jcols, n, 1.0, alg.cons.x.ptr(), n, Jz->ptr(), jcols, 0.0, cxJ.ptr(), jcols);
        bl.gemm(false, false, n, jcols, r, -1.0, alg.cons.P.ptr(), r, cxJ.ptr(), jcols, 1.0, Jz->ptr(), jcols);
    }
}

// check, do not repair: the residual of the constraints of the configuration just propagated on the state
// that arrives at a configuration change.  The configuration's tables are those of its minimal coordinates
// (config.cpp, project_top), so the residual is the rounding of the last step; it is recorded relative to its
// rounding scale |C'||x| + |c'||u| (stats.drift_max, a report) and the state is left as it is.  python:
// integrate.py check_arrival.
static void check_arrival(const CompiledNet& net, IntegrateStats& stats, const Alg& alg, const double* z) {
    if (!alg.cons.valid || alg.cons.x.rows == 0) return;
    const int32_t n = net.n;
    const int32_t m = net.m;
    const int32_t r = alg.cons.x.rows;
    for (int32_t i = 0; i < r; ++i) {
        const double* cx = alg.cons.x.row(i);
        const double* cu = alg.cons.u.row(i);
        double v = dot_n(n, cx, z) + dot_n(m, cu, z + n);
        double sabs = 0.0;
        for (int32_t j = 0; j < n; ++j) sabs += std::abs(cx[j]) * std::abs(z[j]);
        for (int32_t j = 0; j < m; ++j) sabs += std::abs(cu[j]) * std::abs(z[n + j]);
        stats.drift_max = std::max(stats.drift_max, std::abs(v) / (sabs + 1e-300));
    }
}

// whether the constraints of `alg` can be enforced at z by the strict projection of a configuration change
// without raising (violation within the jump allowance, or a capacitor-loop violation within loop_jump_rtol).  The
// instantaneous solver uses it to tell a configuration that needs a state jump (not admissible during a run) from one
// whose constraints hold to rounding.  python: integrate.strict_jump_ok
static bool strict_jump_ok(const CompiledNet& net, const RunOptions& opts, const StateScales& scales,
                           const IntervalState& interval_state, const Alg& alg, const double* z) {
    if (!alg.cons.valid || alg.cons.x.rows == 0) return true;
    const int32_t n = net.n;
    const int32_t m = net.m;
    const int32_t r = alg.cons.x.rows;
    std::vector<double> allow, sc;
    jump_allowance(net, scales, interval_state, alg, z, z + n, allow, sc);
    bool exceed = false;
    std::vector<double> v(r);
    for (int32_t i = 0; i < r; ++i) {
        v[i] = std::abs(dot_n(n, alg.cons.x.row(i), z) + dot_n(m, alg.cons.u.row(i), z + n));
        if (v[i] > allow[i]) exceed = true;
    }
    if (!exceed) return true;
    if (opts.loop_jump_rtol > 0.0) {
        for (int32_t i = 0; i < r; ++i) {
            if (v[i] <= allow[i]) continue;
            if (!(alg.cons.kinds[i] == 0 && v[i] / (sc[i] + 1e-300) <= opts.loop_jump_rtol)) return false;
        }
        return true;
    }
    return false;
}

// the configuration at the start state is the instantaneous solver's decision, jumps included (the resolution
// policy allows them here): it enters a configuration whose loop / cut-set constraints the start state violates only
// where the ideal pairs carry their impulses forward.  This projects onto the constraints of the chosen configuration
// and re-solves at the projected state until the configuration is stable.  A jump into a configuration the solver
// entered by changing pair modes is reported in start_jumps (the pairs, resistive energy), a jump of the ordinary
// start projection in start_projections; both in start_energy with the threshold loss V_F dQ.
// python: integrate.consistent_start
static ConfigKey consistent_start(
    const CompiledNet& net, ConfigurationCache& cache, const RunOptions& opts,
    double time_tol, StateScales& scales, RunState& run_state,
    IntervalState& interval_state, IntegrateStats& stats,
    double* z, ConfigKey key, Matrix* Jz, bool exact) {
    const int32_t n = net.n;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    run_state.start_jumps.clear();
    run_state.start_projections.clear();
    run_state.start_energy.clear();

    interval_state.resolution.allow_jump = true;
    // exact: the start state carries no event-location error (a section start is a located crossing: not exact;
    // python: events.start_configuration)
    interval_state.resolution.exact = exact;
    struct RestoreJump {
        bool& f;
        bool& e;
        ~RestoreJump() { f = false; e = false; }
    } guard_jump{interval_state.resolution.allow_jump, interval_state.resolution.exact};

    const ConfigKey key_in = key;
    const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
    key = resolve_configuration(net, cache, interval_state.resolution, time_tol, viq, z, key);
    auto a0 = cache.lookup(key);
    if (a0->cons.valid && a0->cons.x.rows > 0) {
        std::vector<double> x_b(z, z + n);
        const int32_t r = a0->cons.x.rows;
        std::vector<double> v0(r);
        for (int32_t i = 0; i < r; ++i) {
            v0[i] = dot_n(n, a0->cons.x.row(i), z) + dot_n(net.m, a0->cons.u.row(i), z + n);
        }
        std::vector<double> allow0, sc0;
        jump_allowance(net, scales, interval_state, *a0, z, z + n, allow0, sc0);
        int32_t worst = -1;
        double worst_ratio = 1.0;
        for (int32_t i = 0; i < r; ++i) {
            double ratio = std::abs(v0[i]) / allow0[i];
            if (std::abs(v0[i]) > allow0[i] && ratio > worst_ratio) {
                worst_ratio = ratio;
                worst = i;
            }
        }
        std::string lbl;
        bool has_lbl = false;
        ConfigKey key_j;
        if (worst >= 0) {
            has_lbl = true;
            key_j = a0->key;
            const char* kstr = (a0->cons.kinds[worst] == 0) ? "capacitor-loop"
                             : ((a0->cons.kinds[worst] == 1) ? "inductor cut-set" : "constraint");
            std::ostringstream os;
            os << kstr << " [";
            for (size_t k = 0; k < a0->cons.names[worst].size(); ++k) {
                if (k > 0) os << ", ";
                os << "'" << a0->cons.names[worst][k] << "'";
            }
            os << "]";
            lbl = os.str();
        }

        double e_res = 0.0;
        for (int it = 0; it < 40; ++it) {
            double ss = 0.0;
            for (int32_t i = 0; i < a0->cons.x.rows; ++i) {
                double vv = dot_n(n, a0->cons.x.row(i), z) + dot_n(net.m, a0->cons.u.row(i), z + n);
                ss += vv * vv;
            }
            e_res += 0.5 * ss;
            project_state(net, opts, scales, interval_state, run_state, stats, *a0, z, Jz, false);
            viq = scales.has_viq ? scales.viq.data() : nullptr;
            ConfigKey k2 = resolve_configuration(net, cache, interval_state.resolution, time_tol, viq, z, key);
            if (k2 == key) break;
            key = std::move(k2);
            a0 = cache.lookup(key);
            if (!a0->cons.valid || a0->cons.x.rows == 0) break;
        }
        if (has_lbl) {
            double e_vf = 0.0;
            try {
                e_vf = threshold_jump_loss(net, key_j, x_b.data(), z);
            } catch (...) {
                e_vf = std::numeric_limits<double>::quiet_NaN();
            }
            std::string changed;
            for (int32_t j = 0; j < nd; ++j) {
                if (key_j[nsw + j] != key_in[nsw + j]) {
                    if (!changed.empty()) changed += ", ";
                    changed += net.d_names[j];
                }
            }
            if (!changed.empty()) {
                run_state.start_jumps.emplace_back(changed, e_res);
                run_state.start_energy.push_back({changed, e_res, e_vf, e_res + e_vf});
            } else {
                run_state.start_projections.emplace_back(lbl, e_res);
                run_state.start_energy.push_back({lbl, e_res, e_vf, e_res + e_vf});
            }
        }
        scales.update(net, z);
    }
    if (!run_state.start_jumps.empty()) ++stats.start_jumps;
    return key;
}

static std::string event_element_name(const CompiledNet& net, const std::vector<TriggerDef>& triggers,
                                        int32_t kind, int32_t el) {
    if (kind == EV_DON || kind == EV_DOFF || kind == EV_QOFF || kind == EV_IRR) {
        return (el >= 0 && el < static_cast<int32_t>(net.d_names.size())) ? net.d_names[el] : "";
    }
    if (kind == EV_CQUP || kind == EV_CQDN) {
        return (el >= 0 && el < static_cast<int32_t>(net.cq_els.size())) ? net.cq_els[el].name : "";
    }
    if (is_mode_event(kind)) {
        return (el >= 0 && el < net.nmode()) ? net.seg[el].name : "";
    }
    return (el >= 0 && el < static_cast<int32_t>(triggers.size())) ? triggers[el].name : "";
}

static void eval_point_arming(const Alg& alg, const double* g, const double* tol,
                              const double* scale, const double* z, uint8_t* armed_out) {
    const int32_t nev = alg.Cev.rows;
    const int32_t N = alg.Cev.cols;
    for (int32_t i = 0; i < nev; ++i) {
        bool arm = (g[i] < -tol[i]);
        if (!arm && alg.ev_kind[i] == EV_TRIG && g[i] < -(4.0 * static_cast<double>(N) * MACHINE_EPSILON) * scale[i]) {
            double slope = dot_n(N, alg.CevM.row(i), z);
            if (slope > 0.0) arm = true;
        }
        armed_out[i] = arm ? 1 : 0;
    }
}

// The cost of a configuration's decay tiers in base steps of its interval (python: integrate.tier_cost_steps): their
// Schur form with Schur vectors, reordering and coarse-step criterion, MODE_TIER_COST n^3 / 2 multiply-adds, against
// a base step's (n + 3 n_ev) N (the state rows, the guard rows, their scales and derivative rows).  An interval no
// longer than that does not consider a coarser grid: even a coarse grid from its start saves fewer steps.
static double tier_cost_steps(int32_t n, int32_t N, int32_t nev) {
    return 0.5 * MODE_TIER_COST * std::pow(static_cast<double>(n), 3) /
           (static_cast<double>(n + 3 * nev) * static_cast<double>(N));
}

// The event tolerances of configuration a's guards from their summed absolute terms S: the absolute floors, the
// near-ideal knees (while the run tracks near-ideal diodes; the return value says whether there are any) and the
// tolerance -- the one definition of the event search of an interval (propagate_interval) and of its grid
// (choose_stride) (python: integrate.guard_tolerances).
static bool guard_tolerances(const StateScales& scales, const Alg& a, const double* S, std::vector<double>& floor,
                             std::vector<double>& knees, double* tolerance) {
    const int32_t nev = a.Cev.rows;
    floor.resize(static_cast<size_t>(nev));
    for (int32_t i = 0; i < nev; ++i)
        floor[static_cast<size_t>(i)] = scales.has_viq ? CIRCUIT_SCALE_FLOOR * scales.viq[a.ev_sk[i]] : 0.0;
    const bool has_knees = scales.track_diode && build_event_knees(&scales.diode_maximum, a, knees);
    compute_event_tolerance(nev, S, floor.data(), has_knees ? knees.data() : nullptr, tolerance);
    return has_knees;
}

// log sum_{q<m} x^q / q! (x >= 0)
static double log_partial_exp(int32_t m, double x) {
    if (!(x > 0.0) || m <= 1) return 0.0;
    double top = -INF;
    std::vector<double> terms(static_cast<size_t>(m));
    for (int32_t q = 0; q < m; ++q) {
        terms[static_cast<size_t>(q)] = q * std::log(x) - std::lgamma(q + 1.0);
        top = std::max(top, terms[static_cast<size_t>(q)]);
    }
    double s = 0.0;
    for (double v : terms) s += std::exp(v - top);
    return top + std::log(s);
}

// The first time s >= 0 from which q e^{-sigma t} sum_{k<m} (nu t)^k / k! <= 1 for all t >= s (python:
// integrate.decay_time).  Every term e^{-sigma t} t^k decreases for t >= k / sigma, so the bound decreases from
// t_m = (m - 1) / sigma: above 1 there, s is its crossing (bisection, the upper end); else s = 0 if the sum of the
// terms' maxima over [0, t_m] (term k at k / sigma) keeps it within 1, t_m otherwise.
static double decay_time(double q, double sigma, double nu, int32_t m) {
    if (!(q > 0.0)) return 0.0;
    if (std::isinf(q)) return INF;
    const double lq = std::log(q);
    if (m <= 1 || !(nu > 0.0)) return lq > 0.0 ? lq / sigma : 0.0;
    auto g = [&](double t) { return lq - sigma * t + log_partial_exp(m, nu * t); };
    const double tm = (m - 1) / sigma;
    if (g(tm) <= 0.0) {
        double top = 0.0;
        std::vector<double> peaks(static_cast<size_t>(m), 0.0);
        for (int32_t k = 1; k < m; ++k) {
            peaks[static_cast<size_t>(k)] = k * std::log(nu * k / sigma) - k - std::lgamma(k + 1.0);
            top = std::max(top, peaks[static_cast<size_t>(k)]);
        }
        double s = 0.0;
        for (double v : peaks) s += std::exp(v - top);
        return (lq + top + std::log(s) <= 0.0) ? 0.0 : tm;
    }
    double lo = tm, hi = tm + std::max(lq, 1.0) / sigma;
    while (g(hi) > 0.0) {
        lo = hi;
        hi = 2.0 * hi;
    }
    for (int32_t it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (g(mid) > 0.0) lo = mid;
        else hi = mid;
    }
    return hi;
}

// The grid of an interval of length D from state z (base propagator d0; tolerance: the guards' event tolerances at z,
// guard_tolerances): (s, j, error), the base grid for s and the grid of 2^j base steps (Dyn::stride) after it; j = 0:
// the base grid throughout.  The K tiers of ConfigurationCache::step_tiers count as decayed from the time each one's
// part in every guard is below MODE_CONTENT_MARGIN / K times that guard's event tolerance at z (their sum below
// MODE_CONTENT_MARGIN times it): |part_i(t)| <= gain_i (|l z|_2 + rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 +
// uerr |u|)
// e^{-sigma t} sum_{k<m} (nu t)^k / k! (decay_time).  The grid that needs the fewest steps is taken (a later start
// costs one dyadic start scan, L levels) (python: integrate.choose_stride).
static std::tuple<double, int32_t, double> choose_stride(const StepTiers& tt, const Alg& a, const Dyn& d0,
                                                         const double* z,
                                                         const double* tolerance, double D) {
    if (tt.K == 0 || !(D > 2.0 * d0.h)) return {0.0, 0, 0.0};
    const int32_t N = a.Cev.cols;
    const int32_t nev = a.Cev.rows;
    std::vector<double> za(static_cast<size_t>(N));
    for (int32_t c = 0; c < N; ++c) za[static_cast<size_t>(c)] = std::abs(z[c]);
    const double share = MODE_CONTENT_MARGIN / tt.K;
    const int32_t n = static_cast<int32_t>(tt.dinv.size());
    double xnorm = 0.0, unorm = 0.0;   // |D^-1 x|_2, |u|_2
    for (int32_t c = 0; c < n; ++c) {
        const double v = z[c] * tt.dinv[static_cast<size_t>(c)];
        xnorm += v * v;
    }
    for (int32_t c = n; c < N; ++c) unorm += z[c] * z[c];
    xnorm = std::sqrt(xnorm);
    unorm = std::sqrt(unorm);
    double best = D / d0.h;
    std::tuple<double, int32_t, double> out{0.0, 0, 0.0};
    double S = 0.0;
    for (int32_t k = 0; k < tt.K; ++k) {
        double w2 = 0.0;
        for (int32_t r = tt.first[static_cast<size_t>(k)]; r < tt.first[static_cast<size_t>(k) + 1]; ++r) {
            const double re = dot_n(N, tt.lre.row(r), z), im = dot_n(N, tt.lim.row(r), z);
            w2 += re * re + im * im;
        }
        const double coefficient = std::sqrt(w2) + tt.rounding * dot_n(N, tt.labs.row(k), za.data()) +
                                   tt.wx[static_cast<size_t>(k)] * xnorm + tt.wu[static_cast<size_t>(k)] * unorm +
                                   dot_n(N - n, tt.uerr.row(k), za.data() + n);
        double q = 0.0;
        const double* g = tt.gain.row(k);
        for (int32_t i = 0; i < nev; ++i) {
            const double part = g[i] * coefficient;
            if (part <= 0.0) continue;
            const double tau = share * tolerance[i];
            q = (tau > 0.0) ? std::max(q, part / tau) : INF;
        }
        const double s = decay_time(q, tt.rate[static_cast<size_t>(k)], tt.nu[static_cast<size_t>(k)],
                                    tt.size[static_cast<size_t>(k)]);
        S = std::max(S, s);
        if (!(S < D)) break;
        const int32_t j = tt.stride[static_cast<size_t>(k)];
        if (j <= 0) continue;
        // the coarse grid starts on a point of its own lattice from the interval start (a whole number of its steps):
        // its points and the dyadic points below them are points of the base grid
        const double H = std::ldexp(d0.h, j);
        const double Sq = std::ceil(S / H) * H;
        if (!(Sq < D)) continue;
        const double cost = Sq / d0.h + (D - Sq) / H + (Sq > 0.0 ? static_cast<double>(d0.L) : 0.0);
        if (cost < best) {
            best = cost;
            out = {Sq, j, tt.stride_error[static_cast<size_t>(k)]};
        }
    }
    return out;
}

// ============================================================================
// Interval Propagation (Scan + Binary Exponentiation Fast Path)
// ============================================================================
template<bool precise>
static std::pair<double, bool> propagate_interval(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const RunOptions& opts,
    double time_tol,
    StateScales& scales,
    IntervalState& interval_state,
    IntegrateStats& stats,
    IntegratorWorkspace& ws,
    const std::shared_ptr<const Alg>& alg_ptr,
    const std::shared_ptr<const Dyn>& dyn_ptr,
    const std::shared_ptr<const Dyn>& base_ptr,
    double t_a,
    const std::vector<double>& z_a, std::vector<double>& z_end,
    double t_b,
    Matrix* Jz,
    RecorderSink* rec,
    const std::unordered_set<EventId, EventIdHash>* suppress_set,
    std::vector<double>& dz_end_out,
    EventCrossing& ev_out,
    std::vector<int32_t>& path_out) {
    const int32_t n = net.n;
    const int32_t N = net.N;
    const Alg& a = *alg_ptr;
    const Dyn& d = *dyn_ptr;
    const auto& bl = BlasLapack::instance();

    timers::Scoped tm_pi(timers::PI_START);
    interval_state.has_armed_end = false;
    ev_out.precise_z.clear();
    ev_out.field_z.clear();
    if (!interval_state.precise_endpoint.empty() && (!precise || interval_state.rounded_endpoint != z_a)) {
        interval_state.precise_endpoint.clear();
        interval_state.rounded_endpoint.clear();
    }
    std::vector<uint8_t> carried;
    const bool has_carried = interval_state.has_armed_in;
    const bool same_flow = interval_state.same_flow;
    const bool continued = interval_state.continued;
    interval_state.same_flow = false;
    interval_state.continued = false;
    if (has_carried) carried.swap(interval_state.armed_in);
    interval_state.has_armed_in = false;
    dz_end_out.assign(N, 0.0);
    path_out.clear();

    double T_int = t_b - t_a;
    if (T_int <= 0.0) {
        // no time passes: the arming handed in is the arming at the end (python: propagate_interval)
        if (has_carried) {
            interval_state.armed_at_end = carried;
            interval_state.has_armed_end = true;
        }
        z_end = z_a;
        return {t_a, false};
    }

    const double h = d.h;
    const int32_t L = d.L;
    int64_t K = static_cast<int64_t>(T_int / h);
    double rem = T_int - static_cast<double>(K) * h;
    if (rem < 0.0) {
        --K;
        rem += h;
    } else if (rem >= h) {
        ++K;
        rem -= h;
    }

    const int32_t nev = a.Cev.rows;
    // A stiff transient can traverse a whole guard excursion inside the nominal time tolerance.
    const int32_t Lb = d.bisection_levels(time_tol);
    const bool track = !scales.maximum.empty();
    const bool need_grid = (rec != nullptr) && rec->needs_step_grid(static_cast<int32_t>(std::min<int64_t>(K, 1000000000LL)), t_a, t_b);

    PairState record_start;
    int64_t ksteps = 0;
    bool has_ev = false;

    if (need_grid) {
        ws.grid_store.resize(N);
        std::memcpy(ws.grid_store.data(), z_a.data(), static_cast<size_t>(N) * sizeof(double));
    }

    if (nev > 0) {
        std::vector<double>& g0 = ws.pi_g0;
        std::vector<double>& S0 = ws.pi_S0;
        std::vector<double>& t0_ = ws.pi_t0;
        g0.resize(nev); S0.resize(nev); t0_.resize(nev);
        bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), z_a.data(), 0.0, g0.data());
        for (int32_t i = 0; i < nev; ++i) S0[i] = abs_dot_n(N, a.Cabs.row(i), z_a.data());

        bool dtr = scales.track_diode && !a.ev_irows.empty();

        const PreciseFlow* precise_flow = nullptr;
        PairState precise_origin, precise_opening;
        if constexpr (precise) {
            // the precise flow: the pair state handed over by the previous interval, or the binary64 start
            precise_flow = &precise_flow_of(net, a, d, triggers);
            precise_origin = interval_state.precise_endpoint.empty() ? PairState(z_a.data(), N)
                                                                     : interval_state.precise_endpoint;
            precise_opening = precise_origin;
            precise_flow->project(precise_opening);
            precise_flow->observe(precise_opening, g0.data(), nullptr, S0.data());
        }
        // the guards' tolerances at the start (one definition with the interval's grid: guard_tolerances)
        const bool has_evcap = guard_tolerances(scales, a, S0.data(), ws.tolc, ws.evcap, t0_.data());
        const double* cap_ptr = has_evcap ? ws.evcap.data() : nullptr;
        ws.armed.resize(nev);
        eval_point_arming(a, g0.data(), t0_.data(), S0.data(), z_a.data(), ws.armed.data());
        if (has_carried && static_cast<int32_t>(carried.size()) == nev) {
            // Across a smooth re-anchor the diode guard is still approaching
            // the same crossing when its derivative points towards it.
            for (int32_t i = 0; i < nev; ++i) {
                if (!carried[i] || ws.armed[i]) continue;
                if (continued) {
                    ws.armed[i] = 1;
                    continue;
                }
                const bool diode = a.ev_kind[i] == EV_DON || a.ev_kind[i] == EV_DOFF;
                if ((a.ev_kind[i] == EV_TRIG || (same_flow && diode)) &&
                    (g0[i] < -t0_[i] || dot_n(N, a.CevM.row(i), z_a.data()) > 0.0)) ws.armed[i] = 1;
            }
        }

        if (has_evcap) {
            for (int32_t i = 0; i < nev; ++i) {
                if (t0_[i] < EVENT_RELATIVE_TOLERANCE * S0[i] + ws.tolc[i]) {
                    ++stats.near_ideal;
                    break;
                }
            }
        }

        ws.supp.assign(nev, 0);
        bool has_supp = false;
        if (suppress_set && !suppress_set->empty()) {
            for (const auto& fid : *suppress_set) {
                auto it = a.ev_row.find(fid);
                if (it != a.ev_row.end()) {
                    ws.supp[it->second] = 1;
                    has_supp = true;
                }
            }
        }

        bool any_above = false;
        std::vector<uint8_t>& above = ws.pi_above;
        above.assign(nev, 0);
        for (int32_t i = 0; i < nev; ++i) {
            if (g0[i] > UNARMED_THRESHOLD_FACTOR * t0_[i]) {
                above[i] = 1;
                any_above = true;
            }
        }
        if (any_above && opts.start_fire) {
            bool any_dk = false;
            std::vector<uint8_t> dk_mask(nev, 0);
            for (int32_t i = 0; i < nev; ++i) {
                if (above[i] && (a.ev_kind[i] == EV_DOFF || a.ev_kind[i] == EV_DON)) {
                    dk_mask[i] = 1;
                    any_dk = true;
                }
            }
            if (any_dk) {
                ++stats.start_fire;
                std::vector<int32_t> vi;
                const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
                violated_pairs(net, a, viq, time_tol, z_a.data(), a.key, vi);
                std::vector<double> bi, bv;
                constraint_bands(net, a, viq, time_tol, z_a.data(), bi, bv);
                for (int32_t i = 0; i < nev; ++i) {
                    if (!dk_mask[i]) continue;
                    int32_t el = a.ev_el[i];
                    bool is_viol = std::find(vi.begin(), vi.end(), el) != vi.end();
                    if (!is_viol) {
                        double bnd = (a.ev_kind[i] == EV_DOFF) ? bi[el] : bv[el];
                        ws.tolc[i] = std::max(ws.tolc[i], 2.0 * bnd / UNARMED_THRESHOLD_FACTOR);
                    }
                    above[i] = 0;
                }
                any_above = false;
                for (uint8_t v : above) if (v) { any_above = true; break; }
            }
        }
        if (any_above) {
            for (int32_t i = 0; i < nev; ++i) {
                if (above[i]) { ws.supp[i] = 1; has_supp = true; }
            }
        }
        const uint8_t* supp_ptr = has_supp ? ws.supp.data() : nullptr;

        if constexpr (precise) {
            PreciseScan scan(*precise_flow, a, opts.near_ideal, opts.hump, ws.tolc.data(), cap_ptr, supp_ptr, ws.armed,
                             L);
            scan.open(scan.sample(precise_opening));
            const std::vector<int32_t> tail = rem > 0 ? dyadic_bits(rem / h, L) : std::vector<int32_t>{};
            const int64_t blocks = K + (tail.empty() ? 0 : 1);
            for (int64_t block = 0; block < blocks; ++block) {
                const bool is_full = block < K;
                path_out.clear();
                has_ev = scan.block(is_full ? std::vector<int32_t>{0} : tail, opts.scan && block == 0, path_out, ev_out);
                if (has_ev || !is_full) break;
                ++ksteps;
                path_out.clear();
                const auto& point = scan.current();
                if (Jz) apply_E_top_jac(bl, n, N, d.E(0).ptr(), *Jz);
                if (need_grid) ws.grid_store.insert(ws.grid_store.end(), point.z.hi.begin(), point.z.hi.end());
                if (track)
                    for (int32_t c = 0; c < n; ++c)
                        scales.maximum[c] = std::max(scales.maximum[c], std::abs(point.z.hi[c]));
                if (dtr) track_diode_currents(scales.diode_maximum, a, point.value.data(), 1);
            }
            const PairState& end = scan.current().z;
            z_end = end.hi;
            for (int32_t c = 0; c < N; ++c) {
                const DD diff = two_sum(end.hi[c], -precise_origin.hi[c]);
                dz_end_out[c] = diff.hi + (diff.lo + (end.lo[c] - precise_origin.lo[c]));
            }
            if (rec) record_start = precise_origin;
            interval_state.precise_endpoint = end;
            interval_state.rounded_endpoint = z_end;
        } else {
        scales.state_scale_vector(net, ws.state_scale);

        auto run_bisect = [&](const double* z_lo, const std::vector<int32_t>& p_lo, int32_t lev_lo,
                              const double* z_hi, const std::vector<int32_t>& p_hi,
                              const uint8_t* arm_use, const double* dz_lo, const double* dz_hi,
                              double cap_val) {
            timers::Scoped tm_bi(timers::PI_BISECT);
            bisect_event(net, a, d, z_lo, p_lo, lev_lo, z_hi, p_hi, arm_use, Lb, supp_ptr,
                         ws.tolc.data(), cap_ptr, z_a.data(), dz_lo, dz_hi, cap_val,
                         opts.bisect_rtol, ws.state_scale, ev_out);
            path_out.swap(ev_out.path_hi);
            has_ev = true;
        };

        // ---- 1. Initial dyadic scan (first step h)
        if (opts.scan) {
            int32_t lmin = (T_int > 0.5 * h)
                               ? 1
                               : std::max<int32_t>(1, static_cast<int32_t>(std::floor(std::log2(h / T_int))) + 1);
            while (lmin <= L && h * std::ldexp(1.0, -lmin) >= T_int) ++lmin;
            int32_t cnt = L - lmin + 1;
            if (cnt > 0) {
                timers::Scoped tm_s(timers::PI_SCAN);
                std::vector<int32_t>& lv = ws.pi_lv;
                lv.resize(cnt);
                for (int32_t i = 0; i < cnt; ++i) lv[i] = L - i;

                std::vector<double>& dZs = ws.pi_dZs;
                std::vector<double>& Zs = ws.pi_Zs;
                dZs.assign(static_cast<size_t>(cnt) * N, 0.0);
                Zs.resize(static_cast<size_t>(cnt) * N);
                std::vector<double>& G_init = ws.pi_G;
                std::vector<double>& Zs_abs = ws.pi_Zabs;
                std::vector<double>& S_init = ws.pi_S;
                std::vector<double>& TOL_init = ws.pi_TOL;
                G_init.resize(static_cast<size_t>(cnt) * nev);
                Zs_abs.resize(static_cast<size_t>(cnt) * N);
                S_init.resize(static_cast<size_t>(cnt) * nev);
                TOL_init.resize(static_cast<size_t>(cnt) * nev);

                // Rows of the levels finer than Lm (the first nf rows): Taylor jet about z_a (TaylorJet), giving
                // the scan states and, linearly in the jet coefficients, the event values G = g0 + sum tau^k Cev u_k
                // and their scales S = S0 + sum tau^k Cabs (sgn(z_a) u_k) (+ exact terms for the state components
                // whose sign differs from z_a's).  Same quantities as the matrix rows up to round-off.
                int32_t nf = 0;
                if (n > 0 && L > d.Lm) {
                    nf = std::min<int32_t>(cnt, L - d.Lm);
                    timers::Scoped tm_j(timers::SC_T_JET);
                    ws.jet.build(a, z_a.data(), ws.state_scale.data(), h * std::ldexp(1.0, -(d.Lm + 1)));
                    if (ws.jet.ok) timers::count(timers::SC_KSUM, ws.jet.K);
                    if (!ws.jet.ok) nf = 0;
                    timers::count(nf > 0 ? timers::SC_JET : timers::SC_JET_FAIL);
                }
                if (nf > 0) {
                    timers::Scoped tm_f(timers::SC_T_FINE);
                    const int32_t Kj = ws.jet.K;
                    // Wg = u Cev[:, :n]^T (K x nev), Ws = (u .* sgn(z_a)) Cabs[:, :n]^T (K x nev)
                    ws.jet_us.resize(static_cast<size_t>(Kj) * n);
                    for (int32_t k = 0; k < Kj; ++k) {
                        const double* uk = ws.jet.u.data() + static_cast<size_t>(k) * n;
                        double* us = ws.jet_us.data() + static_cast<size_t>(k) * n;
                        for (int32_t c = 0; c < n; ++c) {
                            us[c] = (z_a[c] > 0.0) ? uk[c] : ((z_a[c] < 0.0) ? -uk[c] : 0.0);
                        }
                    }
                    ws.jet_wg.resize(static_cast<size_t>(Kj) * nev);
                    ws.jet_ws.resize(static_cast<size_t>(Kj) * nev);
                    bl.gemm(false, true, Kj, nev, n, 1.0, ws.jet.u.data(), n, a.Cev.ptr(), N, 0.0, ws.jet_wg.data(), nev);
                    bl.gemm(false, true, Kj, nev, n, 1.0, ws.jet_us.data(), n, a.Cabs.ptr(), N, 0.0, ws.jet_ws.data(), nev);
                    for (int32_t i = 0; i < nf; ++i) {
                        const double tau = h * std::ldexp(1.0, -lv[i]);
                        double* dzr = dZs.data() + static_cast<size_t>(i) * N;
                        double* zr = Zs.data() + static_cast<size_t>(i) * N;
                        ws.jet.eval(tau, dzr);
                        for (int32_t c = 0; c < N; ++c) zr[c] = z_a[c] + dzr[c];
                        double* gr = G_init.data() + static_cast<size_t>(i) * nev;
                        double* sr = S_init.data() + static_cast<size_t>(i) * nev;
                        const double* wg = ws.jet_wg.data() + static_cast<size_t>(Kj - 1) * nev;
                        const double* wsv = ws.jet_ws.data() + static_cast<size_t>(Kj - 1) * nev;
                        for (int32_t j = 0; j < nev; ++j) { gr[j] = wg[j]; sr[j] = wsv[j]; }
                        for (int32_t k = Kj - 2; k >= 0; --k) {
                            const double* wgk = ws.jet_wg.data() + static_cast<size_t>(k) * nev;
                            const double* wsk = ws.jet_ws.data() + static_cast<size_t>(k) * nev;
                            for (int32_t j = 0; j < nev; ++j) {
                                gr[j] = wgk[j] + tau * gr[j];
                                sr[j] = wsk[j] + tau * sr[j];
                            }
                        }
                        for (int32_t j = 0; j < nev; ++j) {
                            gr[j] = g0[j] + tau * gr[j];
                            sr[j] = S0[j] + tau * sr[j];
                        }
                        for (int32_t c = 0; c < n; ++c) {
                            const double za = z_a[c];
                            const double zn = zr[c];
                            if (za != 0.0 && (zn > 0.0) == (za > 0.0) && zn != 0.0) continue;
                            // |z_c| term not linear in dz: replace |za| + sgn(za) dz by |zn|
                            const double sg = (za > 0.0) ? 1.0 : ((za < 0.0) ? -1.0 : 0.0);
                            const double corr = std::abs(zn) - std::abs(za) - sg * dzr[c];
                            if (corr == 0.0) continue;
                            for (int32_t j = 0; j < nev; ++j) sr[j] += a.Cabs(j, c) * corr;
                        }
                    }
                }
                timers::Scoped tm_c(timers::SC_T_COARSE);
                for (int32_t i = nf; i < cnt; ++i) {
                    int32_t lvl = lv[i];
                    if (n > 0) {
                        bl.gemv(false, n, N, 1.0, d.E(lvl).ptr(), z_a.data(), 0.0,
                                dZs.data() + static_cast<size_t>(i) * N);
                    }
                    const double* dzr = dZs.data() + static_cast<size_t>(i) * N;
                    double* zr = Zs.data() + static_cast<size_t>(i) * N;
                    for (int32_t c = 0; c < N; ++c) zr[c] = z_a[c] + dzr[c];
                }
                if (cnt > nf) {
                    const size_t o_z = static_cast<size_t>(nf) * N;
                    const size_t o_g = static_cast<size_t>(nf) * nev;
                    bl.gemm(false, true, cnt - nf, nev, N, 1.0, Zs.data() + o_z, N, a.Cev.ptr(), N, 0.0,
                            G_init.data() + o_g, nev);
                    for (size_t i = o_z; i < Zs.size(); ++i) Zs_abs[i] = std::abs(Zs[i]);
                    bl.gemm(false, true, cnt - nf, nev, N, 1.0, Zs_abs.data() + o_z, N, a.Cabs.ptr(), N, 0.0,
                            S_init.data() + o_g, nev);
                }
                for (int32_t i = 0; i < cnt; ++i) {
                    compute_event_tolerance(nev, S_init.data() + static_cast<size_t>(i) * nev,
                                            ws.tolc.data(), cap_ptr,
                                            TOL_init.data() + static_cast<size_t>(i) * nev);
                }

                ws.armed_next.resize(nev);
                int32_t k_cross = first_crossing(G_init.data(), TOL_init.data(), cnt, nev,
                                                 ws.armed.data(), supp_ptr, ws.armed_next.data());

                HumpResult hk;
                if (opts.hump) {
                    int32_t kk = (k_cross >= 0) ? k_cross : (cnt - 1);
                    int32_t j0 = std::max<int32_t>(L - Lb + 1, 0);
                    int32_t m_int = kk - j0;
                    if (m_int >= 1) {
                        int32_t rows_sub = m_int + 1;
                        std::vector<double> Dr(static_cast<size_t>(rows_sub) * nev);
                        bl.gemm(false, true, rows_sub, nev, N, 1.0,
                                Zs.data() + static_cast<size_t>(j0) * N, N,
                                a.CevM.ptr(), N, 0.0, Dr.data(), nev);
                        bool any_pos_neg = false;
                        for (int32_t r = 0; r < m_int && !any_pos_neg; ++r) {
                            for (int32_t j = 0; j < nev; ++j) {
                                if (Dr[static_cast<size_t>(r) * nev + j] > 0.0 &&
                                    Dr[static_cast<size_t>(r + 1) * nev + j] < 0.0) {
                                    any_pos_neg = true;
                                    break;
                                }
                            }
                        }
                        if (any_pos_neg) {
                            std::vector<uint8_t> arm0(nev);
                            if (j0 > 0) {
                                first_crossing(G_init.data(), TOL_init.data(), j0 + 1, nev,
                                               ws.armed.data(), supp_ptr, arm0.data());
                            } else {
                                arm0 = ws.armed;
                            }
                            hk = interior_maximum(
                                a, d,
                                Zs.data() + static_cast<size_t>(j0) * N,
                                dZs.data() + static_cast<size_t>(j0) * N,
                                G_init.data() + static_cast<size_t>(j0) * nev,
                                Dr.data(),
                                TOL_init.data() + static_cast<size_t>(j0) * nev,
                                m_int, lv.data() + j0, arm0.data(), supp_ptr, Lb);
                            if (hk.found) hk.interval_idx += j0;
                        }
                    }
                }

                if (hk.found) {
                    int32_t hi_i = hk.interval_idx;
                    std::vector<uint8_t> ab2(nev);
                    first_crossing(G_init.data(), TOL_init.data(), hi_i, nev,
                                   ws.armed.data(), supp_ptr, ab2.data());
                    std::vector<int32_t> p_lo{lv[hi_i - 1]};
                    std::vector<int32_t> p_hi = p_lo;
                    p_hi.insert(p_hi.end(), hk.path.begin(), hk.path.end());
                    run_bisect(Zs.data() + static_cast<size_t>(hi_i - 1) * N, p_lo, lv[hi_i - 1],
                               hk.z_star.data(), p_hi, ab2.data(),
                               dZs.data() + static_cast<size_t>(hi_i - 1) * N, hk.dz_star.data(), hk.cap);
                    ws.armed = ev_out.armed;
                } else if (k_cross >= 0) {
                    if (k_cross == 0) {
                        std::vector<double> zero_dz(N, 0.0);
                        run_bisect(z_a.data(), {}, lv[0],
                                   Zs.data(), {lv[0]}, ws.armed_next.data(),
                                   zero_dz.data(), dZs.data(), 0.0);
                    } else {
                        run_bisect(Zs.data() + static_cast<size_t>(k_cross - 1) * N, {lv[k_cross - 1]}, lv[k_cross - 1],
                                   Zs.data() + static_cast<size_t>(k_cross) * N, {lv[k_cross]}, ws.armed_next.data(),
                                   dZs.data() + static_cast<size_t>(k_cross - 1) * N,
                                   dZs.data() + static_cast<size_t>(k_cross) * N, 0.0);
                    }
                    ws.armed = ev_out.armed;
                } else {
                    ws.armed = ws.armed_next;
                }
            }
        }

        // ---- 2. Standard steps K (vectorized chunks with reusable workspace)
        timers::Scoped tm_st(timers::PI_STEPS);
        auto& zk = z_end;
        auto& dk = dz_end_out;
        if (!has_ev) zk = z_a;
        int64_t kdone = 0;
        int32_t opt_chunk = dyn_ptr->get_power_width();
        int32_t kc_max = d.chunk_limit(h, opt_chunk, 512);
        // First chunk: as many steps as cost about one call overhead (CHUNK_RAMP_MACS multiply-adds for the state
        // rows, the event rows, their scales and the derivative rows), then doubling up to the chunk width.  An
        // interval that ends in its first steps (diode chains: most of them) does not compute and check a full chunk,
        // nor build the power table for it.  Depends only on the dimensions, not on history.
        int32_t kc_lim = opt_chunk;
        {
            const double per_step = static_cast<double>(n) * N + 3.0 * static_cast<double>(nev) * N;
            while (kc_lim > 1 && static_cast<double>(kc_lim) * per_step > CHUNK_RAMP_MACS) kc_lim >>= 1;
        }
        bool has_prev_gd = false;

        while (!has_ev && kdone < K) {
            int32_t kc = static_cast<int32_t>(std::min<int64_t>(kc_lim, K - kdone));
            timers::count(timers::PI_CHUNKS);
            timers::count(timers::PI_NSTEPS, kc);
            auto pblk = d.get_powers(kc);

            ws.inc.resize(static_cast<size_t>(kc) * n);
            ws.Z.resize(static_cast<size_t>(kc) * N);
            ws.Z_abs.resize(static_cast<size_t>(kc) * N);
            ws.G.resize(static_cast<size_t>(kc) * nev);
            ws.S.resize(static_cast<size_t>(kc) * nev);
            ws.TOL.resize(static_cast<size_t>(kc) * nev);

            // inc[s, :n] = Pk[s] @ zk for all s at once: the kc blocks are contiguous rows of the PowerBlock
            if (n > 0) bl.gemv(false, kc * n, N, 1.0, pblk->row_block(0), zk.data(), 0.0, ws.inc.data());
            for (int32_t s = 0; s < kc; ++s) {
                double* inc_s = ws.inc.data() + static_cast<size_t>(s) * n;
                double* Z_s = ws.Z.data() + static_cast<size_t>(s) * N;
                double* Za_s = ws.Z_abs.data() + static_cast<size_t>(s) * N;
                for (int32_t c = 0; c < n; ++c) {
                    double v = zk[c] + inc_s[c];
                    Z_s[c] = v;
                    Za_s[c] = std::abs(v);
                }
                for (int32_t c = n; c < N; ++c) {
                    double v = zk[c];
                    Z_s[c] = v;
                    Za_s[c] = std::abs(v);
                }
            }

            bl.gemm(false, true, kc, nev, N, 1.0, ws.Z.data(), N, a.Cev.ptr(), N, 0.0, ws.G.data(), nev);
            bl.gemm(false, true, kc, nev, N, 1.0, ws.Z_abs.data(), N, a.Cabs.ptr(), N, 0.0, ws.S.data(), nev);
            for (int32_t s = 0; s < kc; ++s) {
                compute_event_tolerance(nev, ws.S.data() + static_cast<size_t>(s) * nev,
                                        ws.tolc.data(), cap_ptr,
                                        ws.TOL.data() + static_cast<size_t>(s) * nev);
            }

            ws.armed_next.resize(nev);
            int32_t k_cross = first_crossing(ws.G.data(), ws.TOL.data(), kc, nev,
                                             ws.armed.data(), supp_ptr, ws.armed_next.data());
            if (dtr) {
                int32_t obs_rows = (k_cross >= 0) ? (k_cross + 1) : kc;
                track_diode_currents(scales.diode_maximum, a, ws.G.data(), obs_rows);
            }

            HumpResult hk;
            int32_t kk = (k_cross >= 0) ? k_cross : (kc - 1);
            if (opts.hump) {
                ws.Dz.resize(static_cast<size_t>(kk + 2) * nev);
                if (!has_prev_gd) {
                    bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), zk.data(), 0.0, ws.Dz.data());
                } else {
                    std::memcpy(ws.Dz.data(), ws.d_prev.data(), static_cast<size_t>(nev) * sizeof(double));
                }
                bl.gemm(false, true, kk + 1, nev, N, 1.0, ws.Z.data(), N, a.CevM.ptr(), N,
                        0.0, ws.Dz.data() + nev, nev);

                bool sg = false;
                for (int32_t r = 0; r <= kk && !sg; ++r) {
                    const double* da = ws.Dz.data() + static_cast<size_t>(r) * nev;
                    const double* db = da + nev;
                    for (int32_t j = 0; j < nev; ++j) {
                        if (da[j] > 0.0 && db[j] < 0.0) { sg = true; break; }
                    }
                }
                if (sg) {
                    ws.Gr.resize(static_cast<size_t>(kk + 2) * nev);
                    if (!has_prev_gd) {
                        bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), zk.data(), 0.0, ws.Gr.data());
                    } else {
                        std::memcpy(ws.Gr.data(), ws.g_prev.data(), static_cast<size_t>(nev) * sizeof(double));
                    }
                    std::memcpy(ws.Gr.data() + nev, ws.G.data(), static_cast<size_t>(kk + 1) * nev * sizeof(double));

                    bool bound_hit = false;
                    for (int32_t r = 0; r <= kk && !bound_hit; ++r) {
                        const double* da = ws.Dz.data() + static_cast<size_t>(r) * nev;
                        const double* db = da + nev;
                        const double* ga = ws.Gr.data() + static_cast<size_t>(r) * nev;
                        const double* gb = ga + nev;
                        for (int32_t j = 0; j < nev; ++j) {
                            if (da[j] > 0.0 && db[j] < 0.0) {
                                double s_ = (gb[j] - ga[j] - db[j] * h) / (da[j] - db[j]);
                                if (!std::isfinite(s_)) s_ = 0.0;
                                s_ = std::clamp(s_, 0.0, h);
                                if (2.0 * (ga[j] + da[j] * s_) - std::max(ga[j], gb[j]) >= 0.0) {
                                    bound_hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (bound_hit) {
                        ws.Rz.resize(static_cast<size_t>(kk + 2) * N);
                        ws.Rd.resize(static_cast<size_t>(kk + 2) * N);
                        ws.Tr.resize(static_cast<size_t>(kk + 2) * nev);
                        std::memcpy(ws.Rz.data(), zk.data(), static_cast<size_t>(N) * sizeof(double));
                        std::memcpy(ws.Rz.data() + N, ws.Z.data(), static_cast<size_t>(kk + 1) * N * sizeof(double));
                        std::memcpy(ws.Rd.data(), dk.data(), static_cast<size_t>(N) * sizeof(double));
                        for (int32_t s = 0; s <= kk; ++s) {
                            double* rdr = ws.Rd.data() + static_cast<size_t>(s + 1) * N;
                            const double* isrc = ws.inc.data() + static_cast<size_t>(s) * n;
                            for (int32_t c = 0; c < n; ++c) rdr[c] = dk[c] + isrc[c];
                            for (int32_t c = n; c < N; ++c) rdr[c] = dk[c];
                        }
                        std::vector<double> sz_k(nev);
                        for (int32_t j = 0; j < nev; ++j) sz_k[j] = abs_dot_n(N, a.Cabs.row(j), zk.data());
                        compute_event_tolerance(nev, sz_k.data(), ws.tolc.data(), cap_ptr, ws.Tr.data());
                        std::memcpy(ws.Tr.data() + nev, ws.TOL.data(), static_cast<size_t>(kk + 1) * nev * sizeof(double));
                        std::vector<int32_t> lev0(kk + 1, 0);
                        hk = interior_maximum(a, d, ws.Rz.data(), ws.Rd.data(), ws.Gr.data(),
                                              ws.Dz.data(), ws.Tr.data(), kk + 1, lev0.data(),
                                              ws.armed.data(), supp_ptr, Lb);
                    }
                }
            }

            int32_t kev = -1;
            std::vector<uint8_t> ab2;
            if (hk.found) {
                kev = hk.interval_idx - 1;
                if (kev > 0) {
                    ab2.resize(nev);
                    first_crossing(ws.G.data(), ws.TOL.data(), kev, nev, ws.armed.data(), supp_ptr, ab2.data());
                } else {
                    ab2 = ws.armed;
                }
            } else if (k_cross >= 0) {
                kev = k_cross;
                ab2 = ws.armed_next;
            }

            if (hk.found || k_cross >= 0) {
                std::vector<double> z_lo(N), dz_lo(N);
                if (kev > 0) {
                    if (Jz) apply_E_top_jac(bl, n, N, pblk->row_block(kev - 1), *Jz);
                    if (need_grid) {
                        size_t old_g = ws.grid_store.size();
                        ws.grid_store.resize(old_g + static_cast<size_t>(kev) * N);
                        std::memcpy(ws.grid_store.data() + old_g, ws.Z.data(), static_cast<size_t>(kev) * N * sizeof(double));
                    }
                    std::memcpy(z_lo.data(), ws.Z.data() + static_cast<size_t>(kev - 1) * N, static_cast<size_t>(N) * sizeof(double));
                    const double* isrc = ws.inc.data() + static_cast<size_t>(kev - 1) * n;
                    for (int32_t c = 0; c < n; ++c) dz_lo[c] = dk[c] + isrc[c];
                    for (int32_t c = n; c < N; ++c) dz_lo[c] = dk[c];
                } else {
                    z_lo = zk;
                    dz_lo = dk;
                }
                if (track) {
                    for (int32_t s = 0; s <= kev; ++s) {
                        const double* zr = ws.Z.data() + static_cast<size_t>(s) * N;
                        for (int32_t c = 0; c < n; ++c) scales.maximum[c] = std::max(scales.maximum[c], std::abs(zr[c]));
                    }
                }
                ksteps = kdone + kev;
                if (hk.found) {
                    run_bisect(z_lo.data(), {}, 0, hk.z_star.data(), hk.path, ab2.data(),
                               dz_lo.data(), hk.dz_star.data(), hk.cap);
                } else {
                    std::vector<double> dz_hi(N);
                    const double* isrc = ws.inc.data() + static_cast<size_t>(kev) * n;
                    for (int32_t c = 0; c < n; ++c) dz_hi[c] = dk[c] + isrc[c];
                    for (int32_t c = n; c < N; ++c) dz_hi[c] = dk[c];
                    run_bisect(z_lo.data(), {}, 0, ws.Z.data() + static_cast<size_t>(kev) * N, {0},
                               ab2.data(), dz_lo.data(), dz_hi.data(), 0.0);
                }
                ws.armed = ev_out.armed;
                break;
            }

            if (Jz) apply_E_top_jac(bl, n, N, pblk->row_block(kc - 1), *Jz);
            if (need_grid) {
                size_t old_g = ws.grid_store.size();
                ws.grid_store.resize(old_g + static_cast<size_t>(kc) * N);
                std::memcpy(ws.grid_store.data() + old_g, ws.Z.data(), static_cast<size_t>(kc) * N * sizeof(double));
            }
            if (track) {
                for (int32_t s = 0; s < kc; ++s) {
                    const double* zr = ws.Z.data() + static_cast<size_t>(s) * N;
                    for (int32_t c = 0; c < n; ++c) scales.maximum[c] = std::max(scales.maximum[c], std::abs(zr[c]));
                }
            }
            const double* last_inc = ws.inc.data() + static_cast<size_t>(kc - 1) * n;
            for (int32_t c = 0; c < n; ++c) {
                dk[c] += last_inc[c];
                zk[c] = z_a[c] + dk[c];
            }
            kdone += kc;
            ws.armed = ws.armed_next;
            if (kc_max > opt_chunk) {
                ws.g_prev.assign(ws.G.data() + static_cast<size_t>(kc - 1) * nev,
                                 ws.G.data() + static_cast<size_t>(kc) * nev);
                if (opts.hump) {
                    ws.d_prev.assign(ws.Dz.data() + static_cast<size_t>(kk + 1) * nev,
                                     ws.Dz.data() + static_cast<size_t>(kk + 2) * nev);
                }
                has_prev_gd = true;
                if (kc_lim < kc_max) kc_lim = std::min(2 * kc_lim, kc_max);
            } else if (kc_lim < opt_chunk) {
                kc_lim = std::min(2 * kc_lim, opt_chunk);
            }
        }

        // ---- 3. Dyadic remainder sub-steps
        if (!has_ev) ksteps = K;
        if (!has_ev && rem > 0) {
            timers::Scoped tm_rm(timers::PI_REM);
            std::vector<int32_t> bits = dyadic_bits(rem / h, L);

            auto run_rem = [&](bool with_hump, std::vector<uint8_t> arm_cur,
                               std::vector<double>& zp_out, std::vector<double>& dp_out,
                               std::vector<uint8_t>& arm_out) -> bool {
                std::vector<double> zp = zk, dp = dk;
                std::vector<int32_t> pth;
                std::vector<double> inc_l(n), dn(N), zn(N);
                std::vector<double> gp, gpd, tp, gn, gnd, tn, sn;
                if (with_hump) {
                    gp.resize(nev); gpd.resize(nev); tp.resize(nev);
                    gn.resize(nev); gnd.resize(nev); tn.resize(nev);
                    sn.resize(nev);
                    bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), zp.data(), 0.0, gp.data());
                    bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), zp.data(), 0.0, gpd.data());
                    for (int32_t j = 0; j < nev; ++j) sn[j] = abs_dot_n(N, a.Cabs.row(j), zp.data());
                    compute_event_tolerance(nev, sn.data(), ws.tolc.data(), cap_ptr, tp.data());
                } else {
                    gn.resize(nev); tn.resize(nev); sn.resize(nev);
                }

                for (int32_t l : bits) {
                    apply_E_top_vec(bl, n, N, d.E(l).ptr(), zp.data(), inc_l.data(), zn.data());
                    for (int32_t c = 0; c < n; ++c) {
                        dn[c] = dp[c] + inc_l[c];
                        zn[c] = z_a[c] + dn[c];
                    }
                    for (int32_t c = n; c < N; ++c) {
                        dn[c] = dp[c];
                        zn[c] = z_a[c] + dn[c];
                    }
                    bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), zn.data(), 0.0, gn.data());
                    for (int32_t j = 0; j < nev; ++j) sn[j] = abs_dot_n(N, a.Cabs.row(j), zn.data());
                    compute_event_tolerance(nev, sn.data(), ws.tolc.data(), cap_ptr, tn.data());

                    bool cr_any = false;
                    for (int32_t j = 0; j < nev; ++j) {
                        bool c = arm_cur[j] ? (gn[j] >= 0.0)
                                            : ((!supp_ptr || !supp_ptr[j]) && gn[j] > UNARMED_THRESHOLD_FACTOR * tn[j]);
                        if (c) { cr_any = true; break; }
                    }
                    if (with_hump && l < Lb && !cr_any) {
                        bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), zn.data(), 0.0, gnd.data());
                        bool chk = false;
                        for (int32_t j = 0; j < nev; ++j) {
                            if (gpd[j] > 0.0 && gnd[j] < 0.0 &&
                                gp[j] < UNARMED_THRESHOLD_FACTOR * tp[j] &&
                                gn[j] < UNARMED_THRESHOLD_FACTOR * tn[j]) {
                                chk = true;
                                break;
                            }
                        }
                        if (chk) {
                            std::vector<double> Rz(2 * N), Rd(2 * N), G2(2 * nev), D2(2 * nev), T2(2 * nev);
                            std::memcpy(Rz.data(), zp.data(), static_cast<size_t>(N) * sizeof(double));
                            std::memcpy(Rz.data() + N, zn.data(), static_cast<size_t>(N) * sizeof(double));
                            std::memcpy(Rd.data(), dp.data(), static_cast<size_t>(N) * sizeof(double));
                            std::memcpy(Rd.data() + N, dn.data(), static_cast<size_t>(N) * sizeof(double));
                            std::memcpy(G2.data(), gp.data(), static_cast<size_t>(nev) * sizeof(double));
                            std::memcpy(G2.data() + nev, gn.data(), static_cast<size_t>(nev) * sizeof(double));
                            std::memcpy(D2.data(), gpd.data(), static_cast<size_t>(nev) * sizeof(double));
                            std::memcpy(D2.data() + nev, gnd.data(), static_cast<size_t>(nev) * sizeof(double));
                            std::memcpy(T2.data(), tp.data(), static_cast<size_t>(nev) * sizeof(double));
                            std::memcpy(T2.data() + nev, tn.data(), static_cast<size_t>(nev) * sizeof(double));
                            auto hk_r = interior_maximum(a, d, Rz.data(), Rd.data(), G2.data(), D2.data(), T2.data(),
                                                         1, &l, arm_cur.data(), supp_ptr, Lb);
                            if (hk_r.found) {
                                auto phi = pth;
                                phi.insert(phi.end(), hk_r.path.begin(), hk_r.path.end());
                                run_bisect(zp.data(), pth, l, hk_r.z_star.data(), phi, arm_cur.data(),
                                           dp.data(), hk_r.dz_star.data(), hk_r.cap);
                                return true;
                            }
                        }
                    }
                    if (cr_any) {
                        auto phi = pth;
                        phi.push_back(l);
                        run_bisect(zp.data(), pth, l, zn.data(), phi, arm_cur.data(),
                                   dp.data(), dn.data(), 0.0);
                        return true;
                    }
                    for (int32_t j = 0; j < nev; ++j) {
                        if (gn[j] < -tn[j]) arm_cur[j] = 1;
                    }
                    zp.swap(zn);
                    dp.swap(dn);
                    if (with_hump) {
                        gp.swap(gn); tp.swap(tn); gpd.swap(gnd);
                    }
                    pth.push_back(l);
                }
                path_out = std::move(pth);
                zp_out = std::move(zp);
                dp_out = std::move(dp);
                arm_out = std::move(arm_cur);
                return false;
            };

            std::vector<double> zp_end, dp_end;
            std::vector<uint8_t> arm0 = ws.armed, arm_res;
            bool ev_hit = run_rem(false, arm0, zp_end, dp_end, arm_res);
            if (!ev_hit && opts.hump && !bits.empty()) {
                std::vector<double> d0(nev), d1(nev), g1(nev), s1(nev), t1_(nev);
                bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), zk.data(), 0.0, d0.data());
                bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), zp_end.data(), 0.0, d1.data());
                bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), zp_end.data(), 0.0, g1.data());
                for (int32_t j = 0; j < nev; ++j) s1[j] = abs_dot_n(N, a.Cabs.row(j), zp_end.data());
                compute_event_tolerance(nev, s1.data(), ws.tolc.data(), cap_ptr, t1_.data());
                bool maybe_hump = false;
                for (int32_t j = 0; j < nev; ++j) {
                    if (d0[j] > 0.0 && d1[j] < 0.0 && g1[j] < UNARMED_THRESHOLD_FACTOR * t1_[j]) {
                        maybe_hump = true;
                        break;
                    }
                }
                if (maybe_hump) {
                    ev_hit = run_rem(true, arm0, zp_end, dp_end, arm_res);
                }
            }
            if (!ev_hit) {
                z_end = std::move(zp_end);
                dz_end_out = std::move(dp_end);
                ws.armed = std::move(arm_res);
            }
        }
        }
        interval_state.armed_at_end = has_ev ? ev_out.armed : ws.armed;
        interval_state.has_armed_end = true;
    } else if constexpr (precise) {
        // the precise flow without guards: pair steps, whole steps beyond the sampled ones by doublings of the base
        // step; the sensitivity in binary64 on the high words of the same tables
        const PreciseFlow& flow = precise_flow_of(net, a, d, triggers);
        PairState initial = interval_state.precise_endpoint.empty() ? PairState(z_a.data(), N)
                                                                    : interval_state.precise_endpoint;
        PairState z = initial;
        flow.project(z);
        const int32_t chunk = std::max<int32_t>(1, d.get_power_width());
        const int64_t sampled = need_grid || K <= std::max<int64_t>(chunk, 32) ? K : (track ? chunk : 0);
        for (int64_t k = 0; k < sampled; ++k) {
            z = flow.step(std::move(z), 0);
            if (Jz) apply_E_top_jac(bl, n, N, d.E(0).ptr(), *Jz);
            for (int32_t i = 0; i < N; ++i) {
                if (need_grid) ws.grid_store.push_back(z.hi[i]);
                if (track && i < n) scales.maximum[i] = std::max(scales.maximum[i], std::abs(z.hi[i]));
            }
        }
        if (K > sampled) {
            int32_t b = 0;
            for (int64_t count = K - sampled; count; count >>= 1, ++b) {
                if (!(count & 1)) continue;
                const auto power = d.pair_power(b);
                pair_step(*power, z);
                if (Jz) apply_E_top_jac(bl, n, N, power->rows.hi.ptr(), *Jz);
            }
        }
        ksteps = K;
        if (rem > 0) path_out = dyadic_bits(rem / h, L);
        z = flow.advance(std::move(z), path_out);
        if (Jz)
            for (int32_t level : path_out) apply_E_top_jac(bl, n, N, d.E(level).ptr(), *Jz);
        z_end = z.hi;
        for (int32_t i = 0; i < N; ++i) {
            const DD diff = two_sum(z.hi[i], -initial.hi[i]);
            dz_end_out[i] = diff.hi + (diff.lo + (z.lo[i] - initial.lo[i]));
        }
        interval_state.precise_endpoint = std::move(z);
        interval_state.rounded_endpoint = z_end;
        if (rec) record_start = std::move(initial);
    } else {
        // ---- Event-free propagation (nev == 0): standard chunks + O(log K) binary exponentiation!
        auto& zk = z_end;
        auto& dk = dz_end_out;
        zk = z_a;
        int64_t kdone = 0;
        const int32_t base_chunk = std::max<int32_t>(1, d.get_power_width());

        if (!need_grid && K > std::max<int64_t>(base_chunk, 32)) {
            // Sample first base_chunk steps to observe initial envelope cleanly
            int32_t k_first = static_cast<int32_t>(std::min<int64_t>(K, base_chunk));
            auto pblk = d.get_powers(k_first);
            ws.inc.resize(static_cast<size_t>(k_first) * n);
            if (track) {
                for (int32_t s = 0; s < k_first; ++s) {
                    double* inc_s = ws.inc.data() + static_cast<size_t>(s) * n;
                    if (n > 0) bl.gemv(false, n, N, 1.0, pblk->row_block(s), zk.data(), 0.0, inc_s);
                    for (int32_t c = 0; c < n; ++c) {
                        scales.maximum[c] = std::max(scales.maximum[c], std::abs(zk[c] + inc_s[c]));
                    }
                }
            } else {
                if (n > 0) {
                    bl.gemv(false, n, N, 1.0, pblk->row_block(k_first - 1), zk.data(), 0.0,
                            ws.inc.data() + static_cast<size_t>(k_first - 1) * n);
                }
            }
            const double* last_inc = ws.inc.data() + static_cast<size_t>(k_first - 1) * n;
            for (int32_t c = 0; c < n; ++c) {
                dk[c] += last_inc[c];
                zk[c] = z_a[c] + dk[c];
            }
            if (Jz) apply_E_top_jac(bl, n, N, pblk->row_block(k_first - 1), *Jz);
            kdone = k_first;

            // Binary exponentiation on compact (n x N) E_top[0] for remaining K_rem steps
            int64_t K_rem = K - kdone;
            if (K_rem > 0 && n > 0) {
                Matrix pow_E = d.E_top[0];
                Matrix acc = Matrix::zeros(n, N);
                Matrix tmp(n, N);
                std::vector<double> z_sample(N), inc_s(n);
                while (K_rem > 0) {
                    if (K_rem & 1LL) {
                        // acc = acc + pow_E + acc[:, :n] @ pow_E
                        std::memcpy(tmp.ptr(), pow_E.ptr(), pow_E.nbytes());
                        for (size_t i = 0; i < acc.size(); ++i) tmp.data[i] += acc.data[i];
                        bl.gemm(false, false, n, N, n, 1.0, acc.ptr(), N, pow_E.ptr(), N, 1.0, tmp.ptr(), N);
                        acc.data.swap(tmp.data);
                        if (track) {
                            apply_E_top_vec(bl, n, N, acc.ptr(), zk.data(), inc_s.data(), z_sample.data());
                            for (int32_t c = 0; c < n; ++c) {
                                scales.maximum[c] = std::max(scales.maximum[c], std::abs(z_sample[c]));
                            }
                        }
                    }
                    K_rem >>= 1;
                    if (K_rem > 0) {
                        // pow_E = 2 * pow_E + pow_E[:, :n] @ pow_E
                        std::memcpy(tmp.ptr(), pow_E.ptr(), pow_E.nbytes());
                        bl.gemm(false, false, n, N, n, 1.0, pow_E.ptr(), N, pow_E.ptr(), N, 2.0, tmp.ptr(), N);
                        pow_E.data.swap(tmp.data);
                        if (track) {
                            apply_E_top_vec(bl, n, N, pow_E.ptr(), zk.data(), inc_s.data(), z_sample.data());
                            for (int32_t c = 0; c < n; ++c) {
                                scales.maximum[c] = std::max(scales.maximum[c], std::abs(z_sample[c]));
                            }
                        }
                    }
                }
                bl.gemv(false, n, N, 1.0, acc.ptr(), zk.data(), 0.0, inc_s.data());
                for (int32_t c = 0; c < n; ++c) {
                    dk[c] += inc_s[c];
                    zk[c] = z_a[c] + dk[c];
                }
                if (Jz) apply_E_top_jac(bl, n, N, acc.ptr(), *Jz);
            }
            kdone = K;
        } else {
            while (kdone < K) {
                int32_t kc = static_cast<int32_t>(std::min<int64_t>(base_chunk, K - kdone));
                auto pblk = d.get_powers(kc);
                if (need_grid || track) {
                    ws.inc.resize(static_cast<size_t>(kc) * n);
                    ws.Z.resize(static_cast<size_t>(kc) * N);
                    for (int32_t s = 0; s < kc; ++s) {
                        double* inc_s = ws.inc.data() + static_cast<size_t>(s) * n;
                        double* Z_s = ws.Z.data() + static_cast<size_t>(s) * N;
                        if (n > 0) bl.gemv(false, n, N, 1.0, pblk->row_block(s), zk.data(), 0.0, inc_s);
                        for (int32_t c = 0; c < n; ++c) Z_s[c] = zk[c] + inc_s[c];
                        for (int32_t c = n; c < N; ++c) Z_s[c] = zk[c];
                    }
                    if (need_grid) {
                        size_t old_g = ws.grid_store.size();
                        ws.grid_store.resize(old_g + static_cast<size_t>(kc) * N);
                        std::memcpy(ws.grid_store.data() + old_g, ws.Z.data(), static_cast<size_t>(kc) * N * sizeof(double));
                    }
                    if (track) {
                        for (int32_t s = 0; s < kc; ++s) {
                            const double* Z_s = ws.Z.data() + static_cast<size_t>(s) * N;
                            for (int32_t c = 0; c < n; ++c) scales.maximum[c] = std::max(scales.maximum[c], std::abs(Z_s[c]));
                        }
                    }
                    const double* last_inc = ws.inc.data() + static_cast<size_t>(kc - 1) * n;
                    for (int32_t c = 0; c < n; ++c) {
                        dk[c] += last_inc[c];
                        zk[c] = z_a[c] + dk[c];
                    }
                } else {
                    std::vector<double> inc_1(n);
                    if (n > 0) bl.gemv(false, n, N, 1.0, pblk->row_block(kc - 1), zk.data(), 0.0, inc_1.data());
                    for (int32_t c = 0; c < n; ++c) {
                        dk[c] += inc_1[c];
                        zk[c] = z_a[c] + dk[c];
                    }
                }
                if (Jz) apply_E_top_jac(bl, n, N, pblk->row_block(kc - 1), *Jz);
                kdone += kc;
            }
        }

        ksteps = K;
        path_out = (rem > 0.0) ? dyadic_bits(rem / h, L) : std::vector<int32_t>{};
        std::vector<double> inc_l(n);
        for (int32_t l : path_out) {
            if (n > 0) bl.gemv(false, n, N, 1.0, d.E(l).ptr(), zk.data(), 0.0, inc_l.data());
            for (int32_t c = 0; c < n; ++c) {
                dk[c] += inc_l[c];
                zk[c] = z_a[c] + dk[c];
            }
        }
    }

    if (Jz && (nev || !precise)) {
        for (int32_t l : path_out) {
            apply_E_top_jac(bl, n, N, d.E(l).ptr(), *Jz);
        }
    }

    double t_end = t_b;
    if constexpr (!precise) {
        // binary64 stepping on tables from the exact stamps: the verdicts at the crossing read the vector field of a
        // stiff configuration on the pair trajectory to it (the binary64 state's rounding along the fast modes,
        // carried through the stiff generator, would exceed the field of the surviving modes)
        if (has_ev && d.precise_M) ev_out.field_z = pair_replay(d, z_a.data(), ksteps, path_out);
    }
    if (has_ev) {
        z_end = ev_out.z;
        if constexpr (!precise) {
            if (!ev_out.dz.empty())
                dz_end_out.swap(ev_out.dz);
            else
                for (int32_t c = 0; c < N; ++c) dz_end_out[c] = z_end[c] - z_a[c];
        }
        double psum = 0.0;
        for (int32_t l : path_out) psum += h * std::ldexp(1.0, -l);
        t_end = t_a + static_cast<double>(ksteps) * h + psum;
        if (t_end > t_b) t_end = t_b;
        if (track) {
            for (int32_t c = 0; c < n; ++c) scales.maximum[c] = std::max(scales.maximum[c], std::abs(z_end[c]));
        }
    }

    if (rec != nullptr) {
        const double* gptr = need_grid ? ws.grid_store.data() : nullptr;
        if (need_grid && has_ev && ksteps == 0) {
            std::memcpy(ws.grid_store.data(), z_a.data(), static_cast<size_t>(N) * sizeof(double));
        }
        rec->on_piece(alg_ptr, dyn_ptr, base_ptr, continued, t_a, t_end, z_a.data(), z_end.data(), gptr,
                      static_cast<int32_t>(ksteps), path_out, std::move(record_start), interval_state.precise_endpoint);
    }

    return {t_end, has_ev};
}

// ============================================================================
// Simultaneous Gate & Action Helpers
// ============================================================================
struct WriteItem {
    int32_t gi = 0;
    int32_t val = 0;
    bool has_grad = false;
    std::vector<double> grad;
};

struct TransitionStep {
    bool is_guard = false;
    std::vector<int32_t> rows;
    std::vector<std::pair<int32_t, int32_t>> writes;
    bool has_grad = false;
    std::vector<double> grad;
};

struct UnorderedStep : std::exception {};

// (value, event tolerance) of guard `row` of configuration a at z (python: integrate.trigger_reading)
static std::pair<double, double> trigger_reading(const Alg& a, int32_t row, const double* z, const double* viq) {
    const double S = abs_dot_n(a.Cabs.cols, a.Cabs.row(row), z);
    const double fl = viq ? CIRCUIT_SCALE_FLOOR * viq[a.ev_sk[static_cast<size_t>(row)]] : 0.0;
    double tol = 0.0;
    compute_event_tolerance(1, &S, &fl, nullptr, &tol);
    return {dot_n(a.Cev.cols, a.Cev.row(row), z), tol};
}

// the trigger whose guard in configuration a is the function of trigger id with the opposite sign, up to a hysteresis the
// event loop cannot resolve: thresholds (constant coordinates: rows of M zero) closer than the unarmed band are one
// surface.  Of several (two comparators on one input) the one that writes the gate of id back, which makes the
// alternation, then the one with the nearest threshold, then the first (python: integrate.trigger_partner)
static std::optional<EventId> trigger_partner(const Alg& a, const EventId& id, const double* z, const double* viq,
                                              const std::vector<TriggerDef>& triggers) {
    const TriggerDef& own = triggers[static_cast<size_t>(id.el)];
    std::optional<EventId> best;
    std::pair<bool, double> best_rank{true, INF};
    const int32_t r = a.ev_row.at(id), N = a.Cev.cols;
    const double* c = a.Cev.row(r);
    std::vector<uint8_t> varies;            // per coordinate: it has a rate
    double band = 0.0;
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        if (a.ev_id[static_cast<size_t>(i)].kind != EV_TRIG || i == r) continue;
        const double* o = a.Cev.row(i);
        bool opposite = true;
        double distance = 0.0;
        for (int32_t j = 0; j < N && opposite; ++j) opposite = o[j] == -c[j];
        if (!opposite) {
            if (varies.empty()) {
                varies.assign(static_cast<size_t>(N), 0);
                for (int32_t q = 0; q < a.M_top.rows && q < N; ++q)
                    for (int32_t j = 0; j < a.M_top.cols && !varies[static_cast<size_t>(q)]; ++j)
                        if (a.M_top(q, j) != 0.0) varies[static_cast<size_t>(q)] = 1;
                band = UNARMED_THRESHOLD_FACTOR * trigger_reading(a, r, z, viq).second;
            }
            opposite = true;
            for (int32_t j = 0; j < N && opposite; ++j) {
                const double d = o[j] + c[j];
                if (d == 0.0) continue;
                opposite = !varies[static_cast<size_t>(j)];
                distance += std::abs(d) * std::abs(z[j]);
            }
            opposite = opposite && distance <= band;
        }
        if (!opposite) continue;
        const EventId& other = a.ev_id[static_cast<size_t>(i)];
        const TriggerDef& tr = triggers[static_cast<size_t>(other.el)];
        const std::pair<bool, double> rank{tr.gate != own.gate || tr.value == own.value, distance};
        if (!best || rank < best_rank) {
            best = other;
            best_rank = rank;
        }
        if (!rank.first && distance == 0.0) break;
    }
    return best;
}

// the trigger that stands for the guards `rows` of configuration a that fired in one step: the first of them where they are
// triggers on one function of the state, their thresholds closer than the event loop resolves (two comparators on one
// input); none otherwise (python: integrate.one_crossing)
static std::optional<EventId> one_crossing(const Alg& a, const std::vector<int32_t>& rows, const double* z,
                                           const double* viq) {
    int32_t first = -1;
    for (int32_t i : rows) {
        if (a.ev_kind[i] != EV_TRIG) return std::nullopt;
        if (first < 0 || a.ev_id[static_cast<size_t>(i)].el < a.ev_id[static_cast<size_t>(first)].el) first = i;
    }
    if (first < 0) return std::nullopt;
    if (rows.size() > 1) {
        const int32_t N = a.Cev.cols;
        const double band = UNARMED_THRESHOLD_FACTOR * trigger_reading(a, first, z, viq).second;
        const double* c = a.Cev.row(first);
        for (int32_t i : rows) {
            const double* o = a.Cev.row(i);
            double distance = 0.0;
            for (int32_t j = 0; j < N; ++j) {
                if (o[j] == c[j]) continue;
                if (j < a.M_top.rows)
                    for (int32_t q = 0; q < a.M_top.cols; ++q)
                        if (a.M_top(j, q) != 0.0) return std::nullopt;       // the functions differ in a state
                distance += std::abs(o[j] - c[j]) * std::abs(z[j]);
            }
            if (!(distance <= band)) return std::nullopt;
        }
    }
    return a.ev_id[static_cast<size_t>(first)];
}

// a matrix with one more column
static void append_column(Matrix& J, const std::vector<double>& column) {
    Matrix Je(J.rows, J.cols + 1, 0.0);
    for (int32_t i = 0; i < J.rows; ++i) {
        std::memcpy(Je.row(i), J.row(i), static_cast<size_t>(J.cols) * sizeof(double));
        Je(i, J.cols) = column[i];
    }
    J = std::move(Je);
}

// the settlement of the logic network after the trigger writes of a round (python: the 'logic' callable of
// integrate.settle_sensed_gates): the blocks clocked at the instant are collected in 'clocked'
struct LogicHook {
    const DiscreteNet* d = nullptr;
    std::vector<int32_t>* clocked = nullptr;
    std::vector<std::pair<double, PendingAction>>* withdrawn = nullptr;
};

// the arming of the guards of the current configuration at one instant, carried from jump to jump (valid: it comes
// from a propagation or a settlement with history; python: the arming returned by settle_sensed_gates)
struct InstantArming {
    std::vector<uint8_t> v;
    bool valid = false;
    void set(std::vector<uint8_t> a, bool had_history) {
        valid = had_history || !a.empty();
        v = std::move(a);
    }
};

// the comparator bits read from their inputs in configuration a at z (a bit changes where its input contradicts it by
// more than the guard's event tolerance); returns whether any changed (python: integrate._comparator_reading)
static bool comparator_reading(const DiscreteNet& d, const std::vector<TriggerDef>& triggers, const Alg& a,
                               const double* z, std::vector<int32_t>& nv, const double* viq, int32_t N) {
    const int32_t nr = a.Cev.rows;
    std::vector<double> S(nr), fl(nr), tol(nr);
    for (int32_t i = 0; i < nr; ++i) {
        S[i] = abs_dot_n(N, a.Cabs.row(i), z);
        fl[i] = viq ? CIRCUIT_SCALE_FLOOR * viq[a.ev_sk[i]] : 0.0;
    }
    if (nr > 0) compute_event_tolerance(nr, S.data(), fl.data(), nullptr, tol.data());
    std::vector<double> margin(triggers.size(), 0.0);
    for (size_t i = 0; i < a.ev_id.size(); ++i)
        if (a.ev_id[i].kind == EV_TRIG) margin[static_cast<size_t>(a.ev_id[i].el)] = tol[i];
    return d.comparator_levels(triggers, a, z, nv, &margin);
}

// the comparator bits from their inputs in configuration a at z where an input contradicts its bit by more than the
// guard's event tolerance; gv0 / held0: the bits at the start of the instant and their reading there (a comparator
// whose bit is still its starting one and whose input already contradicted it at the start is left to the
// propagation); a comparator without delay takes the level now, a delayed one gets its write scheduled (unless
// pending); returns the event ids of the triggers that act (python: integrate.reread_comparators)
static std::vector<EventId> reread_comparators(const DiscreteNet& d, const std::vector<TriggerDef>& triggers,
                                               const Alg& a, const double* z, const std::vector<int32_t>& gv0,
                                               const std::vector<int32_t>& held0, std::vector<int32_t>& gv, double t,
                                               std::vector<PendingAction>& pending,
                                               std::vector<std::pair<double, double>>& dlog,
                                               const std::vector<double>* delay_grad, const double* viq, int32_t N) {
    std::vector<int32_t> nv = gv;
    std::vector<EventId> out;
    if (!comparator_reading(d, triggers, a, z, nv, viq, N)) return out;
    for (size_t k = 0; k < d.comparators.size(); ++k) {
        const int32_t bit = d.comparators[k];
        // a comparator whose bit is still its starting one and whose input already contradicted it at the start of
        // the instant is left to the propagation (a crossing of the flow inside its arming band)
        if (nv[bit] == gv[bit] || (gv[bit] == gv0[bit] && held0[bit] != gv0[bit])) continue;
        const int32_t idx = nv[bit] == 1 ? static_cast<int32_t>(2 * k) : static_cast<int32_t>(2 * k + 1);
        const auto& tr = triggers[static_cast<size_t>(idx)];
        const EventId fid{EV_TRIG, idx, tr.direction > 0 ? 1 : -1};
        if (tr.delay > 0.0) {
            bool have = false;
            for (const auto& p : pending) if (p.gate == bit && p.value == nv[bit]) have = true;
            if (have) continue;
            pending.push_back(PendingAction{t + tr.delay, bit, nv[bit], delay_grad != nullptr,
                                            delay_grad ? *delay_grad : std::vector<double>{}});
            dlog.emplace_back(t, t + tr.delay);
        } else {
            gv[bit] = nv[bit];
        }
        out.push_back(fid);
    }
    return out;
}

// whether the rounds j0.. of an instant (key, triggers that fired and changed their gate) are the alternation of
// zero-hysteresis comparator pairs: every round has such a trigger, none has a delay, and the partner of each (the
// trigger whose guard is the same function with the opposite sign, in configuration a) fires in the cycle too (python:
// integrate._sliding_cycle)
static bool sliding_cycle(const std::vector<std::pair<ConfigKey, std::vector<EventId>>>& rounds, size_t j0,
                          const std::vector<TriggerDef>& triggers, const Alg& a) {
    std::vector<EventId> ids;
    for (size_t j = j0; j < rounds.size(); ++j) {
        if (rounds[j].second.empty()) return false;
        ids.insert(ids.end(), rounds[j].second.begin(), rounds[j].second.end());
    }
    if (ids.size() < 2) return false;
    const int32_t N_ = a.Cev.cols;
    for (const auto& f : ids) {
        if (triggers[static_cast<size_t>(f.el)].delay > 0.0) return false;
        auto rf = a.ev_row.find(f);
        if (rf == a.ev_row.end()) return false;
        bool partner = false;
        for (const auto& g : ids) {
            if (g == f) continue;
            auto rg = a.ev_row.find(g);
            if (rg == a.ev_row.end()) continue;
            bool neg = true;
            for (int32_t c = 0; c < N_ && neg; ++c)
                if (a.Cev(rg->second, c) != -a.Cev(rf->second, c)) neg = false;
            if (neg) { partner = true; break; }
        }
        if (!partner) return false;
    }
    return true;
}

static std::tuple<ConfigKey, std::vector<EventId>, std::vector<uint8_t>> settle_sensed_gates(
    const CompiledNet& net, ConfigurationCache& cache,
    const ResolutionPolicy& policy, double time_tol, const StateScales& scales,
    const std::shared_ptr<const Alg>& before_in, const ConfigKey& key_in,
    std::vector<int32_t>& gv, const double* z, double t,
    const std::vector<TriggerDef>& triggers, std::vector<PendingAction>& pending,
    std::vector<std::pair<double, double>>& dlog,
    const std::vector<uint8_t>* armed_in_or_null,
    const std::vector<double>* delay_grad_or_null,
    const double* z_left_or_null = nullptr,
    const LogicHook* logic = nullptr,
    const std::vector<int32_t>* gv_left = nullptr,
    const std::vector<int32_t>* gv_start = nullptr) {
    // z_left: the state before a scheduled jump of z itself (a source event); the left values are the
    // guards of 'before' at z_left and the jump is judged also when the configuration does not change
    // (python: integrate.settle_sensed_gates z_left).  gv_left: the bits before the scheduled changes of the
    // instant (already in gv): the first settlement of the logic network acts on them together with the
    // comparators judged across the jump (python: gv_left)
    const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
    auto floor_vec = [&](const Alg& c, std::vector<double>& out) {
        out.resize(c.ev_sk.size());
        for (size_t i = 0; i < c.ev_sk.size(); ++i) {
            out[i] = viq ? (CIRCUIT_SCALE_FLOOR * viq[c.ev_sk[i]]) : 0.0;
        }
    };

    std::vector<EventId> fired;
    std::shared_ptr<const Alg> before = before_in;
    ConfigKey key = key_in;
    // the state the instant started from (python: key0, gv0; gv_start: the bits before the instant)
    const ConfigKey key0 = before_in->key;
    const std::vector<int32_t> gv0 = gv_start ? *gv_start : (gv_left ? *gv_left : gv);
    std::vector<uint8_t> armed;
    if (armed_in_or_null) armed = *armed_in_or_null;

    const bool jumped = (z_left_or_null != nullptr);
    const bool bits_in = gv_left != nullptr && *gv_left != gv;
    if (triggers.empty() || (key == before->key && !jumped)) {
        if (bits_in && logic) {
            // no guard to judge: the logic network acts on the scheduled bit changes of the instant
            std::vector<int32_t> gv_before = gv;
            logic->d->settle(t, *gv_left, gv, pending, dlog, delay_grad_or_null, *logic->clocked, *logic->withdrawn);
            if (gv != gv_before) {
                key = resolve_configuration(net, cache, policy, time_tol, scales.has_viq ? scales.viq.data() : nullptr,
                                            z, make_scheduled_key(net, key, gv.data()));
                if (!triggers.empty()) {
                    return settle_sensed_gates(net, cache, policy, time_tol, scales, before_in, key, gv, z, t, triggers,
                                               pending, dlog, armed_in_or_null, delay_grad_or_null, nullptr, logic);
                }
            }
        }
        return {key, fired, armed};
    }
    const double* zl = jumped ? z_left_or_null : z;

    const int32_t N = net.N;
    const auto& bl = BlasLapack::instance();
    std::vector<double> lv(before->Cev.rows), S(before->Cev.rows), fl, tol(before->Cev.rows);
    if (before->Cev.rows > 0) {
        bl.gemv(false, before->Cev.rows, N, 1.0, before->Cev.ptr(), zl, 0.0, lv.data());
    }
    for (int32_t i = 0; i < before->Cev.rows; ++i) S[i] = abs_dot_n(N, before->Cabs.row(i), zl);
    floor_vec(*before, fl);
    compute_event_tolerance(before->Cev.rows, S.data(), fl.data(), nullptr, tol.data());
    if (!armed_in_or_null) {
        armed.resize(before->Cev.rows);
        eval_point_arming(*before, lv.data(), tol.data(), S.data(), zl, armed.data());
    }
    // a guard within its zero band is on the side of its exact derivative: one that lands on zero and leaves
    // downward is below zero (no crossing), and a later jump of the same instant that lifts it fires
    // (python: integrate._below)
    auto below = [&](const Alg& c, const double* v, const double* tl, const double* zz, int32_t i) -> uint8_t {
        return (v[i] < 0.0 || (v[i] <= tl[i] && dot_n(N, c.CevM.row(i), zz) < 0.0)) ? 1 : 0;
    };
    std::vector<uint8_t> left(before->Cev.rows), on_zero(before->Cev.rows, 0);
    for (int32_t i = 0; i < before->Cev.rows; ++i) {
        left[i] = below(*before, lv.data(), tol.data(), zl, i);
        // a jump that lifts a guard sitting on zero crosses zero whatever its arming when the guard is not rising
        // (falling, or stationary: a held register on its threshold) or its trigger's gate does not hold the
        // trigger's value yet (python: settle_sensed_gates)
        // without a jump: a guard on zero armed by its propagation (history, not the arming of a point) whose
        // trigger's gate does not hold the trigger's value yet has its crossing due at this instant as well.
        // A guard that rests on zero (not moved by the jump beyond its tolerance, not rising after it) crosses
        // nothing: the comparator keeps its bit
        if ((jumped || (armed_in_or_null && armed[i])) && !left[i] && std::abs(lv[i]) <= tol[i] &&
            before->ev_kind[i] == EV_TRIG) {
            const auto& tr_ = triggers[before->ev_el[i]];
            const bool moved = jumped && std::abs(dot_n(N, before->Cev.row(i), z) - lv[i]) > tol[i];
            const double rate_left = dot_n(N, before->CevM.row(i), zl);
            const double rate_right = jumped ? dot_n(N, before->CevM.row(i), z) : rate_left;
            const bool due = gv[tr_.gate] != tr_.value;
            if ((moved && (rate_left <= 0.0 || due)) || (due && rate_right > 0.0)) left[i] = 1;
        }
        if (jumped && left[i] && lv[i] >= -tol[i]) on_zero[i] = 1;
    }

    std::unordered_set<ConfigKey, ConfigKeyHash> visited;
    std::vector<std::pair<ConfigKey, std::vector<EventId>>> rounds;   // (key, the triggers fired from it) per round
    bool first = jumped;
    while (first || key != before->key) {
        first = false;
        if (visited.count(key)) {
            size_t j0 = 0;
            while (j0 < rounds.size() && rounds[j0].first != key) ++j0;
            auto ak = cache.lookup(key);
            bool on_zero_all = true, single = true;
            for (size_t j = j0; j < rounds.size(); ++j) {
                single = single && rounds[j].second.size() == 1;
                for (const auto& f : rounds[j].second) {
                    const auto [value, tolerance] = trigger_reading(*ak, ak->ev_row.at(f), z, viq);
                    on_zero_all = on_zero_all && std::abs(value) <= tolerance;
                }
            }
            const bool reread = logic && !logic->d->comparators.empty() && single;
            if (sliding_cycle(rounds, j0, triggers, *before) && (reread || on_zero_all)) {
                // the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                // functions on zero: the instant continues a sliding motion; it settles in the configuration the cycle
                // closes on (reread: one comparator whose input jumps with its own switching is judged below; python:
                // settle_sensed_gates)
                const int32_t nk = ak->Cev.rows;
                std::vector<double> vk(nk), Sk(nk), flk, tk(nk);
                if (nk > 0) bl.gemv(false, nk, N, 1.0, ak->Cev.ptr(), z, 0.0, vk.data());
                for (int32_t i = 0; i < nk; ++i) Sk[i] = abs_dot_n(N, ak->Cabs.row(i), z);
                floor_vec(*ak, flk);
                if (nk > 0) compute_event_tolerance(nk, Sk.data(), flk.data(), nullptr, tk.data());
                armed.assign(static_cast<size_t>(nk), 0);
                for (int32_t i = 0; i < nk; ++i) armed[i] = vk[i] < -tk[i] ? 1 : 0;
                break;
            }
            std::ostringstream os;
            os << "sensed gate changes cycle at t = " << pyfmt::g(t, 12) << " s: ";
            std::set<std::string> names;
            for (size_t j = j0; j < rounds.size(); ++j)
                for (const auto& event : rounds[j].second) names.insert(triggers[event.el].name);
            for (const auto& name : names) os << (name == *names.begin() ? "" : ", ") << name;
            throw PwlException(PWL_ERR_CHATTERING, os.str());
        }
        visited.insert(key);
        rounds.push_back({key, {}});
        auto after = cache.lookup(key);
        const std::vector<int32_t> gv_of_key = gv;   // the gates the configuration stands for
        const std::vector<int32_t> gv_before = gv_left ? *gv_left : gv;
        gv_left = nullptr;
        const int32_t nev_a = after->Cev.rows;
        std::vector<double> values(nev_a), Sa(nev_a), fla, tola;
        if (nev_a > 0) {
            bl.gemv(false, nev_a, N, 1.0, after->Cev.ptr(), z, 0.0, values.data());
            for (int32_t i = 0; i < nev_a; ++i) Sa[i] = abs_dot_n(N, after->Cabs.row(i), z);
            floor_vec(*after, fla);
            tola.resize(nev_a);
            compute_event_tolerance(nev_a, Sa.data(), fla.data(), nullptr, tola.data());
        }
        std::vector<uint8_t> following(nev_a), below_a(nev_a);
        for (int32_t j = 0; j < nev_a; ++j) {
            following[j] = (values[j] < -tola[j]) ? 1 : 0;
            below_a[j] = below(*after, values.data(), tola.data(), z, j);
        }

        for (size_t i = 0; i < before->ev_id.size(); ++i) {
            const EventId& ev = before->ev_id[i];
            if (ev.kind != EV_TRIG || !(armed[i] || on_zero[i]) || !left[i]) continue;
            auto it = after->ev_row.find(ev);
            if (it == after->ev_row.end()) continue;
            int32_t j = it->second;
            if (below_a[j]) {
                following[j] = 1;
                continue;
            }
            following[j] = 0;
            const auto& trg = triggers[ev.el];
            fired.push_back(ev);
            if (trg.delay > 0.0 || gv[trg.gate] != trg.value) rounds.back().second.push_back(ev);
            if (trg.delay > 0.0) {
                double due = t + trg.delay;
                PendingAction pa{due, trg.gate, trg.value, delay_grad_or_null != nullptr,
                                 delay_grad_or_null ? *delay_grad_or_null : std::vector<double>{}};
                pending.push_back(std::move(pa));
                dlog.emplace_back(t, due);
            } else {
                gv[trg.gate] = trg.value;
            }
        }
        if (logic) logic->d->settle(t, gv_before, gv, pending, dlog, delay_grad_or_null, *logic->clocked, *logic->withdrawn);
        before = std::move(after);
        armed = std::move(following);
        left = std::move(below_a);
        on_zero.assign(left.size(), 0);
        if (gv == gv_of_key) break;
        key = resolve_configuration(net, cache, policy, time_tol, viq, z,
                                    make_scheduled_key(net, key, gv.data()));
    }

    if (logic && !logic->d->comparators.empty() && (jumped || key != key0)) {
        // the comparators read their inputs in the configuration the instant settled on (event iteration on the
        // relations); back at the state the instant started from: refused (python: settle_sensed_gates)
        std::set<std::pair<std::vector<int32_t>, std::vector<int32_t>>> seen;
        seen.insert({key0.vals, gv0});
        std::vector<int32_t> held0 = gv0;
        comparator_reading(*logic->d, triggers, *before_in, zl, held0, viq, N);
        for (;;) {
            auto a_ = cache.lookup(key);
            std::vector<int32_t> gv_b = gv;
            std::vector<EventId> changed = reread_comparators(*logic->d, triggers, *a_, z, gv0, held0, gv, t,
                                                              pending, dlog, delay_grad_or_null, viq, N);
            if (changed.empty()) break;
            fired.insert(fired.end(), changed.begin(), changed.end());
            logic->d->settle(t, gv_b, gv, pending, dlog, delay_grad_or_null, *logic->clocked, *logic->withdrawn);
            key = resolve_configuration(net, cache, policy, time_tol, viq, z, make_scheduled_key(net, key, gv.data()));
            if (!seen.insert({key.vals, gv}).second) {
                std::set<std::string> names;
                for (const auto& e : changed) {
                    const std::string& nm = triggers[e.el].name;
                    const size_t dot = nm.rfind('.');
                    names.insert(dot == std::string::npos ? nm : nm.substr(0, dot));
                }
                std::ostringstream os;
                os << "inconsistent instant at t = " << pyfmt::g(t, 12) << " s: the comparator ";
                bool first_n = true;
                for (const auto& nm : names) { os << (first_n ? "" : ", ") << nm; first_n = false; }
                os << " reads an input that the switching it commands moves across its threshold by a jump, and no "
                      "configuration of the instant agrees with its bit (an algebraic loop through the switching; with "
                      "a delay the loop oscillates and its limit depends on the delay): use a delay, hysteresis wider "
                      "than the jump, or an input that does not jump with the switching";
                throw PwlException(PWL_ERR_CHATTERING, os.str());
            }
            auto ak = cache.lookup(key);
            const int32_t nk = ak->Cev.rows;
            std::vector<double> vk(nk), Sk(nk), flk, tk(nk);
            if (nk > 0) bl.gemv(false, nk, N, 1.0, ak->Cev.ptr(), z, 0.0, vk.data());
            for (int32_t i = 0; i < nk; ++i) Sk[i] = abs_dot_n(N, ak->Cabs.row(i), z);
            floor_vec(*ak, flk);
            if (nk > 0) compute_event_tolerance(nk, Sk.data(), flk.data(), nullptr, tk.data());
            armed.assign(static_cast<size_t>(nk), 0);
            for (int32_t i = 0; i < nk; ++i) armed[i] = vk[i] < -tk[i] ? 1 : 0;
        }
    }
    // a trigger that fired at this instant and whose partner, the trigger of the opposite direction on the same threshold,
    // wrote its gate back, its function on zero and rising: the crossing is due again (a comparator held on its threshold
    // over the instant).  It fires as the next interval starts, where the run enters the sliding segment.  A gate written
    // back by anything else leaves the trigger as fired: once per crossing (python: settle_sensed_gates)
    std::shared_ptr<const Alg> at_end;
    for (const auto& f : fired) {
        const auto& tr = triggers[static_cast<size_t>(f.el)];
        if (tr.delay != 0.0 || gv[tr.gate] == tr.value) continue;
        if (!at_end) at_end = cache.lookup(key);
        const auto row = at_end->ev_row.find(f);
        if (row == at_end->ev_row.end() || !(dot_n(N, at_end->CevM.row(row->second), z) > 0.0)) continue;
        const auto [value, tolerance] = trigger_reading(*at_end, row->second, z, viq);
        if (!(std::abs(value) <= tolerance)) continue;
        const auto partner = trigger_partner(*at_end, f, z, viq, triggers);
        if (partner && std::find(fired.begin(), fired.end(), *partner) != fired.end())
            armed[static_cast<size_t>(row->second)] = 1;
    }
    if (!fired.empty() && !pending.empty()) {
        std::stable_sort(pending.begin(), pending.end(),
                         [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
    }
    return {key, fired, armed};
}

static std::vector<WriteItem> effective_writes(const std::vector<WriteItem>& writes,
                                               const std::vector<int32_t>& gv_old) {
    std::unordered_map<int32_t, int32_t> cnt;
    for (const auto& w : writes) ++cnt[w.gi];
    std::vector<WriteItem> out;
    for (const auto& w : writes) {
        if (w.val != gv_old[w.gi] || cnt[w.gi] > 1) out.push_back(w);
    }
    return out;
}

// the vector field does not jump at the transition state z: |M_new z - M_old z| within the rounding of the two
// products (4 N eps sum_j |M_ij z_j| each) in every state row; the saltation matrix of such a transition is the
// identity whatever the crossing rate (python integrate.field_continuous)
static bool field_continuous(int32_t n, int32_t N, const Matrix& M_old, const Matrix& M_new, const double* z) {
    const double k = 4.0 * static_cast<double>(N) * MACHINE_EPSILON;
    for (int32_t i = 0; i < n; ++i) {
        const double* ro = M_old.row(i);
        const double* rn = M_new.row(i);
        double fo = 0.0, fn = 0.0, so = 0.0, sn = 0.0;
        for (int32_t j = 0; j < N; ++j) {
            fo += ro[j] * z[j];
            fn += rn[j] * z[j];
            so += std::abs(ro[j] * z[j]);
            sn += std::abs(rn[j] * z[j]);
        }
        if (!(std::abs(fn - fo) <= k * (so + sn))) return false;
    }
    return true;
}

static std::vector<TransitionStep> write_steps_from_items(const std::vector<WriteItem>& writes) {
    std::vector<TransitionStep> steps;
    for (const auto& w : writes) {
        bool grouped = false;
        for (auto& st : steps) {
            if (!w.has_grad && !st.has_grad) {
                st.writes.emplace_back(w.gi, w.val);
                grouped = true;
                break;
            }
            if (w.has_grad && st.has_grad && w.grad == st.grad) {
                st.writes.emplace_back(w.gi, w.val);
                grouped = true;
                break;
            }
        }
        if (!grouped) {
            TransitionStep st;
            st.is_guard = false;
            st.writes.emplace_back(w.gi, w.val);
            st.has_grad = w.has_grad;
            st.grad = w.grad;
            steps.push_back(std::move(st));
        }
    }
    return steps;
}

static std::pair<Matrix, int32_t> compose_simultaneous(
    const CompiledNet& net, ConfigurationCache& cache,
    const ResolutionPolicy& policy, double time_tol, const StateScales& scales,
    const std::shared_ptr<const Alg>& a, const double* z, const Matrix& Jz,
    const std::vector<TransitionStep>& steps,
    const ConfigKey& key0, const std::vector<int32_t>& gv0, const std::vector<uint8_t>& armed0,
    const ConfigKey& target, double t, const std::vector<TriggerDef>& triggers) {
    // status: 0=smooth, 1=one-sided, 2=undefined
    const int32_t count = static_cast<int32_t>(steps.size());
    if (count > SIMULTANEOUS_STEP_LIMIT) return {Jz, 2};
    const uint32_t full = (1u << count) - 1u;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    const int32_t n = net.n;
    const int32_t N = net.N;
    const int32_t jcols = Jz.cols;
    const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
    const auto& bl = BlasLapack::instance();

    struct NodeState {
        ConfigKey key;
        std::vector<int32_t> gv;
        std::vector<uint8_t> armed;
        std::shared_ptr<const Alg> alg;
        Matrix J;
        Matrix size;
    };

    Matrix absJz(N, jcols);
    for (size_t i = 0; i < Jz.size(); ++i) absJz.data[i] = std::abs(Jz.data[i]);

    std::unordered_map<uint32_t, NodeState> reached;
    reached.emplace(0u, NodeState{key0, gv0, armed0, a, Jz, std::move(absJz)});

    int32_t status = 0;
    bool blocked = false;
    std::vector<PendingAction> dummy_p;
    std::vector<std::pair<double, double>> dummy_d;

    std::vector<uint32_t> masks(full);
    std::iota(masks.begin(), masks.end(), 0u);
    std::stable_sort(masks.begin(), masks.end(), [](uint32_t x, uint32_t y) {
        return std::popcount(x) < std::popcount(y);
    });

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
    std::vector<double> flow_cur(n), flow_new(n);

    for (uint32_t mask : masks) {
        auto it = reached.find(mask);
        if (it == reached.end()) continue;
        const NodeState st_cur = it->second; // copy because reached might rehash

        for (int32_t s = 0; s < count; ++s) {
            uint32_t bit = (1u << s);
            if (mask & bit) continue;
            const auto& step = steps[s];

            try {
                std::vector<int32_t> gv_next = st_cur.gv;
                ConfigKey cand = st_cur.key;
                if (step.is_guard) {
                    for (int32_t r_idx : step.rows) {
                        const EventId& eid = a->ev_id[r_idx];
                        if (eid.kind == EV_TRIG) {
                            if (triggers[eid.el].delay == 0.0) gv_next[triggers[eid.el].gate] = triggers[eid.el].value;
                        } else if (eid.kind == EV_CQUP || eid.kind == EV_CQDN) {
                            cand.vals[nsw + nd + eid.el] = target.vals[nsw + nd + eid.el];
                        } else if (is_mode_event(eid.kind)) {
                            cand.vals[net.moff() + eid.el] = target.vals[net.moff() + eid.el];
                        } else if (eid.kind != EV_IRR) {
                            cand.vals[nsw + eid.el] = target.vals[nsw + eid.el];
                        }
                    }
                }
                for (const auto& [gi, val] : step.writes) gv_next[gi] = val;

                ConfigKey new_k = resolve_configuration(
                    net, cache, policy, time_tol, viq, z, make_scheduled_key(net, cand, gv_next.data()));
                dummy_p.clear();
                auto [settled_k, fired, next_armed] = settle_sensed_gates(
                    net, cache, policy, time_tol, scales, st_cur.alg, new_k, gv_next, z, t,
                    triggers, dummy_p, dummy_d, &st_cur.armed, nullptr);
                if (!dummy_p.empty()) throw UnorderedStep();
                new_k = std::move(settled_k);

                NodeState next_node;
                if (new_k == st_cur.alg->key) {
                    next_node = NodeState{new_k, gv_next, next_armed, st_cur.alg, st_cur.J, st_cur.size};
                } else {
                    auto following = cache.lookup(new_k);
                    if (new_k != target && constraint_inconsistent(*following, z)) {
                        throw PwlException(PWL_ERR_CONSISTENCY, "intermediate configuration violates constraints");
                    }
                    if (n > 0) {
                        bl.gemv(false, n, N, 1.0, st_cur.alg->M_top.ptr(), z, 0.0, flow_cur.data());
                        bl.gemv(false, n, N, 1.0, following->M_top.ptr(), z, 0.0, flow_new.data());
                    }
                    std::vector<double> time_grad(jcols, 0.0);
                    if (step.is_guard) {
                        auto r_it = st_cur.alg->ev_row.find(a->ev_id[step.rows[0]]);
                        if (r_it == st_cur.alg->ev_row.end()) throw UnorderedStep();
                        int32_t ridx = r_it->second;
                        const double* rowp = st_cur.alg->Cev.row(ridx);
                        const double* arowp = st_cur.alg->Cabs.row(ridx);
                        double den = dot_n(n, rowp, flow_cur.data());
                        double dscale = abs_dot_n(n, arowp, flow_cur.data());
                        if (std::abs(den) <= 1e-12 * dscale) throw UnorderedStep();
                        // time_grad = (rowp @ st_cur.J) / den
                        bl.gemv(true, N, jcols, 1.0 / den, st_cur.J.ptr(), rowp, 0.0, time_grad.data());
                        // jump = (flow_new - flow_cur) * time_grad^T
                        Matrix J_new = st_cur.J;
                        Matrix size_new = st_cur.size;
                        for (int32_t i = 0; i < n; ++i) {
                            double df = flow_new[i] - flow_cur[i];
                            double* jp = J_new.row(i);
                            double* sp = size_new.row(i);
                            for (int32_t c = 0; c < jcols; ++c) {
                                double dv = df * time_grad[c];
                                jp[c] += dv;
                                sp[c] += std::abs(dv);
                            }
                        }
                        next_node = NodeState{new_k, gv_next, next_armed, std::move(following),
                                              std::move(J_new), std::move(size_new)};
                    } else {
                        // flow - flow_new times gradient
                        Matrix J_new = st_cur.J;
                        Matrix size_new = st_cur.size;
                        for (int32_t i = 0; i < n; ++i) {
                            double df = flow_cur[i] - flow_new[i];
                            double* jp = J_new.row(i);
                            double* sp = size_new.row(i);
                            for (int32_t c = 0; c < jcols; ++c) {
                                double dv = df * step.grad[c];
                                jp[c] += dv;
                                sp[c] += std::abs(dv);
                            }
                        }
                        next_node = NodeState{new_k, gv_next, next_armed, std::move(following),
                                              std::move(J_new), std::move(size_new)};
                    }
                }

                uint32_t fol_mask = mask | bit;
                auto kit = reached.find(fol_mask);
                if (kit == reached.end()) {
                    reached.emplace(fol_mask, std::move(next_node));
                } else {
                    if (kit->second.key != next_node.key) {
                        status = 1;
                    } else {
                        for (size_t e = 0; e < next_node.J.size(); ++e) {
                            double diff = std::abs(kit->second.J.data[e] - next_node.J.data[e]);
                            double sc = std::max(kit->second.size.data[e], next_node.size.data[e]);
                            if (diff > sqrt_eps * sc) { status = 1; break; }
                        }
                    }
                }
            } catch (const UnorderedStep&) {
                return {Jz, 2};
            } catch (const PwlException&) {
                blocked = true;
            }
        }
    }

    auto fit = reached.find(full);
    if (fit == reached.end()) {
        bool all_writes = true;
        for (const auto& st : steps) {
            if (st.is_guard || !st.has_grad) { all_writes = false; break; }
        }
        if (all_writes && !steps.empty()) {
            std::vector<double> mean_g(jcols, 0.0);
            for (const auto& st : steps) {
                for (int32_t c = 0; c < jcols; ++c) mean_g[c] += st.grad[c];
            }
            const double inv_cnt = 1.0 / static_cast<double>(steps.size());
            for (int32_t c = 0; c < jcols; ++c) mean_g[c] *= inv_cnt;
            auto target_alg = cache.lookup(target);
            if (n > 0) {
                bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z, 0.0, flow_cur.data());
                bl.gemv(false, n, N, 1.0, target_alg->M_top.ptr(), z, 0.0, flow_new.data());
            }
            Matrix J_out = Jz;
            for (int32_t i = 0; i < n; ++i) {
                double df = flow_cur[i] - flow_new[i];
                double* jp = J_out.row(i);
                for (int32_t c = 0; c < jcols; ++c) jp[c] += df * mean_g[c];
            }
            return {std::move(J_out), 0};
        }
        return {Jz, 2};
    }

    if (fit->second.key != target) return {Jz, 2};
    return {std::move(fit->second.J), blocked ? 2 : status};
}

} // namespace

// ============================================================================
// GateTiming & StateScales Implementations
// ============================================================================
std::vector<int32_t> GateTiming::gates_at(double t) const {
    if (initial.empty()) return {};
    if (period <= 0.0) return initial;
    // the edges at t (within 1e-12 period, as edges_at) have acted (python: netlist.gates_at)
    const double eps = 1e-12 * period;
    double ph = t - std::floor(t / period) * period;
    if (ph >= period - eps) ph = 0.0;
    std::vector<int32_t> gv = initial;
    for (const auto& e : edges) {
        if (e.t <= ph + eps) gv[e.gate] = e.value;
        else break;
    }
    for (const auto& c : clocks) gv[c.bit] = clock_level(c, t, 1e-12 * period);
    return gv;
}

std::vector<std::pair<int32_t, int32_t>> GateTiming::edges_at(double tm) const {
    if (initial.empty() || period <= 0.0) return {};
    double ph = tm - std::floor(tm / period) * period;
    double eps = 1e-12 * period;
    if (ph <= eps || ph >= period - eps) {
        std::vector<int32_t> gend = initial;
        for (const auto& e : edges) gend[e.gate] = e.value;
        std::vector<std::pair<int32_t, int32_t>> out;
        for (size_t gi = 0; gi < initial.size(); ++gi) {
            if (gend[gi] != initial[gi]) out.emplace_back(static_cast<int32_t>(gi), initial[gi]);
        }
        append_clock_edges_at(tm, eps, out);
        return out;
    }
    std::vector<std::pair<int32_t, int32_t>> out;
    for (const auto& e : edges) {
        if (std::abs(e.t - ph) <= eps) out.emplace_back(e.gate, e.value);
    }
    append_clock_edges_at(tm, eps, out);
    return out;
}

void GateTiming::append_clock_edges_at(double tm, double eps, std::vector<std::pair<int32_t, int32_t>>& out) const {
    std::vector<RawEdge> ce;
    for (const auto& c : clocks) clock_edges(c, tm - eps, tm + eps, 0.0, true, ce);
    for (const auto& e : ce) out.emplace_back(e.gate, e.value);
}

std::vector<GateEdge> GateTiming::edges_inside(double t0, double t1) const {
    if (initial.empty() || period <= 0.0 || t1 <= t0) return {};
    std::vector<int32_t> gend = initial;
    for (const auto& e : edges) gend[e.gate] = e.value;
    std::vector<std::pair<int32_t, int32_t>> zero;
    for (size_t gi = 0; gi < initial.size(); ++gi) {
        if (gend[gi] != initial[gi]) zero.emplace_back(static_cast<int32_t>(gi), initial[gi]);
    }
    std::vector<GateEdge> groups;
    for (const auto& e : edges) {
        if (!groups.empty() && groups.back().t == e.t) {
            groups.back().updates.emplace_back(e.gate, e.value);
        } else {
            GateEdge ge;
            ge.t = e.t;
            ge.updates.emplace_back(e.gate, e.value);
            groups.push_back(std::move(ge));
        }
    }
    std::vector<GateEdge> out;
    // an edge within 1e-12 period of t0 or t1 is at that end (edges_at), not inside (python: netlist.interior_edges)
    const double eps = 1e-12 * period;
    double k = std::floor(t0 / period);
    while (k * period < t1) {
        double base = k * period;
        if (!zero.empty() && t0 + eps < base && base < t1 - eps) {
            out.push_back(GateEdge{base, zero});
        }
        for (const auto& g : groups) {
            double ta = base + g.t;
            if (t0 + eps < ta && ta < t1 - eps) {
                out.push_back(GateEdge{ta, g.updates});
            }
        }
        k += 1.0;
    }
    if (clocks.empty()) return out;
    // clock edges join the group of a schedule edge within 1e-12 period (python: netlist.interior_edges)
    std::vector<RawEdge> ce;
    for (const auto& c : clocks) clock_edges(c, t0, t1, eps, false, ce);
    std::stable_sort(ce.begin(), ce.end(), [](const RawEdge& a, const RawEdge& b) { return a.t < b.t; });
    for (const auto& e : ce) {
        bool joined = false;
        for (auto& g : out) {
            if (std::abs(g.t - e.t) <= eps) {
                g.updates.emplace_back(e.gate, e.value);
                joined = true;
                break;
            }
        }
        if (!joined) {
            GateEdge ge;
            ge.t = e.t;
            ge.updates.emplace_back(e.gate, e.value);
            auto pos = std::upper_bound(out.begin(), out.end(), ge.t,
                                        [](double tv, const GateEdge& g) { return tv < g.t; });
            out.insert(pos, std::move(ge));
        }
    }
    return out;
}

void StateScales::init_for_run(const CompiledNet& net, const RunOptions& opts, const double* z) {
    if (!tracking || static_cast<int32_t>(maximum.size()) != net.n) {
        maximum.resize(net.n);
        for (int32_t i = 0; i < net.n; ++i) maximum[i] = std::abs(z[i]);
    }
    v_src_mask = net.u_is_V;
    i_src_mask = net.u_is_I;
    update(net, z);

    bool any_ni = false;
    for (uint8_t v : net.d_ni) if (v) { any_ni = true; break; }
    if (opts.near_ideal && net.nd > 0 && any_ni) {
        diode_maximum.assign(net.nd, 0.0);
        track_diode = true;
    } else {
        diode_maximum.clear();
        track_diode = false;
    }
}

void StateScales::update(const CompiledNet& net, const double* z) {
    const int32_t n = net.n;
    const int32_t m = net.m;
    double V = 0.0, I = 0.0, Q = 0.0, E = 0.0, S = 0.0;

    for (int32_t i = 0; i < n; ++i) {
        double xm = std::max(maximum[i], std::abs(z[i]));
        maximum[i] = xm;
        int32_t kc = net.x_kind_code[i];
        if (kc == 0) V = std::max(V, xm);
        else if (kc == 2) I = std::max(I, xm);
        else if (kc == 4 || kc == 5) { S = std::max(S, xm); continue; } // block state, register: no stored energy
        else if (kc == 6) {   // generator state: the class of its consumer (x_param 0 V / 1 I / 2 signal), no energy
            const double cls = net.x_param[i];
            if (cls == 0.0) V = std::max(V, xm);
            else if (cls == 1.0) I = std::max(I, xm);
            else S = std::max(S, xm);
            continue;
        }
        else Q = std::max(Q, xm); // CQ or Dq
        E += 0.5 * net.w_diag[i] * xm * xm;
    }
    signal = S;
    for (int32_t j = 0; j < m; ++j) {
        double au = std::abs(z[n + j]);
        if (j < static_cast<int32_t>(v_src_mask.size()) && v_src_mask[j]) V = std::max(V, au);
        if (j < static_cast<int32_t>(i_src_mask.size()) && i_src_mask[j]) I = std::max(I, au);
    }
    if (E > 0.0) {
        if (net.L_min > 0.0) I = std::max(I, std::sqrt(2.0 * E / net.L_min));
        if (net.C_max > 0.0) Q = std::max(Q, std::sqrt(2.0 * E * net.C_max));
    }
    if (I == 0.0 && V > 0.0) I = V * 1e-3;
    if (V == 0.0 && I > 0.0) V = I * 1e3;

    viq = {V, I, Q, 0.0};
    has_viq = true;
    energy = E;
}

void StateScales::energy_scale_vector(const CompiledNet& net, std::vector<double>& out) const {
    out.assign(net.n, 0.0);
    if (energy > 0.0) {
        for (int32_t i = 0; i < net.n; ++i) {
            if (net.w_diag[i] > 0.0) out[i] = std::sqrt(2.0 * energy / net.w_diag[i]);
        }
    }
}

void StateScales::kind_scale_vector(const CompiledNet& net, std::vector<double>& out) const {
    out.assign(net.n, 0.0);
    if (!has_viq) return;
    for (int32_t i = 0; i < net.n; ++i) {
        int32_t kc = net.x_kind_code[i];
        if (kc == 0) out[i] = viq[0];
        else if (kc == 2) out[i] = viq[1];
        else if (kc == 4 || kc == 5) out[i] = signal;   // class 'signal'
        else if (kc == 6) out[i] = (net.x_param[i] == 0.0) ? viq[0] : ((net.x_param[i] == 1.0) ? viq[1] : signal);
        else out[i] = viq[2];
    }
}

void StateScales::state_scale_vector(const CompiledNet& net, std::vector<double>& out) const {
    const int32_t n = net.n;
    if (static_cast<int32_t>(maximum.size()) == n) out = maximum;
    else out.assign(n, 0.0);

    std::vector<double> esc, ksc;
    energy_scale_vector(net, esc);
    for (int32_t i = 0; i < n; ++i) out[i] = std::max(out[i], esc[i]);
    if (has_viq) {
        kind_scale_vector(net, ksc);
        for (int32_t i = 0; i < n; ++i) out[i] = std::max(out[i], CIRCUIT_SCALE_FLOOR * ksc[i]);
    }
}

namespace {

// the arming of the guards of configuration a where an interval opens at z: that of a point, and the triggers that the
// arming handed in (carried) holds armed below zero or rising (python: integrate.opening_arming)
std::vector<uint8_t> opening_arming(const Alg& a, const double* z, const std::vector<uint8_t>* carried, const double* viq) {
    const int32_t nr = a.Cev.rows, N = a.Cev.cols;
    std::vector<double> v(static_cast<size_t>(nr)), S(static_cast<size_t>(nr)), tol(static_cast<size_t>(nr));
    for (int32_t i = 0; i < nr; ++i) {
        S[static_cast<size_t>(i)] = abs_dot_n(N, a.Cabs.row(i), z);
        std::tie(v[static_cast<size_t>(i)], tol[static_cast<size_t>(i)]) = trigger_reading(a, i, z, viq);
    }
    std::vector<uint8_t> armed(static_cast<size_t>(nr));
    eval_point_arming(a, v.data(), tol.data(), S.data(), z, armed.data());
    for (int32_t i = 0; carried && i < nr; ++i)
        if ((*carried)[static_cast<size_t>(i)] && a.ev_kind[i] == EV_TRIG &&
            (v[static_cast<size_t>(i)] < -tol[static_cast<size_t>(i)] || dot_n(N, a.CevM.row(i), z) > 0.0))
            armed[static_cast<size_t>(i)] = 1;
    return armed;
}

// the triggers that fired at an instant wait for their function to come back to zero, all but those that the instant left
// armed again (armed: the arming of the guards of the configuration a it ends in; python: suppress_fired)
void suppress_fired(std::unordered_set<EventId, EventIdHash>& suppress, const std::vector<EventId>& fired,
                    const std::vector<uint8_t>& armed, const Alg& a) {
    for (const EventId& f : fired) {
        const auto row = a.ev_row.find(f);
        if (row != a.ev_row.end() && static_cast<size_t>(row->second) < armed.size() &&
            armed[static_cast<size_t>(row->second)])
            suppress.erase(f);
        else
            suppress.insert(f);
    }
}

// drop from the suppressed triggers those whose function in configuration a is back at zero (within its event tolerance)
// and does not rise at z (field: the state's rate where it is not the configuration's own): its next rise is a new
// crossing.  One that turned above zero has not come back: it stays suppressed until it does (python: release_turned)
void release_turned(std::unordered_set<EventId, EventIdHash>& suppress, const Alg& a, const double* z,
                    const double* viq, const double* field = nullptr) {
    for (auto it = suppress.begin(); it != suppress.end();) {
        const auto row = it->kind == EV_TRIG ? a.ev_row.find(*it) : a.ev_row.end();
        bool turned = row != a.ev_row.end() &&
                      (field ? dot_n(a.Cev.cols, a.Cev.row(row->second), field)
                             : dot_n(a.CevM.cols, a.CevM.row(row->second), z)) <= 0.0;
        if (turned) {
            const auto [value, tol] = trigger_reading(a, row->second, z, viq);
            turned = value <= tol;
        }
        it = turned ? suppress.erase(it) : std::next(it);
    }
}

// the sensitivity where a segment ends at the zero of the guard `row`, as the run goes on from it in configuration a, one
// side of the switching: the motion changes there from the mean motion (rate) to the field of a, at a time with the
// gradient (row Jz) / (row rate) = (row J') / (row M_a z).  The crossing of the guard, taken with the field of a, and
// every time gradient read from it are then those of the mean motion (python: integrate.leave_mean_motion)
void leave_mean_motion(RunState& run_state, const Alg& a, const std::vector<double>& rate, const double* z, Matrix& Jz,
                       const std::vector<double>& row) {
    const int32_t N = static_cast<int32_t>(rate.size());
    double den = 0.0, size = 0.0;
    for (int32_t j = 0; j < N; ++j) {
        den += row[static_cast<size_t>(j)] * rate[static_cast<size_t>(j)];
        size += std::abs(row[static_cast<size_t>(j)] * rate[static_cast<size_t>(j)]);
    }
    if (!(std::abs(den) > 1e-12 * size)) {
        run_state.jacobian_bad = true;
        return;
    }
    std::vector<double> gradient(static_cast<size_t>(Jz.cols), 0.0);
    for (int32_t j = 0; j < N; ++j)
        for (int32_t c = 0; c < Jz.cols; ++c)
            gradient[static_cast<size_t>(c)] += row[static_cast<size_t>(j)] * Jz(j, c) / den;
    for (int32_t i = 0; i < a.M_top.rows; ++i) {
        const double jump = dot_n(N, a.M_top.row(i), z) - rate[static_cast<size_t>(i)];
        for (int32_t c = 0; c < Jz.cols; ++c) Jz(i, c) += jump * gradient[static_cast<size_t>(c)];
    }
}

// the constraint rows of a configuration on the augmented state, each coordinate in its size
std::vector<std::vector<double>> sized_constraints(const Alg& a, int32_t n, const std::vector<double>& size) {
    std::vector<std::vector<double>> rows;
    if (!a.cons.valid) return rows;
    for (int32_t r = 0; r < a.cons.x.rows; ++r) {
        std::vector<double> row(size.size());
        for (size_t j = 0; j < size.size(); ++j) {
            const int32_t c = static_cast<int32_t>(j);
            row[j] = (c < n ? a.cons.x(r, c) : a.cons.u(r, c - n)) * size[j];
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

// v without its part in the span of the orthonormal rows (twice: to rounding)
void remove_span(std::vector<double>& v, const std::vector<std::vector<double>>& span) {
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& q : span) {
            double c = 0.0;
            for (size_t j = 0; j < v.size(); ++j) c += v[j] * q[j];
            for (size_t j = 0; j < v.size(); ++j) v[j] -= c * q[j];
        }
}

// the states of the first constraint of a configuration that a switching of the surfaces moves off it at z, or an empty
// string.  The mean motion keeps the constraints that all configurations have; one that some of them lack is broken where
// a switching moves the state off it, beyond the rounding of the two matrices whose difference the move is and beyond
// SLIDING_ADDITIVE_RTOL of the difference's terms (python: integrate.broken_constraints)
std::string broken_constraints(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs,
                               const double* z, int32_t n) {
    const int32_t N = mode.N, k = mode.k;
    Matrix D(n, k, 0.0), size(n, k, 0.0), terms(n, k, 0.0);
    for (int32_t s = 0; s < k; ++s)
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < N; ++j) {
                D(i, s) += mode.dM[s](i, j) * z[j];
                size(i, s) += std::abs(mode.dM[s](i, j) * z[j]);
                terms(i, s) += (std::abs(mode.Ms[size_t(1) << s](i, j)) + std::abs(mode.Ms[0](i, j))) * std::abs(z[j]);
            }
    std::vector<double> size_z(static_cast<size_t>(N));
    for (int32_t j = 0; j < N; ++j) size_z[static_cast<size_t>(j)] = std::max(mode.scale[static_cast<size_t>(j)], std::abs(z[j]));
    std::vector<std::vector<std::vector<double>>> rows_of, spans;      // of the constraint rows; spans: orthonormal
    for (const auto& a : configs) {
        rows_of.push_back(sized_constraints(*a, n, size_z));
        spans.emplace_back();
        for (std::vector<double> v : rows_of.back()) {
            remove_span(v, spans.back());
            const double length = norm2(v);
            if (length == 0.0) continue;
            for (double& x : v) x /= length;
            spans.back().push_back(std::move(v));
        }
    }
    // whether the constraints of every other configuration contain constraint r of configuration b
    auto common = [&](size_t b, size_t r) {
        for (size_t o = 0; o < configs.size(); ++o) {
            if (o == b) continue;
            std::vector<double> v = rows_of[b][r];
            const double length = norm2(v);
            remove_span(v, spans[o]);
            if (!(norm2(v) <= (SLIDING_ADDITIVE_RTOL + configs[b]->cons.rounding + configs[o]->cons.rounding) * length))
                return false;
        }
        return true;
    };
    for (size_t b = 0; b < configs.size(); ++b) {
        const auto& a = configs[b];
        for (int32_t r = 0; r < static_cast<int32_t>(rows_of[b].size()); ++r)
            for (int32_t s = 0; s < k; ++s) {
                double v = 0.0, sc = 0.0, tm = 0.0;
                for (int32_t i = 0; i < n; ++i) {
                    v += a->cons.x(r, i) * D(i, s);
                    sc += std::abs(a->cons.x(r, i)) * size(i, s);
                    tm += std::abs(a->cons.x(r, i)) * terms(i, s);
                }
                if (std::abs(v) <= SLIDING_ADDITIVE_RTOL * sc + (4.0 * N * MACHINE_EPSILON + a->cons.rounding) * tm)
                    continue;
                if (common(b, static_cast<size_t>(r))) break;
                std::string names;
                for (const auto& nm : a->cons.names[static_cast<size_t>(r)]) names += (names.empty() ? "" : ", ") + nm;
                return names;
            }
    }
    return {};
}

// python integrate.SlidingWatch: event steps of one trigger firing each, grouped by surface (a trigger and its partner,
// whose guard is the same function with the opposite sign); a group's steps alternate when each reverses the
// switching of the one before, still when every state is within SLIDING_STATE_FRACTION of its scale of the group's
// previous step and its rate times the dwell within the same fraction.  After SLIDING_ENTRY still alternations of a
// group a Filippov sliding segment is entered on it and on every other surface chattering in the same stretch
// (enter_sliding); where none can be formed the alternation goes on and after SLIDING_ALTERNATIONS it is refused
// (ChatteringError naming the reason).  Any other event step starts the watch afresh.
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
    SlidingFlip flip;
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

struct SlidingWatch {
    std::vector<SlidingGroup> groups;
    std::shared_ptr<SlidingStep> last;
    bool last_pseudo = false;
    std::string reason;                          // why the last refused entry formed no segment

    void reset() {
        groups.clear();
        last.reset();
        last_pseudo = false;
    }

    static bool still(const SlidingStep& s0, const SlidingStep& s1, const std::vector<double>& scale, int32_t n) {
        for (int32_t i = 0; i < n; ++i) {
            const double sc = scale[i];
            if (sc > 0.0 && std::abs(s1.z[i] - s0.z[i]) / sc > SLIDING_STATE_FRACTION) return false;
        }
        // the ends agree; the dwell between the firings must be short as well: the state's rate times the dwell is
        // within the same fraction (a periodic orbit touching the threshold once per period returns to the same
        // state after a whole period)
        const double dwell = s1.t - s0.t;
        for (int32_t i = 0; i < n && i < static_cast<int32_t>(s1.rate.size()); ++i)
            if (scale[i] > 0.0 && std::abs(s1.rate[static_cast<size_t>(i)]) * dwell / scale[i] > SLIDING_STATE_FRACTION)
                return false;
        return true;
    }

    // the event step just completed (a: the configuration before it); names: trigger names for the refusal text.  The rate
    // the state came with is that of a, or the mean motion of the segment that ended at the event (within width)
    void push(std::shared_ptr<SlidingStep> st, const Alg& a, const std::vector<double>& scale, int32_t n,
              const std::vector<TriggerDef>& triggers, double t, const double* viq, double width) {
        if (last && last_pseudo && st->t - last->t <= width) {
            st->rate = last->rate;
        } else {
            st->rate.resize(static_cast<size_t>(a.M_top.rows));
            for (int32_t i = 0; i < a.M_top.rows; ++i)
                st->rate[static_cast<size_t>(i)] = dot_n(a.M_top.cols, a.M_top.row(i), st->z.data());
        }
        if (!st->has_id || (last && (st->key_before != last->key_after || st->gv_before != last->gv))) {
            reset();
            if (!st->has_id) return;
        }
        const auto found = a.ev_row.count(st->id) ? trigger_partner(a, st->id, st->z.data(), viq, triggers) : std::nullopt;
        if (!found) {
            reset();
            return;
        }
        const EventId partner = *found;
        for (size_t i = 0; i < st->key_after.size(); ++i)
            if (st->key_before[i] != st->key_after[i])
                st->flip.k.push_back({static_cast<int32_t>(i), st->key_before[i], st->key_after[i]});
        for (size_t i = 0; i < st->gv.size(); ++i)
            if (st->gv_before[i] != st->gv[i])
                st->flip.g.push_back({static_cast<int32_t>(i), st->gv_before[i], st->gv[i]});
        int32_t gi = -1;
        for (size_t i = 0; i < groups.size(); ++i)
            if (groups[i].has(st->id) && groups[i].has(partner)) gi = static_cast<int32_t>(i);
        st->group = gi;
        last = st;
        last_pseudo = false;
        if (gi >= 0) {
            SlidingGroup& g = groups[gi];
            const SlidingStep& pv = *g.alt.back();
            if (!(pv.id == st->id) && !st->flip.empty() && st->flip == pv.flip.reversed()) {
                g.count = still(pv, *st, scale, n) ? g.count + 1 : 0;
                g.alt.push_back(st);
                if (static_cast<int32_t>(g.alt.size()) > SLIDING_ALTERNATIONS + 2) g.alt.erase(g.alt.begin());
            } else {
                g.count = 0;
                g.alt.assign(1, st);
            }
        } else {
            SlidingGroup g;
            g.a = st->id;
            g.b = partner;
            g.alt.push_back(st);
            groups.push_back(std::move(g));
            gi = static_cast<int32_t>(groups.size()) - 1;
            st->group = gi;
        }
        if (groups[gi].count >= SLIDING_ALTERNATIONS) {
            std::ostringstream os;
            os << "sliding at t = " << pyfmt::g(t, 12) << " s: the triggers " << pair_names(groups[gi], triggers)
               << " fire in alternation " << groups[gi].count
               << " times while no state moves by more than " << pyfmt::g(SLIDING_STATE_FRACTION)
               << " of its scale -- a zero-hysteresis comparator whose action reverses its own input at the "
               << "threshold, and no sliding segment can be formed: " << reason;
            throw PwlException(PWL_ERR_CHATTERING, os.str());
        }
    }

    // whether z lies on the surface of a group: its guards in configuration a within the band an alternation moves in
    // (python: SlidingWatch.on_surface)
    static bool on_surface(const SlidingGroup& g, const Alg& a, const double* z, const double* viq) {
        for (const EventId& e : {g.a, g.b}) {
            const auto row = a.ev_row.find(e);
            if (row == a.ev_row.end()) return false;
            const auto [value, tol] = trigger_reading(a, row->second, z, viq);
            if (!(std::abs(value) <= 1.5 * UNARMED_THRESHOLD_FACTOR * tol)) return false;
        }
        return true;
    }

    static std::string pair_names(const SlidingGroup& g, const std::vector<TriggerDef>& triggers) {
        auto nm = [&](const EventId& e) {
            return (e.el >= 0 && e.el < static_cast<int32_t>(triggers.size())) ? triggers[e.el].name : std::string("?");
        };
        std::string x = nm(g.a), y = nm(g.b);
        if (y < x) std::swap(x, y);
        return x + " and " + y;
    }

    // a scheduled instant at t left the state z in configuration a: a surface whose segment ended there and on which the
    // state still lies holds at the state after it (the time sources' generators re-anchored; a reference that stepped
    // has moved the surface away); an alternation from before the instant is forgotten (python: SlidingWatch.instant)
    void instant(double t, const std::vector<double>& z, const Alg& a, const double* viq) {
        std::vector<SlidingGroup> held;
        for (auto& g : groups) {
            if (!g.alt.back()->carried || g.alt.back()->t != t || !on_surface(g, a, z.data(), viq)) continue;
            auto st = std::make_shared<SlidingStep>(*g.alt.back());
            st->z = z;
            st->group = static_cast<int32_t>(held.size());
            g.count = 0;
            g.alt.assign(1, st);
            held.push_back(std::move(g));
        }
        groups = std::move(held);
        if (groups.empty()) last.reset();
    }

    bool ready() const {
        return last && !last_pseudo && last->group >= 0 && groups[last->group].count >= SLIDING_ENTRY - 1;
    }

    struct Surface {
        SlidingGroup pair;
        std::shared_ptr<SlidingStep> step, entry;
    };
    // the ready group first, then every group whose last step is still with respect to the last step; the entry
    // step of each: the first crossing of its alternation (python SlidingWatch.surfaces)
    std::vector<Surface> surfaces(const std::vector<double>& scale, int32_t n) const {
        std::vector<Surface> out;
        std::vector<int32_t> order{last->group};
        for (int32_t i = 0; i < static_cast<int32_t>(groups.size()); ++i)
            if (i != last->group) order.push_back(i);
        for (int32_t gi : order) {
            const SlidingGroup& g = groups[gi];
            const auto& alt = g.alt;
            if (gi != last->group && !(alt.back() == last || still(*alt.back(), *last, scale, n))) continue;
            const size_t run_n = static_cast<size_t>(g.count) + 1;
            const size_t r0 = alt.size() - std::min(run_n, alt.size());
            std::shared_ptr<SlidingStep> entry = alt[r0];
            if (r0 >= 1 && alt.size() - r0 >= 2) {
                const auto& s0 = alt[r0 - 1];
                if ((alt[r0]->t - s0->t) <= SLIDING_FIRST_DWELLS * std::max(alt[r0 + 1]->t - alt[r0]->t, 0.0))
                    entry = s0;
            }
            out.push_back({g, alt.back(), entry});
        }
        return out;
    }

    // the surfaces that a segment ended at t (within the time tolerance width) left held, with the time since which each is
    // held (python SlidingWatch.held)
    std::vector<std::pair<SlidingGroup, double>> held(double t, double width) const {
        std::vector<std::pair<SlidingGroup, double>> out;
        for (const auto& g : groups)
            if (g.alt.back()->carried && t - g.alt.back()->t <= width) out.push_back({g, g.alt.back()->since});
        return out;
    }

    // after a segment on the surfaces `pairs`: those of them that still hold (keep) stay known at the exit state, and so
    // does the alternation of the other groups (python SlidingWatch.carry)
    void carry(const std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>>& keep,
               const std::vector<SlidingGroup>& pairs, double t, const std::vector<double>& z,
               const std::vector<double>& rate, const ConfigKey& key, const std::vector<int32_t>& gv) {
        std::vector<SlidingGroup> others;
        for (auto& g : groups) {
            const bool own = std::any_of(pairs.begin(), pairs.end(), [&](const SlidingGroup& p) { return p.has(g.a); });
            if (!own && !g.alt.back()->carried) others.push_back(std::move(g));
        }
        reset();
        for (auto& g : others) {
            for (auto& st : g.alt) st->group = static_cast<int32_t>(groups.size());
            groups.push_back(std::move(g));
        }
        for (const auto& kv : keep) {
            auto st = std::make_shared<SlidingStep>(*kv.second);
            st->z = z;
            st->t = t;
            st->rate = rate;
            st->has_J = false;
            st->Jz = Matrix();
            st->carried = true;
            SlidingGroup g = kv.first;
            g.count = 0;
            g.alt.assign(1, st);
            st->group = static_cast<int32_t>(groups.size());
            groups.push_back(std::move(g));
        }
        auto ps = std::make_shared<SlidingStep>();
        ps->key_after = key;
        ps->gv = gv;
        ps->t = t;
        ps->rate = rate;
        last = ps;
        last_pseudo = true;
    }
};

// the instant a continued run starts at (key0 given): the left limit -- key, gv, a (its configuration, looked up when it is
// needed), z (the given state, generator states at their left limits where t0 is a source knot) -- and the changes
// scheduled there: bits (the gates differ after the edges and the delayed actions due at t0), clocked (the sampled blocks
// these edges clock), jump (z jumps: a source event or a register write), steps (the effective writes, one per time
// gradient), gradient (that of the only step; zeros where everything is at the fixed time t0) and timed (it is not
// zero).  z_given, Jz_given: the given state with the generators as the run before it left them, and its sensitivity.
// python: integrate.StartInstant
struct StartInstant {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::shared_ptr<const Alg> a;
    std::vector<double> z, z_given;
    Matrix Jz_given;
    bool bits = false, jump = false, timed = false, has_gradient = false;
    std::vector<int32_t> clocked;
    std::vector<TransitionStep> steps;
    std::vector<double> gradient;

    const std::shared_ptr<const Alg>& configuration(ConfigurationCache& cache) {
        if (!a) a = cache.lookup(key);
        return a;
    }
    bool changed() const { return bits || jump; }
};

// the events of the start of a run, held until its recorder has the state the run starts from (python:
// integrate.EventBuffer)
class OpeningEvents : public RecorderSink {
public:
    void on_begin(double, double, const double*, const ConfigKey&, const int32_t*) override {}
    bool needs_step_grid(int32_t, double, double) const override { return false; }
    void on_piece(const std::shared_ptr<const Alg>&, const std::shared_ptr<const Dyn>&, const std::shared_ptr<const Dyn>&,
                  bool, double, double, const double*, const double*, const double*, int32_t, const std::vector<int32_t>&,
                  PairState&&, const PairState&) override {}
    void on_event(double t, bool is_gate, const std::shared_ptr<const Alg>& a_old, const ConfigKey& key_old,
                  const ConfigKey& key_new, const double* z, const int32_t* gv_old, const int32_t* gv_new,
                  const std::vector<std::pair<int32_t, int32_t>>& triggered) override {
        items_.push_back({t, is_gate, a_old, key_old, key_new, std::vector<double>(z, z + N_),
                          std::vector<int32_t>(gv_old, gv_old + ngates_), std::vector<int32_t>(gv_new, gv_new + ngates_),
                          triggered});
    }
    void on_end(double, const double*, const ConfigKey&) override {}
    void replay(RecorderSink& rec) const {
        for (const auto& e : items_)
            rec.on_event(e.t, e.is_gate, e.a_old, e.key_old, e.key_new, e.z.data(), e.gv_old.data(), e.gv_new.data(),
                         e.triggered);
    }
    OpeningEvents(int32_t ngates, int32_t N) : ngates_(ngates), N_(N) {}

private:
    struct Item {
        double t;
        bool is_gate;
        std::shared_ptr<const Alg> a_old;
        ConfigKey key_old, key_new;
        std::vector<double> z;
        std::vector<int32_t> gv_old, gv_new;
        std::vector<std::pair<int32_t, int32_t>> triggered;
    };
    int32_t ngates_, N_;
    std::vector<Item> items_;
};

} // namespace

// ============================================================================
// run_core
// ============================================================================
RunOutput run_core(
    const CompiledNet& net,
    ConfigurationCache& cache,
    const std::vector<TriggerDef>& triggers,
    const GateTiming& timing,
    const RunOptions& opts,
    const double* u_vec,
    StateScales& scales,
    RunState& run_state,
    IntervalState& interval_state,
    IntegrateStats& stats,
    const double* x0,
    double t0,
    double t1,
    const ConfigKey* key0_or_null,
    bool jac,
    RecorderSink* rec,
    const int32_t* gv0_or_null,
    int32_t section,
    const std::vector<PendingAction>* pending0_or_null,
    const std::vector<EventId>* suppress0_or_null,
    int32_t nsec) {
    timers::Scoped tm_run_(timers::RUN_CORE);
    const int32_t n = net.n;
    const int32_t m = net.m;
    const int32_t N = net.N;
    const int32_t ngates = static_cast<int32_t>(net.gate_names.size());
    const auto& bl = BlasLapack::instance();
    const bool continued = key0_or_null && section < 0;

    std::vector<double> z(N, 0.0);
    if (n > 0) std::memcpy(z.data(), x0, static_cast<size_t>(n) * sizeof(double));
    if (m > 0) {
        const double* u_src = u_vec ? u_vec : net.u0.data();
        std::memcpy(z.data() + n, u_src, static_cast<size_t>(m) * sizeof(double));
    }
    // generator states from the closed form at t0 (anchored: not unknowns, not taken from x0)
    const SourceSet* srcs = timing.sources ? timing.sources.get() : nullptr;
    if (srcs) srcs->anchor_into(z.data(), t0, timing.tolerance);

    std::vector<int32_t> gv = gv0_or_null
                                  ? std::vector<int32_t>(gv0_or_null, gv0_or_null + ngates)
                                  : timing.gates_at(t0);
    if (static_cast<int32_t>(gv.size()) < ngates) gv.resize(ngates, 0);

    if (section < 0) {
        // the edges of the clocks in (t0, t1) count against the event limits of the run (python
        // integrate.check_edge_density): a clock with more is refused before its edges are generated
        const double n_per = (timing.period > 0.0) ? std::max(1.0, (t1 - t0) / timing.period) : 1.0;
        double lim = (opts.max_events_period > 0) ? static_cast<double>(opts.max_events_period) * n_per : INF;
        if (opts.max_events > 0) lim = std::min(lim, static_cast<double>(opts.max_events));
        for (const auto& c : timing.clocks) {
            const double ne = 2.0 * (t1 - t0) / c.period;
            if (ne > lim) {
                ErrorInfo err;
                err.status = PWL_ERR_EVENT_DENSITY;
                std::ostringstream os;
                os << "event density: the clock of bit " << c.bit << " (period " << pyfmt::g(c.period)
                   << " s) has " << pyfmt::g(ne, 3) << " edges in the run (" << pyfmt::g(t0) << ", " << pyfmt::g(t1)
                   << "), more than the limit " << static_cast<int64_t>(lim) << " (max_events_period = "
                   << opts.max_events_period << " per period, max_events = " << opts.max_events
                   << "): a clock this fast cannot be simulated edge by edge";
                err.message = os.str();
                err.ev_count = static_cast<int32_t>(std::min(ne, 2.0e9));
                err.periods = n_per;
                err.ev_limit = opts.max_events_period;
                throw PwlException(std::move(err));
            }
        }
    }
    std::vector<GateEdge> edges = (section < 0) ? timing.edges_inside(t0, t1) : std::vector<GateEdge>{};
    ConfigKey key = key0_or_null ? make_scheduled_key(net, *key0_or_null, gv.data())
                                 : make_initial_key(net, z.data(), gv.data());

    scales.init_for_run(net, opts, z.data());
    const double* viq_ = scales.has_viq ? scales.viq.data() : nullptr;
    // the suppressed triggers a run that starts at z in configuration a has to be told: not those whose function has risen
    // well above the unarmed band (a trigger that fired unarmed stands at its edge), which it finds by itself.  The
    // discrete state of an orbit holds this set, at both ends of the period (python: stated_suppression)
    auto stated_suppression = [&](const auto& given, const Alg& a, const double* z_) {
        std::vector<EventId> out_;
        for (const EventId& fid : given) {
            if (fid.kind != EV_TRIG) continue;
            const auto row = a.ev_row.find(fid);
            if (row != a.ev_row.end()) {
                const auto [value, tol] = trigger_reading(a, row->second, z_, viq_);
                if (value > 2.0 * UNARMED_THRESHOLD_FACTOR * tol) continue;
            }
            out_.push_back(fid);
        }
        return out_;
    };

    std::vector<PendingAction> pending;
    int32_t np0 = pending0_or_null ? static_cast<int32_t>(pending0_or_null->size()) : 0;
    if (pending0_or_null) {
        for (int32_t k_ = 0; k_ < np0; ++k_) {
            PendingAction pa = (*pending0_or_null)[k_];
            if (jac) {
                pa.has_dtdx = true;
                pa.dtdx.assign(n + np0, 0.0);
                pa.dtdx[n + k_] = 1.0;
            }
            pending.push_back(std::move(pa));
        }
        std::stable_sort(pending.begin(), pending.end(),
                         [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
    }

    Matrix Jz;
    if (jac) {
        Jz.assign_zeros(N, n + np0);
        for (int32_t i = 0; i < n; ++i) Jz(i, i) = 1.0;
        if (srcs) {
            for (const auto& g : srcs->gens) {
                for (int32_t i = 0; i < g.dim; ++i) Jz(g.offset + i, g.offset + i) = 0.0;   // d w / d x0 = 0
            }
        }
    }
    run_state.source_jumps.clear();
    run_state.register_rounding.assign(static_cast<size_t>(n), 0.0);

    // the instantaneous solver of this run: the strict projection test (jump allowance of this run's scales and
    // event bracket), active elements, the run's counters; cleared when the run ends
    interval_state.resolution.jump_ok = [&net, &opts, &scales, &interval_state](const Alg& alg, const double* zz) {
        return strict_jump_ok(net, opts, scales, interval_state, alg, zz);
    };
    interval_state.resolution.active = net.active_elements;
    interval_state.resolution.lcp_stats = &stats.lcp;
    struct ClearPolicy {
        ResolutionPolicy& p;
        ~ClearPolicy() {
            p.jump_ok = nullptr;
            p.lcp_stats = nullptr;
            p.allow_jump = false;
        }
    } clear_policy{interval_state.resolution};

    std::vector<std::pair<double, double>> dlog;
    for (const auto& p : pending) dlog.emplace_back(t0, p.t);
    std::unordered_set<EventId, EventIdHash> suppress;
    if (suppress0_or_null) {
        // a trigger named in the continuation data stands for the guard rows its direction creates (a falling-only
        // trigger has no rising row): an id of a row that does not exist would never be released and would come
        // back as the trigger's name at the end, suppressing the real row of the next continued run
        for (const auto& fid : *suppress0_or_null) {
            if (fid.kind == EV_TRIG && fid.el >= 0 && fid.el < static_cast<int32_t>(triggers.size())) {
                const int32_t dir = triggers[fid.el].direction;
                if ((fid.sign > 0 && dir < 0) || (fid.sign < 0 && dir > 0)) continue;
            }
            suppress.insert(fid);
        }
    }
    // the state with the generators at their left limits at t0 where they differ (t0 is a source knot that the run before
    // left to this one), else empty
    // (python: integrate.left_sources)
    auto left_sources = [&]() {
        std::vector<double> zl;
        if (srcs && srcs->any_active()) {
            zl = z;
            srcs->left_into(zl.data(), t0, timing.tolerance, BOUNDARY_RTOL * timing.period);
            if (zl == z) zl.clear();
        }
        return zl;
    };
    // a start from given gates (gv0) at a source knot: the knot's jump is an instant of this run (the
    // previous run ended at its left limit), its trigger crossings are judged from the generators' left limits
    std::vector<double> z_left0;
    if (gv0_or_null && !continued) z_left0 = left_sources();
    // the discrete layer at t0: the scheduled edges at t0 act at the start of the run (start-inclusive: x0 holds
    // the registers at t0-).  A fresh start builds the left limit at t0 first: the combinational outputs of the bits
    // before the edges, the comparator levels at x0 in the configuration of those bits, the outputs again; the edges
    // at t0 then propagate through the logic network as at any instant (python: integrate.run_core)
    const DiscreteNet* disc = timing.discrete ? timing.discrete.get() : nullptr;
    std::vector<int32_t> clocked;
    std::vector<std::pair<double, PendingAction>> withdrawn;   // pending actions cancelled by inertial nodes
    LogicHook hook{disc, &clocked, &withdrawn};
    const LogicHook* hook_ptr = disc ? &hook : nullptr;
    std::vector<double> zero_grad(jac ? static_cast<size_t>(n + np0) : 0, 0.0);
    const std::vector<double>* zero_grad_ptr = jac ? &zero_grad : nullptr;
    // the comparator bits of a gate vector given with a start state, at the left limit zc of the start: a bit its input
    // contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
    // solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start; key_
    // follows the bits (python: integrate.correct_comparators)
    auto correct_comparators = [&](ConfigKey& key_, const double* zc, std::vector<int32_t>& gv_) {
        auto ac = cache.lookup(key_);
        const int32_t nr = ac->Cev.rows;
        std::vector<double> S(nr), fl(nr), tolc(nr);
        for (int32_t i = 0; i < nr; ++i) {
            S[i] = abs_dot_n(N, ac->Cabs.row(i), zc);
            fl[i] = scales.has_viq ? CIRCUIT_SCALE_FLOOR * scales.viq[ac->ev_sk[i]] : 0.0;
        }
        if (nr > 0) compute_event_tolerance(nr, S.data(), fl.data(), nullptr, tolc.data());
        std::vector<double> margin(triggers.size(), 0.0);
        for (size_t i = 0; i < ac->ev_id.size(); ++i) {
            const EventId& e = ac->ev_id[i];
            if (e.kind == EV_TRIG && e.el >= 0 && static_cast<size_t>(e.el) < margin.size()) margin[e.el] = tolc[i];
        }
        // a delayed comparator whose write is pending has taken its crossing already and changes at the write's time
        for (size_t i = 0; i < triggers.size(); ++i)
            for (const auto& p : pending)
                if (triggers[i].delay > 0.0 && p.gate == triggers[i].gate && p.value == triggers[i].value)
                    margin[i] = INF;
        const std::vector<int32_t> prevc = gv_;
        if (disc->comparator_levels(triggers, *ac, zc, gv_, &margin)) {
            disc->settle(t0, prevc, gv_, pending, dlog, zero_grad_ptr, clocked, withdrawn);
            key_ = make_scheduled_key(net, key_, gv_.data());
        }
    };
    // the bits before the edges at t0 of a start without given gates (prev: gv with those edges undone): the combinational
    // outputs, the comparator levels at z in the configuration of those bits, the outputs again; gv takes the levels and
    // the outputs of that left limit (python: integrate.left_limit_bits)
    auto left_limit_bits = [&](std::vector<int32_t>& prev) {
        disc->fresh_start(prev);
        if (disc->comparator_levels(triggers, *cache.lookup(make_scheduled_key(net, key, prev.data())), z.data(), prev))
            disc->fresh_start(prev);
        for (int32_t b : disc->comparators) gv[b] = prev[b];
        for (const auto& nd : disc->nodes) for (int32_t o : nd.outs) gv[o] = prev[o];
    };
    std::optional<StartInstant> start;
    const std::vector<double>* start_grad = zero_grad_ptr;
    if (continued) {
        if (disc && !gv0_or_null) {
            std::vector<int32_t> prev = gv;
            for (const auto& [gi_, v_] : timing.edges_at(t0)) prev[gi_] = 1 - v_;
            left_limit_bits(prev);
        }
        // the left limit: a gate stood where its switch stands in key0, whatever the schedule says (a trigger may have
        // switched it before): one that the given gates hold at the other level changes at t0, with or without a scheduled
        // edge.  A gate that drives no switch stood at the other level where it has an edge.  The bits of the discrete layer
        // stand as given, the comparators where their inputs are at this limit; where these bits move a switch away from
        // key0 its diodes are resolved for them
        start.emplace();
        auto& st = *start;
        st.z_given = z;
        st.z = left_sources();
        const bool source = !st.z.empty();
        if (!source) st.z = z;
        if (disc) st.Jz_given = Jz;
        const auto edges0 = timing.edges_at(t0);
        st.gv = gv;
        std::vector<uint8_t> at_start(static_cast<size_t>(ngates), 0), given(static_cast<size_t>(ngates), 0);
        if (disc) {
            for (const auto& c : disc->clocks) given[c.bit] = 1;
            for (const auto& nd : disc->nodes) for (int32_t o : nd.outs) given[o] = 1;
            for (int32_t b : disc->comparators) given[b] = 1;
        }
        for (const auto& [gi_, v_] : edges0) {
            st.gv[gi_] = 1 - v_;
            at_start[gi_] = 1;
            given[gi_] = 0;
        }
        for (int32_t j = net.nsw - 1; j >= 0; --j)               // of several switches of a gate the first one counts
            if (!given[net.sw_gate[j]]) st.gv[net.sw_gate[j]] = (*key0_or_null)[j];
        for (int32_t i = 0; i < ngates; ++i)
            if (st.gv[i] != gv[i]) at_start[i] = 1;
        // the configuration with the switches at the gates of the left limit: key_ where they stand there, otherwise its
        // diodes and modes are resolved for them
        auto standing = [&](const ConfigKey& key_) {
            ConfigKey forced = make_scheduled_key(net, key_, st.gv.data());
            if (forced == key_) return forced;
            interval_state.resolution.allow_jump = true;
            struct RestoreJ {
                bool& f;
                ~RestoreJ() { f = false; }
            } rj{interval_state.resolution.allow_jump};
            return resolve_configuration(net, cache, interval_state.resolution, timing.tolerance, viq_, st.z.data(), forced);
        };
        st.key = standing(*key0_or_null);
        if (disc && !disc->comparators.empty()) {
            ConfigKey corrected = st.key;
            correct_comparators(corrected, st.z.data(), st.gv);
            st.key = standing(st.key);
        }
        std::vector<int32_t> after = st.gv;
        std::vector<WriteItem> writes;
        for (int32_t i = 0; i < ngates; ++i)
            if (at_start[i]) {
                after[i] = gv[i];
                writes.push_back(WriteItem{i, gv[i], jac, zero_grad});
            }
        while (!pending.empty() && pending.front().t <= t0 + timing.tolerance) {
            PendingAction pa = std::move(pending.front());
            pending.erase(pending.begin());
            after[pa.gate] = pa.value;
            writes.push_back(WriteItem{pa.gate, pa.value, pa.has_dtdx, pa.dtdx});
        }
        gv = std::move(after);
        st.bits = gv != st.gv;
        if (st.bits) st.steps = write_steps_from_items(effective_writes(writes, st.gv));
        if (!st.steps.empty()) start_grad = st.steps.size() == 1 && st.steps[0].has_grad ? &st.steps[0].grad : nullptr;
        if (jac && start_grad)
            for (double g : *start_grad) if (g != 0.0) st.timed = true;
        if (disc && st.bits) disc->clocked_blocks(st.gv, gv, st.clocked);
        st.jump = source || !st.clocked.empty();
        if (disc && !st.jump) disc->settle(t0, st.gv, gv, pending, dlog, start_grad, clocked, withdrawn);
        key = make_scheduled_key(net, st.key, gv.data());
        if (st.timed) {
            // the field before an action due at t0, carried through the projections of the start (the reset-map
            // saltation of input_jump)
            std::vector<double> f(N, 0.0);
            if (n > 0) bl.gemv(false, n, N, 1.0, st.configuration(cache)->M_top.ptr(), z.data(), 0.0, f.data());
            append_column(Jz, f);
            if (disc) st.Jz_given = Jz;
        }
    } else if (disc) {
        if (gv0_or_null && !disc->comparators.empty() && section < 0)
            correct_comparators(key, z_left0.empty() ? z.data() : z_left0.data(), gv);
        if (gv0_or_null && !z_left0.empty()) {
            // given gates at a source knot: the comparators take the knot's jump and the logic network settles
            // before the edges at t0 act
            key = std::get<0>(settle_sensed_gates(net, cache, interval_state.resolution, timing.tolerance, scales,
                                                  cache.lookup(key), key, gv, z.data(), t0, triggers, pending, dlog,
                                                  nullptr, zero_grad_ptr, z_left0.data(), hook_ptr));
            z_left0.clear();
        }
        std::vector<int32_t> prev = gv;
        for (const auto& [gi_, v_] : timing.edges_at(t0)) prev[gi_] = 1 - v_;
        if (!gv0_or_null) left_limit_bits(prev);
        disc->settle(t0, prev, gv, pending, dlog, zero_grad_ptr, clocked, withdrawn);
        key = make_scheduled_key(net, key, gv.data());
    }

    run_state.track_increments = false;
    key = consistent_start(net, cache, opts, timing.tolerance, scales, run_state, interval_state, stats,
                           z.data(), std::move(key), jac ? &Jz : nullptr, section < 0);
    auto a0 = cache.lookup(key);
    std::vector<double> x_start(z.data(), z.data() + n);
    std::vector<double> z_start = z;
    run_state.increments.assign(N, 0.0);
    run_state.track_increments = true;
    run_state.jacobian_bad = false;
    run_state.jacobian_nonsmooth = false;

    // (diag) the energy of the constraints of a_ that a jump of the inputs violates (python: report_source_jump)
    auto report_source_jump = [&](double t_, const Alg& a_) {
        bool big = false;
        double e_j = 0.0;
        for (int32_t i = 0; i < a_.cons.x.rows; ++i) {
            const double* cx = a_.cons.x.row(i);
            const double* cu = a_.cons.u.row(i);
            const double v = dot_n(n, cx, z.data()) + dot_n(m, cu, z.data() + n);
            double sc = 0.0;
            for (int32_t j = 0; j < n; ++j) sc += std::abs(cx[j]) * std::abs(z[j]);
            for (int32_t j = 0; j < m; ++j) sc += std::abs(cu[j]) * std::abs(z[n + j]);
            if (std::abs(v) > SOURCE_JUMP_REPORT_RTOL * (sc + 1e-300)) big = true;
            e_j += 0.5 * v * v;
        }
        if (big) run_state.source_jumps.emplace_back(t_, e_j);
    };

    // the last column of Jz_, the field before a timed jump carried through its projections, minus the field after it in
    // configuration a_, times the time gradient g
    auto close_saltation = [&](Matrix& Jz_, const Alg& a_, const std::vector<double>& g) {
        std::vector<double> f_new(N, 0.0);
        if (n > 0) bl.gemv(false, n, N, 1.0, a_.M_top.ptr(), z.data(), 0.0, f_new.data());
        const int32_t cols = Jz_.cols - 1;
        Matrix Jn(Jz_.rows, cols, 0.0);
        for (int32_t i = 0; i < Jz_.rows; ++i) {
            const double w = Jz_(i, cols) - f_new[i];
            const double* jr = Jz_.row(i);
            double* nr = Jn.row(i);
            for (int32_t c = 0; c < cols; ++c) nr[c] = jr[c] + w * g[c];
        }
        Jz_ = std::move(Jn);
    };

    // a jump of the input part of z at a fixed instant (a source step, a register write), z_left the state before
    // it: project the constraints of configuration a_, re-resolve as an impulsive input, fire the armed triggers
    // whose guards jumped across zero, enforce a new configuration's constraints.  sal_vec / sal_g: the jump happens
    // at a time with gradient g (a register write at a crossing): Jz += (R f- - f+) g with R f- carried through the
    // projections as an extra column.  python: integrate.input_jump
    // arm_out: the arming of the guards of the new configuration (python: the fourth return value)
    auto input_jump = [&](double t_, const ConfigKey& key_, const double* z_left, Matrix* Jz_,
                          const std::shared_ptr<const Alg>& a_, const std::vector<uint8_t>* arm,
                          const std::vector<double>* sal_vec, const std::vector<double>* sal_g,
                          const std::vector<double>* delay_grad, bool record_jump, RecorderSink* rec_,
                          InstantArming* arm_out, const std::vector<int32_t>* gv_left = nullptr) -> ConfigKey {
        if (Jz_ && sal_vec) append_column(*Jz_, *sal_vec);
        std::vector<int32_t> gv_old_s = gv_left ? *gv_left : gv;
        if (a_->cons.valid && a_->cons.x.rows > 0) {
            report_source_jump(t_, *a_);
            project_state(net, opts, scales, interval_state, run_state, stats, *a_, z.data(), Jz_, false, t_);
        }
        // a source step is an impulsive input: the solver decides the configuration including the jumps it
        // needs, and the jump into the new configuration is reported like the projection of the current one
        ConfigKey key_new;
        {
            interval_state.resolution.allow_jump = true;
            struct RestoreJ {
                bool& f;
                ~RestoreJ() { f = false; }
            } rj{interval_state.resolution.allow_jump};
            key_new = resolve_configuration(
                net, cache, interval_state.resolution, timing.tolerance,
                scales.has_viq ? scales.viq.data() : nullptr, z.data(),
                make_scheduled_key(net, key_, gv.data()));
        }
        auto [settled_k, sensed, armed_new] = settle_sensed_gates(
            net, cache, interval_state.resolution, timing.tolerance, scales, a_, key_new, gv,
            z.data(), t_, triggers, pending, dlog, arm, delay_grad, z_left, hook_ptr, gv_left);
        key_new = std::move(settled_k);
        suppress_fired(suppress, sensed, armed_new, *cache.lookup(key_new));
        if (arm_out) arm_out->set(std::move(armed_new), arm != nullptr);
        if (key_new != key_) {
            auto an = cache.lookup(key_new);
            if (an->cons.valid && an->cons.x.rows > 0) {
                report_source_jump(t_, *an);
                project_state(net, opts, scales, interval_state, run_state, stats,
                              *an, z.data(), Jz_, false, t_);
            }
        }
        if (Jz_ && sal_vec) close_saltation(*Jz_, *cache.lookup(key_new), *sal_g);
        if (rec_ && (key_new != key_ || !sensed.empty() || gv != gv_old_s || record_jump)) {
            std::vector<std::pair<int32_t, int32_t>> rec_ev;
            for (const auto& s_ev : sensed) rec_ev.emplace_back(s_ev.kind, s_ev.el);
            rec_->on_event(t_, true, a_, key_, key_new, z.data(), gv_old_s.data(), gv.data(), rec_ev);
        }
        return key_new;
    };

    // the register writes of the blocks clocked at t_ (collected by the settlements of the instant); python:
    // integrate.run_core flush
    // arm: the arming of the guards of configuration key_ at this instant, carried through the writes (nullptr: no
    // history)
    auto flush = [&](double t_, ConfigKey key_, Matrix* Jz_, RecorderSink* rec_, const std::vector<double>* dtau,
                     InstantArming* arm) -> ConfigKey {
        while (!clocked.empty()) {
            std::vector<int32_t> blocks_ = clocked;
            clocked.clear();
            auto a_ = cache.lookup(key_);
            bool corr = false;
            if (Jz_ && dtau) {
                for (double g : *dtau) if (g != 0.0) { corr = true; break; }
            }
            const std::vector<double> z_left = z;
            std::vector<std::vector<double>> vecs;
            if (corr) {
                std::vector<double> f(N, 0.0);
                if (n > 0) bl.gemv(false, n, N, 1.0, a_->M_top.ptr(), z.data(), 0.0, f.data());
                vecs.push_back(std::move(f));
            }
            disc->write(blocks_, *a_, z, Jz_, vecs, &run_state.register_rounding);
            for (int32_t i : disc->reg_index) run_state.increments[i] = z[i] - z_start[i];
            key_ = input_jump(t_, key_, z_left.data(), Jz_, a_, arm && arm->valid ? &arm->v : nullptr,
                              corr ? &vecs[0] : nullptr, corr ? dtau : nullptr, dtau, true, rec_, arm);
            scales.update(net, z.data());
        }
        return key_;
    };

    // the triggers whose function stands above the unarmed band at a run's start: they have their crossing behind them and
    // wait for their function to come back to zero like one that fired in the run (python: standing_above)
    auto add_standing = [&](const Alg& as, const double* zz) {
        for (size_t i = 0; i < as.ev_id.size(); ++i) {
            if (as.ev_id[i].kind != EV_TRIG) continue;
            const auto [value, tol] = trigger_reading(as, static_cast<int32_t>(i), zz, viq_);
            if (value > UNARMED_THRESHOLD_FACTOR * tol) suppress.insert(as.ev_id[i]);
        }
    };

    InstantArming start_armed;   // the arming a settlement of guards at t0 leaves
    std::optional<OpeningEvents> opening;
    if (rec && continued) opening.emplace(ngates, N);
    if (start && start->changed()) {
        // from the left limit to the configuration and the state the start resolved after the scheduled changes: the
        // register writes of the blocks they clock, which read the left limit after the source events, then the guards
        // judged across the instant, the logic network and the comparators (the rule of an instant inside a run; the left
        // limit has the arming of a point), and the constraints of the configuration they lead to.  Where the start itself
        // moved the state (a constraint the given state violates) the left value of a guard is the one before that move.
        // python: integrate.start_transition
        auto& st = *start;
        const auto al = st.configuration(cache);
        if (!triggers.empty()) add_standing(*al, st.z.data());
        LeftRounding left_s(interval_state.left_rounding, al->cons.rounding);
        ConfigKey key_new = key;
        if (!st.clocked.empty()) {
            std::vector<double> written = st.z_given;
            std::vector<std::vector<double>> vecs;
            disc->write(st.clocked, *al, written, jac ? &st.Jz_given : nullptr, vecs, &run_state.register_rounding);
            for (int32_t i : disc->reg_index) {
                z[i] = written[i];
                run_state.increments[i] = z[i] - z_start[i];
                if (jac) std::memcpy(Jz.row(i), st.Jz_given.row(i), static_cast<size_t>(Jz.cols) * sizeof(double));
            }
            if (jac && !start_grad) run_state.jacobian_bad = true;   // registers written without one time gradient
            interval_state.resolution.allow_jump = true;
            struct RestoreJ {
                bool& f;
                ~RestoreJ() { f = false; }
            } rj{interval_state.resolution.allow_jump};
            key_new = resolve_configuration(net, cache, interval_state.resolution, timing.tolerance, viq_, z.data(),
                                            make_scheduled_key(net, key, gv.data()));
        }
        if (st.jump && jac && st.steps.size() > 1)
            for (const auto& step : st.steps)
                if (step.has_grad)
                    for (double g : step.grad)
                        if (g != 0.0) run_state.jacobian_bad = true;   // delayed actions of different gradients
        const bool moved = st.jump || !run_state.start_jumps.empty() || !run_state.start_projections.empty();
        auto [settled_k, fired, armed_new] = settle_sensed_gates(
            net, cache, interval_state.resolution, timing.tolerance, scales, al, key_new, gv, z.data(), t0, triggers,
            pending, dlog, nullptr, start_grad, moved ? st.z.data() : nullptr, hook_ptr,
            st.jump && st.bits ? &st.gv : nullptr);
        key_new = std::move(settled_k);
        suppress_fired(suppress, fired, armed_new, *cache.lookup(key_new));
        start_armed.set(std::move(armed_new), false);
        if (jac && !st.jump && st.steps.size() > 1 && key_new != st.key) {
            const int32_t nr = al->Cev.rows;
            std::vector<double> v(nr), S(nr), tol(nr);
            for (int32_t i = 0; i < nr; ++i) {
                S[i] = abs_dot_n(N, al->Cabs.row(i), z.data());
                std::tie(v[i], tol[i]) = trigger_reading(*al, i, z.data(), viq_);
            }
            std::vector<uint8_t> arm_left(nr);
            eval_point_arming(*al, v.data(), tol.data(), S.data(), z.data(), arm_left.data());
            auto [J_comp, code] = compose_simultaneous(net, cache, interval_state.resolution, timing.tolerance, scales, al,
                                                       z.data(), Jz, st.steps, st.key, st.gv, arm_left, key_new, t0,
                                                       triggers);
            Jz = std::move(J_comp);
            if (code == 2) run_state.jacobian_bad = true;
            else if (code == 1) run_state.jacobian_nonsmooth = true;
        }
        if (key_new != key || !st.clocked.empty()) {
            auto an = cache.lookup(key_new);
            if (an->cons.valid && an->cons.x.rows > 0) {
                if (st.jump) report_source_jump(t0, *an);
                project_state(net, opts, scales, interval_state, run_state, stats, *an, z.data(), jac ? &Jz : nullptr,
                              !st.jump, t0);
            }
        }
        if (st.timed) close_saltation(Jz, *cache.lookup(key_new), *start_grad);
        for (int32_t bi : st.clocked) {
            auto it = std::find(clocked.begin(), clocked.end(), bi);
            if (it != clocked.end()) clocked.erase(it);
        }
        if (st.jump) scales.update(net, z.data());
        if (opening && (st.bits || key_new != st.key || !fired.empty() || gv != st.gv)) {
            std::vector<std::pair<int32_t, int32_t>> rec_ev;
            for (const auto& e : fired) rec_ev.emplace_back(e.kind, e.el);
            opening->on_event(t0, true, al, st.key, key_new, z.data(), st.gv.data(), gv.data(), rec_ev);
        }
        key = std::move(key_new);
    }
    if (!clocked.empty()) {
        if (start && jac && !start_grad) run_state.jacobian_bad = true;
        key = flush(t0, std::move(key), jac ? &Jz : nullptr, opening ? &*opening : nullptr, start ? start_grad : nullptr,
                    &start_armed);
    }
    if (!z_left0.empty()) {
        std::vector<double> zl = z;
        for (const auto& g : srcs->gens) {
            for (int32_t i = 0; i < g.dim; ++i) zl[g.offset + i] = z_left0[g.offset + i];
        }
        key = input_jump(t0, key, zl.data(), jac ? &Jz : nullptr, a0, nullptr, nullptr, nullptr, zero_grad_ptr,
                         false, nullptr, &start_armed);
    }
    if (disc && !gv0_or_null && !continued) {
        // a fresh start: the comparators read their inputs after the start's register writes (the configuration
        // follows their bits)
        std::vector<int32_t> prev = gv;
        if (disc->comparator_levels(triggers, *cache.lookup(key), z.data(), gv)) {
            disc->settle(t0, prev, gv, pending, dlog, zero_grad_ptr, clocked, withdrawn);
            const std::vector<double> zl = z;
            start_armed = InstantArming();
            key = input_jump(t0, key, zl.data(), jac ? &Jz : nullptr, cache.lookup(key), nullptr, nullptr, nullptr,
                             zero_grad_ptr, false, nullptr, &start_armed);
            if (!clocked.empty()) key = flush(t0, std::move(key), jac ? &Jz : nullptr, nullptr, nullptr, &start_armed);
        }
    }

    if (rec) rec->on_begin(t0, t1, z.data(), key, gv.data());
    if (opening) opening->replay(*rec);

    interval_state.has_armed_in = false;
    if (start_armed.valid) {
        // the first interval arms its guards as at any point, and those the settlement left with their crossing due
        // (python: run_core)
        const auto as = cache.lookup(key);
        const int32_t nr = as->Cev.rows;
        std::vector<double> v(static_cast<size_t>(nr)), S(static_cast<size_t>(nr)), tol(static_cast<size_t>(nr));
        for (int32_t i = 0; i < nr; ++i) {
            S[static_cast<size_t>(i)] = abs_dot_n(N, as->Cabs.row(i), z.data());
            std::tie(v[static_cast<size_t>(i)], tol[static_cast<size_t>(i)]) = trigger_reading(*as, i, z.data(), viq_);
        }
        std::vector<uint8_t> point(static_cast<size_t>(nr));
        eval_point_arming(*as, v.data(), tol.data(), S.data(), z.data(), point.data());
        for (int32_t i = 0; i < nr; ++i)
            if (start_armed.v[static_cast<size_t>(i)]) point[static_cast<size_t>(i)] = 1;
        interval_state.armed_in = std::move(point);
        interval_state.has_armed_in = true;
    }
    std::vector<EventId> suppress_start;
    if (suppress0_or_null && !suppress0_or_null->empty())
        // read at the left limit of a continued run, as the run before it reads its own set at its end
        suppress_start = start ? stated_suppression(*suppress0_or_null, *start->configuration(cache), start->z_given.data())
                               : stated_suppression(*suppress0_or_null, *cache.lookup(key), z.data());
    if (!triggers.empty()) add_standing(*cache.lookup(key), z.data());
    interval_state.continued = false;
    // Low words belong to adjacent intervals of this run only.
    interval_state.precise_endpoint.clear();
    interval_state.rounded_endpoint.clear();
    double t = t0;
    size_t ie = 0;

    if (run_state.has_density_abort) {
        throw PwlException(run_state.density_abort);
    }

    int64_t n_ev = 0;
    std::map<std::pair<std::string, std::string>, int64_t> ev_count;
    // first-occurrence order of the labels: Counter.most_common orders equal counts by insertion
    std::map<std::pair<std::string, std::string>, int64_t> ev_first;
    double n_per_run = (timing.period > 0.0) ? std::max(1.0, (t1 - t0) / timing.period) : 1.0;
    double ev_lim = (opts.max_events_period > 0) ? (static_cast<double>(opts.max_events_period) * n_per_run) : INF;

    int32_t same = 0;
    int32_t rep = 0;
    struct ClusterKey {
        ConfigKey key;
        std::vector<int32_t> gv;
        bool operator==(const ClusterKey& o) const noexcept { return key == o.key && gv == o.gv; }
    };
    struct ClusterKeyHash {
        size_t operator()(const ClusterKey& c) const noexcept {
            uint64_t h = ConfigKeyHash{}(c.key);
            for (int32_t g : c.gv) h = (h * 1315423911ULL) ^ static_cast<uint64_t>(g);
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<ClusterKey, int32_t, ClusterKeyHash> visited;
    double t_last = -INF;
    // the cluster's first event time and its number of distinct event times: the chattering message
    // says whether the configurations cycle at a single instant or events accumulate at advancing times
    double t_first = -INF;
    int32_t n_times = 0;
    std::vector<std::vector<std::pair<std::string, std::string>>> recent;
    SlidingWatch sliding;
    const double tol_t = timing.tolerance;
    // the merged event stream of the time-varying sources (an event within tol_t of a gate edge / pending
    // action is applied at that instant); python: integrate.run_core src
    SourceCursor src;
    const bool has_src = (srcs != nullptr) && srcs->any_active();
    if (has_src) src.start(*srcs, t0, tol_t);

    // python integrate.enter_sliding / _sliding_segment / slide_segment: the sliding segment of the chattering surfaces
    // of the watch, from the latest first crossing to its exit (at most t_stop_s); false (watch reason) when none can
    // be formed
    auto full_of = [&](const Matrix& Mt) {
        Matrix M(N, N, 0.0);
        for (int32_t i = 0; i < Mt.rows; ++i)
            for (int32_t j = 0; j < N; ++j) M(i, j) = Mt(i, j);
        return M;
    };
    auto full_matrix = [&](const Alg& al) { return full_of(al.M_top); };
    std::vector<double> sc_sl;
    auto row_of = [](const Alg& al, const EventId& id) -> int32_t {
        for (size_t i = 0; i < al.ev_id.size(); ++i)
            if (al.ev_id[i] == id) return static_cast<int32_t>(i);
        return -1;
    };
    auto tolerances = [&](const Alg& al, const double* zz) {
        const int32_t nr = al.Cev.rows;
        std::vector<double> S(nr), fl(nr), tol(nr);
        for (int32_t i = 0; i < nr; ++i) {
            S[i] = abs_dot_n(N, al.Cabs.row(i), zz);
            fl[i] = scales.has_viq ? CIRCUIT_SCALE_FLOOR * scales.viq[al.ev_sk[i]] : 0.0;
        }
        if (nr > 0) compute_event_tolerance(nr, S.data(), fl.data(), nullptr, tol.data());
        return tol;
    };
    std::optional<EventId> exit_guard;       // the guard on whose zero the last segment ended
    // the time gradient of the delayed actions due at t_stop_s, null where they have none (a fixed time); marks the
    // sensitivity where actions of different gradients are due together (python: integrate.due_gradient)
    auto due_gradient = [&](double t_stop_s) -> const std::vector<double>* {
        const std::vector<double>* found = nullptr;
        bool one = ie >= edges.size() || edges[ie].t > t_stop_s + tol_t;
        const std::vector<double>* first = nullptr;
        for (const auto& p : pending) {
            if (p.t > t_stop_s + tol_t) continue;
            const bool moves = p.has_dtdx && std::any_of(p.dtdx.begin(), p.dtdx.end(), [](double g) { return g != 0.0; });
            if (moves) found = &p.dtdx;
            if (!first && p.has_dtdx) first = &p.dtdx;
            if (!p.has_dtdx || p.dtdx != *first) one = false;
        }
        if (found && !one) {
            run_state.jacobian_bad = true;
            return nullptr;
        }
        return found;
    };
    struct SurfaceSides {
        SlidingGroup pair;
        double since = 0.0;              // the time since which the surface is held
        EventId fid;
        std::vector<std::pair<int32_t, int32_t>> kA, kB, gA, gB;
        std::shared_ptr<SlidingStep> entry, last;
    };
    auto slide_on = [&](const std::vector<std::vector<SlidingWatch::Surface>>& sets, const SlidingStep& lastst,
                        double t_stop_s) -> bool {
        for (const auto& cand : sets) {
            const int32_t k = static_cast<int32_t>(cand.size());
            ConfigKey key0 = lastst.key_after;
            std::vector<int32_t> gv0_ = lastst.gv;
            std::set<int32_t> used_k, used_g;
            std::vector<SurfaceSides> surf;
            bool coupled_flip = false;
            for (const auto& sf : cand) {
                const SlidingStep& st = *sf.step;
                for (const auto& e : st.flip.k) if (!used_k.insert(e[0]).second) coupled_flip = true;
                for (const auto& e : st.flip.g) if (!used_g.insert(e[0]).second) coupled_flip = true;
                const SlidingGroup& g = sf.pair;
                // the surface's row: the pair's trigger of rising direction (sign +1; else the lower trigger index);
                // side A the one it fires from
                auto rank = [](const EventId& e) { return std::make_pair(e.sign, -e.el); };
                SurfaceSides s;
                s.pair = sf.pair;
                s.fid = rank(g.a) > rank(g.b) ? g.a : g.b;
                std::vector<std::pair<int32_t, int32_t>> kb, ka, gb, ga;
                for (const auto& e : st.flip.k) { kb.push_back({e[0], e[1]}); ka.push_back({e[0], e[2]}); }
                for (const auto& e : st.flip.g) { gb.push_back({e[0], e[1]}); ga.push_back({e[0], e[2]}); }
                if (st.id == s.fid) {
                    s.kA = kb; s.kB = ka; s.gA = gb; s.gB = ga;
                } else {
                    s.kA = ka; s.kB = kb; s.gA = ga; s.gB = gb;
                }
                s.entry = sf.entry;
                s.last = sf.step;
                surf.push_back(std::move(s));
            }
            if (coupled_flip) {
                sliding.reason = "the switchings of the chattering comparators change the same element or gate: the "
                                 "surfaces are coupled and the field on their intersection is not determined by the "
                                 "circuit";
                continue;
            }
            std::vector<ConfigKey> keys;
            std::vector<std::vector<int32_t>> gvs;
            std::vector<std::shared_ptr<const Alg>> configs;
            bool singular = false;
            for (int32_t b = 0; b < (1 << k); ++b) {
                ConfigKey kb = key0;
                std::vector<int32_t> gb = gv0_;
                for (int32_t i = 0; i < k; ++i) {
                    const bool B = (b >> i) & 1;
                    for (const auto& e : (B ? surf[i].kB : surf[i].kA)) kb[static_cast<size_t>(e.first)] = e.second;
                    for (const auto& e : (B ? surf[i].gB : surf[i].gA)) gb[static_cast<size_t>(e.first)] = e.second;
                }
                try {
                    configs.push_back(cache.lookup(kb));
                } catch (const PwlException& err) {
                    if (err.info.status != PWL_ERR_SINGULAR) throw;
                    singular = true;
                    break;
                }
                keys.push_back(std::move(kb));
                gvs.push_back(std::move(gb));
            }
            if (singular) {
                sliding.reason = "a combination of the chattering switchings has no solution (singular configuration)";
                continue;
            }
            Matrix C(k, N, 0.0);
            bool same_rows = true;
            for (int32_t i = 0; i < k && same_rows; ++i) {
                const int32_t r0 = row_of(*configs[0], surf[i].fid);
                const SlidingGroup& gp = surf[i].pair;
                const int32_t rp = row_of(*configs[0], gp.a == surf[i].fid ? gp.b : gp.a);
                if (r0 < 0 || rp < 0) { same_rows = false; break; }
                // the surface: the middle of the pair's thresholds (python _sliding_segment)
                for (int32_t j = 0; j < N; ++j) C(i, j) = 0.5 * (configs[0]->Cev(r0, j) - configs[0]->Cev(rp, j));
                for (size_t b = 1; b < configs.size() && same_rows; ++b) {
                    const int32_t rb = row_of(*configs[b], surf[i].fid);
                    if (rb < 0) { same_rows = false; break; }
                    for (int32_t j = 0; j < N; ++j)
                        if (configs[b]->Cev(rb, j) != configs[0]->Cev(r0, j)) { same_rows = false; break; }
                }
            }
            if (!same_rows) {
                sliding.reason = "the comparator input is not the same function of the state in the configurations of "
                                 "the alternation (an algebraic input that jumps with the switching): no single sliding "
                                 "surface";
                continue;
            }
            // the segment starts where the last of its surfaces was reached.  One that a segment left held was reached at
            // its 'since', and its step only records that it still holds: a new surface reached later has the state and
            // sensitivity (python: _sliding_segment)
            size_t ie_ = 0;
            int32_t reached = -1;
            for (size_t i = 0; i < surf.size(); ++i) {
                const SlidingStep &e = *surf[i].entry, &best = *surf[ie_].entry;
                if (e.t > best.t || (e.t == best.t && best.carried && !e.carried)) ie_ = i;
                if (!e.carried && (reached < 0 || e.t > surf[static_cast<size_t>(reached)].entry->t))
                    reached = static_cast<int32_t>(i);
            }
            if (surf[ie_].entry->carried && reached >= 0 &&
                std::all_of(surf.begin(), surf.end(), [&](const SurfaceSides& s) {
                    return !s.entry->carried || s.entry->since <= surf[static_cast<size_t>(reached)].entry->t;
                }))
                ie_ = static_cast<size_t>(reached);
            const SlidingStep& entry = *surf[ie_].entry;
            for (auto& s : surf) s.since = s.entry->has_since ? s.entry->since : entry.t;
            std::vector<Matrix> Ms;
            for (const auto& al : configs) Ms.push_back(full_matrix(*al));
            // the state scale vector (absolute tolerance of a numerically integrated segment; python _sliding_segment)
            std::vector<double> scale(N, 1.0), ssv_;
            scales.state_scale_vector(net, ssv_);
            for (int32_t i = 0; i < n && i < static_cast<int32_t>(ssv_.size()); ++i) scale[i] = std::max(ssv_[i], 1e-300);
            SlidingMode mode;
            std::string why;
            if (!mode.init(Ms, C, entry.z, scale, timing.period, why)) {
                sliding.reason = why;
                continue;
            }
            std::vector<double> zs = entry.z;
            mode.project(zs);
            const std::string left_out = broken_constraints(mode, configs, zs.data(), n);
            if (!left_out.empty()) {
                sliding.reason = "the mean motion leaves the constraint on " + left_out + " that one of the alternating "
                                 "configurations sets: a branch (a diode) conducts in part of every switching, which is "
                                 "not integrated as a segment";
                continue;
            }
            if (!mode.attractive(zs.data())) {
                std::vector<double> l(k), gn(k);
                mode.lam(zs.data(), l.data());
                mode.gains(zs.data(), gn.data());
                std::ostringstream os;
                os << "the surfaces are not attractive from both sides (shares [";
                for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::g(l[i], 3);
                os << "], c_i D_i z = [";
                for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::e(gn[i], 3);
                os << "])";
                sliding.reason = os.str();
                continue;
            }
            Matrix Jent;
            const bool withJ = jac;
            if (withJ) {
                // a retained surface has no crossing of its own: the sensitivity of the run, whose part along the
                // switchings is the side the run was left on
                const Matrix S = mode.saltation(zs);
                const Matrix& Jin = entry.has_J ? entry.Jz : Jz;
                Jent = Matrix(N, Jin.cols, 0.0);
                for (int32_t i = 0; i < N; ++i)
                    for (int32_t q = 0; q < N; ++q) {
                        const double siq = S(i, q);
                        if (siq == 0.0) continue;
                        for (int32_t c = 0; c < Jin.cols; ++c) Jent(i, c) += siq * Jin(q, c);
                    }
            }
            // the functions watched along the segment: every guard of the configurations other than the surfaces' pairs,
            // with the event loop's arming; arms: the function one arms, or -1 (python: _sliding_segment)
            std::vector<EventId> pair_ids;
            for (const auto& s : surf) {
                pair_ids.push_back(s.pair.a);
                pair_ids.push_back(s.pair.b);
            }
            auto is_pair = [&](const EventId& e) {
                return std::find(pair_ids.begin(), pair_ids.end(), e) != pair_ids.end();
            };
            const auto& supp_ = lastst.suppress;
            std::vector<std::vector<double>> erows;
            std::vector<double> eoff;
            std::vector<int32_t> arms;
            std::vector<EventId> eown;
            auto watch_function = [&](const std::vector<double>& row, double offset, const EventId& id, int32_t arm = -1) {
                erows.push_back(row);
                eoff.push_back(offset);
                eown.push_back(id);
                arms.push_back(arm);
            };
            std::set<std::pair<std::tuple<int32_t, int32_t, int32_t>, std::vector<double>>> seen;
            for (int32_t b = 0; b < static_cast<int32_t>(configs.size()); ++b) {
                const Alg& al = *configs[b];
                std::vector<double> tol;
                for (size_t r = 0; r < al.ev_id.size(); ++r) {
                    const EventId& e = al.ev_id[r];
                    if (is_pair(e)) continue;
                    std::vector<double> row(al.Cev.row(static_cast<int32_t>(r)), al.Cev.row(static_cast<int32_t>(r)) + N);
                    if (!seen.insert({std::make_tuple(e.kind, e.el, e.sign), row}).second) continue;
                    if (tol.empty()) tol = tolerances(al, zs.data());
                    double g0 = 0.0;
                    for (int32_t j = 0; j < N; ++j) g0 += row[j] * zs[j];
                    std::vector<double> neg(N);
                    for (int32_t j = 0; j < N; ++j) neg[j] = -row[j];
                    if (!(g0 < -tol[r])) {
                        if (supp_.find(e) == supp_.end()) watch_function(neg, UNARMED_THRESHOLD_FACTOR * tol[r], e);
                        watch_function(row, tol[r], e, static_cast<int32_t>(erows.size()) + 1);
                    }
                    watch_function(neg, 0.0, e);
                }
            }
            Matrix E(static_cast<int32_t>(erows.size()), N, 0.0);
            for (size_t r = 0; r < erows.size(); ++r)
                for (int32_t j = 0; j < N; ++j) E(static_cast<int32_t>(r), j) = erows[r][j];
            // the segment from the entry; it replaces the alternation after it and the interval that opened there
            if (run_state.border_log)
                while (!run_state.border_log->empty() &&
                       (run_state.border_log->back().t > entry.t ||
                        (run_state.border_log->back().kind == 0 && run_state.border_log->back().t == entry.t)))
                    run_state.border_log->pop_back();
            for (int32_t q = 0; q < N; ++q) {
                run_state.increments[q] += zs[q] - z[q];
                z[q] = z_start[q] + run_state.increments[q];
            }
            const double t_a = entry.t;
            SlidingMode::Segment seg = mode.propagate(zs, std::max(t_stop_s - t_a, 0.0), E, eoff, arms,
                                                      withJ ? &Jent : nullptr);
            for (int32_t q = 0; q < N; ++q) {
                run_state.increments[q] += seg.z[q] - z[q];
                z[q] = z_start[q] + run_state.increments[q];
            }
            t = t_a + seg.tau;
            if (rec) {
                std::vector<std::pair<std::string, std::string>> names;
                for (const auto& s : surf) {
                    EventId x = s.pair.a, y = s.pair.b;
                    if (std::make_tuple(y.kind, y.el, y.sign) < std::make_tuple(x.kind, x.el, x.sign)) std::swap(x, y);
                    names.push_back({triggers[x.el].name, triggers[y.el].name});
                }
                rec->on_sliding(mode, configs, t_a, t, zs.data(), z.data(), seg.flow, seg.times, names);
            }
            // all sides of a surface that holds stand for the same motion, so the state alone chooses them, and one that
            // returns after a period has the same bits: lam_i = 1 leaves surface i into its side B, a guard goes on from the
            // first sides on which its function rises (it rises along their mean), every other surface is on its side A
            // (python: slide_segment)
            const int32_t left = seg.reason == 1 || seg.reason == 2 ? seg.which : -1;
            int32_t b = seg.reason == 2 ? 1 << left : 0;
            for (int32_t b_ = 0; seg.reason == 3 && b_ < static_cast<int32_t>(configs.size()); ++b_) {
                const Alg& c_ = *configs[static_cast<size_t>(b_)];
                const std::vector<double>& e_ = erows[static_cast<size_t>(seg.which)];
                const auto found = c_.ev_row.find(eown[static_cast<size_t>(seg.which)]);
                if (found == c_.ev_row.end()) continue;
                bool same = true;
                for (int32_t j = 0; j < N && same; ++j) same = c_.Cev(found->second, j) == -e_[static_cast<size_t>(j)];
                double rate = 0.0;
                for (int32_t i = 0; same && i < c_.M_top.rows; ++i)
                    rate -= e_[static_cast<size_t>(i)] * dot_n(N, c_.M_top.row(i), seg.z.data());
                if (rate > 0.0) {
                    b = b_;
                    break;
                }
            }
            key = keys[b];
            gv = gvs[b];
            suppress = supp_;
            for (const auto& e : pair_ids) suppress.erase(e);
            const auto& ax = configs[b];
            const std::vector<double> mean_rate = mode.motion(seg.z.data(), zs.data());
            if (withJ) {
                Jz = std::move(Jent);
                if (seg.reason == 3) {
                    std::vector<double> row = erows[static_cast<size_t>(seg.which)];
                    for (double& x : row) x = -x;
                    leave_mean_motion(run_state, *ax, mean_rate, seg.z.data(), Jz, row);
                } else if (seg.reason == 0) {
                    if (const std::vector<double>* due = due_gradient(t_stop_s)) {
                        for (int32_t i = 0; i < ax->M_top.rows; ++i) {
                            const double jump = mean_rate[static_cast<size_t>(i)] - dot_n(N, ax->M_top.row(i), seg.z.data());
                            for (int32_t c = 0; c < Jz.cols; ++c) Jz(i, c) += jump * (*due)[static_cast<size_t>(c)];
                        }
                    }
                } else if (mode.grip_lost(seg.z.data(), zs.data())) {
                    run_state.jacobian_bad = true;   // the field jumps where the switchings no longer move the surfaces
                }
            }
            std::vector<EventId> below;              // the guards that have been below their band
            for (size_t r = 0; r < seg.armed.size(); ++r)
                if (seg.armed[r]) below.push_back(eown[r]);
            for (const auto& e : below) suppress.erase(e);
            if (seg.reason == 3) below.push_back(eown[static_cast<size_t>(seg.which)]);
            if (!suppress.empty())
                release_turned(suppress, *ax, seg.z.data(), viq_, mean_rate.data());
            interval_state.armed_in.assign(static_cast<size_t>(ax->Cev.rows), 0);
            for (size_t i = 0; i < ax->ev_id.size(); ++i) {
                const EventId& e = ax->ev_id[i];
                // the end of the interval (a scheduled instant): every surface's guards armed, judged at the instant
                // by the field after it (python: slide_segment)
                if (seg.reason == 0)
                    for (const auto& s : surf)
                        if (s.pair.has(e)) interval_state.armed_in[i] = 1;
                if (left >= 0 && surf[left].pair.has(e)) interval_state.armed_in[i] = 1;
                if (std::find(below.begin(), below.end(), e) != below.end()) interval_state.armed_in[i] = 1;
            }
            interval_state.has_armed_in = true;
            scales.update(net, z.data());
            std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>> keep;
            std::vector<SlidingGroup> pairs;
            for (int32_t i = 0; i < k; ++i) {
                pairs.push_back(surf[i].pair);
                if (i == left) continue;
                auto st = std::make_shared<SlidingStep>(*surf[i].last);
                st->has_since = true;
                st->since = surf[i].since;
                keep.push_back({surf[i].pair, std::move(st)});
            }
            sliding.carry(keep, pairs, t, z, mean_rate, key, gv);
            if (seg.reason == 3) exit_guard = eown[static_cast<size_t>(seg.which)];
            return true;
        }
        return false;
    };
    // the ready surface with every other surface that chatters in the same stretch, then alone (python: enter_sliding)
    auto enter_sliding = [&](double t_stop_s, const std::vector<double>& sc_) -> bool {
        const auto found = sliding.surfaces(sc_, n);
        std::vector<std::vector<SlidingWatch::Surface>> sets{found};
        if (found.size() > 1) sets.push_back({found[0]});
        const std::shared_ptr<SlidingStep> last_step = sliding.last;
        return slide_on(sets, *last_step, t_stop_s);
    };
    // the segment that goes on after an event at the end of one, on the surfaces it left held.  What the switching of a
    // surface changes is read by firing the trigger of its pair whose gate does not hold the trigger's value yet: the logic
    // network settles and the configuration is resolved at the state, which does not move.  False where a surface is not on
    // zero any more, where its switching changes nothing, starts a delayed action or clocks a register, or where no segment
    // is formed: the alternation of the comparators then decides (python: resume_sliding)
    auto resume_sliding = [&](const std::vector<std::pair<SlidingGroup, double>>& held, double t_stop_s) -> bool {
        const auto a = cache.lookup(key);
        SlidingStep now;
        now.key_before = now.key_after = key;
        now.gv_before = now.gv = gv;
        now.suppress = suppress;
        now.z = z;
        now.t = t;
        now.has_J = jac;
        if (jac) now.Jz = Jz;
        std::vector<SlidingWatch::Surface> cand;
        for (const auto& [pair, since] : held) {
            std::array<EventId, 2> ids{pair.a, pair.b};
            if (std::make_tuple(ids[1].kind, ids[1].el, ids[1].sign) < std::make_tuple(ids[0].kind, ids[0].el, ids[0].sign))
                std::swap(ids[0], ids[1]);
            const EventId* fires = nullptr;
            for (const EventId& e : ids)
                if (!fires && gv[triggers[e.el].gate] != triggers[e.el].value) fires = &e;
            if (!fires || triggers[fires->el].delay > 0.0 || !SlidingWatch::on_surface(pair, *a, z.data(), viq_)) return false;
            auto step = std::make_shared<SlidingStep>(now);
            step->gv[triggers[fires->el].gate] = triggers[fires->el].value;
            std::vector<int32_t> clocked_blocks;
            try {
                if (disc) {
                    std::vector<PendingAction> waiting = pending;
                    std::vector<std::pair<double, double>> log;
                    std::vector<std::pair<double, PendingAction>> cancelled;
                    disc->settle(t, gv, step->gv, waiting, log, nullptr, clocked_blocks, cancelled);
                    if (waiting.size() != pending.size()) return false;
                }
                step->key_after = resolve_configuration(net, cache, interval_state.resolution, tol_t, viq_, z.data(),
                                                        make_scheduled_key(net, key, step->gv.data()));
            } catch (const PwlException&) {
                return false;
            }
            for (size_t i = 0; i < key.size(); ++i)
                if (key[i] != step->key_after[i])
                    step->flip.k.push_back({static_cast<int32_t>(i), key[i], step->key_after[i]});
            for (size_t i = 0; i < gv.size(); ++i)
                if (gv[i] != step->gv[i]) step->flip.g.push_back({static_cast<int32_t>(i), gv[i], step->gv[i]});
            if (!clocked_blocks.empty() || step->flip.empty()) return false;
            step->has_id = true;
            step->id = *fires;
            step->has_since = true;
            step->since = since;
            cand.push_back({pair, step, step});
        }
        return slide_on({cand}, now, t_stop_s);
    };
    auto cluster_kind = [&](double t_now) -> std::string {
        std::ostringstream os;
        if (n_times <= 1) {
            os << " -- all at the same time t: the configurations cycle at one instant (the resolution at that "
                  "instant does not settle)";
        } else {
            os << " -- " << n_times << " distinct event times over " << pyfmt::g(t_now - t_first, 4)
               << " s, each within 4 x the event tolerance (" << pyfmt::g(4.0 * tol_t, 4)
               << " s) of the previous one: events accumulating at advancing times (sliding along a guard or "
                  "Zeno-like), not a cycle at a single instant";
        }
        return os.str();
    };

    bool has_sec_hit = false;
    std::pair<int32_t, int32_t> sec_hit{-1, -1};
    double stiff = 0.0;
    double error_rate = 0.0;   // largest rounding rate of the configurations propagated (python: run_core error_rate)
    int32_t nhit = 0;
    ++stats.n_runs;

    IntegratorWorkspace ws;
    std::vector<double> dz, unresolved_f, interval_z;
    EventCrossing ev;
    std::vector<int32_t> path_dummy;
    std::vector<int32_t> unresolved_idx;

    auto recent_summary = [&]() -> std::string {
        std::ostringstream os;
        os << "[";
        size_t start_i = (recent.size() > 6) ? (recent.size() - 6) : 0;
        for (size_t i = start_i; i < recent.size(); ++i) {
            if (i > start_i) os << ", ";
            os << "[";
            for (size_t j = 0; j < recent[i].size(); ++j) {
                if (j > 0) os << ", ";
                os << "('" << recent[i][j].first << "', '" << recent[i][j].second << "')";
            }
            os << "]";
        }
        os << "]";
        return os.str();
    };

    std::vector<ConfigKey> pattern;
    int32_t idle = 0;            // rounds of the loop since the time moved on that were no event
    // the changes scheduled at the end of the run (gate edges, source knots, delayed actions) are the start of the next
    // one, whatever the rounding of the two times (python: run_core)
    const double t_own = section >= 0 ? t1 : t1 - BOUNDARY_RTOL * timing.period;
    while (true) {
        double t_stop = t1;
        if (ie < edges.size() && edges[ie].t < t_stop) t_stop = edges[ie].t;
        if (!pending.empty() && pending.front().t < std::min(t_stop, t_own)) t_stop = std::max(pending.front().t, t);
        if (has_src) {
            const double ts_ = src.next_time();
            if (ts_ < std::min(t_stop, t_own) && (t_stop == t1 || ts_ < t_stop - tol_t)) t_stop = std::max(ts_, t);
        }

        std::shared_ptr<const Alg> a;
        {
            timers::Scoped tm_lk(timers::CFG_LOOKUP);
            a = cache.lookup(key);
        }
        auto d = cache.dynamics(a);
        stiff = std::max(stiff, d->error);
        error_rate = std::max(error_rate, d->precise_M ? d->error / d->h : MACHINE_EPSILON * d->rho);

        if (rec && opts.rec_steps_max > 0 && a->Cev.rows > 0) {
            double t_cap = t + static_cast<double>(opts.rec_steps_max) * d->h;
            if (t_cap < t_stop) t_stop = t_cap;
        }

        release_turned(suppress, *a, z.data(), viq_);

        if (!net.seg.empty()) {
            // the held values of the configuration's modes (segments.hpp anchor_modes): the increment carries the move
            // and the constraints of the configuration follow it (a capacitor on a block output)
            std::vector<double> za = z;
            if (anchor_modes(net, *a, za, jac ? &Jz : nullptr)) {
                for (int32_t c = 0; c < N; ++c) run_state.increments[c] += za[c] - z[c];
                z = std::move(za);
                project_state(net, opts, scales, interval_state, run_state, stats, *a, z.data(), jac ? &Jz : nullptr,
                              false, t);
            }
        }
        // the guard on whose zero the segment before ended is the event there (python: located_event)
        bool located = false;
        if (exit_guard) {
            const auto row = a->ev_row.find(*exit_guard);
            exit_guard.reset();
            if (row != a->ev_row.end()) {
                located = true;
                const int32_t nr = a->Cev.rows;
                ev = EventCrossing();
                ev.z = ev.zlo = z;
                ev.dz.assign(static_cast<size_t>(N), 0.0);
                ev.crossed.assign(static_cast<size_t>(nr), 0);
                ev.crossed[static_cast<size_t>(row->second)] = 1;
                ev.armed = opening_arming(*a, z.data(), interval_state.has_armed_in ? &interval_state.armed_in : nullptr, viq_);
                ev.armed[static_cast<size_t>(row->second)] = 1;
                interval_state.armed_at_end = ev.armed;
                interval_state.has_armed_end = true;
                interval_state.has_armed_in = false;
                interval_state.precise_endpoint.clear();
                interval_state.rounded_endpoint.clear();
            }
        }
        if (run_state.border_log && jac && !located) {
            // the border test's record (python run_core blog): the interval's configuration, start, sensitivity and
            // the absolute floor of its guards' event tolerances
            RunState::BorderEntry be;
            be.kind = 0;
            be.a = a;
            be.t = t;
            be.z = z;
            be.Jz = Jz;
            be.floor.resize(static_cast<size_t>(a->Cev.rows));
            for (int32_t i = 0; i < a->Cev.rows; ++i)
                be.floor[i] = scales.has_viq ? CIRCUIT_SCALE_FLOOR * scales.viq[a->ev_sk[i]] : 0.0;
            run_state.border_log->push_back(std::move(be));
        }
        // the grid of the interval: the base grid, or from the time the oscillatory modes that set the base step have
        // decayed below the guards' event tolerances the grid of 2^j base steps (choose_stride; python: run_core).  A
        // recorded interval on two grids is one piece (its base part continued on the coarse grid).
        std::shared_ptr<const Dyn> d_next;
        const std::shared_ptr<const Dyn> d_base = d;   // the parent of a coarse grid, held while it steps
        double t_part = t_stop;
        if (!located && !d->extended && !d->precise_M && a->Cev.rows > 0 && t_stop - t > 2.0 * d->h &&
            (t_stop - t) / d->h > tier_cost_steps(n, N, a->Cev.rows)) {
            const StepTiers& tt = cache.step_tiers(*a, *d);
            if (tt.K > 0) {
                const int32_t nev_a = a->Cev.rows;
                std::vector<double> Sz(static_cast<size_t>(nev_a)), fl, kn, tol(static_cast<size_t>(nev_a));
                for (int32_t i = 0; i < nev_a; ++i) Sz[static_cast<size_t>(i)] = abs_dot_n(N, a->Cabs.row(i), z.data());
                guard_tolerances(scales, *a, Sz.data(), fl, kn, tol.data());
                const auto [s_split, j, table_error] = choose_stride(tt, *a, *d, z.data(), tol.data(), t_stop - t);
                if (j > 0) {
                    if (s_split > 0.0) timers::count(timers::PI_SPLIT_STEPS, std::llround(s_split / d->h));
                    auto coarse = d->stride(j, table_error);
                    stiff = std::max(stiff, coarse->error);
                    if (s_split > 0.0) {
                        // the base part a whole number of base steps: its end rounded up so that no remainder of
                        // nearly a step is left to the dyadic levels
                        t_part = t + s_split;
                        while (t_part - t < s_split) t_part = std::nextafter(t_part, INF);
                        d_next = std::move(coarse);
                    } else {
                        d = std::move(coarse);
                    }
                }
            }
        }
        bool ev_hit = located;
        const double t_open = t;
        while (!located) {
            const auto propagate = d->extended ? propagate_interval<true> : propagate_interval<false>;
            const auto [t_next, hit] = propagate(
                net, triggers, opts, tol_t, scales, interval_state, stats, ws,
                a, d, d_base, t, z, interval_z, t_part, jac ? &Jz : nullptr, rec,
                suppress.empty() ? nullptr : &suppress, dz, ev, path_dummy);
            ev_hit = hit;
            z.swap(interval_z);  // retain the interval start for unresolved contacts
            // switching pattern: configurations with a dwell (not the passage of a cascade at one instant)
            if (t_next > t && (pattern.empty() || !(pattern.back() == key))) pattern.push_back(key);
            t = t_next;
            if (interval_state.precise_endpoint.empty()) {
                for (int32_t c = 0; c < N; ++c) {
                    run_state.increments[c] += dz[c];
                    z[c] = z_start[c] + run_state.increments[c];
                }
            } else {
                // the increment from the run's start state, read from the pair endpoint before rounding
                const auto& endpoint = interval_state.precise_endpoint;
                for (int32_t c = 0; c < N; ++c) {
                    const DD diff = two_sum(endpoint.hi[c], -z_start[c]);
                    run_state.increments[c] = diff.hi + (diff.lo + endpoint.lo[c]);
                }
            }
            scales.update(net, z.data());

            if (!suppress.empty() && interval_state.has_armed_end) {
                std::vector<EventId> to_rm;
                for (const auto& f_ : suppress) {
                    auto it = a->ev_row.find(f_);
                    if (it != a->ev_row.end() && interval_state.armed_at_end[it->second]) {
                        to_rm.push_back(f_);
                    }
                }
                for (const auto& f_ : to_rm) suppress.erase(f_);
                release_turned(suppress, *a, z.data(), viq_);
            }
            if (ev_hit || !d_next || t < t_part) break;
            // the same flow continues on the coarser grid with the arming at the end of the base grid
            interval_state.armed_in = interval_state.armed_at_end;
            interval_state.has_armed_in = interval_state.has_armed_end;
            interval_state.continued = true;
            d = std::move(d_next);
            d_next.reset();
            t_part = t_stop;
        }

        if (ev_hit && !located) {
            double lim = std::min(d->h, t_stop - t);
            std::vector<double> ssv;
            scales.state_scale_vector(net, ssv);
            if (!ev.precise_z.empty()) {
                precise_contacts(precise_flow_of(net, *a, *d, triggers), ev, lim, unresolved_idx);
            } else {
                unresolved_contacts(*a, ev, interval_z.data(), lim, unresolved_idx, &ssv, d->precise_M.get());
            }
            for (int32_t contact : unresolved_idx) {
                ev.crossed[contact] = 0;
                suppress.insert(a->ev_id[contact]);
                if (run_state.border_log && jac) {
                    // a tangent contact of a guard with zero: a border of the period map at the orbit
                    RunState::BorderEntry be;
                    be.kind = 2;
                    be.a = a;
                    be.t = t;
                    be.z = z;
                    be.Jz = Jz;
                    be.rows = {contact};
                    run_state.border_log->push_back(std::move(be));
                }
            }
            bool any_crossed = false;
            for (uint8_t c : ev.crossed) if (c) { any_crossed = true; break; }
            if (!any_crossed && t < t_stop) {
                idle = t == t_open ? idle + 1 : 0;
                if (idle > opts.max_cascade)
                    throw PwlException(PWL_ERR_CHATTERING, "the run does not leave t = " + pyfmt::g(t, 12) + " s: the search of " +
                                                               net.describe_key(key) + " finds no crossing guard again and again");
                continue;
            }
            if (!any_crossed) ev_hit = false;
        }
        if (ev_hit && t_stop < t1 && t_stop - t <= tol_t) {
            // a guard that reaches zero at a scheduled instant whose changes jump z (a source step, a register
            // write) is judged across that instant, from its left limit to its right limit, not as a state event
            // before it (python: integrate.instant_jumps)
            bool jumps = has_src && src.jump_due(t_stop);
            if (!jumps && disc && !disc->blocks.empty()) {
                std::vector<int32_t> gv_after = gv;
                for (size_t k = ie; k < edges.size() && edges[k].t <= t_stop + tol_t; ++k) {
                    for (const auto& [gi, val] : edges[k].updates) gv_after[gi] = val;
                }
                for (const auto& pa : pending) {
                    if (pa.t > t_stop + tol_t) break;
                    gv_after[pa.gate] = pa.value;
                }
                std::vector<int32_t> cl;
                disc->clocked_blocks(gv, gv_after, cl);
                jumps = !cl.empty();
            }
            if (jumps) ev_hit = false;
        }

        if (ev_hit && t == t1 && section < 0 && !timing.edges_at(t).empty()) {
            // At a scheduled boundary the opening configuration resolves the passive diodes.
            bool passive = true;
            for (size_t i = 0; i < ev.crossed.size(); ++i) {
                if (ev.crossed[i] && a->ev_kind[i] != EV_DON && a->ev_kind[i] != EV_DOFF) passive = false;
            }
            if (passive) ev_hit = false;
        }
        if (ev_hit) {
            timers::Scoped tm_bk(timers::EV_BOOK);
            ++n_ev;
            // the state before the event's transition (a sliding segment starts at the first crossing of an
            // alternation, with the sensitivity before it)
            const ConfigKey key_pre = key;
            const std::vector<double> z_pre = z;
            const double t_pre = t;
            const bool has_J_pre = jac;
            Matrix Jz_pre;
            if (jac) Jz_pre = Jz;
            if (run_state.border_log && jac) {
                RunState::BorderEntry be;
                be.kind = 1;
                be.a = a;
                be.t = t;
                be.z = z;
                be.Jz = Jz;
                for (int32_t i_ = 0; i_ < static_cast<int32_t>(ev.crossed.size()); ++i_)
                    if (ev.crossed[i_]) be.rows.push_back(i_);
                run_state.border_log->push_back(std::move(be));
            }
            if (t - t_last <= 4.0 * tol_t) {
                ++same;
                if (t != t_last) ++n_times;
            } else {
                same = 0;
                rep = 0;
                visited.clear();
                recent.clear();
                t_first = t;
                n_times = 1;
            }
            t_last = t;

            std::vector<int32_t> idx;
            std::vector<std::pair<std::string, std::string>> step_labels;
            for (int32_t i_ = 0; i_ < static_cast<int32_t>(ev.crossed.size()); ++i_) {
                if (!ev.crossed[i_]) continue;
                idx.push_back(i_);
                int32_t kd = a->ev_kind[i_];
                int32_t el = a->ev_el[i_];
                if (kd == EV_IRR || kd == EV_TRIG) suppress.insert(a->ev_id[i_]);
                std::pair<std::string, std::string> lbl{event_kind_name(kd), event_element_name(net, triggers, kd, el)};
                step_labels.push_back(lbl);
                if (ev_first.find(lbl) == ev_first.end()) {
                    const int64_t order = static_cast<int64_t>(ev_first.size());
                    ev_first.emplace(lbl, order);
                }
                ++ev_count[lbl];
            }
            // the stillness of an alternation is judged on the states the switching drives, each against its state
            // scale; the generator states of the time sources move with time alone (scale 0: not judged)
            scales.state_scale_vector(net, sc_sl);
            for (int32_t i_ = 0; i_ < n; ++i_)
                if (net.x_kind_code[i_] == 6) sc_sl[i_] = 0.0;
            recent.push_back(std::move(step_labels));

            if (static_cast<double>(n_ev) > ev_lim) {
                std::vector<std::pair<std::pair<std::string, std::string>, int64_t>> top(ev_count.begin(), ev_count.end());
                std::sort(top.begin(), top.end(), [&](const auto& x, const auto& y) {
                    if (x.second != y.second) return x.second > y.second;
                    return ev_first.at(x.first) < ev_first.at(y.first);
                });
                if (top.size() > 6) top.resize(6);
                std::ostringstream os, tjson;
                os << "event density: more than " << static_cast<int64_t>(ev_lim) << " state events in "
                   << pyfmt::g(n_per_run, 3) << " period(s) of the run (" << pyfmt::g(t0) << ", " << pyfmt::g(t1)
                   << ") (limit max_events_period = " << opts.max_events_period << " per period); most frequent: ";
                tjson << "[";
                for (size_t i = 0; i < top.size(); ++i) {
                    if (i > 0) { os << ", "; tjson << ","; }
                    os << top[i].first.first << " " << top[i].first.second << " x" << top[i].second;
                    tjson << "[\"" << top[i].first.first << "\",\"" << top[i].first.second << "\"," << top[i].second << "]";
                }
                tjson << "]";
                // the typical cause by the kind of the most frequent events (python: integrate.density_cause)
                if (!top.empty() && top[0].first.first == event_kind_name(EV_TRIG))
                    os << ".  Typical cause: a comparator loop that reverses its own input far faster than the period "
                          "-- the relay cycle of a hysteresis band or a delay too narrow for the event budget (thousands "
                          "of reversals per period).  As the band and the delay go to 0 the cycle converges to the "
                          "Filippov sliding motion, with an error of the order of the band; a comparator without delay "
                          "whose hysteresis lies below the unarmed band of its guard (UNARMED_THRESHOLD_FACTOR x its "
                          "event tolerance) is integrated as that sliding motion: set the hysteresis to 0 for the "
                          "sliding limit, widen the hysteresis or give the comparator its delay for a resolved cycle, "
                          "or raise Simulator.max_events_period / PWLSIM_MAX_EVENTS_PERIOD knowingly";
                else
                    os << ".  Typical cause: an undamped high-Q LC loop (e.g. a commutation-loop inductance damped "
                          "only by a diode) whose ringing crosses PWL capacitance-table breakpoints (C_oss / C_j) "
                          "again and again: add the loop damping (resistance in parallel with the loop inductance), "
                          "use fewer table segments, or raise Simulator.max_events_period / PWLSIM_MAX_EVENTS_PERIOD "
                          "knowingly";
                if (!sliding.reason.empty())
                    os << ".  An alternation of comparators did not become a sliding segment: " << sliding.reason;
                ErrorInfo err;
                err.status = PWL_ERR_EVENT_DENSITY;
                err.message = os.str();
                err.ev_count = static_cast<int32_t>(n_ev);
                err.periods = n_per_run;
                err.ev_limit = opts.max_events_period;
                err.top_json = tjson.str();
                if (run_state.busy) {
                    run_state.density_abort = err;
                    run_state.has_density_abort = true;
                }
                throw PwlException(std::move(err));
            }
            if (same > opts.max_cascade) {
                std::ostringstream os;
                os << "chattering at t = " << pyfmt::g(t, 12) << " s: " << same << " events at one instant "
                   << "(cascade limit max_cascade), last ones " << recent_summary()
                   << " [" << net.describe_key(key) << "]" << cluster_kind(t);
                throw PwlException(PWL_ERR_CHATTERING, os.str());
            }
            if (n_ev > opts.max_events) {
                std::ostringstream os;
                os << "more than " << opts.max_events << " events in (" << pyfmt::g(t0) << ", " << pyfmt::g(t1) << ")";
                throw PwlException(PWL_ERR_CHATTERING, os.str());
            }

            // a state event at a source corner (a knot due within tol_t whose re-anchoring leaves every guard value
            // of the configuration unchanged to rounding: the source law's derivative changes, its value does not): the
            // generators take their right-limit law first, so that the derivative ladder of the instantaneous solver
            // decides the configuration with the law that follows the corner.  A value step keeps its order (the
            // source event follows with its projection and trigger jump crossing).  python: integrate.run_core
            if (has_src && srcs && src.next_time() <= t + tol_t) {
                std::vector<double> zr = z;
                srcs->anchor_into(zr.data(), t, tol_t);
                if (zr != z) {
                    bool corner = true;
                    for (int32_t i = 0; i < a->Cev.rows && corner; ++i) {
                        double dg = 0.0, sc = 0.0;
                        const double* c = a->Cev.row(i);
                        for (int32_t q = 0; q < N; ++q) {
                            dg += c[q] * (zr[q] - z[q]);
                            sc += std::abs(c[q]) * std::abs(z[q]);
                        }
                        if (std::abs(dg) > 1e-12 * sc) corner = false;
                    }
                    if (corner) {
                        // the pair endpoint of a precise interval takes the re-anchored generator states too (exact
                        // binary64 values), so that the decision and the next interval start from it
                        const bool pair = !interval_state.precise_endpoint.empty() && interval_state.rounded_endpoint == z;
                        for (const auto& g : srcs->gens) {
                            for (int32_t i = 0; i < g.dim; ++i) {
                                const int32_t q = g.offset + i;
                                z[q] = zr[q];
                                run_state.increments[q] = z[q] - z_start[q];
                                if (pair) {
                                    interval_state.precise_endpoint.hi[q] = z[q];
                                    interval_state.precise_endpoint.lo[q] = 0.0;
                                    interval_state.rounded_endpoint[q] = z[q];
                                }
                            }
                        }
                    }
                }
            }

            // apply_state_actions
            ConfigKey newkey = key;
            std::vector<int32_t> gv_old = gv;
            std::vector<std::pair<int32_t, int32_t>> trig;
            for (int32_t e_i : idx) {
                int32_t kd = a->ev_kind[e_i];
                int32_t el = a->ev_el[e_i];
                if (kd == EV_DON) newkey.vals[net.nsw + el] = 1;
                else if (kd == EV_DOFF || kd == EV_QOFF) newkey.vals[net.nsw + el] = 0;
                else if (kd == EV_CQUP) newkey.vals[net.nsw + net.nd + el] += 1;
                else if (kd == EV_CQDN) newkey.vals[net.nsw + net.nd + el] -= 1;
                else if (is_mode_event(kd)) newkey.vals[net.moff() + el] = mode_target(a->ev_id[e_i]);
                else if (kd == EV_TRIG) trig.emplace_back(e_i, el);
            }

            for (const auto& [e_i, ti] : trig) {
                const auto& tr = triggers[ti];
                bool is_sec = (section >= 0 && ti == section && t > t0);
                if (is_sec) {
                    ++nhit;
                    if (nhit < nsec) is_sec = false;
                }
                if (tr.delay > 0.0) {
                    PendingAction pa{t + tr.delay, tr.gate, tr.value, false, {}};
                    if (jac) {
                        std::vector<double> f_tmp(n, 0.0);
                        if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_tmp.data());
                        const double* crow = a->Cev.row(e_i);
                        double den = dot_n(n, crow, f_tmp.data());
                        if (den != 0.0) {
                            pa.has_dtdx = true;
                            pa.dtdx.assign(Jz.cols, 0.0);
                            bl.gemv(true, N, Jz.cols, -1.0 / den, Jz.ptr(), crow, 0.0, pa.dtdx.data());
                        } else {
                            run_state.jacobian_bad = true;
                        }
                    }
                    pending.push_back(std::move(pa));
                    std::stable_sort(pending.begin(), pending.end(),
                                     [](const PendingAction& p1, const PendingAction& p2) { return p1.t < p2.t; });
                    dlog.emplace_back(t, t + tr.delay);
                } else if (!is_sec) {
                    gv[tr.gate] = tr.value;
                }
                if (is_sec) {
                    has_sec_hit = true;
                    sec_hit = {e_i, ti};
                }
            }

            if (has_sec_hit) {
                if (jac) {
                    const double* crow = a->Cev.row(sec_hit.first);
                    std::vector<double> f_tmp(n, 0.0);
                    if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_tmp.data());
                    double den = dot_n(n, crow, f_tmp.data());
                    if (den != 0.0) {
                        std::vector<double> dT(Jz.cols, 0.0);
                        bl.gemv(true, N, Jz.cols, -1.0 / den, Jz.ptr(), crow, 0.0, dT.data());
                        for (int32_t i = 0; i < n; ++i) {
                            double fi = f_tmp[i];
                            double* jp = Jz.row(i);
                            for (int32_t c = 0; c < Jz.cols; ++c) jp[c] += fi * dT[c];
                        }
                        for (auto& pa : pending) {
                            if (pa.has_dtdx) {
                                for (int32_t c = 0; c < Jz.cols && c < static_cast<int32_t>(pa.dtdx.size()); ++c) {
                                    pa.dtdx[c] -= dT[c];
                                }
                            }
                        }
                    } else {
                        run_state.jacobian_bad = true;
                    }
                }
                const auto& tr_sec = triggers[sec_hit.second];
                if (tr_sec.delay <= 0.0) {
                    // the section's own action belongs to the section instant: its gate write and, with a discrete
                    // layer, the settlement of the logic network and the register writes it clocks (an integrator
                    // reset by the section comparator); the projected state carries the section's time dependence,
                    // so the writes and the actions they schedule have no further time gradient (python:
                    // integrate.run_core)
                    std::vector<int32_t> gv_sec = gv;
                    gv[tr_sec.gate] = tr_sec.value;
                    if (disc) {
                        std::vector<double> zg(jac ? static_cast<size_t>(Jz.cols) : 0, 0.0);
                        disc->settle(t, gv_sec, gv, pending, dlog, jac ? &zg : nullptr, clocked, withdrawn);
                        if (!clocked.empty()) {
                            key = flush(t, std::move(key), jac ? &Jz : nullptr, rec, nullptr, nullptr);
                        }
                    }
                }
                break;
            }

            // the edges and delayed actions of this instant (due up to t + tol_t)
            std::vector<WriteItem> writes;
            if ((ie < edges.size() && edges[ie].t <= t + tol_t) ||
                (!pending.empty() && pending.front().t <= t + tol_t)) {
                std::vector<int32_t> gv_state = gv;
                std::vector<double> zeros_g(jac ? Jz.cols : 0, 0.0);
                while (ie < edges.size() && edges[ie].t <= t + tol_t) {
                    for (const auto& [gi, val] : edges[ie].updates) {
                        gv[gi] = val;
                        writes.push_back(WriteItem{gi, val, jac, zeros_g});
                    }
                    ++ie;
                }
                while (!pending.empty() && pending.front().t <= t + tol_t) {
                    PendingAction pa = std::move(pending.front());
                    pending.erase(pending.begin());
                    gv[pa.gate] = pa.value;
                    writes.push_back(WriteItem{pa.gate, pa.value, pa.has_dtdx, pa.dtdx});
                    if (!pa.has_dtdx && jac) run_state.jacobian_bad = true;
                }
                writes = effective_writes(writes, gv_state);
            }
            bool joint = !writes.empty();
            // the logic network at the event instant; its delayed outputs carry the event's time gradient
            // (python: integrate.run_core, event_time_gradient)
            std::vector<double> dtau_ev;
            bool has_dtau_ev = false;
            if (disc) {
                if (jac) {
                    std::vector<int32_t> cand;
                    for (int32_t i_ : idx) if (a->ev_kind[i_] != EV_IRR) cand.push_back(i_);
                    if (cand.empty()) cand = idx;
                    if (!cand.empty()) {
                        int32_t best = cand[0];
                        double best_s = INF;
                        for (int32_t i_ : cand) {
                            const double gl = dot_n(N, a->Cev.row(i_), ev.zlo.data());
                            const double gh = dot_n(N, a->Cev.row(i_), z.data());
                            const double fr = (gh - gl > 0.0) ? (-gl / (gh - gl)) : 1.0;
                            if (fr < best_s) { best_s = fr; best = i_; }
                        }
                        std::vector<double> f_tmp(n, 0.0);
                        if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_tmp.data());
                        const double* crow = a->Cev.row(best);
                        const double den = dot_n(n, crow, f_tmp.data());
                        if (den != 0.0) {
                            dtau_ev.assign(Jz.cols, 0.0);
                            bl.gemv(true, N, Jz.cols, -1.0 / den, Jz.ptr(), crow, 0.0, dtau_ev.data());
                            has_dtau_ev = true;
                        }
                    }
                }
                disc->settle(t, gv_old, gv, pending, dlog, has_dtau_ev ? &dtau_ev : nullptr, clocked, withdrawn);
            }

            {
                const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
                ConfigKey key_new;
                {
                    // the event bracket widens the jump allowance of the configurations the solver may enter (the
                    // allowance of the strict projection below)
                    interval_state.has_bracket = true;
                    interval_state.bracket_lo = ev.zlo;
                    interval_state.bracket_hi = z;
                    struct ClearBr0 {
                        bool& hb;
                        ~ClearBr0() { hb = false; }
                    } clr0{interval_state.has_bracket};
                    LeftRounding left0(interval_state.left_rounding, a->cons.rounding);
                    timers::Scoped tm_rs(timers::EV_RESOLVE);
                    auto scheduled = make_scheduled_key(net, newkey, gv.data());
                    if (!ev.precise_z.empty() && ev.z == z) {
                        auto resolution = interval_state.resolution;
                        std::vector<int32_t> root_diodes;
                        for (int32_t row : idx) {
                            if (a->ev_kind[row] == EV_DON || a->ev_kind[row] == EV_DOFF)
                                root_diodes.push_back(a->ev_el[row]);
                        }
                        resolution.precise_z = &ev.precise_z;
                        resolution.precise_crossing = true;
                        resolution.root_diodes = &root_diodes;
                        if (idx.size() == 1 && idx.front() == ev.bracketed_guard && root_diodes.size() == 1)
                            resolution.contact_key = &a->key;
                        key_new = resolve_configuration(net, cache, resolution, tol_t, viq, z.data(), scheduled);
                    } else if (!ev.field_z.empty()) {
                        // the Lie fields of the crossing's stiff candidates on the pair state of the crossing
                        auto resolution = interval_state.resolution;
                        resolution.field_z = &ev.field_z;
                        key_new = resolve_configuration(net, cache, resolution, tol_t, viq, z.data(), scheduled);
                    } else {
                        key_new = resolve_configuration(net, cache, interval_state.resolution, tol_t, viq, z.data(),
                                                        scheduled);
                    }
                }

                std::vector<uint8_t> armed_post(ev.armed.size());
                for (size_t i = 0; i < ev.armed.size(); ++i) {
                    armed_post[i] = (ev.armed[i] && !ev.crossed[i]) ? 1 : 0;
                }
                timers::Scoped tm_se(timers::EV_SETTLE);
                interval_state.has_bracket = true;
                interval_state.bracket_lo = ev.zlo;
                interval_state.bracket_hi = z;
                auto [settled_k, sensed, armed_event] = [&]() {
                    struct ClearBr1 {
                        bool& hb;
                        ~ClearBr1() { hb = false; }
                    } clr1{interval_state.has_bracket};
                    LeftRounding left1(interval_state.left_rounding, a->cons.rounding);
                    return settle_sensed_gates(net, cache, interval_state.resolution, tol_t, scales, a, key_new, gv,
                                               z.data(), t, triggers, pending, dlog, &armed_post, nullptr, nullptr,
                                               hook_ptr, nullptr, &gv_old);
                }();
                key_new = std::move(settled_k);

                if (jac) {
                    for (const auto& sid : sensed) {
                        if (triggers[sid.el].delay > 0.0) { run_state.jacobian_bad = true; break; }
                    }
                }

                if (jac && key_new != key &&
                    (joint || !field_continuous(n, N, a->M_top, cache.lookup(key_new)->M_top, z.data()))) {
                    std::vector<int32_t> cand, at_root;
                    for (int32_t i_ : idx) {
                        if (a->ev_kind[i_] != EV_IRR) cand.push_back(i_);
                    }
                    double unc_scale = 4.0 * static_cast<double>(N) * MACHINE_EPSILON;
                    for (int32_t i_ : cand) {
                        double val = dot_n(N, a->Cev.row(i_), ev.z.data());
                        double sc = abs_dot_n(N, a->Cabs.row(i_), ev.z.data());
                        if (val >= -unc_scale * sc) at_root.push_back(i_);
                    }
                    if (!at_root.empty()) cand.swap(at_root);

                    std::vector<double> f_old(n, 0.0);
                    if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_old.data());

                    if (cand.size() > 1) {
                        std::vector<double> frac(cand.size());
                        for (size_t k_ = 0; k_ < cand.size(); ++k_) {
                            int32_t i_ = cand[k_];
                            double gl = dot_n(N, a->Cev.row(i_), ev.zlo.data());
                            double gh = dot_n(N, a->Cev.row(i_), z.data());
                            frac[k_] = (gh - gl > 0.0) ? (-gl / (gh - gl)) : 1.0;
                        }
                        std::vector<size_t> ord(cand.size());
                        std::iota(ord.begin(), ord.end(), 0);
                        std::stable_sort(ord.begin(), ord.end(),
                                         [&](size_t p, size_t q) { return frac[p] < frac[q]; });
                        std::vector<int32_t> sorted_c(cand.size());
                        for (size_t k_ = 0; k_ < cand.size(); ++k_) sorted_c[k_] = cand[ord[k_]];
                        cand.swap(sorted_c);
                    }

                    struct Group {
                        std::vector<double> timing;
                        std::vector<int32_t> members;
                    };
                    std::vector<Group> groups;
                    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
                    for (int32_t i_ : cand) {
                        const double* rowp = a->Cev.row(i_);
                        const double* arowp = a->Cabs.row(i_);
                        double den = dot_n(n, rowp, f_old.data());
                        double dscale = abs_dot_n(n, arowp, f_old.data());
                        if (std::abs(den) <= 1e-12 * dscale) {
                            run_state.jacobian_bad = true;
                            continue;
                        }
                        std::vector<double> tg(Jz.cols);
                        bl.gemv(true, N, Jz.cols, 1.0 / den, Jz.ptr(), rowp, 0.0, tg.data());
                        bool matched = false;
                        for (auto& g : groups) {
                            bool eq = true;
                            for (int32_t c = 0; c < Jz.cols; ++c) {
                                double sc = std::max(std::abs(tg[c]), std::abs(g.timing[c]));
                                if (std::abs(tg[c] - g.timing[c]) > sqrt_eps * sc) { eq = false; break; }
                            }
                            if (eq) { g.members.push_back(i_); matched = true; break; }
                        }
                        if (!matched) groups.push_back(Group{std::move(tg), {i_}});
                    }

                    // the crossings of one time are one group; a fixed time has the gradient zero.  Two times are one where
                    // their gradients agree to sqrt(eps), or differ by a shift that, for a change of the start state by its
                    // scale (of a pending time by its own shift), moves the states at their largest rates by less than
                    // their rounding (python: integrate.join_equal_times)
                    bool all_fixed = false;
                    if (joint || groups.size() > 1) {
                        std::vector<double> sc_;
                        scales.state_scale_vector(net, sc_);
                        const auto an = cache.lookup(key_new);
                        double speed = 0.0;
                        for (int32_t i = 0; i < n; ++i)
                            if (sc_[i] > 0.0)
                                speed = std::max(speed, std::max(std::abs(f_old[i]), std::abs(dot_n(N, an->M_top.row(i),
                                                                                                    z.data()))) / sc_[i]);
                        auto nothing = [&](const std::vector<double>& shift) {
                            double states = 0.0, times = 0.0;
                            for (int32_t c = 0; c < Jz.cols; ++c)
                                (c < n ? states : times) += std::abs(shift[c]) * (c < n ? sc_[c] : 1.0);
                            return speed * states + times <= 4.0 * N * MACHINE_EPSILON;
                        };
                        std::vector<Group> joined;
                        for (auto& g : groups) {
                            if (nothing(g.timing)) std::fill(g.timing.begin(), g.timing.end(), 0.0);
                            bool found = false;
                            for (auto& to : joined) {
                                std::vector<double> shift(static_cast<size_t>(Jz.cols));
                                for (int32_t c = 0; c < Jz.cols; ++c) {
                                    const double d = g.timing[c] - to.timing[c];
                                    const double size = std::max(std::abs(g.timing[c]), std::abs(to.timing[c]));
                                    shift[static_cast<size_t>(c)] = std::abs(d) <= sqrt_eps * size ? 0.0 : d;
                                }
                                if (!nothing(shift)) continue;
                                to.members.insert(to.members.end(), g.members.begin(), g.members.end());
                                found = true;
                                break;
                            }
                            if (!found) joined.push_back(std::move(g));
                        }
                        groups = std::move(joined);
                        all_fixed = std::all_of(groups.begin(), groups.end(), [](const Group& g) {
                                        return std::all_of(g.timing.begin(), g.timing.end(), [](double x) { return x == 0.0; });
                                    }) &&
                                    std::all_of(writes.begin(), writes.end(), [](const WriteItem& w) {
                                        return w.has_grad && std::all_of(w.grad.begin(), w.grad.end(),
                                                                         [](double g) { return g == 0.0; });
                                    });
                    }
                    std::vector<TransitionStep> steps;
                    for (auto& g : groups) {
                        TransitionStep ts;
                        ts.is_guard = true;
                        ts.rows = std::move(g.members);
                        ts.has_grad = false;
                        steps.push_back(std::move(ts));
                    }
                    auto wsteps = write_steps_from_items(writes);
                    steps.insert(steps.end(), wsteps.begin(), wsteps.end());

                    if (all_fixed) {
                        // everything at one fixed time: the sensitivity does not change
                    } else if (joint || groups.size() > 1) {
                        bool missing_grad = false;
                        for (const auto& st : steps) {
                            if (!st.is_guard && !st.has_grad) { missing_grad = true; break; }
                        }
                        if (missing_grad) {
                            run_state.jacobian_bad = true;
                        } else if (steps.size() == 1) {
                            auto an = cache.lookup(key_new);
                            std::vector<double> f_new(n, 0.0);
                            if (n > 0) bl.gemv(false, n, N, 1.0, an->M_top.ptr(), z.data(), 0.0, f_new.data());
                            for (int32_t i = 0; i < n; ++i) {
                                double df = f_old[i] - f_new[i];
                                double* jp = Jz.row(i);
                                for (int32_t c = 0; c < Jz.cols; ++c) jp[c] += df * steps[0].grad[c];
                            }
                        } else {
                            auto [J_comp, st_code] = compose_simultaneous(
                                net, cache, interval_state.resolution, tol_t, scales,
                                a, z.data(), Jz, steps, key, gv_old, armed_post, key_new, t, triggers);
                            Jz = std::move(J_comp);
                            if (st_code == 2) run_state.jacobian_bad = true;
                            else if (st_code == 1) run_state.jacobian_nonsmooth = true;
                        }
                    } else if (!cand.empty()) {
                        int32_t best_k = 0;
                        double best_s = INF;
                        for (size_t k_ = 0; k_ < cand.size(); ++k_) {
                            int32_t i_ = cand[k_];
                            double gl = dot_n(N, a->Cev.row(i_), ev.zlo.data());
                            double gh = dot_n(N, a->Cev.row(i_), z.data());
                            double s = (gh - gl > 0.0) ? (-gl / (gh - gl)) : 1.0;
                            if (s < best_s) { best_s = s; best_k = cand[k_]; }
                        }
                        const double* crow = a->Cev.row(best_k);
                        auto an = cache.lookup(key_new);
                        std::vector<double> f_new(n, 0.0);
                        if (n > 0) bl.gemv(false, n, N, 1.0, an->M_top.ptr(), z.data(), 0.0, f_new.data());
                        double den = dot_n(n, crow, f_old.data());
                        double dscale = abs_dot_n(n, a->Cabs.row(best_k), f_old.data());
                        if (den != 0.0 && std::abs(den) > 1e-12 * dscale) {
                            std::vector<double> tg(Jz.cols);
                            bl.gemv(true, N, Jz.cols, 1.0 / den, Jz.ptr(), crow, 0.0, tg.data());
                            for (int32_t i = 0; i < n; ++i) {
                                double df = f_new[i] - f_old[i];
                                double* jp = Jz.row(i);
                                for (int32_t c = 0; c < Jz.cols; ++c) jp[c] += df * tg[c];
                            }
                        } else {
                            run_state.jacobian_bad = true;
                        }
                    }
                }

                if (key_new != key) {
                    auto an = cache.lookup(key_new);
                    if (an->cons.valid && an->cons.x.rows > 0) {
                        check_arrival(net, stats, *a, z.data());   // checked, not repaired
                        interval_state.has_bracket = true;
                        interval_state.bracket_lo = ev.zlo;
                        interval_state.bracket_hi = z;
                        struct ClearBr {
                            bool& hb;
                            ~ClearBr() { hb = false; }
                        } clr{interval_state.has_bracket};
                        LeftRounding left2(interval_state.left_rounding, a->cons.rounding);
                        project_state(net, opts, scales, interval_state, run_state, stats,
                                      *an, z.data(), jac ? &Jz : nullptr, true, t);
                    }
                }

                ClusterKey ck{key_new, gv};
                int32_t& vcnt = visited[ck];
                if (vcnt > 0) {
                    ++rep;
                    if (rep > opts.max_same) {
                        std::ostringstream os;
                        os << "chattering at t = " << pyfmt::g(t, 12) << " s: " << (same + 1)
                           << " events at one instant, " << rep
                           << " of them re-entering a configuration already visited at that instant, last ones "
                           << recent_summary() << " [" << net.describe_key(key) << "]" << cluster_kind(t);
                        throw PwlException(PWL_ERR_CHATTERING, os.str());
                    }
                }
                ++vcnt;

                suppress_fired(suppress, sensed, armed_event, *cache.lookup(key_new));
                if (rec) {
                    std::vector<std::pair<int32_t, int32_t>> rec_ev;
                    for (int32_t e_i : idx) rec_ev.emplace_back(a->ev_kind[e_i], a->ev_el[e_i]);
                    for (const auto& s_ev : sensed) rec_ev.emplace_back(s_ev.kind, s_ev.el);
                    rec->on_event(t, joint, a, key, key_new, z.data(), gv_old.data(), gv.data(), rec_ev);
                }
                key = std::move(key_new);
                if (disc && !clocked.empty()) {
                    if (jac && !has_dtau_ev) run_state.jacobian_bad = true;   // sampling without a defined time
                    InstantArming arm_event;
                    arm_event.set(std::move(armed_event), true);
                    key = flush(t, std::move(key), jac ? &Jz : nullptr, rec, has_dtau_ev ? &dtau_ev : nullptr,
                                &arm_event);
                    armed_event = std::move(arm_event.v);
                }
                interval_state.armed_in = std::move(armed_event);
                interval_state.has_armed_in = true;
                const auto held = sliding.held(t, tol_t);
                {
                    auto st = std::make_shared<SlidingStep>();
                    st->key_before = key_pre;
                    st->key_after = key;
                    st->gv_before = gv_old;
                    st->gv = gv;
                    st->suppress = suppress;
                    if (const auto crossing = one_crossing(*a, idx, z_pre.data(), viq_)) {
                        st->has_id = true;
                        st->id = *crossing;
                    }
                    st->has_J = has_J_pre;
                    if (has_J_pre) st->Jz = Jz_pre;
                    st->z = z_pre;
                    st->t = t_pre;
                    sliding.push(st, *a, sc_sl, n, triggers, t_pre, viq_, tol_t);
                }
                if (sliding.ready() || !held.empty()) {
                    double t_stop_s = t1;
                    if (ie < edges.size() && edges[ie].t < t_stop_s) t_stop_s = edges[ie].t;
                    if (!pending.empty() && pending.front().t < std::min(t_stop_s, t_own)) t_stop_s = std::max(pending.front().t, t);
                    if (has_src && srcs && src.next_time() < std::min(t_stop_s, t_own)) t_stop_s = std::max(src.next_time(), t);
                    if (sliding.ready()) enter_sliding(t_stop_s, sc_sl);
                    else resume_sliding(held, t_stop_s);
                }
                continue;
            }
        }

        // ---- Reached t_stop
        if (run_state.border_log) {
            RunState::BorderEntry be;
            be.kind = 3;
            be.t = t;
            run_state.border_log->push_back(std::move(be));
        }
        if (t >= t1) break;

        // the scheduled changes of the instant (source events, edges, delayed actions, the register writes they
        // clock) together, then once the projection, resolution, jump-crossing of the guards from the left limit of
        // the instant and the logic network on all bit changes; writes of blocks clocked by logic outputs follow in
        // flush.  The arming of the guards is carried through the later jumps of the instant.
        // python: integrate.apply_instant
        LeftRounding left_i(interval_state.left_rounding, a->cons.rounding);   // until the flush below
        InstantArming arm_i;
        if (interval_state.has_armed_end) arm_i.set(interval_state.armed_at_end, true);
        std::vector<double> z_left_i;
        bool jump_i = false;
        if (has_src && src.next_time() <= t + tol_t) {
            z_left_i = z;
            std::vector<int32_t> applied;
            jump_i = src.apply(t, z.data(), applied);
            for (int32_t k : applied) {
                const auto& g = srcs->gens[k];
                for (int32_t i = 0; i < g.dim; ++i) {
                    run_state.increments[g.offset + i] = z[g.offset + i] - z_start[g.offset + i];
                }
            }
        }
        std::vector<int32_t> gv_old = gv;
        std::vector<WriteItem> writes;
        std::vector<double> zeros_g(jac ? Jz.cols : 0, 0.0);
        while (ie < edges.size() && edges[ie].t <= t + tol_t) {
            for (const auto& [gi, val] : edges[ie].updates) {
                gv[gi] = val;
                writes.push_back(WriteItem{gi, val, jac, zeros_g});
            }
            ++ie;
        }
        while (!pending.empty() && pending.front().t <= t + tol_t) {
            PendingAction pa = std::move(pending.front());
            pending.erase(pending.begin());
            gv[pa.gate] = pa.value;
            writes.push_back(WriteItem{pa.gate, pa.value, pa.has_dtdx, pa.dtdx});
            if (!pa.has_dtdx && jac) run_state.jacobian_bad = true;
        }
        std::vector<double> dtau_w;
        bool has_dtau_w = false;
        const bool bits_i = gv != gv_old;
        std::vector<TransitionStep> steps;
        if (bits_i) {
            auto eff = effective_writes(writes, gv_old);
            steps = write_steps_from_items(eff);
            if (steps.size() == 1 && steps[0].has_grad) {
                dtau_w = steps[0].grad;
                has_dtau_w = true;
            }
        }
        bool timed = false;
        if (jac && has_dtau_w) {
            for (double gval : dtau_w) if (gval != 0.0) { timed = true; break; }
        }
        std::vector<int32_t> clocked_i;
        if (disc && bits_i) disc->clocked_blocks(gv_old, gv, clocked_i);
        std::vector<double> f_minus;
        if (!clocked_i.empty()) {
            if (jac && !has_dtau_w) run_state.jacobian_bad = true;   // registers written without one time gradient
            if (z_left_i.empty()) z_left_i = z;
            std::vector<std::vector<double>> vecs;
            if (timed) {
                std::vector<double> f(N, 0.0);
                if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f.data());
                vecs.push_back(std::move(f));
            }
            disc->write(clocked_i, *a, z, jac ? &Jz : nullptr, vecs, &run_state.register_rounding);
            for (int32_t i : disc->reg_index) run_state.increments[i] = z[i] - z_start[i];
            if (timed) f_minus = std::move(vecs[0]);
            jump_i = true;
        }
        if (jump_i) {
            if (timed && f_minus.empty()) {
                f_minus.assign(N, 0.0);
                if (n > 0) bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_minus.data());
            }
            if (jac && steps.size() > 1) {
                for (const auto& st : steps) {
                    bool nz = false;
                    if (st.has_grad) for (double gval : st.grad) if (gval != 0.0) { nz = true; break; }
                    if (nz) { run_state.jacobian_bad = true; break; }   // delayed actions of different gradients
                }
            }
            ConfigKey key_new = input_jump(t, key, z_left_i.data(), jac ? &Jz : nullptr, a,
                                           arm_i.valid ? &arm_i.v : nullptr, timed ? &f_minus : nullptr,
                                           timed ? &dtau_w : nullptr, (bits_i && has_dtau_w) ? &dtau_w : nullptr,
                                           !clocked_i.empty(), rec, &arm_i, bits_i ? &gv_old : nullptr);
            if (!clocked_i.empty()) {
                for (int32_t bi : clocked_i) {
                    auto it = std::find(clocked.begin(), clocked.end(), bi);
                    if (it != clocked.end()) clocked.erase(it);
                }
            }
            scales.update(net, z.data());
            if (key_new != key) {
                key = std::move(key_new);
                a = cache.lookup(key);
            }
        } else if (bits_i) {
            if (disc) disc->settle(t, gv_old, gv, pending, dlog, has_dtau_w ? &dtau_w : nullptr, clocked, withdrawn);
            ConfigKey key_new;
            try {
                // the current of a conducting pair of finite resistance is read from the state through its conductance:
                // at a gate edge after an extended interval it is decided on the unrounded state.  A blocking pair's
                // voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a
                // constraint projected in binary64: both keep the banded verdicts of the binary64 state (python:
                // apply_instant).
                const double* viq_ptr = scales.has_viq ? scales.viq.data() : nullptr;
                if (!interval_state.precise_endpoint.empty() && interval_state.rounded_endpoint == z) {
                    auto resolution = interval_state.resolution;
                    std::vector<int32_t> blocking;
                    for (int32_t j = 0; j < net.nd; ++j)
                        if (!key[net.nsw + j] || !net.d_ni[j]) blocking.push_back(j);
                    resolution.precise_z = &interval_state.precise_endpoint;
                    resolution.banded_pairs = &blocking;
                    key_new = resolve_configuration(net, cache, resolution, tol_t, viq_ptr, z.data(),
                                                    make_scheduled_key(net, key, gv.data()));
                } else {
                    key_new = resolve_configuration(net, cache, interval_state.resolution, tol_t, viq_ptr, z.data(),
                                                    make_scheduled_key(net, key, gv.data()));
                }
            } catch (const PwlException& e) {
                // the configuration the edges of this instant need is singular: the message names the instant
                if (e.info.status != PWL_ERR_SINGULAR) throw;
                throw PwlException(PWL_ERR_SINGULAR, e.info.message + " (at the gate edges at t = " + pyfmt::g(t, 12) +
                                                         ")");
            }

            const std::vector<uint8_t>* arm_ptr = arm_i.valid ? &arm_i.v : nullptr;
            const std::vector<uint8_t> arm_before = arm_i.valid ? arm_i.v : std::vector<uint8_t>(a->Cev.rows, 0);
            const std::vector<double>* dg_ptr = (steps.size() == 1 && steps[0].has_grad) ? &steps[0].grad : nullptr;
            auto [settled_k, sensed, armed_new] = settle_sensed_gates(
                net, cache, interval_state.resolution, tol_t, scales, a, key_new, gv,
                z.data(), t, triggers, pending, dlog, arm_ptr, dg_ptr, nullptr, hook_ptr);
            arm_i.set(std::move(armed_new), arm_ptr != nullptr);
            key_new = std::move(settled_k);
            suppress_fired(suppress, sensed, arm_i.v, *cache.lookup(key_new));

            if (jac && key_new != key) {
                bool any_none = false;
                for (const auto& st : steps) if (!st.has_grad) { any_none = true; break; }
                if (!any_none) {
                    if (steps.size() == 1) {
                        bool any_nz = false;
                        for (double gval : steps[0].grad) if (gval != 0.0) { any_nz = true; break; }
                        if (any_nz) {
                            auto an = cache.lookup(key_new);
                            std::vector<double> f_old(n, 0.0), f_new(n, 0.0);
                            if (n > 0) {
                                bl.gemv(false, n, N, 1.0, a->M_top.ptr(), z.data(), 0.0, f_old.data());
                                bl.gemv(false, n, N, 1.0, an->M_top.ptr(), z.data(), 0.0, f_new.data());
                            }
                            for (int32_t i = 0; i < n; ++i) {
                                double df = f_old[i] - f_new[i];
                                double* jp = Jz.row(i);
                                for (int32_t c = 0; c < Jz.cols; ++c) jp[c] += df * steps[0].grad[c];
                            }
                        }
                    } else {
                        auto [J_comp, st_code] = compose_simultaneous(
                            net, cache, interval_state.resolution, tol_t, scales,
                            a, z.data(), Jz, steps, key, gv_old, arm_before, key_new, t, triggers);
                        Jz = std::move(J_comp);
                        if (st_code == 2) run_state.jacobian_bad = true;
                        else if (st_code == 1) run_state.jacobian_nonsmooth = true;
                    }
                }
            }

            if (key_new != key) {
                auto an = cache.lookup(key_new);
                if (an->cons.valid && an->cons.x.rows > 0) {
                    check_arrival(net, stats, *a, z.data());       // checked, not repaired
                    project_state(net, opts, scales, interval_state, run_state, stats,
                                  *an, z.data(), jac ? &Jz : nullptr, true, t);
                }
            }
            if (rec) {
                std::vector<std::pair<int32_t, int32_t>> rec_ev;
                for (const auto& s_ev : sensed) rec_ev.emplace_back(s_ev.kind, s_ev.el);
                rec->on_event(t, true, a, key, key_new, z.data(), gv_old.data(), gv.data(), rec_ev);
            }
            key = std::move(key_new);
        }
        interval_state.left_rounding = 0.0;
        if (disc && !clocked.empty()) {
            if (jac && !has_dtau_w) run_state.jacobian_bad = true;
            key = flush(t, std::move(key), jac ? &Jz : nullptr, rec, has_dtau_w ? &dtau_w : nullptr, &arm_i);
        }
        if (arm_i.valid) {
            interval_state.same_flow = !jump_i && !bits_i;
            interval_state.armed_in = arm_i.v;
            interval_state.has_armed_in = true;
        }
        sliding.instant(t, z, *cache.lookup(key), viq_);
    }

    if (has_src) {
        // the generators end the run at their closed-form right limit at t: a source step at the run
        // end (a pulse edge at the orbit boundary) then gives w(t0 + T_orb) = W(t0) exactly.  Only the generator
        // states; the step's other actions belong to the next run, as gate edges at t1 do.  python: integrate.run_core
        srcs->anchor_into(z.data(), t, tol_t);
        for (const auto& g : srcs->gens) {
            for (int32_t i = 0; i < g.dim; ++i) {
                run_state.increments[g.offset + i] = z[g.offset + i] - z_start[g.offset + i];
            }
        }
    }
    for (auto& p : pending) p.t = std::max(p.t, t);      // none is due before the end
    stats.n_events += n_ev;
    stats.t_simulated += (t - t0);
    // no projection of the final state onto its own configuration: the propagators keep it on the
    // constraint manifold

    if (rec) rec->on_end(t, z.data(), key);

    RunOutput out;
    out.z = std::move(z);
    out.x.assign(out.z.begin(), out.z.begin() + n);
    out.key = std::move(key);
    out.key_start = std::move(a0->key);
    out.has_key0 = key0_or_null != nullptr;
    if (key0_or_null) out.key0 = *key0_or_null;
    out.gv = std::move(gv);
    out.has_jac = jac;
    if (jac) out.Jz = std::move(Jz);
    out.t = t;
    out.n_ev = n_ev;
    out.pending = std::move(pending);
    out.has_sec_hit = has_sec_hit;
    out.sec_hit = sec_hit;
    out.x_start = std::move(x_start);
    out.dx.assign(run_state.increments.begin(), run_state.increments.begin() + n);
    out.jac_bad = run_state.jacobian_bad;
    out.jac_nonsmooth = run_state.jacobian_nonsmooth;
    if (!suppress.empty()) out.suppress = stated_suppression(suppress, *cache.lookup(out.key), out.z.data());
    out.suppress_start = std::move(suppress_start);
    out.delayed = std::move(dlog);
    out.start_jumps = std::move(run_state.start_jumps);
    for (const auto& pr : run_state.start_projections) out.start_jumps.push_back(pr);
    out.start_jump_energy = std::move(run_state.start_energy);
    out.stiffness = stiff;
    // the largest rounding rate of the arithmetic used over the span of the run (binary64 tables: eps |lambda|max)
    out.stiffness_span = error_rate * std::abs(out.t - t0);
    out.pattern = std::move(pattern);
    out.source_jumps = std::move(run_state.source_jumps);
    out.register_rounding = std::move(run_state.register_rounding);
    return out;
}

} // namespace pwlsim
