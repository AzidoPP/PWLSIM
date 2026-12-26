// One run of the engine from a state at t0 to t1 (python: integrate.py, the same functions): RunContext, what is constant
// during a run; Run, what changes; run_core, the loop over its intervals, state events and scheduled instants.
#include "pwlsim/run.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/small_linalg.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <sstream>
#include <tuple>

namespace pwlsim {

// ============================================================================
// GateTiming & StateScales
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
        maximum.assign(net.n, 0.0);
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

    track(z);
    for (int32_t i = 0; i < n; ++i) {
        const double xm = maximum[i];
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

// ============================================================================
// RunContext
// ============================================================================
ConfigKey RunContext::scheduled_key(const ConfigKey& key, const std::vector<int32_t>& gv) const {
    ConfigKey k = key;
    for (int32_t i = 0; i < net.nsw; ++i) k.vals[i] = gv[net.sw_gate[i]] ? 1 : 0;
    return k;
}

ConfigKey RunContext::initial_key(const double* z, const std::vector<int32_t>& gv) const {
    ConfigKey k;
    k.vals.assign(static_cast<size_t>(net.key_len()), 0);
    for (int32_t c = 0; c < net.ncq; ++c) k.vals[net.nsw + net.nd + c] = net.cq_els[c].segment(z[net.cq_els[c].x_idx]);
    return scheduled_key(k, gv);
}

std::string RunContext::event_name(int32_t kind, int32_t el) const {
    auto at = [el](const auto& elements, auto name) {
        return el >= 0 && el < static_cast<int32_t>(elements.size()) ? name(elements[static_cast<size_t>(el)]) : std::string();
    };
    auto own = [](const auto& element) { return element.name; };
    if (kind == EV_DON || kind == EV_DOFF || kind == EV_QOFF || kind == EV_IRR)
        return at(net.d_names, [](const std::string& name) { return name; });
    if (kind == EV_CQUP || kind == EV_CQDN) return at(net.cq_els, own);
    if (is_mode_event(kind)) return at(net.seg, own);
    return at(triggers, own);
}

ConfigKey RunContext::resolve(const double* z, const ConfigKey& key, const Decision& decision) const {
    InstantProblem p;
    p.net = &net;
    p.cache = cache.get();
    p.viq = viq();
    p.time_tol = timing.tolerance;
    p.active = net.active_elements;
    p.stats = &stats.lcp;
    p.allow_jump = decision.jump;
    p.exact = decision.exact;
    p.precise_z = decision.precise_z;
    p.precise_crossing = decision.precise_crossing;
    p.root_diodes = &decision.roots;
    p.contact_key = decision.contact_key;
    p.banded_pairs = &decision.banded;
    p.field_z = decision.field_z;
    const std::function<bool(const Alg&, const double*)> jump_ok = [&](const Alg& a, const double* at) {
        return strict_jump_ok(a, at, decision.allowance);
    };
    p.jump_ok = &jump_ok;
    return solve_instant(p, z, key);
}

void RunContext::jump_allowance(const Alg& a, const double* z, const Allowance& allowance, std::vector<double>& allowed,
                                std::vector<double>& scale) const {
    const int32_t r = a.cons.x.rows, n = net.n, m = net.m;
    allowed.resize(static_cast<size_t>(r));
    scale.resize(static_cast<size_t>(r));
    if (r == 0) return;
    std::vector<double> size, kind_scale;                 // per state: its size, energy scale included; its class scale
    scales.energy_scale_vector(net, size);
    if (scales.has_viq) scales.kind_scale_vector(net, kind_scale);
    for (int32_t i = 0; i < n; ++i) {
        size[i] = std::max(size[i], std::abs(z[i]));
        if (!scales.maximum.empty()) size[i] = std::max(size[i], scales.maximum[i]);
    }
    const double rounding = a.cons.rounding + allowance.rounding;
    for (int32_t i = 0; i < r; ++i) {
        const double *cx = a.cons.x.row(i), *cu = a.cons.u.row(i);
        double s = 0.0, floor = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            const double c = std::abs(cx[j]);
            s += c * size[j];
            if (scales.has_viq) floor += c * kind_scale[j];
        }
        for (int32_t j = 0; j < m; ++j) s += std::abs(cu[j]) * std::abs(z[n + j]);
        scale[i] = s;
        double al = 1e-8 * s + 1e-300 + CIRCUIT_SCALE_FLOOR * floor;
        if (allowance.bracket_lo) {
            double change = 0.0;
            for (int32_t j = 0; j < n; ++j) change += cx[j] * (allowance.bracket_hi[j] - allowance.bracket_lo[j]);
            al += 2.0 * std::abs(change);
        }
        if (rounding != 0.0) al += rounding * s;
        allowed[i] = al;
    }
}

bool RunContext::refused_constraints(const Alg& a, const double* z, const Allowance& allowance, std::vector<double>& v,
                                     std::vector<double>& allowed, std::vector<double>& scale) const {
    constraint_residual(a, z, v);
    jump_allowance(a, z, allowance, allowed, scale);
    for (size_t i = 0; i < v.size(); ++i) {
        const double size = std::abs(v[i]);
        if (size > allowed[i] && !(opts.loop_jump_rtol > 0.0 && a.cons.kinds[i] == 0 &&
                                   size / (scale[i] + 1e-300) <= opts.loop_jump_rtol))
            return true;
    }
    return false;
}

bool RunContext::strict_jump_ok(const Alg& a, const double* z, const Allowance& allowance) const {
    std::vector<double> v, allowed, scale;
    return !a.cons.any() || !refused_constraints(a, z, allowance, v, allowed, scale);
}

void RunContext::check_arrival(const Alg& a, const double* z) const {
    if (!a.cons.any()) return;
    std::vector<double> v, scale;
    constraint_residual(a, z, v, &scale);
    for (size_t i = 0; i < v.size(); ++i) stats.drift_max = std::max(stats.drift_max, std::abs(v[i]) / (scale[i] + 1e-300));
}

// ============================================================================
// Run
// ============================================================================
std::string EventCluster::kind() const {
    if (times <= 1)
        return " -- all at the same time t: the configurations cycle at one instant (the resolution at that instant does "
               "not settle)";
    std::ostringstream os;
    os << " -- " << times << " distinct event times over " << pyfmt::g(last - first, 4)
       << " s, each within 4 x the event tolerance (" << pyfmt::g(width, 4)
       << " s) of the previous one: events accumulating at advancing times (sliding along a guard or Zeno-like), not a "
          "cycle at a single instant";
    return os.str();
}

std::string EventCluster::last_ones() const {
    std::ostringstream os;
    const size_t from = recent.size() > 6 ? recent.size() - 6 : 0;
    for (size_t i = from; i < recent.size(); ++i) {
        os << (i > from ? ", [" : "[");
        for (size_t j = 0; j < recent[i].size(); ++j)
            os << (j ? ", " : "") << "('" << recent[i][j].first << "', '" << recent[i][j].second << "')";
        os << "]";
    }
    return "[" + os.str() + "]";
}

// (the most state events of a run from t0 to t1, max_events_period per period of its length and at least one period; the
// periods) (python: integrate.event_limit)
static std::pair<double, double> event_limit(const RunContext& context, double t0, double t1) {
    const double period = context.timing.period;
    const double periods = period > 0.0 ? std::max(1.0, (t1 - t0) / period) : 1.0;
    return {context.opts.max_events_period > 0 ? context.opts.max_events_period * periods : INF, periods};
}

Run::Run(const RunContext& context_, const RunRequest& request)
    : context(context_), rec(request.rec), border_log(request.border_log), t0(request.t0), t1(request.t1), jac(request.jac),
      t(request.t0), section(request.section), nsec(request.nsec), sliding(context_) {
    const CompiledNet& net = context.net;
    const GateTiming& timing = context.timing;
    const SourceSet* sources = timing.sources.get();
    const int32_t n = net.n;
    z.assign(static_cast<size_t>(net.N), 0.0);
    std::copy_n(request.x0, n, z.begin());
    std::copy_n(context.u ? context.u : net.u0.data(), net.m, z.begin() + n);
    // generator states from the closed form at t0 (anchored: not unknowns, not taken from x0)
    if (sources) sources->anchor_into(z.data(), t0, timing.tolerance);
    const size_t ngates = net.gate_names.size();
    if (request.gv0) gv.assign(request.gv0, request.gv0 + ngates);
    else gv = timing.gates_at(t0);
    gv.resize(std::max(gv.size(), ngates), 0);
    key = request.key0 ? context.scheduled_key(*request.key0, gv) : context.initial_key(z.data(), gv);

    const int32_t np0 = request.pending0 ? static_cast<int32_t>(request.pending0->size()) : 0;
    if (jac) {
        Jz.assign_zeros(net.N, n + np0);
        for (int32_t i = 0; i < n; ++i) Jz(i, i) = 1.0;
        if (sources)
            for (const auto& g : sources->gens)
                for (int32_t i = 0; i < g.dim; ++i) Jz(g.offset + i, g.offset + i) = 0.0;   // d w / d x0 = 0
        fixed.assign(static_cast<size_t>(n + np0), 0.0);
    }
    if (section < 0) schedule.edges = timing.edges_inside(t0, t1);
    schedule.width = timing.tolerance;
    schedule.end = t1;
    // the changes scheduled at the end of the run (gate edges, source knots, delayed actions) are the start of the next
    // one, whatever the rounding of the two times
    schedule.own_end = section >= 0 ? t1 : t1 - BOUNDARY_RTOL * timing.period;
    schedule.has_source = sources && sources->any_active();
    if (schedule.has_source) schedule.source.start(*sources, t0, timing.tolerance);
    for (int32_t k = 0; k < np0; ++k) {
        PendingAction action = (*request.pending0)[static_cast<size_t>(k)];
        if (jac) {                                       // the time of each action given is a column of its own
            action.has_dtdx = true;
            action.dtdx = fixed;
            action.dtdx[static_cast<size_t>(n + k)] = 1.0;
        }
        schedule.insert(std::move(action));
    }
    for (const auto& p : schedule.pending) schedule.log.emplace_back(t0, p.t);
    register_rounding.assign(static_cast<size_t>(n), 0.0);
    std::tie(cluster.limit, cluster.periods) = event_limit(context, t0, t1);
    cluster.width = 4.0 * timing.tolerance;
}

namespace {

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

// Size of the first chunk of standard steps of an interval, in multiply-adds (scan_standard_steps).
constexpr double CHUNK_RAMP_MACS = 16384.0;

// ============================================================================
// One interval
// ============================================================================
// The cost of a configuration's decay tiers in base steps of its interval (python: integrate.tier_cost_steps): their
// Schur form with Schur vectors, reordering and coarse-step criterion, MODE_TIER_COST n^3 / 2 multiply-adds, against
// a base step's (n + 3 n_ev) N (the state rows, the guard rows, their scales and derivative rows).  An interval no
// longer than that does not consider a coarser grid: even a coarse grid from its start saves fewer steps.
static double tier_cost_steps(int32_t n, int32_t N, int32_t nev) {
    return 0.5 * MODE_TIER_COST * std::pow(static_cast<double>(n), 3) /
           (static_cast<double>(n + 3 * nev) * static_cast<double>(N));
}

// the end of an interval of a whole number of steps, span long, from t: rounded up so that no remainder of nearly a step is
// left to the dyadic levels (python: integrate.grid_end)
static double grid_end(double t, double span) {
    double end = t + span;
    while (end - t < span) end = std::nextafter(end, INF);
    return end;
}

// the knees of the near-ideal diodes of configuration a, null while the run has seen no current of one (python:
// events.event_knees)
static const double* guard_knees(const StateScales& scales, const Alg& a, std::vector<double>& knees) {
    return scales.track_diode && build_event_knees(&scales.diode_maximum, a, knees) ? knees.data() : nullptr;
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
// GuardReading): (s, j, error), the base grid for s and the grid of 2^j base steps (Dyn::stride) after it; j = 0:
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

// the arming of the guards where an interval opens at the state of the reading: that of a point, and of those that the carry
// holds armed the ones that its way to the start leaves so (Carry::Since): every one where the flow goes on, else a trigger,
// and after a re-anchored smooth source a diode guard as well, that is clearly below zero or rising (python:
// integrate.opening_arming)
void opening_arming(const GuardReading& reading, const Carry& carry, std::vector<uint8_t>& armed) {
    armed.resize(static_cast<size_t>(reading.size()));
    for (int32_t i = 0; i < reading.size(); ++i) armed[i] = reading.point_armed(i) ? 1 : 0;
    if (carry.armed.size() != armed.size()) return;
    for (int32_t i = 0; i < reading.size(); ++i) {
        if (!carry.armed[i] || armed[i]) continue;
        const int32_t kind = reading.a->ev_kind[i];
        const bool kept = kind == EV_TRIG || (carry.since == Carry::Since::SameFlow && (kind == EV_DON || kind == EV_DOFF));
        if (carry.since == Carry::Since::Continued || (kept && reading.approaching(i))) armed[i] = 1;
    }
}

// One interval as its stages share it (python: integrate.Interval): configuration a on the grid of d from the state of the
// run, which stays as it is, to t_b or the first state event
struct Interval {
    Run& run;
    const CompiledNet& net;
    const RunOptions& opts;
    StateScales& scales;
    IntegratorWorkspace& ws;
    const BlasLapack& bl;
    const Alg& a;
    const Dyn& d;
    const int32_t n, N, nev;

    // the window: z_a the state at t_a; span = t_b - t_a = K h + rem with the base step h; L the finest dyadic level, Lb that
    // of the time tolerance (a stiff transient can hold a complete excursion of a guard inside the tolerance: it is resolved
    // on the levels beyond it)
    const double t_a, t_b;
    const std::vector<double>& z_a;
    const double span, h;
    int64_t K;
    double rem;
    const int32_t L, Lb;

    // the guards (open_guards): floor and knees of their event tolerances (knees null: none), suppressed (null: none)
    const double* floor = nullptr;
    const double* knees = nullptr;
    const uint8_t* suppressed = nullptr;

    // the current point: z; dz = z - z_a from the exact increments; the arming of the guards; the base steps passed and the
    // dyadic levels passed after them; the sensitivity after the base steps (null: none); the states at the base steps, row by
    // row (null: not wanted)
    std::vector<double>& z;
    std::vector<double>& dz;
    std::vector<uint8_t>& armed;
    int64_t steps = 0;
    std::vector<int32_t>& path;
    Matrix* Jz;
    std::vector<double>* grid = nullptr;

    // the state event found (hit), steps and path then lead to it
    bool& hit;
    EventCrossing& event;

    // the precise flow (null: binary64 stepping), the pair state it starts from and the current one
    const PreciseFlow* flow = nullptr;
    PairState start;
    PairState& pair;

    Interval(Run& run_, const Alg& a_, const Dyn& d_, double t_b_, IntervalResult& end)
        : run(run_), net(run_.context.net), opts(run_.context.opts), scales(run_.context.scales), ws(run_.ws),
          bl(BlasLapack::instance()), a(a_), d(d_), n(net.n), N(net.N), nev(a_.Cev.rows), t_a(run_.t), t_b(t_b_), z_a(run_.z),
          span(t_b_ - run_.t), h(d_.h), K(static_cast<int64_t>(span / h)), rem(span - static_cast<double>(K) * h), L(d_.L),
          Lb(d_.bisection_levels(run_.context.timing.tolerance)), z(end.z), dz(end.dz), armed(end.armed), path(run_.ws.path),
          Jz(run_.sensitivity()), hit(end.hit), event(end.ev), pair(end.pair) {
        if (rem < 0.0) {
            --K;
            rem += h;
        } else if (rem >= h) {
            ++K;
            rem -= h;
        }
        z = z_a;
        dz.assign(static_cast<size_t>(N), 0.0);
        armed.clear();
        path.clear();
        hit = false;
        event.precise_z.clear();
        event.field_z.clear();
        pair.clear();
        if (run.rec && run.rec->needs_step_grid(static_cast<int32_t>(std::min<int64_t>(K, 1000000000LL)), t_a, t_b)) {
            grid = &ws.grid_store;
            grid->assign(z_a.begin(), z_a.end());
        }
        if (d.extended) {
            const PairState* handed = run.carry.unrounded(z_a);
            flow = &precise_flow_of(net, a, d, run.context.triggers);
            start = handed ? *handed : PairState(z_a.data(), N);
            pair = start;
            flow->project(pair);
        }
    }
    Interval(const Interval&) = delete;
    Interval& operator=(const Interval&) = delete;

    // the dyadic levels of the remainder, the coarsest first
    std::vector<int32_t> tail() const { return rem > 0.0 ? dyadic_bits(rem / h, L) : std::vector<int32_t>{}; }
    // the increment from z_a to the point that the state rows inc lead to from the current one
    void increment_to(const double* inc, double* out) const {
        for (int32_t c = 0; c < n; ++c) out[c] = dz[c] + inc[c];
        for (int32_t c = n; c < N; ++c) out[c] = dz[c];
    }
    // the current point moves by the state rows inc
    void move(const double* inc) {
        for (int32_t c = 0; c < n; ++c) {
            dz[c] += inc[c];
            z[c] = z_a[c] + dz[c];
        }
    }
    // the sensitivity over the table E_top = exp(M t) - I
    void transport(const double* E_top) {
        if (Jz) apply_E_top_jac(bl, n, N, E_top, *Jz);
    }
    // the states at the next base steps, row by row
    void keep(const double* rows, int64_t count) {
        if (grid) grid->insert(grid->end(), rows, rows + count * N);
    }
};

// read the guards where the interval opens: the floors and knees of their tolerances, which are armed, and which are
// suppressed: the triggers of the run that wait for their function to come back, and those already beyond the band in which an
// unarmed guard does not fire (a trigger whose condition holds fires only after re-arming) (python: integrate.open_guards)
static void open_guards(Interval& s) {
    const RunContext& context = s.run.context;
    const Alg& a = s.a;
    const int32_t nev = s.nev;
    const double *viq = context.viq(), *z = s.z_a.data();
    GuardReading& reading = s.ws.opening;
    std::vector<double>& floor = s.ws.floor;
    std::vector<uint8_t>& suppressed = s.ws.suppressed;
    s.knees = guard_knees(s.scales, a, s.ws.knees);
    reading.read(a, z, viq, s.knees);
    if (s.flow) {
        s.flow->observe(s.pair, reading.value.data(), nullptr, reading.scale.data());
        reading.set_tolerance(viq, s.knees);
    }
    floor = reading.floor;
    s.floor = floor.data();
    opening_arming(reading, s.run.carry, s.armed);
    if (s.knees) {
        for (int32_t i = 0; i < nev; ++i) {
            if (reading.tolerance[i] < EVENT_RELATIVE_TOLERANCE * reading.scale[i] + floor[i]) {
                ++context.stats.near_ideal;
                break;
            }
        }
    }
    suppressed.resize(static_cast<size_t>(nev));
    bool late = false;                  // a diode function beyond its threshold
    auto diode = [&](int32_t i) { return suppressed[i] && (a.ev_kind[i] == EV_DOFF || a.ev_kind[i] == EV_DON); };
    for (int32_t i = 0; i < nev; ++i) {
        suppressed[i] = reading.above(i) ? 1 : 0;
        late = late || diode(i);
    }
    if (late && s.opts.start_fire) {
        // a diode function already beyond its threshold (state moved after the resolution, e.g. by the projection of a
        // configuration change) is not suppressed: (a) if the resolution judges that diode inconsistent it fires at once;
        // (b) else it fires when it leaves twice the resolution band
        ++context.stats.start_fire;
        std::vector<int32_t> inconsistent;
        std::vector<double> current, voltage;
        violated_pairs(s.net, a, viq, context.timing.tolerance, z, a.key, inconsistent);
        constraint_bands(s.net, a, viq, context.timing.tolerance, z, current, voltage);
        for (int32_t i = 0; i < nev; ++i) {
            if (!diode(i)) continue;
            suppressed[i] = 0;
            const int32_t el = a.ev_el[i];
            if (std::find(inconsistent.begin(), inconsistent.end(), el) != inconsistent.end()) continue;
            const double band = a.ev_kind[i] == EV_DOFF ? current[el] : voltage[el];
            floor[i] = std::max(floor[i], 2.0 * band / UNARMED_THRESHOLD_FACTOR);
        }
    }
    for (const EventId& id : s.run.suppress) {
        const auto row = a.ev_row.find(id);
        if (row != a.ev_row.end()) suppressed[static_cast<size_t>(row->second)] = 1;
    }
    const bool any = std::find(suppressed.begin(), suppressed.end(), uint8_t(1)) != suppressed.end();
    s.suppressed = any ? suppressed.data() : nullptr;
}

// the event of the interval: the crossing between the current point (not crossed) and z_hi (crossed), one step of `level`
// apart or the time cap (> 0), found by bisection (python: integrate.locate_crossing)
static void locate_crossing(Interval& s, int32_t level, const double* z_hi, const double* dz_hi,
                            const std::vector<int32_t>& path_hi, double cap = 0.0) {
    timers::Scoped tm_bi(timers::PI_BISECT);
    s.scales.state_scale_vector(s.net, s.ws.state_scale);
    bisect_event(s.net, s.a, s.d, s.z.data(), s.path, level, z_hi, path_hi, s.armed.data(), s.Lb, s.suppressed, s.floor,
                 s.knees, s.z_a.data(), s.dz.data(), dz_hi, cap, s.opts.bisect_rtol, s.ws.state_scale, s.event);
    s.path.swap(s.event.path_hi);
    s.armed = s.event.armed;
    s.hit = true;
}

// ... between the current point and an interior maximum after it
static void locate_crossing(Interval& s, int32_t level, const HumpResult& peak) {
    std::vector<int32_t> path_hi = s.path;
    path_hi.insert(path_hi.end(), peak.path.begin(), peak.path.end());
    locate_crossing(s, level, peak.z_star.data(), peak.dz_star.data(), path_hi, peak.cap);
}

// the event tolerances of the guards at the state z; scale: a buffer
static void tolerance_at(const Interval& s, const double* z, std::vector<double>& scale, double* tolerance) {
    scale.resize(static_cast<size_t>(s.nev));
    for (int32_t j = 0; j < s.nev; ++j) scale[j] = abs_dot_n(s.N, s.a.Cabs.row(j), z);
    compute_event_tolerance(s.nev, scale.data(), s.floor, s.knees, tolerance);
}

// the guard values and event tolerances at the states Z, row by row; Z_abs, S: buffers
static void read_rows(const Interval& s, int32_t rows, const double* Z, double* Z_abs, double* G, double* S, double* TOL) {
    const int32_t N = s.N, nev = s.nev;
    s.bl.gemm(false, true, rows, nev, N, 1.0, Z, N, s.a.Cev.ptr(), N, 0.0, G, nev);
    for (size_t i = 0; i < static_cast<size_t>(rows) * N; ++i) Z_abs[i] = std::abs(Z[i]);
    s.bl.gemm(false, true, rows, nev, N, 1.0, Z_abs, N, s.a.Cabs.ptr(), N, 0.0, S, nev);
    for (int32_t r = 0; r < rows; ++r)
        compute_event_tolerance(nev, S + static_cast<size_t>(r) * nev, s.floor, s.knees, TOL + static_cast<size_t>(r) * nev);
}

// whether a guard rises at one of the m points after which it falls at the next one (D: its rates, m + 1 rows): a maximum
// between them
static bool turns(const double* D, int32_t m, int32_t nev) {
    for (size_t i = 0; i < static_cast<size_t>(m) * nev; ++i)
        if (D[i] > 0.0 && D[i + nev] < 0.0) return true;
    return false;
}

// the first interior maximum that crosses between the current point and the m points Z that the state rows inc lead to from
// it, steps of `level` apart; G, D: the guards and their rates, those of the current point first (python:
// integrate.maximum_after)
static HumpResult maximum_after(Interval& s, int32_t m, const double* Z, const double* inc, const double* G, const double* D,
                                const double* TOL, int32_t level) {
    const size_t n = static_cast<size_t>(s.n), N = static_cast<size_t>(s.N), nev = static_cast<size_t>(s.nev);
    std::vector<double>&Rz = s.ws.Rz, &Rd = s.ws.Rd, &Tr = s.ws.Tr;
    Rz.assign(s.z.begin(), s.z.end());
    Rz.insert(Rz.end(), Z, Z + m * N);
    Rd.assign(s.dz.begin(), s.dz.end());
    Rd.resize((m + 1) * N);
    for (int32_t r = 0; r < m; ++r) s.increment_to(inc + r * n, Rd.data() + (r + 1) * N);
    Tr.resize((m + 1) * nev);
    tolerance_at(s, s.z.data(), s.ws.scale, Tr.data());
    std::copy_n(TOL, m * nev, Tr.data() + nev);
    const std::vector<int32_t> levels(static_cast<size_t>(m), level);
    return interior_maximum(s.a, s.d, Rz.data(), Rd.data(), G, D, Tr.data(), m, levels.data(), s.armed.data(), s.suppressed,
                            s.Lb);
}

// the increment between two pair states before rounding
static void pair_increment(const PairState& z, const PairState& start, std::vector<double>& dz) {
    for (int32_t c = 0; c < z.size(); ++c) {
        const DD diff = two_sum(z.hi[c], -start.hi[c]);
        dz[c] = diff.hi + (diff.lo + (z.lo[c] - start.lo[c]));
    }
}

// the guards along an interval of the precise flow (PreciseScan; python: events.scan_stiff_guards)
static void scan_stiff_guards(Interval& s) {
    PreciseScan scan(*s.flow, s.a, s.opts.near_ideal, s.opts.hump, s.floor, s.knees, s.suppressed, s.armed, s.L);
    scan.open(scan.sample(s.pair));
    const std::vector<int32_t> whole{0}, tail = s.tail();
    const int64_t blocks = s.K + (tail.empty() ? 0 : 1);
    for (int64_t block = 0; block < blocks; ++block) {
        const bool is_full = block < s.K;
        s.path.clear();
        s.hit = scan.block(is_full ? whole : tail, s.opts.scan && block == 0, s.path, s.event);
        if (s.hit || !is_full) break;
        ++s.steps;
        s.path.clear();
        const PreciseGuardPoint& point = scan.current();
        s.transport(s.d.E(0).ptr());
        s.keep(point.z.hi.data(), 1);
        s.scales.track(point.z.hi.data());
        track_diode_currents(s.scales.diode_maximum, s.a, point.value.data(), 1);
    }
    s.pair = scan.current().z;
    s.z = s.pair.hi;
    pair_increment(s.pair, s.start, s.dz);
}

// The first nf of the points h 2^-lv[i], those of the levels finer than Dyn::Lm, on the Taylor jet of the trajectory about z_a
// (TaylorJet): the states and, linearly in the jet coefficients, the guard values G = g0 + sum tau^k Cev u_k and their scales
// S = S0 + sum tau^k Cabs (sgn(z_a) u_k) (+ exact terms for the state components whose sign differs from z_a's), the same
// quantities as from the tables up to rounding.  Returns nf, 0 where the jet does not hold
static int32_t read_on_jet(Interval& s, const std::vector<int32_t>& lv) {
    const int32_t n = s.n, N = s.N, nev = s.nev;
    if (n == 0 || s.L <= s.d.Lm) return 0;
    const Alg& a = s.a;
    const double h = s.h;
    const std::vector<double>&z_a = s.z_a, &g0 = s.ws.opening.value, &S0 = s.ws.opening.scale;
    IntegratorWorkspace& ws = s.ws;
    TaylorJet& jet = ws.jet;
    {
        timers::Scoped tm_j(timers::SC_T_JET);
        s.scales.state_scale_vector(s.net, ws.state_scale);
        jet.build(a, z_a.data(), ws.state_scale.data(), h * std::ldexp(1.0, -(s.d.Lm + 1)));
        timers::count(jet.ok ? timers::SC_JET : timers::SC_JET_FAIL);
        if (!jet.ok) return 0;
        timers::count(timers::SC_KSUM, jet.K);
    }
    timers::Scoped tm_f(timers::SC_T_FINE);
    const int32_t nf = std::min(static_cast<int32_t>(lv.size()), s.L - s.d.Lm), Kj = jet.K;
    // Wg = u Cev[:, :n]^T (K x nev), Ws = (u .* sgn(z_a)) Cabs[:, :n]^T (K x nev)
    ws.jet_us.resize(static_cast<size_t>(Kj) * n);
    for (int32_t k = 0; k < Kj; ++k) {
        const double* uk = jet.u.data() + static_cast<size_t>(k) * n;
        double* us = ws.jet_us.data() + static_cast<size_t>(k) * n;
        for (int32_t c = 0; c < n; ++c) us[c] = (z_a[c] > 0.0) ? uk[c] : ((z_a[c] < 0.0) ? -uk[c] : 0.0);
    }
    ws.jet_wg.resize(static_cast<size_t>(Kj) * nev);
    ws.jet_ws.resize(static_cast<size_t>(Kj) * nev);
    s.bl.gemm(false, true, Kj, nev, n, 1.0, jet.u.data(), n, a.Cev.ptr(), N, 0.0, ws.jet_wg.data(), nev);
    s.bl.gemm(false, true, Kj, nev, n, 1.0, ws.jet_us.data(), n, a.Cabs.ptr(), N, 0.0, ws.jet_ws.data(), nev);
    for (int32_t i = 0; i < nf; ++i) {
        const double tau = h * std::ldexp(1.0, -lv[i]);
        double* dzr = ws.pi_dZ.data() + static_cast<size_t>(i) * N;
        double* zr = ws.pi_Z.data() + static_cast<size_t>(i) * N;
        jet.eval(tau, dzr);
        for (int32_t c = 0; c < N; ++c) zr[c] = z_a[c] + dzr[c];
        double* gr = ws.pi_G.data() + static_cast<size_t>(i) * nev;
        double* sr = ws.pi_S.data() + static_cast<size_t>(i) * nev;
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
        compute_event_tolerance(nev, sr, s.floor, s.knees, ws.pi_TOL.data() + static_cast<size_t>(i) * nev);
    }
    return nf;
}

// the points h 2^-L, .., h/2 of the first step, read from its start: stiff transients right after a change (python:
// integrate.scan_initial_dyadics)
static void scan_initial_dyadics(Interval& s) {
    const Alg& a = s.a;
    const int32_t n = s.n, N = s.N, nev = s.nev, L = s.L;
    const double h = s.h;
    const std::vector<double>& z_a = s.z_a;
    IntegratorWorkspace& ws = s.ws;
    // levels L, L-1, ..., lmin with h 2^-l < span, in time order
    int32_t lmin =
        (s.span > 0.5 * h) ? 1 : std::max<int32_t>(1, static_cast<int32_t>(std::floor(std::log2(h / s.span))) + 1);
    while (lmin <= L && h * std::ldexp(1.0, -lmin) >= s.span) ++lmin;
    const int32_t cnt = L - lmin + 1;
    if (cnt <= 0) return;
    timers::Scoped tm_s(timers::PI_SCAN);
    std::vector<int32_t>& lv = ws.pi_lv;
    lv.resize(cnt);
    for (int32_t i = 0; i < cnt; ++i) lv[i] = L - i;

    std::vector<double>&dZ = ws.pi_dZ, &Z = ws.pi_Z, &Z_abs = ws.pi_Zabs, &G = ws.pi_G, &S = ws.pi_S, &TOL = ws.pi_TOL;
    dZ.assign(static_cast<size_t>(cnt) * N, 0.0);
    Z.resize(static_cast<size_t>(cnt) * N);
    Z_abs.resize(static_cast<size_t>(cnt) * N);
    G.resize(static_cast<size_t>(cnt) * nev);
    S.resize(static_cast<size_t>(cnt) * nev);
    TOL.resize(static_cast<size_t>(cnt) * nev);
    const int32_t nf = read_on_jet(s, lv);
    {
        timers::Scoped tm_c(timers::SC_T_COARSE);
        for (int32_t i = nf; i < cnt; ++i) {
            double* dzr = dZ.data() + static_cast<size_t>(i) * N;
            double* zr = Z.data() + static_cast<size_t>(i) * N;
            if (n > 0) s.bl.gemv(false, n, N, 1.0, s.d.E(lv[i]).ptr(), z_a.data(), 0.0, dzr);
            for (int32_t c = 0; c < N; ++c) zr[c] = z_a[c] + dzr[c];
        }
        const size_t o_g = static_cast<size_t>(nf) * nev;
        if (cnt > nf)
            read_rows(s, cnt - nf, Z.data() + static_cast<size_t>(nf) * N, Z_abs.data(), G.data() + o_g, S.data() + o_g,
                      TOL.data() + o_g);
    }

    std::vector<uint8_t>& armed = ws.armed_next;
    armed.resize(nev);
    int32_t k = first_crossing(G.data(), TOL.data(), cnt, nev, s.armed.data(), s.suppressed, armed.data());
    HumpResult peak;
    if (s.opts.hump) {
        // scan intervals (Z[i-1], Z[i]) of level lv[i-1] = L - i + 1; only those coarser than the time-resolution level Lb can
        // hide a maximum that matters
        const int32_t last = (k >= 0) ? k : (cnt - 1);
        const int32_t j0 = std::max<int32_t>(L - s.Lb + 1, 0);
        const int32_t m = last - j0;
        if (m >= 1) {
            std::vector<double>& D = ws.Dz;
            D.resize(static_cast<size_t>(m + 1) * nev);
            s.bl.gemm(false, true, m + 1, nev, N, 1.0, Z.data() + static_cast<size_t>(j0) * N, N, a.CevM.ptr(), N, 0.0,
                      D.data(), nev);
            if (turns(D.data(), m, nev)) {
                std::vector<uint8_t> before(static_cast<size_t>(nev));
                first_crossing(G.data(), TOL.data(), j0, nev, s.armed.data(), s.suppressed, before.data());
                const size_t o_z = static_cast<size_t>(j0) * N, o_g = static_cast<size_t>(j0) * nev;
                peak = interior_maximum(a, s.d, Z.data() + o_z, dZ.data() + o_z, G.data() + o_g, D.data(), TOL.data() + o_g, m,
                                        lv.data() + j0, before.data(), s.suppressed, s.Lb);
                if (peak.found) {
                    k = peak.interval_idx + j0;        // a maximum between Z[k-1] and Z[k]
                    first_crossing(G.data(), TOL.data(), k, nev, s.armed.data(), s.suppressed, armed.data());
                }
            }
        }
    }
    s.armed.swap(armed);
    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(k) * N;
    if (k > 0) {
        s.z.assign(Z.begin() + row - N, Z.begin() + row);
        s.dz.assign(dZ.begin() + row - N, dZ.begin() + row);
        s.path.assign(1, lv[k - 1]);
    }
    if (peak.found)
        locate_crossing(s, lv[k - 1], peak);
    else if (k >= 0)
        locate_crossing(s, lv[std::max(k - 1, 0)], Z.data() + row, dZ.data() + row, {lv[k]});
}

// the next kc base steps from the current point: ws.inc, the state rows of their increments from it, and ws.Z, their states;
// returns the powers of the step
static std::shared_ptr<const PowerBlock> read_chunk(Interval& s, int32_t kc) {
    const int32_t n = s.n, N = s.N;
    auto powers = s.d.get_powers(kc);
    s.ws.inc.resize(static_cast<size_t>(kc) * n);
    s.ws.Z.resize(static_cast<size_t>(kc) * N);
    const double* z = s.z.data();
    // inc[r] = P[r] @ z for all r at once: the kc blocks are contiguous rows of the PowerBlock
    if (n > 0) s.bl.gemv(false, kc * n, N, 1.0, powers->row_block(0), z, 0.0, s.ws.inc.data());
    for (int32_t r = 0; r < kc; ++r) {
        const double* inc = s.ws.inc.data() + static_cast<size_t>(r) * n;
        double* Z = s.ws.Z.data() + static_cast<size_t>(r) * N;
        for (int32_t c = 0; c < n; ++c) Z[c] = z[c] + inc[c];
        for (int32_t c = n; c < N; ++c) Z[c] = z[c];
    }
    return powers;
}

// the base steps, vectorized in chunks (python: integrate.scan_standard_steps)
static void scan_standard_steps(Interval& s) {
    if (s.K == 0) return;
    timers::Scoped tm_st(timers::PI_STEPS);
    const Alg& a = s.a;
    const int32_t n = s.n, N = s.N, nev = s.nev;
    const double h = s.h;
    IntegratorWorkspace& ws = s.ws;
    std::vector<double>&inc = ws.inc, &Z = ws.Z, &Z_abs = ws.Z_abs, &G = ws.G, &S = ws.S, &TOL = ws.TOL, &D = ws.Dz;
    std::vector<uint8_t>& armed = ws.armed_next;
    // First chunk: as many steps as cost about one call overhead (CHUNK_RAMP_MACS multiply-adds for the state rows, the event
    // rows, their scales and the derivative rows), then doubling up to the chunk width.  An interval that ends in its first
    // steps (diode chains: most of them) does not compute and check a full chunk, nor build the power table for it.  Depends
    // only on the dimensions, not on history.
    const int32_t width = s.d.get_power_width();
    int32_t kc_lim = width;
    const double per_step = static_cast<double>(n) * N + 3.0 * static_cast<double>(nev) * N;
    while (kc_lim > 1 && static_cast<double>(kc_lim) * per_step > CHUNK_RAMP_MACS) kc_lim >>= 1;

    while (s.steps < s.K) {
        const int32_t kc = static_cast<int32_t>(std::min<int64_t>(kc_lim, s.K - s.steps));
        timers::count(timers::PI_CHUNKS);
        timers::count(timers::PI_NSTEPS, kc);
        const auto powers = read_chunk(s, kc);
        Z_abs.resize(static_cast<size_t>(kc) * N);
        G.resize(static_cast<size_t>(kc) * nev);
        S.resize(static_cast<size_t>(kc) * nev);
        TOL.resize(static_cast<size_t>(kc) * nev);
        read_rows(s, kc, Z.data(), Z_abs.data(), G.data(), S.data(), TOL.data());
        armed.resize(nev);
        int32_t k = first_crossing(G.data(), TOL.data(), kc, nev, s.armed.data(), s.suppressed, armed.data());
        track_diode_currents(s.scales.diode_maximum, a, G.data(), k >= 0 ? k + 1 : kc);

        HumpResult peak;
        if (s.opts.hump) {
            const int32_t m = (k >= 0 ? k : kc - 1) + 1;        // steps up to the crossing or the end of the chunk
            D.resize(static_cast<size_t>(m + 1) * nev);
            s.bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), s.z.data(), 0.0, D.data());
            s.bl.gemm(false, true, m, nev, N, 1.0, Z.data(), N, a.CevM.ptr(), N, 0.0, D.data() + nev, nev);
            if (turns(D.data(), m, nev)) {
                std::vector<double>& Gr = ws.Gr;
                Gr.resize(static_cast<size_t>(m + 1) * nev);
                s.bl.gemv(false, nev, N, 1.0, a.Cev.ptr(), s.z.data(), 0.0, Gr.data());
                std::copy_n(G.data(), static_cast<size_t>(m) * nev, Gr.data() + nev);
                // necessary condition for a maximum that can reach a threshold >= 0: tangent-line bound with the factor-2
                // margin of interior_maximum
                bool reaches = false;
                for (size_t i = 0; i < static_cast<size_t>(m) * nev && !reaches; ++i) {
                    const double ga = Gr[i], gb = Gr[i + nev], da = D[i], db = D[i + nev];
                    if (!(da > 0.0 && db < 0.0)) continue;
                    double at = (gb - ga - db * h) / (da - db);
                    if (!std::isfinite(at)) at = 0.0;
                    at = std::clamp(at, 0.0, h);
                    reaches = 2.0 * (ga + da * at) - std::max(ga, gb) >= 0.0;
                }
                if (reaches) peak = maximum_after(s, m, Z.data(), inc.data(), Gr.data(), D.data(), TOL.data(), 0);
            }
        }
        if (peak.found) {
            k = peak.interval_idx - 1;                 // a maximum before Z[k], after Z[k - 1] or the current point (k = 0)
            first_crossing(G.data(), TOL.data(), k, nev, s.armed.data(), s.suppressed, armed.data());
        }
        s.armed.swap(armed);
        const int32_t passed = k >= 0 ? k : kc;        // steps before the event
        if (passed > 0) {
            s.transport(powers->row_block(passed - 1));
            s.keep(Z.data(), passed);
            s.scales.track(Z.data(), passed, N);
            s.steps += passed;
        }
        if (k >= 0) {
            ws.dz_next.resize(static_cast<size_t>(N));
            s.increment_to(inc.data() + static_cast<size_t>(k) * n, ws.dz_next.data());
            if (k > 0) {
                s.move(inc.data() + static_cast<size_t>(k - 1) * n);
                std::copy_n(Z.data() + static_cast<size_t>(k - 1) * N, N, s.z.data());
            }
            if (peak.found) locate_crossing(s, 0, peak);
            else locate_crossing(s, 0, Z.data() + static_cast<size_t>(k) * N, ws.dz_next.data(), {0});
            return;
        }
        s.move(inc.data() + static_cast<size_t>(kc - 1) * n);
        kc_lim = std::min(2 * kc_lim, width);
    }
}

// the guards at the state z of an interval: their values, their event tolerances and, where asked, their rates
static void read_guards(const Interval& s, const double* z, bool with_rate, GuardPoint& out) {
    const Alg& a = s.a;
    const size_t nev = static_cast<size_t>(s.nev);
    out.value.resize(nev);
    out.tolerance.resize(nev);
    out.rate.resize(nev);
    s.bl.gemv(false, s.nev, s.N, 1.0, a.Cev.ptr(), z, 0.0, out.value.data());
    if (with_rate) s.bl.gemv(false, s.nev, s.N, 1.0, a.CevM.ptr(), z, 0.0, out.rate.data());
    tolerance_at(s, z, s.ws.scale, out.tolerance.data());
}

// the binary sub-steps `bits` from the current point; maxima: with the search for interior maxima in each (python:
// integrate.pass_remainder)
static void pass_remainder(Interval& s, const std::vector<int32_t>& bits, bool maxima) {
    const int32_t n = s.n, N = s.N, nev = s.nev;
    IntegratorWorkspace& ws = s.ws;
    GuardPoint &left = ws.left, &right = ws.right;
    std::vector<double>&z = ws.z_next, &dz = ws.dz_next;
    z.resize(static_cast<size_t>(N));
    dz.resize(static_cast<size_t>(N));
    ws.inc.resize(static_cast<size_t>(n));
    if (maxima) read_guards(s, s.z.data(), true, left);
    for (int32_t l : bits) {
        if (n > 0) s.bl.gemv(false, n, N, 1.0, s.d.E(l).ptr(), s.z.data(), 0.0, ws.inc.data());
        s.increment_to(ws.inc.data(), dz.data());
        for (int32_t c = 0; c < N; ++c) z[c] = s.z_a[c] + dz[c];
        const bool search = maxima && l < s.Lb;
        read_guards(s, z.data(), search, right);
        const double *gn = right.value.data(), *tn = right.tolerance.data();
        bool crossed = false;
        for (int32_t j = 0; j < nev && !crossed; ++j)
            crossed = s.armed[j] ? gn[j] >= 0.0
                                 : (!s.suppressed || !s.suppressed[j]) && gn[j] > UNARMED_THRESHOLD_FACTOR * tn[j];
        if (search && !crossed) {
            bool turning = false;
            for (int32_t j = 0; j < nev && !turning; ++j)
                turning = left.rate[j] > 0.0 && right.rate[j] < 0.0 &&
                          left.value[j] < UNARMED_THRESHOLD_FACTOR * left.tolerance[j] &&
                          gn[j] < UNARMED_THRESHOLD_FACTOR * tn[j];
            if (turning) {
                auto rows = [](const std::vector<double>& p, const std::vector<double>& q) {
                    std::vector<double> both(p);
                    both.insert(both.end(), q.begin(), q.end());
                    return both;
                };
                const HumpResult peak = maximum_after(s, 1, z.data(), ws.inc.data(), rows(left.value, right.value).data(),
                                                      rows(left.rate, right.rate).data(), tn, l);
                if (peak.found) {
                    locate_crossing(s, l, peak);
                    return;
                }
            }
        }
        if (crossed) {
            std::vector<int32_t> path_hi = s.path;
            path_hi.push_back(l);
            locate_crossing(s, l, z.data(), dz.data(), path_hi);
            return;
        }
        for (int32_t j = 0; j < nev; ++j)
            if (gn[j] < -tn[j]) s.armed[j] = 1;
        s.z.swap(z);
        s.dz.swap(dz);
        std::swap(left, right);
        s.path.push_back(l);
    }
}

// the binary sub-steps of the remainder; where a guard rises at its start and falls at its end they are passed again with the
// search for interior maxima in each (python: integrate.scan_dyadic_remainder)
static void scan_dyadic_remainder(Interval& s) {
    const std::vector<int32_t> bits = s.tail();
    if (bits.empty()) return;
    timers::Scoped tm_rm(timers::PI_REM);
    IntegratorWorkspace& ws = s.ws;
    if (s.opts.hump) {
        ws.z_start = s.z;
        ws.dz_start = s.dz;
        ws.armed_start = s.armed;
    }
    pass_remainder(s, bits, false);
    if (s.hit || !s.opts.hump) return;
    GuardPoint& end = ws.right;
    read_guards(s, s.z.data(), true, end);
    std::vector<double>& rate = ws.left.rate;          // at the start
    rate.resize(static_cast<size_t>(s.nev));
    s.bl.gemv(false, s.nev, s.N, 1.0, s.a.CevM.ptr(), ws.z_start.data(), 0.0, rate.data());
    bool turning = false;
    for (int32_t j = 0; j < s.nev && !turning; ++j)
        turning = rate[j] > 0.0 && end.rate[j] < 0.0 && end.value[j] < UNARMED_THRESHOLD_FACTOR * end.tolerance[j];
    if (!turning) return;
    s.z.swap(ws.z_start);
    s.dz.swap(ws.dz_start);
    s.armed.swap(ws.armed_start);
    s.path.clear();
    pass_remainder(s, bits, true);
}

// the precise flow without guards: steps on the pair tables, beyond OBSERVED_STEPS (where no step states are kept) by
// doublings of the base step, the sensitivity on their high words (python: integrate.advance_stiff_free)
static void advance_stiff_free(Interval& s) {
    const PreciseFlow& flow = *s.flow;
    PairState& z = s.pair;
    const int64_t stepped = s.grid ? s.K : std::min(s.K, OBSERVED_STEPS);
    for (; s.steps < stepped; ++s.steps) {
        z = flow.step(std::move(z), 0);
        s.transport(s.d.E(0).ptr());
        s.keep(z.hi.data(), 1);
        if (StateScales::observed_step(s.steps + 1)) s.scales.track(z.hi.data());
    }
    if (s.K > stepped) {
        const std::vector<double> from = z.hi;
        std::vector<double> inc(static_cast<size_t>(s.n)), sample(static_cast<size_t>(s.N));
        int32_t b = 0;
        for (int64_t count = s.K - stepped; count; count >>= 1, ++b) {
            const auto power = s.d.pair_power(b);
            apply_E_top_vec(s.bl, s.n, s.N, power->rows.hi.ptr(), from.data(), inc.data(), sample.data());
            s.scales.track(sample.data());                     // 2^b steps from there (observed_step)
            if (!(count & 1)) continue;
            pair_step(*power, z);
            s.transport(power->rows.hi.ptr());
        }
        s.steps = s.K;
    }
    s.path = s.tail();
    z = flow.advance(std::move(z), s.path);
    s.z = z.hi;
    pair_increment(z, s.start, s.dz);
}

// binary64 stepping without guards: base steps in chunks, beyond OBSERVED_STEPS (where no step states are kept) by doublings
// (python: integrate.advance_event_free)
static void advance_event_free(Interval& s) {
    const int32_t n = s.n, N = s.N;
    std::vector<double>&inc = s.ws.inc, &Z = s.ws.Z;
    const int64_t stepped = s.grid ? s.K : std::min(s.K, OBSERVED_STEPS);
    const int32_t width = std::max<int32_t>(1, s.d.get_power_width());
    while (s.steps < stepped) {
        const int32_t kc = static_cast<int32_t>(std::min<int64_t>(width, stepped - s.steps));
        const auto powers = read_chunk(s, kc);
        for (int32_t r = 0; r < kc; ++r)
            if (StateScales::observed_step(s.steps + r + 1)) s.scales.track(Z.data() + static_cast<size_t>(r) * N);
        s.keep(Z.data(), kc);
        s.move(inc.data() + static_cast<size_t>(kc - 1) * n);
        s.transport(powers->row_block(kc - 1));
        s.steps += kc;
    }
    inc.resize(static_cast<size_t>(n));
    if (s.K > stepped && n > 0) {
        Matrix power = s.d.E_top[0];               // of 2^b steps, (n x N)
        Matrix acc = Matrix::zeros(n, N);          // of the steps of the bits of the count passed
        Matrix tmp(n, N);
        std::vector<double> sample(static_cast<size_t>(N));
        for (int64_t count = s.K - stepped; count;) {
            apply_E_top_vec(s.bl, n, N, power.ptr(), s.z.data(), inc.data(), sample.data());
            s.scales.track(sample.data());         // 2^b steps from there (observed_step)
            if (count & 1) {
                // acc = acc + power + acc[:, :n] @ power
                for (size_t i = 0; i < acc.size(); ++i) tmp.data[i] = power.data[i] + acc.data[i];
                s.bl.gemm(false, false, n, N, n, 1.0, acc.ptr(), N, power.ptr(), N, 1.0, tmp.ptr(), N);
                acc.data.swap(tmp.data);
            }
            count >>= 1;
            if (count) {
                // power = 2 * power + power[:, :n] @ power
                std::memcpy(tmp.ptr(), power.ptr(), power.nbytes());
                s.bl.gemm(false, false, n, N, n, 1.0, power.ptr(), N, power.ptr(), N, 2.0, tmp.ptr(), N);
                power.data.swap(tmp.data);
            }
        }
        s.bl.gemv(false, n, N, 1.0, acc.ptr(), s.z.data(), 0.0, inc.data());
        s.move(inc.data());
        s.transport(acc.ptr());
    }
    s.steps = s.K;
    s.path = s.tail();
    for (int32_t l : s.path) {
        if (n > 0) s.bl.gemv(false, n, N, 1.0, s.d.E(l).ptr(), s.z.data(), 0.0, inc.data());
        s.move(inc.data());
    }
}

// the end of the interval, at t_b or at its event: the sensitivity over the dyadic levels, the time (returned), the recorder's
// piece (python: integrate.finish_interval)
static double finish_interval(Interval& s, const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
                              const std::shared_ptr<const Dyn>& base, bool same_piece) {
    if (s.Jz)
        for (int32_t l : s.path) s.transport(d->E(l).ptr());
    double t_end = s.t_b;
    if (s.hit) {
        // binary64 stepping on tables from the exact stamps: the verdicts at the crossing read the vector field of a stiff
        // configuration on the pair trajectory to it (the binary64 state's rounding along the fast modes, carried through the
        // stiff generator, would exceed the field of the surviving modes)
        if (!s.flow && d->precise_M) s.event.field_z = pair_replay(*d, s.z_a.data(), s.steps, s.path);
        s.z = s.event.z;
        if (!s.flow) s.dz.swap(s.event.dz);
        double fine = 0.0;
        for (int32_t l : s.path) fine += s.h * std::ldexp(1.0, -l);
        t_end = std::min(s.t_b, s.t_a + static_cast<double>(s.steps) * s.h + fine);
    }
    if (s.run.rec)
        s.run.rec->on_piece(a, d, base, same_piece, s.t_a, t_end, s.z_a.data(), s.z.data(), s.grid ? s.grid->data() : nullptr,
                            static_cast<int32_t>(s.steps), s.path, std::move(s.start), s.pair);
    return t_end;
}

// propagate configuration a on the grid of d from the state of the run to t_b or to the first state event.  end is filled with
// what the interval returns; the run keeps its state, its sensitivity goes on.  base: the configuration's base propagator, d
// or the one it is a coarser grid of (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on
// (python: integrate.propagate_interval)
static void propagate_interval(Run& run, const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
                               const std::shared_ptr<const Dyn>& base, double t_b, bool same_piece, IntervalResult& end) {
    timers::Scoped tm_pi(timers::PI_START);
    if (t_b <= run.t) {
        // no time passes: what is handed in is the end
        const PairState* handed = run.carry.unrounded(run.z);
        end.t = run.t;
        end.z = run.z;
        end.hit = false;
        end.dz.assign(run.z.size(), 0.0);
        end.armed = run.carry.armed;
        end.pair = handed ? *handed : PairState();
        return;
    }
    Interval s(run, *a, *d, t_b, end);
    if (s.nev > 0) {
        open_guards(s);
        if (s.flow) {
            scan_stiff_guards(s);
        } else {
            if (s.opts.scan) scan_initial_dyadics(s);
            if (!s.hit) scan_standard_steps(s);
            if (!s.hit) scan_dyadic_remainder(s);
        }
    } else if (s.flow) {
        advance_stiff_free(s);
    } else {
        advance_event_free(s);
    }
    end.t = finish_interval(s, a, d, base, same_piece);
}

// ============================================================================
// The start of a run
// ============================================================================
// the configuration at the start state is the instantaneous solver's decision, jumps included: it enters a
// configuration whose loop / cut-set constraints the start state violates only where the ideal pairs carry their impulses
// forward.  This projects onto the constraints of the chosen configuration
// and re-solves at the projected state until the configuration is stable.  A jump into a configuration the solver
// entered by changing pair modes is reported in start_jumps (the pairs, resistive energy), a jump of the ordinary
// start projection in start_projections; both in start_energy with the threshold loss V_F dQ.  exact: the start state
// carries no event-location error (a section start is a located crossing: not exact).  allowance: that of the transition out
// of the configuration a continued run was left in (python: integrate.consistent_start)
void consistent_start(Run& run, bool exact, const Allowance& allowance) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    const Decision decision{.jump = true, .exact = exact, .allowance = allowance};
    const ConfigKey key_in = run.key;
    run.key = run.resolve(run.key, decision);
    auto a = run.configuration(run.key);
    if (!a->cons.any()) return;
    const std::vector<double> x_b(run.z.begin(), run.z.begin() + net.n);
    std::vector<double> v, allowed, scale;
    constraint_residual(*a, run.z.data(), v);
    context.jump_allowance(*a, run.z.data(), allowance, allowed, scale);
    int32_t worst = -1;
    double worst_ratio = 1.0;
    for (int32_t i = 0; i < static_cast<int32_t>(v.size()); ++i) {
        const double ratio = std::abs(v[i]) / allowed[i];
        if (std::abs(v[i]) > allowed[i] && ratio > worst_ratio) {
            worst_ratio = ratio;
            worst = i;
        }
    }
    std::string label;
    ConfigKey key_j;
    if (worst >= 0) {
        label = constraint_label(*a, worst, "capacitor-loop", "inductor cut-set", "constraint");
        key_j = a->key;
    }
    double e_res = 0.0;
    for (int it = 0; it < 40; ++it) {
        constraint_residual(*a, run.z.data(), v);
        e_res += 0.5 * dot_n(static_cast<int32_t>(v.size()), v.data(), v.data());
        project_state(run, *a, false);
        ConfigKey key = run.resolve(run.key, decision);
        if (key == run.key) break;
        run.key = std::move(key);
        a = run.configuration(run.key);
        if (!a->cons.any()) break;
    }
    if (worst >= 0) {
        double e_vf = 0.0;
        try {
            e_vf = threshold_jump_loss(net, key_j, x_b.data(), run.z.data());
        } catch (...) {
            e_vf = std::numeric_limits<double>::quiet_NaN();
        }
        std::string changed;
        for (int32_t j = 0; j < net.nd; ++j)
            if (key_j[net.nsw + j] != key_in[net.nsw + j]) changed += (changed.empty() ? "" : ", ") + net.d_names[j];
        (changed.empty() ? run.start_projections : run.start_jumps).emplace_back(changed.empty() ? label : changed, e_res);
        run.start_energy.push_back({changed.empty() ? label : changed, e_res, e_vf, e_res + e_vf});
    }
    context.scales.update(net, run.z.data());
    if (!run.start_jumps.empty()) ++context.stats.start_jumps;
}

// the left limit of a fresh start (returned): the gates of the run with the edges at t0 undone, their combinational outputs,
// the comparator levels at the state in the configuration of those bits, the outputs again; the gates of the run take the
// levels and the outputs of that left limit (python: integrate.left_limit_bits)
std::vector<int32_t> left_limit_bits(Run& run) {
    const DiscreteNet& disc = *run.discrete();
    std::vector<int32_t> prev = run.gv;
    for (const auto& [gate, value] : run.context.timing.edges_at(run.t)) prev[gate] = 1 - value;
    disc.combine(prev, true);
    const auto a = run.configuration(run.context.scheduled_key(run.key, prev));
    if (disc.comparator_levels(run.context.triggers, *a, run.z.data(), prev)) disc.combine(prev, true);
    for (int32_t bit : disc.comparators) run.gv[bit] = prev[bit];
    for (const auto& node : disc.nodes)
        for (int32_t bit : node.outs) run.gv[bit] = prev[bit];
    return prev;
}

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

// the discrete layer at the start of a run that is not continued: the scheduled edges at t0 act at the start of the run
// (start-inclusive: x0 holds the registers at t0-); a fresh start builds its left limit first (left_limit_bits); the edges
// at t0 then propagate through the logic network as at any instant.  z_left: the state with the generators at their left
// limits where t0 is a source knot, else empty.  The sampled blocks clocked are appended to clocked (python:
// integrate.start_logic)
void start_logic(Run& run, bool fresh, const std::vector<double>& z_left, ClockedBlocks& clocked) {
    std::vector<int32_t> before;
    if (fresh) {
        before = left_limit_bits(run);
    } else {
        if (!run.discrete()->comparators.empty() && run.section < 0)
            correct_comparators(run, run.key, z_left.empty() ? run.z.data() : z_left.data(), run.gv, clocked);
        if (!z_left.empty()) {
            // given gates at a source knot: the comparators and the triggers take the knot's jump and the logic network
            // settles before the edges at t0 act
            const auto a = run.configuration(run.key);
            Settled settled = settle_sensed_gates(run, {.a = a, .gv = run.gv, .gradient = run.fixed_time(), .z_left = z_left},
                                                  run.gv, run.schedule, run.discrete(),
                                                  {.jump = true, .allowance = {a->cons.rounding}});
            clocked.insert(clocked.end(), settled.clocked.begin(), settled.clocked.end());
            run.key = std::move(settled.key);
            suppress_fired(run.suppress, settled.fired, settled.armed, *run.configuration(run.key));
        }
        before = run.gv;
        for (const auto& [gate, value] : run.context.timing.edges_at(run.t)) before[gate] = 1 - value;
    }
    run.discrete()->settle(run.t, before, run.gv, run.schedule, run.fixed_gradient());
    run.key = run.scheduled_key(run.key);
    run.discrete()->clocked(before, run.gv, run.configuration(run.key), clocked);
}

// from the arguments of run_core to the state and configuration the first interval starts from (python: integrate.start_run)
void start_run(Run& run, const RunRequest& request) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    const bool continued = request.key0 && run.section < 0, fresh = !request.gv0;
    context.scales.init_for_run(net, context.opts, run.z.data());
    std::optional<StartInstant> start;
    std::vector<double> z_left;
    ClockedBlocks clocked;
    const DiscreteNet* disc = run.discrete();
    if (continued) {
        if (disc && fresh) left_limit_bits(run);
        start.emplace(run, *request.key0);
        clocked = start->corrected;
        if (disc && !start->jump) {
            disc->settle(run.t, start->gv, run.gv, run.schedule, start->gradient ? &*start->gradient : nullptr);
            disc->clocked(start->gv, run.gv, start->configuration(run), clocked);
        }
        run.key = run.scheduled_key(start->key);
        // the field before an action due at t0, carried through the projections of the start (the reset-map
        // saltation of take_inputs)
        if (start->timed) append_column(run.Jz, run.flow(*start->configuration(run)));
        if (!start->clocked.empty()) start->Jz_given = run.Jz;
    } else {
        // a start from given gates at a source knot: the knot's jump is an instant of this run (the previous run ended at its
        // left limit), its trigger crossings are judged from the generators' left limits
        if (!fresh) z_left = left_sources(run);
        if (disc) {
            start_logic(run, fresh, z_left, clocked);
            z_left.clear();                     // the logic network has judged the knot
        }
    }
    consistent_start(run, run.section < 0,
                     start && start->changed() ? Allowance{start->configuration(run)->cons.rounding} : Allowance{});
    run.key_start = run.key;
    run.z_start = run.z;
    run.increments.assign(run.z.size(), 0.0);
    if (request.suppress0) run.suppress.insert(request.suppress0->begin(), request.suppress0->end());
    std::optional<OpeningEvents> opening;
    if (run.rec && continued) opening.emplace(static_cast<int32_t>(run.gv.size()), net.N);
    RecorderSink* sink = opening ? &*opening : nullptr;
    std::vector<uint8_t> armed;              // the arming a settlement of guards at t0 leaves (empty: none)
    if (start && start->changed()) {
        const auto above = standing_above(*start->configuration(run), start->z.data(), context.viq());
        run.suppress.insert(above.begin(), above.end());
        armed = start_transition(run, *start, clocked, sink);
    }
    if (!clocked.empty()) {
        resolve_instant(run, {.a = run.configuration(run.key), .gv = run.gv, .armed = std::move(armed),
                              .gradient = start ? start->gradient : std::nullopt, .clocked = std::move(clocked)}, sink);
        armed = std::move(run.carry.armed);
    }
    if (!z_left.empty()) {
        std::vector<double> left = run.z;
        for (const auto& g : context.timing.sources->gens) std::copy_n(z_left.begin() + g.offset, g.dim, left.begin() + g.offset);
        resolve_instant(run, {.a = run.configuration(run.key), .gv = run.gv, .gradient = run.fixed_time(), .z_left = left}, nullptr);
        armed = std::move(run.carry.armed);
    }
    if (disc && fresh && !continued) {
        // a fresh start: the comparators read their inputs after the start's register writes (the configuration
        // follows their bits)
        const std::vector<int32_t> before = run.gv;
        const auto a = run.configuration(run.key);
        if (disc->comparator_levels(context.triggers, *a, run.z.data(), run.gv)) {
            disc->settle(run.t, before, run.gv, run.schedule, run.fixed_gradient());
            Instant instant{.a = a, .gv = run.gv, .gradient = run.fixed_time(), .z_left = run.z};
            disc->clocked(before, run.gv, a, instant.clocked);
            resolve_instant(run, std::move(instant), nullptr);
            armed = std::move(run.carry.armed);
        }
    }
    const auto a = run.configuration(run.key);
    if (!armed.empty()) {
        // the first interval arms its guards as at any point, and those the settlement left with their crossing due
        run.ws.opening.read(*a, run.z.data(), context.viq());
        run.carry.armed = run.ws.opening.all(&GuardReading::point_armed);
        for (size_t i = 0; i < armed.size(); ++i)
            if (armed[i]) run.carry.armed[i] = 1;
    }
    if (request.suppress0)
        // read at the left limit of a continued run, as the run before it reads its own set at its end
        run.suppress_start = start ? stated_suppression(*request.suppress0, *start->configuration(run), start->z_given.data(),
                                                        context.viq())
                                   : stated_suppression(*request.suppress0, *a, run.z.data(), context.viq());
    const auto above = standing_above(*a, run.z.data(), context.viq());
    run.suppress.insert(above.begin(), above.end());
    if (run.rec) run.rec->on_begin(run.t0, run.t1, run.z.data(), run.key, run.gv.data());
    if (opening) opening->replay(*run.rec);
    if (context.call.has_density_abort) throw PwlException(context.call.density_abort);
    ++context.stats.n_runs;
}

// ============================================================================
// The loop of a run
// ============================================================================
// the end of an interval of no length at the zero of the guard that a sliding segment ended on, which is an event there;
// false where configuration a has no such guard (python: integrate.located_event)
bool located_event(Run& run, const Alg& a, IntervalResult& end) {
    const auto row = a.ev_row.find(*run.exit_guard);
    run.exit_guard.reset();
    if (row == a.ev_row.end()) return false;
    EventCrossing& ev = end.ev;
    ev = EventCrossing();
    ev.z = ev.zlo = run.z;
    ev.dz.assign(run.z.size(), 0.0);
    ev.crossed.assign(static_cast<size_t>(a.Cev.rows), 0);
    ev.crossed[static_cast<size_t>(row->second)] = 1;
    run.ws.opening.read(a, run.z.data(), run.context.viq());
    opening_arming(run.ws.opening, run.carry, ev.armed);
    ev.armed[static_cast<size_t>(row->second)] = 1;
    end.t = run.t;
    end.hit = true;
    end.armed = ev.armed;
    end.pair.clear();
    return true;
}

bool any_crossed(const EventCrossing& ev) {
    return std::any_of(ev.crossed.begin(), ev.crossed.end(), [](uint8_t c) { return c != 0; });
}

// whether the event ev of configuration a, found before the stop t_stop, belongs to what follows at its time: a guard
// that reaches zero at a scheduled instant whose changes jump z (a source step, a register write) is judged across that
// instant, from its left limit to its right limit, not as a state event before it; a passive diode
// transition coincident with the next run's opening gate edge is resolved with that edge by the start of that run (python:
// integrate.judged_later)
bool judged_later(const Run& run, const Alg& a, const EventCrossing& ev, double t_stop) {
    if (t_stop < run.t1 && t_stop - run.t <= run.schedule.width && instant_jumps(run, t_stop)) return true;
    if (run.t != run.t1 || run.section >= 0 || run.context.timing.edges_at(run.t).empty()) return false;
    for (size_t i = 0; i < ev.crossed.size(); ++i)
        if (ev.crossed[i] && a.ev_kind[i] != EV_DON && a.ev_kind[i] != EV_DOFF) return false;
    return true;
}

// propagate configuration a (base propagator d) to t_stop or the first state event: the parts of the interval on its base and
// coarser grid and between the cuts of a record.  end: that of the last part; false where what was found is a contact that is
// no crossing before t_stop (python: integrate.propagate_to_stop)
bool propagate_to_stop(Run& run, const std::shared_ptr<const Alg>& a, std::shared_ptr<const Dyn> d, double t_stop,
                       IntervalResult& end) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    // the grid of the interval: the base grid, or from the time the oscillatory modes that set the base step have
    // decayed below the guards' event tolerances the grid of 2^j base steps (choose_stride).  A
    // recorded interval on two grids is one piece (its base part continued on the coarse grid).
    std::shared_ptr<const Dyn> d_next;
    const std::shared_ptr<const Dyn> d_base = d;   // the parent of a coarse grid, held while it steps
    double t_grid = t_stop;
    bool same_piece = false;
    const double span = t_stop - run.t;
    if (!d->extended && !d->precise_M && a->Cev.rows > 0 && span > 2.0 * d->h &&
        span / d->h > tier_cost_steps(net.n, net.N, a->Cev.rows)) {
        const StepTiers& tt = context.cache->step_tiers(*a, *d);
        if (tt.K > 0) {
            run.ws.opening.read(*a, run.z.data(), context.viq(), guard_knees(context.scales, *a, run.ws.knees));
            const auto [s_split, j, table_error] =
                choose_stride(tt, *a, *d, run.z.data(), run.ws.opening.tolerance.data(), span);
            if (j > 0) {
                if (s_split > 0.0) timers::count(timers::PI_SPLIT_STEPS, std::llround(s_split / d->h));
                auto coarse = d->stride(j, table_error);
                run.stiffness = std::max(run.stiffness, coarse->error);
                if (s_split > 0.0) {
                    t_grid = grid_end(run.t, s_split);        // the base part: a whole number of base steps
                    d_next = std::move(coarse);
                } else {
                    d = std::move(coarse);
                }
            }
        }
    }
    double t_in = run.t;
    while (true) {
        t_in = run.t;
        double t_part = t_grid;
        // the step states of a recorded interval are held until it ends: it is cut after rec_steps_max steps (without
        // guards none are held beyond the recorder's grid)
        if (run.rec && context.opts.rec_steps_max > 0 && a->Cev.rows > 0)
            t_part = std::min(t_grid, grid_end(run.t, static_cast<double>(context.opts.rec_steps_max) * d->h));
        propagate_interval(run, a, d, d_base, t_part, same_piece, end);
        run.advance(end);
        // switching pattern: configurations with a dwell (not the passage of a cascade at one instant)
        if (run.t > t_in && (run.pattern.empty() || !(run.pattern.back() == run.key))) run.pattern.push_back(run.key);
        if (!run.suppress.empty() && !end.armed.empty()) {
            // functions that re-armed are not suppressed
            std::erase_if(run.suppress, [&](const EventId& f) {
                const auto row = a->ev_row.find(f);
                return row != a->ev_row.end() && end.armed[static_cast<size_t>(row->second)];
            });
            release_turned(run.suppress, *a, run.z.data(), context.viq());
        }
        if (end.hit || run.t >= t_stop) break;
        // the same flow goes on: after a cut, or on the coarser grid
        run.carry.armed.swap(end.armed);
        run.carry.since = Carry::Since::Continued;
        std::swap(run.carry.pair, end.pair);
        same_piece = run.t >= t_grid;
        if (same_piece) {
            d = std::exchange(d_next, nullptr);
            t_grid = t_stop;
        }
    }
    if (!end.hit) return true;
    EventCrossing& ev = end.ev;
    std::vector<int32_t> contacts;
    const double limit = std::min(d->h, t_stop - run.t);
    if (!ev.precise_z.empty()) {
        precise_contacts(precise_flow_of(net, *a, *d, context.triggers), ev, limit, contacts);
    } else {
        std::vector<double>& scale = run.ws.state_scale;
        context.scales.state_scale_vector(net, scale);
        unresolved_contacts(*a, ev, end.z.data(), limit, contacts, &scale, d->precise_M.get());
    }
    for (int32_t contact : contacts) {
        ev.crossed[contact] = 0;
        run.suppress.insert(a->ev_id[contact]);
        run.log_border(BorderEntry::Contact, a, {contact});       // a border of the period map at the orbit
    }
    if (any_crossed(ev)) return true;
    if (run.t >= t_stop) {
        end.hit = false;
        return true;
    }
    run.idle = run.t == t_in ? run.idle + 1 : 0;
    if (run.idle > context.opts.max_cascade)
        throw PwlException(PWL_ERR_CHATTERING, "the run does not leave t = " + pyfmt::g(run.t, 12) + " s: the search of " +
                                                   net.describe_key(run.key) + " finds no crossing guard again and again");
    run.carry = Carry{{}, Carry::Since::Instant, end.pair};
    return false;
}

// one interval: from the present state in its configuration a to the next stop of the schedule or the first state event, end
// (hit: an event that is judged here, not at the instant or the start after it); false where the search found a contact that is
// no crossing: the run goes on from it (python: integrate.run_interval)
bool run_interval(Run& run, std::shared_ptr<const Alg>& a, IntervalResult& end) {
    const RunContext& context = run.context;
    const double t_stop = run.schedule.next_stop(run.t);
    {
        timers::Scoped tm_lk(timers::CFG_LOOKUP);
        a = run.configuration(run.key);
    }
    const std::shared_ptr<const Dyn> d = context.cache->dynamics(a);
    run.stiffness = std::max(run.stiffness, d->error);
    run.error_rate = std::max(run.error_rate, d->precise_M ? d->error / d->h : MACHINE_EPSILON * d->rho);
    release_turned(run.suppress, *a, run.z.data(), context.viq());
    if (!context.net.seg.empty()) {
        // the held values of the configuration's modes (segments.hpp anchor_modes): the increment carries the move
        // and the constraints of the configuration follow it (a capacitor on a block output)
        std::vector<double> z = run.z;
        if (anchor_modes(context.net, *a, z, run.sensitivity())) {
            for (size_t q = 0; q < z.size(); ++q) run.increments[q] += z[q] - run.z[q];
            run.z = std::move(z);
            project_state(run, *a, false);
        }
    }
    if (!run.exit_guard || !located_event(run, *a, end)) {
        run.log_border(BorderEntry::Interval, a);
        if (!propagate_to_stop(run, a, d, t_stop, end)) return false;
    }
    if (end.hit && judged_later(run, *a, end.ev, t_stop)) end.hit = false;
    return true;
}

// the guards of configuration a that crossed at the event ev (their rows, returned) enter the counts of the run; a trigger
// fires once per crossing of its function: it is suppressed until it comes back (python: integrate.count_crossing_labels)
std::vector<int32_t> count_crossing_labels(Run& run, const Alg& a, const EventCrossing& ev) {
    std::vector<int32_t> rows;
    std::vector<EventLabel> labels;
    for (int32_t i = 0; i < static_cast<int32_t>(ev.crossed.size()); ++i) {
        if (!ev.crossed[i]) continue;
        rows.push_back(i);
        const int32_t kind = a.ev_kind[i];
        if (kind == EV_IRR || kind == EV_TRIG) run.suppress.insert(a.ev_id[i]);
        labels.emplace_back(event_kind_name(kind), run.context.event_name(kind, a.ev_el[i]));
        auto& counts = run.cluster.counts;
        ++counts.try_emplace(labels.back(), 0, static_cast<int64_t>(counts.size())).first->second.first;
    }
    run.cluster.recent.push_back(std::move(labels));
    return rows;
}

// the typical cause of an event density refusal, by the kind of its most frequent events (python: integrate.density_cause)
const char* density_cause(const std::string& kind) {
    if (kind == event_kind_name(EV_TRIG))
        return "Typical cause: a comparator loop that reverses its own input far faster than the period "
               "-- the relay cycle of a hysteresis band or a delay too narrow for the event budget (thousands "
               "of reversals per period).  As the band and the delay go to 0 the cycle converges to the "
               "Filippov sliding motion, with an error of the order of the band; a comparator without delay "
               "whose hysteresis lies below the unarmed band of its guard (UNARMED_THRESHOLD_FACTOR x its "
               "event tolerance) is integrated as that sliding motion: set the hysteresis to 0 for the "
               "sliding limit, widen the hysteresis or give the comparator its delay for a resolved cycle, "
               "or raise Simulator.max_events_period / PWLSIM_MAX_EVENTS_PERIOD knowingly";
    return "Typical cause: an undamped high-Q LC loop (e.g. a commutation-loop inductance damped "
           "only by a diode) whose ringing crosses PWL capacitance-table breakpoints (C_oss / C_j) "
           "again and again: add the loop damping (resistance in parallel with the loop inductance), "
           "use fewer table segments, or raise Simulator.max_events_period / PWLSIM_MAX_EVENTS_PERIOD "
           "knowingly";
}

// python: integrate.check_event_limits
void check_event_limits(Run& run) {
    const EventCluster& cluster = run.cluster;
    const RunOptions& opts = run.context.opts;
    std::ostringstream os;
    if (static_cast<double>(cluster.n_ev) > cluster.limit) {
        std::vector<std::pair<EventLabel, std::pair<int64_t, int64_t>>> top(cluster.counts.begin(), cluster.counts.end());
        std::sort(top.begin(), top.end(), [](const auto& x, const auto& y) {
            return x.second.first != y.second.first ? x.second.first > y.second.first : x.second.second < y.second.second;
        });
        if (top.size() > 6) top.resize(6);
        std::ostringstream tjson;
        os << "event density: more than " << static_cast<int64_t>(cluster.limit) << " state events in "
           << pyfmt::g(cluster.periods, 3) << " period(s) of the run (" << pyfmt::g(run.t0) << ", " << pyfmt::g(run.t1)
           << ") (limit max_events_period = " << opts.max_events_period << " per period); most frequent: ";
        tjson << "[";
        for (size_t i = 0; i < top.size(); ++i) {
            const auto& [label, count] = top[i];
            os << (i ? ", " : "") << label.first << " " << label.second << " x" << count.first;
            tjson << (i ? "," : "") << "[\"" << label.first << "\",\"" << label.second << "\"," << count.first << "]";
        }
        tjson << "]";
        os << ".  " << density_cause(top.empty() ? "" : top[0].first.first);
        if (!run.sliding.reason.empty())
            os << ".  An alternation of comparators did not become a sliding segment: " << run.sliding.reason;
        ErrorInfo err;
        err.status = PWL_ERR_EVENT_DENSITY;
        err.message = os.str();
        err.ev_count = static_cast<int32_t>(cluster.n_ev);
        err.periods = cluster.periods;
        err.ev_limit = opts.max_events_period;
        err.top_json = tjson.str();
        run.context.call.refuse(err);
        throw PwlException(std::move(err));
    }
    if (cluster.same > opts.max_cascade) {
        os << "chattering at t = " << pyfmt::g(run.t, 12) << " s: " << cluster.same << " events at one instant "
           << "(cascade limit max_cascade), last ones " << cluster.last_ones() << " ["
           << run.context.net.describe_key(run.key) << "]" << cluster.kind();
        throw PwlException(PWL_ERR_CHATTERING, os.str());
    }
    if (cluster.n_ev > opts.max_events) {
        os << "more than " << opts.max_events << " events in (" << pyfmt::g(run.t0) << ", " << pyfmt::g(run.t1) << ")";
        throw PwlException(PWL_ERR_CHATTERING, os.str());
    }
}

// a state event at the end of an interval in configuration a: the actions of the guards that crossed and the scheduled gate
// changes of the instant in one configuration change (an intermediate configuration has no time to carry storage current),
// the register writes the logic network clocks, then the sliding segment that starts or goes on there.  False at the section:
// the run ends (python: integrate.state_event)
bool state_event(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end) {
    timers::Scoped tm_bk(timers::EV_BOOK);
    const RunContext& context = run.context;
    const EventCrossing& ev = end.ev;
    // the state before the event's transition: a sliding segment starts at the first crossing of an alternation, with the
    // sensitivity before it
    auto before = std::make_shared<SlidingStep>();
    before->key_before = run.key;
    before->gv_before = run.gv;
    before->z = run.z;
    before->t = run.t;
    before->has_J = run.jac;
    before->Jz = run.Jz;
    if (run.border_log) {
        std::vector<int32_t> crossed;
        for (size_t i = 0; i < ev.crossed.size(); ++i)
            if (ev.crossed[i]) crossed.push_back(static_cast<int32_t>(i));
        run.log_border(BorderEntry::Event, a, std::move(crossed));
    }
    run.cluster.add(run.t);
    const std::vector<int32_t> rows = count_crossing_labels(run, *a, ev);
    const std::vector<double> scale = SlidingWatch::scale(context);
    check_event_limits(run);
    if (run.schedule.source_due(run.t)) anchor_source_corner(run, *a, end);
    const std::vector<int32_t>& gv_old = before->gv_before;
    const ConfigKey newkey = apply_state_actions(run, *a, rows);
    if (run.section_hit) {
        section_instant(run, a);
        return false;
    }
    std::vector<PendingAction> writes;
    if (run.schedule.gates_due(run.t)) {
        const std::vector<int32_t> gv_state = run.gv;
        writes = effective_writes(collect_due_gates(run), gv_state);
    }
    Instant instant{.a = a, .gv = gv_old, .armed = ev.armed, .gradient = event_time_gradient(run, *a, ev, rows), .key = newkey,
                    .crossing = &ev, .rows = rows, .steps = write_steps(writes), .pair = &end.pair};
    // functions that cross at this event are actions of the event, not jumps of a sensed value
    for (int32_t i : rows) instant.armed[static_cast<size_t>(i)] = 0;
    {
        timers::Scoped tm_se(timers::EV_SETTLE);
        resolve_instant(run, std::move(instant), run.rec);
    }
    // cycling between configurations at one instant (a zero-hysteresis comparator, inconsistent devices); monotone cascades
    // through distinct configurations do not count
    if (run.cluster.enter(run.key, run.gv) && run.cluster.rep > context.opts.max_same) {
        std::ostringstream os;
        os << "chattering at t = " << pyfmt::g(run.t, 12) << " s: " << (run.cluster.same + 1) << " events at one instant, "
           << run.cluster.rep << " of them re-entering a configuration already visited at that instant, last ones "
           << run.cluster.last_ones() << " [" << context.net.describe_key(a->key) << "]" << run.cluster.kind();
        throw PwlException(PWL_ERR_CHATTERING, os.str());
    }
    const auto held = run.sliding.held(run.t, context.timing.tolerance);
    before->key_after = run.key;
    before->gv = run.gv;
    before->suppress = run.suppress;
    if (const auto crossing = one_crossing(*a, rows, before->z.data(), context.viq())) {
        before->has_id = true;
        before->id = *crossing;
    }
    run.sliding.push(before, *a, scale);
    std::optional<SlidingSegment> seg;
    if (run.sliding.ready()) seg = enter_sliding(run, scale);
    else if (!held.empty()) seg = resume_sliding(run, held);
    if (seg) slide_segment(run, *seg);
    return true;
}

// the interval in configuration a ended at a scheduled instant: its source events (generator states re-anchored from the closed
// form), clock and schedule edges and delayed actions act together (resolve_instant).  A pure re-anchor of a periodic law changes
// nothing else: the flow goes on.  Source events and edges have a fixed time, a delayed action carries its time gradient
// (python: integrate.scheduled_instant)
void scheduled_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end) {
    Instant instant{.a = a, .armed = std::move(end.armed), .pair = &end.pair};
    if (run.schedule.source_due(run.t)) {
        std::vector<double> z = run.z, before = run.z;
        if (run.schedule.source.apply(run.t, z.data())) instant.z_left = std::move(before);
        set_generators(run, z, {&end.pair});
    }
    instant.gv = run.gv;
    const std::vector<PendingAction> writes = collect_due_gates(run);
    if (run.gv != instant.gv) instant.steps = write_steps(effective_writes(writes, instant.gv));
    if (instant.z_left || run.gv != instant.gv) {
        instant.gradient = instant_gradient(run, instant.steps);
        resolve_instant(run, std::move(instant), run.rec);
    } else {
        run.carry = Carry{std::move(instant.armed), Carry::Since::SameFlow};
        std::swap(run.carry.pair, end.pair);
    }
    run.sliding.instant(run.t, run.z, *run.configuration(run.key), run.context.viq());
}

// the result of the run.  No projection of the final state onto its own configuration: the propagators keep it on the
// constraint manifold (python: integrate.end_run)
RunOutput end_run(Run& run, const RunRequest& request) {
    const RunContext& context = run.context;
    const int32_t n = context.net.n;
    if (run.schedule.has_source) {
        // the generators end the run at their closed-form right limit at t: a source step at the run
        // end (a pulse edge at the orbit boundary) then gives w(t0 + T_orb) = W(t0) exactly.  Only the generator
        // states; the step's other actions belong to the next run, as gate edges at t1 do
        std::vector<double> z = run.z;
        context.timing.sources->anchor_into(z.data(), run.t, context.timing.tolerance);
        set_generators(run, z);
    }
    for (auto& p : run.schedule.pending) p.t = std::max(p.t, run.t);      // none is due before the end
    context.stats.n_events += run.cluster.n_ev;
    context.stats.t_simulated += run.t - run.t0;
    if (run.rec) run.rec->on_end(run.t, run.z.data(), run.key);

    RunOutput out;
    if (!run.suppress.empty())
        out.suppress = stated_suppression(run.suppress, *run.configuration(run.key), run.z.data(), context.viq());
    out.x.assign(run.z.begin(), run.z.begin() + n);
    out.z = std::move(run.z);
    out.key = std::move(run.key);
    out.key_start = std::move(run.key_start);
    out.has_key0 = request.key0 != nullptr;
    if (request.key0) out.key0 = *request.key0;
    out.gv = std::move(run.gv);
    out.has_jac = run.jac;
    out.Jz = std::move(run.Jz);
    out.t = run.t;
    out.n_ev = run.cluster.n_ev;
    out.pending = std::move(run.schedule.pending);
    out.has_sec_hit = run.section_hit.has_value();
    if (run.section_hit) out.sec_hit = *run.section_hit;
    out.x_start.assign(run.z_start.begin(), run.z_start.begin() + n);
    out.dx.assign(run.increments.begin(), run.increments.begin() + n);
    out.jac_bad = run.jacobian_bad;
    out.jac_nonsmooth = run.jacobian_nonsmooth;
    out.suppress_start = std::move(run.suppress_start);
    out.delayed = std::move(run.schedule.log);
    out.start_jumps = std::move(run.start_jumps);
    out.start_jumps.insert(out.start_jumps.end(), run.start_projections.begin(), run.start_projections.end());
    out.start_jump_energy = std::move(run.start_energy);
    out.stiffness = run.stiffness;
    // the largest rounding rate of the arithmetic used over the span of the run (binary64 tables: eps |lambda|max)
    out.stiffness_span = run.error_rate * std::abs(run.t - run.t0);
    out.pattern = std::move(run.pattern);
    out.source_jumps = std::move(run.source_jumps);
    out.register_rounding = std::move(run.register_rounding);
    return out;
}

// the edges of the clocks in (t0, t1) count against the event limits of the run (max_events_period per period, max_events): a
// clock with more is refused before its edges are generated (python: integrate.check_edge_density)
void check_edge_density(const RunContext& context, double t0, double t1) {
    const RunOptions& opts = context.opts;
    auto [lim, periods] = event_limit(context, t0, t1);
    if (opts.max_events > 0) lim = std::min(lim, static_cast<double>(opts.max_events));
    for (const auto& c : context.timing.clocks) {
        const double edges = 2.0 * (t1 - t0) / c.period;
        if (!(edges > lim)) continue;
        ErrorInfo err;
        err.status = PWL_ERR_EVENT_DENSITY;
        std::ostringstream os;
        os << "event density: the clock of bit " << c.bit << " (period " << pyfmt::g(c.period)
           << " s) has " << pyfmt::g(edges, 3) << " edges in the run (" << pyfmt::g(t0) << ", " << pyfmt::g(t1)
           << "), more than the limit " << static_cast<int64_t>(lim) << " (max_events_period = "
           << opts.max_events_period << " per period, max_events = " << opts.max_events
           << "): a clock this fast cannot be simulated edge by edge";
        err.message = os.str();
        err.ev_count = static_cast<int32_t>(std::min(edges, 2.0e9));
        err.periods = periods;
        err.ev_limit = opts.max_events_period;
        throw PwlException(std::move(err));
    }
}

} // namespace

RunOutput run_core(const RunContext& context, const RunRequest& request) {
    timers::Scoped tm_run_(timers::RUN_CORE);
    if (request.section < 0) check_edge_density(context, request.t0, request.t1);
    Run run(context, request);
    start_run(run, request);
    std::shared_ptr<const Alg> a;
    IntervalResult end;
    while (true) {
        if (!run_interval(run, a, end)) continue;
        if (end.hit) {
            if (!state_event(run, a, end)) break;
        } else {
            if (run.border_log) run.border_log->push_back({BorderEntry::Instant, nullptr, run.t, {}, {}, {}, {}});
            if (run.t >= run.t1) break;
            scheduled_instant(run, a, end);
        }
    }
    return end_run(run, request);
}

} // namespace pwlsim
