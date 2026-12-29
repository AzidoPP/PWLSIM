// One run of the engine from a state at t0 to t1: RunContext, what is constant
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
    // the edges at t (within 1e-12 period, as edges_at) have acted, the rule of netlist.gates_at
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
    // an edge within 1e-12 period of t0 or t1 is at that end (edges_at), not inside, the rule of netlist.interior_edges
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
    // clock edges join the group of a schedule edge within 1e-12 period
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
    // a scale below the rounding of the one the other stands for is none yet
    if (I <= CIRCUIT_SCALE_FLOOR * V * 1e-3) I = V * 1e-3;
    if (V <= CIRCUIT_SCALE_FLOOR * I * 1e3) V = I * 1e3;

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

ConfigKey RunContext::resolve(const double* z, const ConfigKey& key, const Decision& decision,
                              std::optional<PairState>* reached) const {
    InstantProblem p{.net = net, .cache = *cache, .viq = viq(), .time_tol = timing.tolerance, .unrounded = decision.unrounded,
                     .allow_jump = decision.jump, .exact = decision.exact,
                     .jump_ok = [&](const Alg& a, const double* at) { return strict_jump_ok(a, at, decision.bracket); },
                     .passage = {}, .stats = stats.lcp};
    if (!decision.exact)
        p.passage = [&](const Alg& a, const PairState& at, bool wide) { return passage(a, at, decision.bracket, wide); };
    std::optional<PairState> own;
    return solve_instant(p, z, key, reached ? *reached : own);
}

Behind RunContext::passage(const Alg& a, const PairState& z, const Bracket& bracket, bool wide) const {
    Behind out;
    auto found = cache->passage(a, timing.tolerance);
    if (!found) return out;
    const int32_t n = net.n, N = net.N;
    Matrix Wi, Wih, Wh;
    net.metric(a.key, Wi, Wih, Wh);
    auto size = [&](const std::vector<double>& x) {
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double part = dot_n(n, Wh.row(i), x.data());
            sum += part * part;
        }
        return std::sqrt(sum);
    };
    double allowed = 0.0;
    if (bracket.lo) {
        std::vector<double> change(n);
        for (int32_t i = 0; i < n; ++i) change[i] = bracket.hi[i] - bracket.lo[i];
        allowed = 2.0 * size(change);
    }
    PairState content(n);
    pair_apply(found->held, z.hi.data(), z.lo.data(), content.hi.data(), content.lo.data());
    const double held = size(content.hi);
    if (!(held <= allowed + PASSAGE_CONTENT * std::sqrt(2.0 * scales.energy))) return out;
    out.held = !wide && held > allowed;
    if (out.held) return out;
    std::vector<double> state(N);
    for (int32_t i = 0; i < N; ++i) state[i] = std::abs(z.hi[i]);
    out.current.resize(net.nd);
    out.voltage.resize(net.nd);
    for (int32_t j = 0; j < net.nd; ++j) {
        out.current[j] = CIRCUIT_SCALE_FLOOR * dot_n(N, found->slow->Ydi_abs.row(j), state.data());
        out.voltage[j] = CIRCUIT_SCALE_FLOOR * dot_n(N, found->slow->Ydv_abs.row(j), state.data());
    }
    out.passage = std::move(found);
    return out;
}

void RunContext::jump_allowance(const Alg& a, const double* z, const Bracket& bracket, std::vector<double>& allowed,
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
        if (bracket.lo) {
            double change = 0.0;
            for (int32_t j = 0; j < n; ++j) change += cx[j] * (bracket.hi[j] - bracket.lo[j]);
            al += 2.0 * std::abs(change);
        }
        allowed[i] = al;
    }
}

bool RunContext::refused_constraints(const Alg& a, const double* z, const Bracket& bracket, std::vector<double>& v,
                                     std::vector<double>& allowed, std::vector<double>& scale) const {
    constraint_residual(a, z, v);
    jump_allowance(a, z, bracket, allowed, scale);
    for (size_t i = 0; i < v.size(); ++i) {
        const double size = std::abs(v[i]);
        if (size > allowed[i] && !(opts.loop_jump_rtol > 0.0 && a.cons.kinds[i] == 0 &&
                                   size / (scale[i] + 1e-300) <= opts.loop_jump_rtol))
            return true;
    }
    return false;
}

bool RunContext::strict_jump_ok(const Alg& a, const double* z, const Bracket& bracket) const {
    std::vector<double> v, allowed, scale;
    return !a.cons.any() || !refused_constraints(a, z, bracket, v, allowed, scale);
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
// periods)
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
    const double beside = BOUNDARY_RTOL * timing.period;
    if (section < 0) {
        schedule.edges = timing.edges_inside(t0, t1);
        for (auto& group : timing.edges_inside(t1 - 2.0 * beside, t1 + 2.0 * beside))
            if (t0 < group.t && group.t < t1) schedule.edges.push_back(std::move(group));
    }
    schedule.width = timing.tolerance;
    schedule.end = t1;
    // the changes scheduled at the end of the run (gate edges, source knots, delayed actions) are the start of the next
    // one, whatever the rounding of the two times
    schedule.own_end = section >= 0 ? t1 : t1 - beside;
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
    z_start = z;
    increments.assign(z.size(), 0.0);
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
// the end of an interval of a whole number of steps, span long, from t: rounded up so that no remainder of nearly a step is
// left to the dyadic levels
static double grid_end(double t, double span) {
    double end = t + span;
    while (end - t < span) end = std::nextafter(end, INF);
    return end;
}

// the knees of the near-ideal diodes of configuration a, null while the run has seen no current of one
static const double* guard_knees(const StateScales& scales, const Alg& a, std::vector<double>& knees) {
    return scales.track_diode && build_event_knees(&scales.diode_maximum, a, knees) ? knees.data() : nullptr;
}

// the arming of the guards where an interval opens at the state of the reading: that of a point, and of those that the carry
// holds armed the ones that its way to the start leaves so (Carry::Since): every one where the flow goes on, else a trigger,
// and after a re-anchored smooth source a diode guard as well, that is clearly below zero or rising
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

// One interval as its stages share it: configuration a on the grid of d from the state of the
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
// unarmed guard does not fire (a trigger whose condition holds fires only after re-arming)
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
        const Behind behind = context.passage(a, PairState(z, s.net.N), {});
        const Alg& judged = behind.passage ? *behind.passage->slow : a;             // as the instant judged it
        const std::vector<int32_t> inconsistent = violated_pairs(s.net, judged, viq, context.timing.tolerance, z);
        const InstantBands bands(judged, viq, context.timing.tolerance, z, flow_rate(judged, z));
        for (int32_t i = 0; i < nev; ++i) {
            if (!diode(i)) continue;
            suppressed[i] = 0;
            const int32_t el = a.ev_el[i];
            if (std::find(inconsistent.begin(), inconsistent.end(), el) != inconsistent.end()) continue;
            const double band = a.ev_kind[i] == EV_DOFF ? bands.current(el) : bands.voltage(el);
            floor[i] = std::max(floor[i], 2.0 * band / UNARMED_THRESHOLD_FACTOR);
        }
    }
    // a trigger that waits for its function to come back is armed by the function here alone, not by what the instant read in
    // the rows of its own solve
    for (const EventId& id : s.run.suppress) {
        const auto row = a.ev_row.find(id);
        if (row == a.ev_row.end()) continue;
        suppressed[static_cast<size_t>(row->second)] = 1;
        if (!reading.point_armed(row->second)) s.armed[static_cast<size_t>(row->second)] = 0;
    }
    const bool any = std::find(suppressed.begin(), suppressed.end(), uint8_t(1)) != suppressed.end();
    s.suppressed = any ? suppressed.data() : nullptr;
}

// the sizes by which an error of each state is measured: its largest value, at least SHOOTING_SCALE_FLOOR of its circuit scale
static std::vector<double> error_scales(const RunContext& context) {
    std::vector<double> out;
    context.scales.kind_scale_vector(context.net, out);
    for (size_t q = 0; q < out.size(); ++q) out[q] = std::max(context.scales.maximum[q], SHOOTING_SCALE_FLOOR * out[q]);
    return out;
}

// the base steps whose rounding a function that is zero may have gathered (note_rounding)
constexpr double ROUNDING_STEPS = 1e3;

// the most that the energy scale of a state counts of its own in the end of a bisection: with bisect_rtol 1e-10 a tenth of
// STIFFNESS_WARNING_THRESHOLD of its largest value stays open
constexpr double ENERGY_SCALE_SHARE = 1e3;

// the event of the interval: the crossing between the current point (not crossed) and z_hi (crossed), one step of `level`
// apart or the time cap (> 0), found by bisection
static void locate_crossing(Interval& s, int32_t level, const double* z_hi, const double* dz_hi,
                            const std::vector<int32_t>& path_hi, double cap = 0.0) {
    timers::Scoped tm_bi(timers::PI_BISECT);
    s.scales.state_scale_vector(s.net, s.ws.state_scale);
    // the energy of another state, however large, leaves a state its own digits
    const std::vector<double> own = error_scales(s.run.context);
    for (size_t q = 0; q < own.size(); ++q)
        if (own[q] > 0.0) s.ws.state_scale[q] = std::min(s.ws.state_scale[q], ENERGY_SCALE_SHARE * own[q]);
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

// whether a guard can cross, or a trigger that is not armed be armed, by an extremum inside one of m steps, the i-th of the
// length width(i) (first, G: the guards at the first and at the m following points; D: their rates, m + 1 rows; state(i): the
// states there)
template <class Width, class State>
static bool turns(const Interval& s, const double* first, const double* G, const double* D, int32_t m, const Width& width,
                  const State& state) {
    const size_t nev = static_cast<size_t>(s.nev);
    std::vector<size_t>& waiting = s.ws.waiting;       // the guards that are not armed
    waiting.clear();
    for (size_t j = 0; j < nev; ++j)
        if (!s.armed[j]) waiting.push_back(j);
    for (int32_t i = 0; i < m; ++i) {
        const double *g1 = G + i * nev, *g0 = i ? g1 - nev : first, *d0 = D + i * nev, *d1 = d0 + nev;
        const double dt = width(i);
        // whether a guard below zero reaches it along one of its tangents: without that it has no maximum beyond
        int64_t near = 0;                                 // of the width of the values: one loop of vector instructions
        for (size_t j = 0; j < nev; ++j) {
            const double rise = d0[j] > 0.0 ? d0[j] : 0.0, fall = d1[j] < 0.0 ? d1[j] : 0.0;
            const double left = g0[j] + rise * dt, right = g1[j] - fall * dt;
            near |= static_cast<int64_t>(g0[j] < 0.0) & static_cast<int64_t>((left > right ? left : right) >= 0.0);
        }
        if (!near && waiting.empty()) continue;
        // e the extremum looked for: where the guard turns once, or twice
        auto inside = [&](double e, size_t j) {
            return can_turn(e, g0[j], g1[j], d0[j], d1[j], dt, 0.0) &&
                   (d0[j] * d1[j] < 0.0 || turns_twice(s.a, static_cast<int32_t>(j), d0[j], state(i), state(i + 1)));
        };
        for (size_t j = 0; near && j < nev; ++j)
            if (inside(1.0, j)) return true;
        for (size_t j : waiting) {
            // within the bands of its tolerance about zero: any turn
            if (d0[j] > 0.0 && d1[j] < 0.0 && !(s.suppressed && s.suppressed[j])) return true;
            if (s.a.ev_kind[j] == EV_TRIG &&
                ((d0[j] < 0.0 && d1[j] > 0.0 && std::min(g0[j], g1[j]) <= 0.0) || inside(-1.0, j)))
                return true;
        }
    }
    return false;
}

// whether the minimum comes before the maximum
static bool earlier(const HumpResult& dip, const HumpResult& peak) {
    return dip.found && (!peak.found || std::tie(dip.interval_idx, dip.cap) < std::tie(peak.interval_idx, peak.cap));
}

// the current point, the left end of a step of `level`, goes to the minimum inside the step, where the trigger that waited is
// armed: the event is what crosses between there and the right end (z_hi, dz_hi, path_hi), where that trigger stands above
// zero, or a crossing before the minimum
static void locate_after_dip(Interval& s, int32_t level, const HumpResult& dip, const double* z_hi, const double* dz_hi,
                             const std::vector<int32_t>& path_hi) {
    GuardReading at;
    at.read(s.a, dip.z_star.data(), s.run.context.viq(), s.knees);
    for (int32_t j = 0; j < s.nev; ++j) {
        if (s.armed[j] ? at.value[j] >= 0.0 : (!s.suppressed || !s.suppressed[j]) && at.above(j)) {
            locate_crossing(s, level, dip);
            return;
        }
        if (at.clear_below(j)) s.armed[j] = 1;
    }
    s.armed[dip.guard] = 1;
    s.z = dip.z_star;
    s.dz = dip.dz_star;
    s.path.insert(s.path.end(), dip.path.begin(), dip.path.end());
    locate_crossing(s, level, z_hi, dz_hi, path_hi, s.h * std::ldexp(1.0, -level) - dip.cap);
}

// the first interior maximum that crosses between the current point and the m points Z that the state rows inc lead to from
// it, steps of `level` apart; G, D: the guards and their rates, those of the current point first; dip: the first minimum there
// that arms a waiting trigger
static HumpResult maximum_after(Interval& s, int32_t m, const double* Z, const double* inc, const double* G, const double* D,
                                const double* TOL, int32_t level, HumpResult& dip) {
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
    auto first = [&](double e) {
        return interior_turn(s.a, s.d, e, Rz.data(), Rd.data(), G, D, Tr.data(), m, levels.data(), s.armed.data(), s.suppressed,
                             s.Lb);
    };
    dip = first(-1.0);
    return first(1.0);
}

// the increment between two pair states before rounding
static void pair_increment(const PairState& z, const PairState& start, std::vector<double>& dz) {
    for (int32_t c = 0; c < z.size(); ++c) {
        const DD diff = two_sum(z.hi[c], -start.hi[c]);
        dz[c] = diff.hi + (diff.lo + (z.lo[c] - start.lo[c]));
    }
}

// the guards along an interval of the precise flow (PreciseScan)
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

// the points h 2^-L, .., h/2 of the first step, read from its start: stiff transients right after a change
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
    HumpResult peak, dip;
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
            const double* first = G.data() + static_cast<size_t>(j0) * nev;
            if (turns(s, first, first + nev, D.data(), m,
                      [&](int32_t i) { return h * std::ldexp(1.0, -lv[static_cast<size_t>(j0 + i)]); },
                      [&](int32_t i) { return Z.data() + static_cast<size_t>(j0 + i) * N; })) {
                std::vector<uint8_t> before(static_cast<size_t>(nev));
                first_crossing(G.data(), TOL.data(), j0, nev, s.armed.data(), s.suppressed, before.data());
                const size_t o_z = static_cast<size_t>(j0) * N, o_g = static_cast<size_t>(j0) * nev;
                auto first = [&](double e) {
                    return interior_turn(a, s.d, e, Z.data() + o_z, dZ.data() + o_z, G.data() + o_g, D.data(), TOL.data() + o_g,
                                         m, lv.data() + j0, before.data(), s.suppressed, s.Lb);
                };
                peak = first(1.0);
                dip = first(-1.0);
                if (earlier(dip, peak)) {
                    peak.found = false;
                    k = dip.interval_idx + j0;         // a minimum between Z[k-1] and Z[k]
                    first_crossing(G.data(), TOL.data(), k, nev, s.armed.data(), s.suppressed, armed.data());
                    if (G[static_cast<size_t>(k) * nev + dip.guard] < 0.0) {      // the trigger comes back later
                        dip.found = false;
                        armed[dip.guard] = 1;
                        const std::vector<uint8_t> from = armed;
                        const size_t o_k = static_cast<size_t>(k) * nev;
                        const int32_t next = first_crossing(G.data() + o_k, TOL.data() + o_k, cnt - k, nev, from.data(),
                                                            s.suppressed, armed.data());
                        k = next < 0 ? -1 : k + next;
                    }
                } else if (peak.found) {
                    dip.found = false;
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
    else if (dip.found)
        locate_after_dip(s, lv[k - 1], dip, Z.data() + row, dZ.data() + row, {lv[k]});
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

// the base steps, vectorized in chunks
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

    std::vector<double>& here = ws.here;               // the guards at the current point
    here = ws.opening.value;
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

        HumpResult peak, dip;
        int32_t passed = kc;                           // steps before the event, or of a chunk that is cut
        if (s.opts.hump) {
            const int32_t m = (k >= 0 ? k : kc - 1) + 1;        // steps up to the crossing or the end of the chunk
            D.resize(static_cast<size_t>(m + 1) * nev);
            s.bl.gemv(false, nev, N, 1.0, a.CevM.ptr(), s.z.data(), 0.0, D.data());
            s.bl.gemm(false, true, m, nev, N, 1.0, Z.data(), N, a.CevM.ptr(), N, 0.0, D.data() + nev, nev);
            if (turns(s, here.data(), G.data(), D.data(), m, [h](int32_t) { return h; },
                      [&](int32_t i) { return i ? Z.data() + static_cast<size_t>(i - 1) * N : s.z.data(); })) {
                here.insert(here.end(), G.begin(), G.begin() + static_cast<std::ptrdiff_t>(m) * nev);
                peak = maximum_after(s, m, Z.data(), inc.data(), here.data(), D.data(), TOL.data(), 0, dip);
            }
        }
        const bool dipped = earlier(dip, peak);
        if (dipped || peak.found) {
            // a turn before Z[k], after Z[k - 1] or the current point (k = 0)
            k = (dipped ? dip : peak).interval_idx - 1;
            first_crossing(G.data(), TOL.data(), k, nev, s.armed.data(), s.suppressed, armed.data());
            if (dipped && G[static_cast<size_t>(k) * nev + dip.guard] < 0.0) {      // the trigger comes back later
                const std::vector<uint8_t> from = armed;
                const size_t row = static_cast<size_t>(k) * nev;
                const bool other = first_crossing(G.data() + row, TOL.data() + row, 1, nev, from.data(), s.suppressed, armed.data()) == 0;
                armed[dip.guard] = 1;
                dip.found = false;
                if (!other) {
                    passed = k + 1;
                    k = -1;
                }
            }
        }
        s.armed.swap(armed);
        if (k >= 0) passed = k;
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
            const double* right = Z.data() + static_cast<size_t>(k) * N;
            if (dipped && dip.found) locate_after_dip(s, 0, dip, right, ws.dz_next.data(), {0});
            else if (!dipped && peak.found) locate_crossing(s, 0, peak);
            else locate_crossing(s, 0, right, ws.dz_next.data(), {0});
            return;
        }
        s.move(inc.data() + static_cast<size_t>(passed - 1) * n);
        here.assign(G.begin() + static_cast<std::ptrdiff_t>(passed - 1) * nev, G.begin() + static_cast<std::ptrdiff_t>(passed) * nev);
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

// two rows of guards one after the other
static std::vector<double> both(std::vector<double> first, const std::vector<double>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

// the binary sub-steps `bits` from the current point; maxima: with the search for interior maxima in each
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
            const std::vector<double> D = both(left.rate, right.rate);
            if (turns(s, left.value.data(), gn, D.data(), 1, [&](int32_t) { return s.h * std::ldexp(1.0, -l); },
                      [&](int32_t i) { return i ? z.data() : s.z.data(); })) {
                HumpResult dip;
                const HumpResult peak = maximum_after(s, 1, z.data(), ws.inc.data(), both(left.value, right.value).data(),
                                                      D.data(), tn, l, dip);
                if (earlier(dip, peak)) {
                    if (gn[dip.guard] >= 0.0) {
                        std::vector<int32_t> path_hi = s.path;
                        path_hi.push_back(l);
                        locate_after_dip(s, l, dip, z.data(), dz.data(), path_hi);
                        return;
                    }
                    s.armed[dip.guard] = 1;                    // it comes back later
                } else if (peak.found) {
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

// the binary sub-steps of the remainder; where a guard can turn between its ends they are passed again with the search for
// interior extrema in each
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
    read_guards(s, ws.z_start.data(), true, ws.left);
    read_guards(s, s.z.data(), true, ws.right);
    if (!turns(s, ws.left.value.data(), ws.right.value.data(), both(ws.left.rate, ws.right.rate).data(), 1,
               [&](int32_t) { return s.rem; }, [&](int32_t i) { return i ? s.z.data() : ws.z_start.data(); }))
        return;
    s.z.swap(ws.z_start);
    s.dz.swap(ws.dz_start);
    s.armed.swap(ws.armed_start);
    s.path.clear();
    pass_remainder(s, bits, true);
}

// the precise flow without guards: steps on the pair tables, beyond OBSERVED_STEPS (where no step states are kept) by
// doublings of the base step, the sensitivity on their high words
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
// piece
static double finish_interval(Interval& s, const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
                              const std::shared_ptr<const Dyn>& base, bool same_piece) {
    if (s.Jz)
        for (int32_t l : s.path) s.transport(d->E(l).ptr());
    double t_end = s.t_b;
    if (s.hit) {
        // binary64 stepping on tables from the exact stamps: the verdicts at the crossing read the vector field of a stiff
        // configuration on the pair trajectory to it (the binary64 state's rounding along the fast modes, carried through the
        // stiff generator, would exceed the field of the surviving modes)
        if (!s.flow && d->exact.generator) s.event.field_z = pair_replay(*d, s.z_a.data(), s.steps, s.path);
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
// or the one it is a coarser grid of (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on.
// Past the instant at which the next run starts no guard is searched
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
    if (s.nev > 0 && !run.handed) {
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
// the left limit of a fresh start (returned): the gates of the run with the edges at t0 undone, their combinational outputs,
// the comparator levels at the state in the configuration of those bits, the outputs again; the gates of the run take the
// levels and the outputs of that left limit
std::vector<int32_t> left_limit_bits(Run& run) {
    const DiscreteNet& disc = *run.discrete();
    std::vector<int32_t> prev = run.context.timing.gates_before(run.t, run.gv);
    disc.combine(prev, true);
    const auto a = run.configuration(run.context.scheduled_key(run.key, prev));
    if (disc.comparator_levels(run.context.triggers, *a, run.z.data(), prev)) disc.combine(prev, true);
    for (int32_t bit : disc.comparators) run.gv[bit] = prev[bit];
    for (const auto& node : disc.nodes)
        for (int32_t bit : node.outs) run.gv[bit] = prev[bit];
    return prev;
}

// the events of the start of a run, held until its recorder has the state the run starts from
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

// a start before which nothing stands: no guard is judged across it and no event is recorded.  The bits of its left limit are
// computed (fresh: all of them, left_limit_bits; else those given stand, but for a comparator that its input contradicts, and
// at a section, a located crossing, as they are), the logic network acts on the edges at t0, the initial value takes its
// configuration (consistent_start).  Then the blocks the edges clock write: x0 holds the registers at t0-, and they read the
// network before the edges, as inside a run, where x0 has one (network_before).  At a fresh start the comparators take the
// levels of their inputs after that
void fresh_start(Run& run, bool fresh) {
    const DiscreteNet* disc = run.discrete();
    ClockedBlocks clocked;
    std::vector<int32_t> before;
    std::shared_ptr<const Alg> left;
    if (disc) {
        if (fresh) {
            before = left_limit_bits(run);
        } else {
            if (!disc->comparators.empty() && run.section < 0) correct_comparators(run, run.key, run.z.data(), run.gv, clocked);
            before = run.context.timing.gates_before(run.t, run.gv);
        }
        disc->settle(run.t, before, run.gv, run.schedule, run.fixed_gradient());
        disc->clocked(before, run.gv, nullptr, clocked);
        if (!clocked.empty())
            if (const auto key = network_before(run, before)) left = run.configuration(*key);
        run.key = run.scheduled_key(run.key);
    }
    consistent_start(run, run.section < 0);              // a section start is a located crossing: not exact
    if (!disc) return;
    auto a = run.configuration(run.key);
    for (auto& block : clocked) block.second = left ? left : a;
    if (!clocked.empty())
        resolve_instant(run, {.a = a, .gv = run.gv, .gradient = run.fixed_time(), .clocked = std::move(clocked)}, nullptr);
    if (!fresh) return;
    before = run.gv;
    a = run.configuration(run.key);
    if (disc->comparator_levels(run.context.triggers, *a, run.z.data(), run.gv))
        resolve_instant(run, {.a = a, .gv = before, .gradient = run.fixed_time(), .z_left = run.z}, nullptr);
}

bool state_event(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end);
void scheduled_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end);
bool judged_later(const Run& run, double t_stop);

// whether the state of the run, which another run reached in configuration key, stands in this circuit as in that one's: the
// switches at the gates, the constraints to rounding, every pair within the bands of an instant, no segment beyond its ends
// and no comparator bit against its input.  Values of the circuit changed since then can contradict it: it is an initial
// value then
bool goes_on(const Run& run, const ConfigKey& key) {
    const RunContext& context = run.context;
    if (!(run.scheduled_key(key) == key)) return false;
    const auto left = left_sources(run);
    const double* z = left ? left->data() : run.z.data();
    const auto a = run.configuration(key);
    if (!context.strict_jump_ok(*a, z, {})) return false;
    const Behind behind = context.net.nd > 0 ? context.passage(*a, PairState(z, context.net.N), {}) : Behind{};
    const Alg& judged = behind.passage ? *behind.passage->slow : *a;
    const InstantBands bands(judged, context.viq(), context.timing.tolerance, z, flow_rate(judged, z));
    GuardReading reading;
    reading.read(*a, z, context.viq());
    const int32_t comparators = run.discrete() ? 2 * static_cast<int32_t>(run.discrete()->comparators.size()) : 0;
    for (int32_t i = 0; i < reading.size(); ++i) {
        const int32_t kind = a->ev_kind[i], el = a->ev_el[i];
        if (!reading.above(i)) continue;
        if (kind == EV_CQUP || kind == EV_CQDN || is_mode_event(kind)) return false;
        if (kind == EV_DON && reading.value[i] > bands.voltage(el)) return false;
        if (kind == EV_DOFF && reading.value[i] > bands.current(el)) return false;
        if (kind != EV_TRIG || el >= comparators) continue;
        const TriggerDef& trigger = context.triggers[el];
        if (run.gv[trigger.gate] != trigger.value && !run.schedule.waits(trigger.gate, trigger.value)) return false;
    }
    return true;
}

// the state z at the left limit of the start with the generator states of x0, as the run before it propagated them, where the
// closed forms of the laws in z give the same to the timing tolerance (configuration a: the rates)
std::vector<double> handed_sources(const Run& run, const double* x0, const Alg& a, std::vector<double> z) {
    if (!run.context.timing.sources) return z;
    const std::vector<double> rate = flow_rate(a, z.data());
    for (const auto& g : run.context.timing.sources->gens) {
        bool same = true;
        for (int32_t q = g.offset; q < g.offset + g.dim; ++q)
            same = same && std::abs(x0[q] - z[q]) <=
                               EVENT_RELATIVE_TOLERANCE * std::abs(z[q]) + std::abs(rate[q]) * run.schedule.width;
        if (same) std::copy(x0 + g.offset, x0 + g.offset + g.dim, z.begin() + g.offset);
    }
    return z;
}

// the run goes on in configuration a from the state another run reached: what is due there, the changes scheduled and the
// crossings that are one instant with them, is taken as inside a run.  A guard that a changed value of the circuit has moved
// off its zero is not armed
void resume(Run& run, const double* x0, const std::shared_ptr<const Alg>& a, const std::vector<EventId>& armed,
            const std::vector<EventId>& crossing, const double* x_low) {
    const RunContext& context = run.context;
    run.key = run.key_start = a->key;
    // changes that close to the start belong to it, at their own time
    const double beside = BOUNDARY_RTOL * context.timing.period;
    const auto opening = context.timing.edges_inside(run.t - 2.0 * beside, run.t + 2.0 * beside);
    run.schedule.edges.insert(run.schedule.edges.begin(), opening.begin(), opening.end());
    const auto left = left_sources(run);
    if (left) run.schedule.source.reopen(run.t, beside, left->data(), run.z.data());
    set_generators(run, handed_sources(run, x0, *a, left ? *left : run.z));
    GuardReading reading;
    reading.read(*a, run.z.data(), context.viq());
    IntervalResult end;
    end.t = run.t;
    if (x_low) {
        end.pair = PairState(run.z.data(), context.net.N);
        for (int32_t q = 0; q < context.net.n; ++q)
            if (run.z[q] == x0[q]) end.pair.lo[q] = x_low[q];          // not of a source with another law
    }
    end.armed.assign(static_cast<size_t>(reading.size()), 0);
    end.ev.crossed = end.armed;
    auto band = [&](size_t i) {
        return UNARMED_THRESHOLD_FACTOR * reading.tolerance[i] +
               std::abs(reading.rate(static_cast<int32_t>(i))) * run.schedule.width;
    };
    for (const EventId& id : armed) {
        const auto row = a->ev_row.find(id);
        if (row == a->ev_row.end()) continue;
        const size_t i = static_cast<size_t>(row->second);
        if (reading.value[i] <= band(i)) end.armed[i] = 1;
    }
    for (const EventId& id : crossing) {
        const auto row = a->ev_row.find(id);
        if (row == a->ev_row.end()) continue;
        const size_t i = static_cast<size_t>(row->second);
        if (std::abs(reading.value[i]) > band(i)) continue;
        end.armed[i] = end.ev.crossed[i] = 1;
        end.hit = true;
    }
    if (end.hit && !judged_later(run, run.t)) {
        end.ev.z = end.ev.zlo = run.z;
        end.ev.dz.assign(run.z.size(), 0.0);
        end.ev.armed = end.armed;
        state_event(run, a, end);
    } else if (end.hit || run.schedule.next_stop(run.t) <= run.t) {
        scheduled_instant(run, a, end);
    } else {
        run.carry = Carry{std::move(end.armed), Carry::Since::Continued, std::move(end.pair)};
    }
}

// from the arguments of run_core to the state and configuration the first interval starts from.  A run that continues from the
// configuration key0, or from gates given at a state whose network before the edges at t0 can be resolved (network_before;
// only where something reads that: a trigger, the discrete layer, the record), starts at an instant like every other
// (start_instant); one from a state that a run reached goes on as that run (resume) where the state still stands in the circuit
// (goes_on).  Else nothing stands before t0 (fresh_start)
void start_run(Run& run, const RunRequest& request) {
    const RunContext& context = run.context;
    context.scales.init_for_run(context.net, context.opts, run.z.data());
    if (request.suppress0) run.suppress.insert(request.suppress0->begin(), request.suppress0->end());
    if (request.key0 && !request.gv0 && run.discrete() && run.section < 0) left_limit_bits(run);
    std::optional<ConfigKey> before;
    if (run.section < 0 && request.key0)
        before = *request.key0;
    else if (run.section < 0 && request.gv0 && (!context.triggers.empty() || run.discrete() || run.rec))
        before = network_before(run, context.timing.gates_before(run.t, run.gv));
    auto states_above = [&](const Alg& a, const double* z) {
        const auto above = standing_above(a, z, context.viq());
        run.suppress.insert(above.begin(), above.end());
    };
    OpeningEvents opening(static_cast<int32_t>(run.gv.size()), context.net.N);
    const bool resumed = before && request.armed && goes_on(run, *before);
    if (resumed) {
        const auto a = run.configuration(*before);
        if (request.suppress0)
            run.suppress_start = stated_suppression(*request.suppress0, *a, run.z.data(), context.viq());
        RecorderSink* rec = std::exchange(run.rec, run.rec ? &opening : nullptr);
        resume(run, request.x0, a, *request.armed, request.crossing ? *request.crossing : std::vector<EventId>(), request.x_low);
        run.rec = rec;
    } else if (before) {
        Instant start = start_instant(run, *before, request.left);
        if (request.suppress0 && request.key0)
            // read at the left limit of a continued run, as the run before it reads its own set at its end
            run.suppress_start = stated_suppression(*request.suppress0, *start.a, run.z.data(), context.viq());
        states_above(*start.a, start.z_left ? start.z_left->data() : run.z.data());
        const bool changes = start.z_left || !start.clocked.empty() || run.gv != start.gv;
        resolve_instant(run, std::move(start), run.rec && changes ? &opening : nullptr);
    } else {
        fresh_start(run, !request.gv0);
    }
    const auto a = run.configuration(run.key);
    if (run.section < 0 && !resumed) {
        // the first interval arms its guards as at any point, those the instant left with their crossing due and, by the side on
        // which the exact start decided them, the diodes
        GuardReading& reading = run.ws.opening;
        reading.read(*a, run.z.data(), context.viq());
        std::vector<uint8_t> armed;
        opening_arming(reading, run.carry, armed);
        for (int32_t i = 0; i < reading.size(); ++i) armed[i] = armed[i] || reading.exact_armed(i);
        run.carry.armed = std::move(armed);
        run.carry.since = Carry::Since::Continued;
    }
    if (request.suppress0 && !(before && request.key0))
        run.suppress_start = stated_suppression(*request.suppress0, *a, run.z.data(), context.viq());
    states_above(*a, run.z.data());
    if (run.rec) {
        run.rec->on_begin(run.t0, run.t1, run.z.data(), run.key, run.gv.data());
        opening.replay(*run.rec);
    }
    if (context.call.has_density_abort) throw PwlException(context.call.density_abort);
    ++context.stats.n_runs;
}

// ============================================================================
// The loop of a run
// ============================================================================
// the end of an interval of no length at the zero of the guard that a sliding segment ended on, which is an event there;
// false where configuration a has no such guard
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

// refuse a state that has left the numbers since t_a: every scale, and with them the tolerances of the guards, is formed from
// the stored energy, which is infinite before the state itself is
void refuse_overflow(const Run& run, double t_a) {
    StateScales& scales = run.context.scales;
    const CompiledNet& net = run.context.net;
    auto finite = [](double v) { return std::isfinite(v); };
    if (std::isfinite(scales.energy) && std::all_of(run.z.begin(), run.z.end(), finite)) return;
    std::vector<std::string> names, others;       // those that grew; those that are no number only in their products with them
    for (size_t q = 0; q < scales.maximum.size(); ++q) {
        const double size = scales.maximum[q];
        if (!std::isfinite(size) || !std::isfinite(net.w_diag[q] * size * size)) names.push_back(net.x_names[q]);
        else if (!std::isfinite(run.z[q])) others.push_back(net.x_names[q]);
    }
    if (names.empty()) names = std::move(others);
    std::fill(scales.maximum.begin(), scales.maximum.end(), 0.0);        // of no use to a run that follows in a solve
    const std::string cause =
        run.stiffness > EVENT_RELATIVE_TOLERANCE
            ? "the propagation error per base step there is " + pyfmt::e(run.stiffness, 1) + " (info['stiffness']), so that the "
              "growth can be rounding: a small resistance or capacitance that asks for precision='required', or a larger value"
            : std::string("the circuit is unstable there (a controlled source or a block that drives its own input); correct it, "
                          "or end the run before");
    throw PwlException(PWL_ERR_PWL, "overflow: the state " + pyfmt::str_list(names) + " or its stored energy grows beyond the "
                                    "largest binary64 number between t = " + pyfmt::g(t_a, 12) + " s and t = " +
                                    pyfmt::g(run.t, 12) + " s [" + net.describe_key(run.key) + "]: " + cause);
}

bool any_crossed(const EventCrossing& ev) {
    return std::any_of(ev.crossed.begin(), ev.crossed.end(), [](uint8_t c) { return c != 0; });
}

// whether a state event at the time of the run, found before the stop t_stop, belongs to what follows at its time: a guard
// that reaches zero at a scheduled instant whose changes jump z (a source step, a register write) is judged across that
// instant, from its left limit to its right limit, not as a state event before it
bool judged_later(const Run& run, double t_stop) {
    return t_stop < run.t1 && t_stop - run.t <= run.schedule.width && instant_jumps(run, t_stop);
}

// the state of the run in configuration a as it hands it over.  carry: the arming of its guards and the unrounded state (null:
// at a section, not known);
// crossing: those that cross here
RunState run_state(Run& run, const Alg& a, const Carry* carry, std::vector<EventId> crossing = {}) {
    const RunContext& context = run.context;
    RunState state{run.t, {run.z.begin(), run.z.begin() + context.net.n}, run.key, run.gv, run.schedule.pending,
                   {run.suppress.begin(), run.suppress.end()}};
    for (auto& p : state.pending) p.t = std::max(p.t - run.t, 0.0);
    if (carry) {
        if (const PairState* pair = carry->unrounded(run.z))
            state.x_low.assign(pair->lo.begin(), pair->lo.begin() + context.net.n);
        std::vector<uint8_t> flags = carry->armed;
        if (flags.empty() || carry->since != Carry::Since::Continued) {
            // an instant without time after it: what the next interval would open with
            run.ws.opening.read(a, run.z.data(), context.viq(), guard_knees(context.scales, a, run.ws.knees));
            opening_arming(run.ws.opening, *carry, flags);
        }
        state.armed.emplace();
        for (size_t i = 0; i < flags.size(); ++i)
            if (flags[i] && std::find(crossing.begin(), crossing.end(), a.ev_id[i]) == crossing.end())
                state.armed->push_back(a.ev_id[i]);
    }
    state.crossing = std::move(crossing);
    return state;
}

// whether the instant at the time of the run, a crossing or scheduled changes, is one with changes that are the start of the next
// run: within the timing tolerance, as inside a run.  The next run starts here then, and the flow of this one goes on to its end
// undisturbed
bool left_to_next(const Run& run) {
    const Schedule& schedule = run.schedule;
    const double last = run.t + schedule.width;
    if (run.section >= 0 || schedule.own_end > last) return false;
    return (schedule.has_source && schedule.source.jump_due(run.t, schedule.own_end)) ||
           std::any_of(schedule.pending.begin(), schedule.pending.end(),
                       [&](const PendingAction& p) { return p.t >= schedule.own_end && p.t <= last; }) ||
           !run.context.timing.edges_at(run.t1).empty();
}

// the crossing ev of configuration a in binary64: whether its finest step leaves a move of a state open (LateEvent)
void open_step(Run& run, const Alg& a, const EventCrossing& ev) {
    const CompiledNet& net = run.context.net;
    const std::vector<double> scale = error_scales(run.context);
    std::vector<double> moves(scale.size(), 0.0);
    bool wide = false;
    for (size_t q = 0; q < scale.size(); ++q) {
        if (net.x_kind_code[q] == 6) continue;                    // a source, read from its law
        moves[q] = ev.z[q] - ev.zlo[q];
        wide = wide || std::abs(moves[q]) > STIFFNESS_WARNING_THRESHOLD * scale[q];
    }
    if (!wide) return;
    run.open_step = std::move(moves);
    const auto row = std::find_if(ev.crossed.begin(), ev.crossed.end(), [](uint8_t c) { return c != 0; }) - ev.crossed.begin();
    const int32_t kind = a.ev_kind[static_cast<size_t>(row)];
    run.open_event = {.size = 0.0, .t = run.t, .state = {}, .kind = event_kind_name(kind),
                      .element = run.context.event_name(kind, a.ev_el[static_cast<size_t>(row)])};
}

// a trigger among the guards that crossed whose function has been within the rounding of the states it reads until now
// (RoundingEvent; judged again at the end of the run, whose states may still grow)
void note_rounding(Run& run, const Alg& a, const Dyn& d, const EventCrossing& ev) {
    const RunContext& context = run.context;
    const int32_t n = context.net.n, N = context.net.N;
    const std::vector<double>& largest = context.scales.maximum;
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        if (!ev.crossed[static_cast<size_t>(i)] || a.ev_kind[i] != EV_TRIG) continue;
        const double* terms = a.Cabs.row(i);
        double size = dot_n(n, terms, largest.data());
        for (int32_t q = n; q < N; ++q) size += terms[q] * std::abs(run.z[static_cast<size_t>(q)]);
        if (size > EVENT_RELATIVE_TOLERANCE * std::max(context.scales.viq[0], context.scales.viq[1])) continue;
        double rounding = 0.0;
        for (int32_t q = 0; q < n; ++q)
            if (terms[q] != 0.0) rounding += terms[q] * MACHINE_EPSILON * abs_dot_n(n, d.E(0).row(q), largest.data());
        const std::string& name = context.event_name(EV_TRIG, a.ev_el[i]);
        if (size > ROUNDING_STEPS * rounding ||
            std::any_of(run.on_rounding.begin(), run.on_rounding.end(), [&](const auto& e) { return e.trigger == name; }))
            continue;
        run.on_rounding.push_back({size, rounding, run.t, name, {terms, terms + N}});
    }
}

// what a base step of the configuration after the crossing (d; null: the run ends there) leaves of the moves of open_step
void close_step(Run& run, const Dyn* d) {
    const std::vector<double> moves = std::exchange(run.open_step, {});
    const int32_t n = static_cast<int32_t>(moves.size());
    if (n > 0) run.late.resize(moves.size());
    for (int32_t q = 0; q < n; ++q) {
        const double kept = std::abs(moves[q] + (d ? dot_n(n, d->E(0).row(q), moves.data()) : 0.0));
        if (!(kept > run.late[q].size)) continue;
        run.late[q] = run.open_event;
        run.late[q].size = kept;
        run.late[q].state = run.context.net.x_names[q];
    }
}

// propagate configuration a (base propagator d) to t_stop or the first state event: the parts of the interval on its base and
// coarser grid and between the cuts of a record.  end: that of the last part; false where what was found is a contact that is
// no crossing before t_stop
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
    if (!d->exact.generator && a->Cev.rows > 0 && span > 2.0 * d->h &&
        span / d->h > tier_cost_steps(net.n, net.N, a->Cev.rows)) {
        const StepTiers& t = context.cache->step_tiers(*a, *d);
        if (!t.tiers.empty()) {
            run.ws.opening.read(*a, run.z.data(), context.viq(), guard_knees(context.scales, *a, run.ws.knees));
            const auto [s_split, j, table_error] =
                choose_stride(t, *a, *d, run.z.data(), run.ws.opening.tolerance.data(), span);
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
        refuse_overflow(run, t_in);
        if (d->exact.generator) run.accumulated += (d->error - MACHINE_EPSILON) * (run.t - t_in) / d->h;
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
        unresolved_contacts(*a, ev, end.z.data(), limit, contacts, &scale, d->exact.generator.get());
    }
    for (int32_t contact : contacts) {
        ev.crossed[contact] = 0;
        run.suppress.insert(a->ev_id[contact]);
        run.log_border(BorderEntry::Contact, a, {contact});       // a border of the period map at the orbit
    }
    if (any_crossed(ev)) {
        note_rounding(run, *a, *d, ev);
        if (ev.precise_z.empty() && !ev.resolved) open_step(run, *a, ev);
        return true;
    }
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
// (hit: an event that is judged here, not at the instant after it); false where the search found a contact that is no crossing,
// or the next run starts here: the run goes on from it
bool run_interval(Run& run, std::shared_ptr<const Alg>& a, IntervalResult& end) {
    const RunContext& context = run.context;
    const double t_stop = run.handed ? run.t1 : run.schedule.next_stop(run.t);
    {
        timers::Scoped tm_lk(timers::CFG_LOOKUP);
        a = run.configuration(run.key);
    }
    const std::shared_ptr<const Dyn> d = context.cache->dynamics(a);
    close_step(run, d.get());
    run.stiffness = std::max(run.stiffness, d->error);
    run.error_rate = std::max(run.error_rate, d->exact.generator ? d->error / d->h : MACHINE_EPSILON * d->rho);
    // the guards along the interval are read with the rows that belong to its tables; the instants compare a with other
    // configurations and read all of them from the same solve
    const std::shared_ptr<const Alg>& along = d->stepped ? d->stepped : a;
    release_turned(run.suppress, *along, run.z.data(), context.viq());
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
        if (!propagate_to_stop(run, along, d, t_stop, end)) return false;
    }
    if (run.handed) return true;
    if ((end.hit || run.t < run.t1) && left_to_next(run)) {
        std::vector<EventId> crossing;
        for (size_t i = 0; end.hit && i < end.ev.crossed.size(); ++i)
            if (end.ev.crossed[i]) crossing.push_back(a->ev_id[i]);
        run.carry = Carry{end.armed, Carry::Since::Continued, end.pair};
        run.handed = run_state(run, *a, &run.carry, std::move(crossing));
        return false;
    }
    if (end.hit && judged_later(run, t_stop)) end.hit = false;
    return true;
}

// the guards of configuration a that crossed at the event ev (their rows, returned) enter the counts of the run; a trigger
// fires once per crossing of its function: it is suppressed until it comes back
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

// the typical cause of an event density refusal, by the kind of its most frequent events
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

// the event limits of a run, judged after an event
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
// the run ends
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
    if (seg) {
        slide_segment(run, *seg);
        refuse_overflow(run, seg->t);
    }
    return true;
}

// the interval in configuration a ended at a scheduled instant: its source events (generator states re-anchored from the
// closed form), clock and schedule edges and delayed actions act together (resolve_instant).  A pure re-anchor of a periodic
// law changes nothing else: the flow goes on.  Source events and edges have a fixed time, a delayed action carries its time
// gradient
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
// constraint manifold
RunOutput end_run(Run& run, const RunRequest& request) {
    const RunContext& context = run.context;
    RunOutput out;
    out.end_state = run.handed ? std::move(*run.handed) : run_state(run, *run.configuration(run.key), nullptr);
    const int32_t n = context.net.n;
    if (run.schedule.has_source) {
        // the generators end the run at their closed-form right limit at t: a source step at the run
        // end (a pulse edge at the orbit boundary) then gives w(t0 + T_orb) = W(t0) exactly.  Only the generator
        // states; the step's other actions belong to the next run, as gate edges at t1 do
        std::vector<double> z = run.z;
        context.timing.sources->anchor_into(z.data(), run.t, context.timing.tolerance);
        set_generators(run, z);
    }
    // what the next run takes with the changes at its start (left_to_next): the edges change the gates, the actions stay pending
    for (size_t k = run.schedule.next_edge; k < run.schedule.edges.size(); ++k)
        for (const auto& [gate, value] : run.schedule.edges[k].updates)
            if (run.schedule.edges[k].t < run.schedule.own_end) run.gv[gate] = value;
    for (auto& p : run.schedule.pending) p.t = std::max(p.t, run.t);
    context.stats.n_events += run.cluster.n_ev;
    context.stats.t_simulated += run.t - run.t0;
    if (run.rec) run.rec->on_end(run.t, run.z.data(), run.key);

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
    out.accumulated = run.accumulated;
    out.pattern = std::move(run.pattern);
    out.source_jumps = std::move(run.source_jumps);
    out.register_rounding = std::move(run.register_rounding);
    close_step(run, nullptr);
    for (RoundingEvent& e : run.on_rounding) {
        e.size = dot_n(n, e.terms.data(), context.scales.maximum.data());
        for (size_t q = static_cast<size_t>(n); q < e.terms.size(); ++q) e.size += e.terms[q] * std::abs(out.z[q]);
        if (!out.on_rounding && e.size <= ROUNDING_STEPS * e.rounding) out.on_rounding = std::move(e);
    }
    if (!run.late.empty()) {
        const std::vector<double> scale = error_scales(context);
        for (size_t q = 0; q < scale.size(); ++q) run.late[q].size /= scale[q] > 0.0 ? scale[q] : INF;
        const auto& worst = *std::max_element(run.late.begin(), run.late.end(),
                                              [](const LateEvent& x, const LateEvent& y) { return x.size < y.size; });
        if (worst.size > STIFFNESS_WARNING_THRESHOLD) out.late = worst;
    }
    return out;
}

// the edges of the clocks in (t0, t1) count against the event limits of the run (max_events_period per period, max_events): a
// clock with more is refused before its edges are generated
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

std::vector<int32_t> start_gates(const RunContext& context, const RunRequest& request) {
    Run run(context, request);
    left_limit_bits(run);
    return run.gv;
}

void build_late_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out) {
    if (!run.late) return;
    const LateEvent& e = *run.late;
    out.push_back({"UserWarning", std::string(what) + ": the switching at the crossing of '" + e.element + "' (" + e.kind +
                                      ") at t = " + pyfmt::g(e.t, 12) + " s acts late: in the finest time step of the event search a "
                                      "transient of the circuit moves the state " + e.state + ", which keeps an error of up to " +
                                      pyfmt::e(e.size, 1) + " of its largest value (info['late_event']); precision='full' "
                                      "locates the crossing inside the transient"});
}

void build_rounding_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out) {
    if (!run.on_rounding) return;
    const RoundingEvent& e = *run.on_rounding;
    out.push_back({"UserWarning", std::string(what) + ": the trigger '" + e.trigger + "' fired at t = " + pyfmt::g(e.t, 12) +
                                      " s on a function that is zero up to rounding (its terms stay below " + pyfmt::e(e.size, 1) +
                                      ", the rounding of a step is " + pyfmt::e(e.rounding, 1) + "; info['rounding_event']): its "
                                      "firings mean nothing; give the comparator a hysteresis or a threshold beside zero, or "
                                      "leave out what is zero by the symmetry of the circuit"});
}

void build_accumulated_warning(const char* what, const RunOutput& run, std::vector<WarningItem>& out) {
    if (!(run.accumulated > STIFFNESS_WARNING_THRESHOLD) || run.stiffness > STIFFNESS_WARNING_THRESHOLD) return;
    out.push_back({"UserWarning", std::string(what) + ": the propagation errors of the steps, up to " +
                                      pyfmt::e(run.stiffness, 1) + " each (info['stiffness']), can add up to " +
                                      pyfmt::e(run.accumulated, 1) + " of a quantity that the circuit conserves or changes "
                                      "slowly: a resistance this small is below what the most precise arithmetic resolves "
                                      "over the run; use a larger one, or an ideal connection"});
}

RunOutput run_core(const RunContext& context, const RunRequest& request) {
    timers::Scoped tm_run_(timers::RUN_CORE);
    if (request.section < 0) check_edge_density(context, request.t0, request.t1);
    Run run(context, request);
    start_run(run, request);
    std::shared_ptr<const Alg> a;
    IntervalResult end;
    double opened = run.t;
    while (true) {
        opened = run.t;
        if (!run_interval(run, a, end)) continue;
        if (end.hit) {
            if (!state_event(run, a, end)) return end_run(run, request);
        } else {
            if (run.border_log) run.border_log->push_back({BorderEntry::Instant, nullptr, run.t, {}, {}, {}, {}});
            if (run.t >= run.t1) break;
            scheduled_instant(run, a, end);
        }
    }
    if (!run.handed) {
        const Carry carry{std::move(end.armed), run.t > opened ? Carry::Since::Continued : run.carry.since, std::move(end.pair)};
        run.handed = run_state(run, *a, &carry);
    }
    return end_run(run, request);
}

} // namespace pwlsim
