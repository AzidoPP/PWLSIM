// One run of the engine from a state at t0 to t1 (python: integrate.py, the same functions): RunContext, what is constant
// during a run; Run, what changes; run_core, the loop over its intervals, state events and scheduled instants.
#include "pwlsim/integrate.hpp"
#include "pwlsim/sliding.hpp"
#include "pwlsim/discrete.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/small_linalg.hpp"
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
    p.root_diodes = decision.root_diodes;
    p.contact_key = decision.contact_key;
    p.banded_pairs = decision.banded_pairs;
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
    std::vector<double> pi_dZs, pi_Zs, pi_G, pi_Zabs, pi_S, pi_TOL;
    // Taylor jet of the fine scan levels
    TaylorJet jet;
    std::vector<double> jet_us, jet_wg, jet_ws;
    std::vector<uint8_t> pi_above;
    GuardReading opening;            // the guards where the interval opens
    GuardReading instant;            // the guards read while an instant is settled (settle_sensed_gates)
    std::vector<int32_t> pi_lv;
};

using EventSet = std::unordered_set<EventId, EventIdHash>;
using EventList = std::vector<std::pair<int32_t, int32_t>>;       // (kind, element) of the events a recorder is told

// ============================================================================
// The logic network, the sliding watch, the event cluster and the run
// ============================================================================
// the logic network of a run: a settlement adds its delayed outputs to the schedule and the sampled blocks it clocks to
// clocked, whose registers are written after it (python: integrate.LogicHook)
struct LogicHook {
    const DiscreteNet* d = nullptr;
    Schedule* schedule = nullptr;
    std::vector<int32_t> clocked;

    void settle(double t, const std::vector<int32_t>& prev, std::vector<int32_t>& gv, const std::vector<double>* gradient) {
        d->settle(t, prev, gv, *schedule, gradient, clocked);
    }
    // the registers of these blocks, clocked by the scheduled changes of the instant, are written
    void written(const std::vector<int32_t>& blocks) {
        for (int32_t b : blocks) {
            const auto it = std::find(clocked.begin(), clocked.end(), b);
            if (it != clocked.end()) clocked.erase(it);
        }
    }
};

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
                band = UNARMED_THRESHOLD_FACTOR * read_guard(a, r, z, viq).second;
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
    static std::vector<double> scale(const RunContext& context) {
        std::vector<double> out;
        context.scales.state_scale_vector(context.net, out);
        for (size_t i = 0; i < out.size(); ++i)
            if (context.net.x_kind_code[i] == 6) out[i] = 0.0;
        return out;
    }

    static bool still(const SlidingStep& s0, const SlidingStep& s1, const std::vector<double>& scale) {
        const int32_t n = static_cast<int32_t>(scale.size());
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

    // the event step just completed (a: the configuration before it; scale: as given by scale()).  The rate
    // the state came with is that of a, or the mean motion of the segment that ended at the event
    void push(const std::shared_ptr<SlidingStep>& st, const Alg& a, const std::vector<double>& scale) {
        if (last && last_pseudo && st->t - last->t <= context.timing.tolerance) {
            st->rate = last->rate;
        } else {
            st->rate = flow_rate(a, st->z.data());
        }
        if (!st->has_id || (last && (st->key_before != last->key_after || st->gv_before != last->gv))) {
            reset();
            if (!st->has_id) return;
        }
        const auto found = a.ev_row.count(st->id)
                               ? trigger_partner(a, st->id, st->z.data(), context.viq(), context.triggers) : std::nullopt;
        if (!found) {
            reset();
            return;
        }
        const EventId partner = *found;
        st->set_flip();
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
                g.count = still(pv, *st, scale) ? g.count + 1 : 0;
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
            os << "sliding at t = " << pyfmt::g(st->t, 12) << " s: the triggers " << pair_names(groups[gi])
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
            const auto [value, tol] = read_guard(a, row->second, z, viq);
            if (!(std::abs(value) <= 1.5 * UNARMED_THRESHOLD_FACTOR * tol)) return false;
        }
        return true;
    }

    std::string pair_names(const SlidingGroup& g) const {
        const std::string &x = name(g.a), &y = name(g.b);
        return std::min(x, y) + " and " + std::max(x, y);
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
    std::vector<Surface> surfaces(const std::vector<double>& scale) const {
        std::vector<Surface> out;
        std::vector<int32_t> order{last->group};
        for (int32_t i = 0; i < static_cast<int32_t>(groups.size()); ++i)
            if (i != last->group) order.push_back(i);
        for (int32_t gi : order) {
            const SlidingGroup& g = groups[gi];
            const auto& alt = g.alt;
            if (gi != last->group && !(alt.back() == last || still(*alt.back(), *last, scale))) continue;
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

using EventLabel = std::pair<std::string, std::string>;           // (kind, element)

// The state events of a run and the cluster the last one belongs to: consecutive events at most 4 time tolerances apart
// (python: integrate.EventCluster)
struct EventCluster {
    struct Entered {
        ConfigKey key;
        std::vector<int32_t> gv;
        bool operator==(const Entered& o) const noexcept { return key == o.key && gv == o.gv; }
    };
    struct EnteredHash {
        size_t operator()(const Entered& c) const noexcept {
            uint64_t h = ConfigKeyHash{}(c.key);
            for (int32_t g : c.gv) h = (h * 1315423911ULL) ^ static_cast<uint64_t>(g);
            return static_cast<size_t>(h);
        }
    };
    // of the run: its events and their number per label with the order in which the labels came; the most events it may have
    // (max_events_period per period of its length)
    int64_t n_ev = 0;
    std::map<EventLabel, std::pair<int64_t, int64_t>> counts;     // (number, order)
    double limit = INF, periods = 1.0;
    double width = 0.0;                    // 4 time tolerances
    // of the cluster: its events less one, the entries into a configuration visited before, its first and last time and the
    // number of its distinct times, the labels of its events
    int32_t same = 0, rep = 0, times = 0;
    double first = -INF, last = -INF;
    std::unordered_map<Entered, int32_t, EnteredHash> visited;
    std::vector<std::vector<EventLabel>> recent;

    // an event at t
    void add(double t) {
        ++n_ev;
        if (t - last <= width) {
            ++same;
            if (t != last) ++times;
        } else {
            same = rep = 0;
            visited.clear();
            recent.clear();
            first = t;
            times = 1;
        }
        last = t;
    }
    // the configuration key with the gates gv is entered: whether the cluster was in it before
    bool enter(const ConfigKey& key, const std::vector<int32_t>& gv) {
        const bool before = visited[Entered{key, gv}]++ > 0;
        rep += before;
        return before;
    }
    // which kind of chattering the cluster is: a cycle of configurations at one instant, or events accumulating at advancing
    // times
    std::string kind() const {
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
    std::string last_ones() const {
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
};

// (the most state events of a run from t0 to t1, max_events_period per period of its length and at least one period; the
// periods) (python: integrate.event_limit)
std::pair<double, double> event_limit(const RunContext& context, double t0, double t1) {
    const double period = context.timing.period;
    const double periods = period > 0.0 ? std::max(1.0, (t1 - t0) / period) : 1.0;
    return {context.opts.max_events_period > 0 ? context.opts.max_events_period * periods : INF, periods};
}

// Everything that changes during one run from t0 to t1 (python: integrate.Run)
struct Run {
    const RunContext& context;
    RecorderSink* rec;
    std::vector<BorderEntry>* border_log;    // the run adds its intervals, events and instants (null: no)
    const double t0, t1;
    const bool jac;                          // with the sensitivity Jz

    double t;
    std::vector<double> z;                   // [x; u]
    Matrix Jz;
    ConfigKey key;
    std::vector<int32_t> gv;
    Schedule schedule;
    LogicHook logic;                         // d null: no discrete layer
    const int32_t section, nsec;             // the run stops at the nsec-th firing of this trigger (-1: none)
    int32_t hits = 0;
    std::optional<std::pair<int32_t, int32_t>> section_hit;     // (guard row, trigger)
    std::vector<double> fixed;               // the time gradient of a fixed instant

    // z - z_start as the sum of the exact increments of all sub-steps and projections: x(t1) - x(t0) is then accurate to the
    // rounding of the increments, not of the states; empty until the start is resolved
    std::vector<double> z_start, increments;
    Carry carry;                             // what the next interval is handed
    EventSet suppress;                       // the triggers that fired and wait for their function to come back to zero
    std::vector<EventId> suppress_start;
    ConfigKey key_start;
    SlidingWatch sliding;
    std::optional<EventId> exit_guard;       // the guard on whose zero the sliding segment before ended
    EventCluster cluster;
    int32_t idle = 0;                        // rounds of the loop since the time moved on that were no event

    // jacobian_bad: the sensitivity is not defined (tangent guard, unknown action time); jacobian_nonsmooth: simultaneous
    // transitions whose orders disagree, the sensitivity is the one-sided one of the realized order
    bool jacobian_bad = false, jacobian_nonsmooth = false;
    std::vector<double> register_rounding;                 // per state: rounding bound of its register writes
    std::vector<std::pair<double, double>> source_jumps;   // (t, J) constraint projections at source steps
    std::vector<std::pair<std::string, double>> start_jumps, start_projections;
    std::vector<StartJumpEnergy> start_energy;
    double stiffness = 0.0;                  // largest propagation error estimate per base step of the configurations
    double error_rate = 0.0;                 // largest rounding rate of the configurations propagated (stiffness_span):
                                             // binary64 tables lose up to eps |lambda|max per unit time along a conserved
                                             // quantity, tables from the exact stamps their error per base step over h
    std::vector<ConfigKey> pattern;          // the configurations in the order visited
    IntegratorWorkspace ws;

    Run(const RunContext& context_, const RunRequest& request);
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    const DiscreteNet* discrete() const { return context.timing.discrete.get(); }
    LogicHook* logic_hook() { return logic.d ? &logic : nullptr; }
    Matrix* sensitivity() { return jac ? &Jz : nullptr; }
    const std::vector<double>* fixed_gradient() const { return jac ? &fixed : nullptr; }
    std::shared_ptr<const Alg> configuration(const ConfigKey& k) const { return context.cache->lookup(k); }
    ConfigKey scheduled_key(const ConfigKey& k) const { return context.scheduled_key(k, gv); }
    ConfigKey resolve(const ConfigKey& k, const Decision& decision) const { return context.resolve(z.data(), k, decision); }
    // the rate of the state in configuration a
    std::vector<double> flow(const Alg& a) const { return flow_rate(a, z.data()); }

    // state q was given a value (a source event, a register write): its increment follows
    void written(int32_t q) { increments[q] = z[q] - z_start[q]; }
    void written(const SourceGenerator& g) {
        for (int32_t i = 0; i < g.dim; ++i) written(g.offset + i);
    }
    // the register writes of the sampled blocks `blocks`, which read the state in configuration a before any write; the
    // vectors are mapped as the state is
    void write_registers(const std::vector<int32_t>& blocks, const Alg& a, std::vector<std::vector<double>>& vectors) {
        discrete()->write(blocks, a, z, sensitivity(), vectors, &register_rounding);
        for (int32_t q : discrete()->reg_index) written(q);
    }
    // to the end of an interval; end.z keeps the state where it started
    void advance(IntervalResult& end) {
        z.swap(end.z);
        t = end.t;
        const bool pair = !end.pair.empty();
        for (size_t q = 0; q < z.size(); ++q) {
            if (pair) {
                // the increment from the run's start state, read from the pair state before rounding
                const DD diff = two_sum(end.pair.hi[q], -z_start[q]);
                increments[q] = diff.hi + (diff.lo + end.pair.lo[q]);
            } else {
                increments[q] += end.dz[q];
                z[q] = z_start[q] + increments[q];
            }
        }
        context.scales.update(context.net, z.data());
    }
    // the state moves to z_new, without time or as the end of a sliding segment
    void shift(const std::vector<double>& z_new) {
        for (size_t q = 0; q < z.size(); ++q) {
            increments[q] += z_new[q] - z[q];
            z[q] = z_start[q] + increments[q];
        }
    }
    // an entry of the border test's record
    void log_border(BorderEntry::Kind kind, const std::shared_ptr<const Alg>& a, std::vector<int32_t> rows = {}) {
        if (!border_log || !jac) return;
        BorderEntry entry{kind, a, t, z, Jz, std::move(rows), {}};
        for (int32_t i = 0; kind == BorderEntry::Interval && i < a->Cev.rows; ++i)
            entry.floor.push_back(guard_floor(*a, i, context.viq()));
        border_log->push_back(std::move(entry));
    }
};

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
    logic = {discrete(), &schedule, {}};
    register_rounding.assign(static_cast<size_t>(n), 0.0);
    std::tie(cluster.limit, cluster.periods) = event_limit(context, t0, t1);
    cluster.width = 4.0 * timing.tolerance;
}

// ============================================================================
// Constraints
// ============================================================================
std::string constraint_label(const Alg& a, int32_t i, const char* loop, const char* cut, const char* other) {
    std::ostringstream os;
    os << (a.cons.kinds[i] == 0 ? loop : a.cons.kinds[i] == 1 ? cut : other) << " [";
    for (size_t k = 0; k < a.cons.names[i].size(); ++k) os << (k ? ", '" : "'") << a.cons.names[i][k] << "'";
    os << "]";
    return os.str();
}

// enforce the algebraic constraints of configuration a on the state and the sensitivity of the run.  strict: a violation
// beyond rounding (and the allowance of the transition) means that the configuration change would need a state jump:
// refused (python: integrate.project_state)
void project_state(Run& run, const Alg& a, bool strict, const Allowance& allowance = {}) {
    if (!a.cons.any()) return;
    const int32_t n = run.context.net.n, r = a.cons.x.rows;
    std::vector<double> v;
    if (strict) {
        std::vector<double> allowed, scale;
        if (run.context.refused_constraints(a, run.z.data(), allowance, v, allowed, scale)) {
            int32_t worst = 0;
            for (int32_t i = 1; i < r; ++i)
                if (std::abs(v[i]) / allowed[i] > std::abs(v[worst]) / allowed[worst]) worst = i;
            std::string label = constraint_label(a, worst, "capacitor-loop constraint on", "inductor cut-set constraint on",
                                                 "loop / cut-set constraint on");
            std::ostringstream os;
            os << "configuration [" << run.context.net.describe_key(a.key) << "] at t = " << pyfmt::repr(run.t)
               << " requires a state jump: " << label << " is violated (jump energy "
               << pyfmt::g(0.5 * v[worst] * v[worst], 3) << " J, relative "
               << pyfmt::e(std::abs(v[worst]) / (scale[worst] + 1e-300), 2)
               << ") -- an inductor current would be interrupted or capacitors with different voltages "
                  "connected without resistance; add resistance (finite roff / nonzero ron / ESR)";
            throw PwlException(PWL_ERR_SINGULAR, os.str());
        }
    } else {
        constraint_residual(a, run.z.data(), v);
    }
    if (std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; })) {
        const std::vector<double> move = constraint_correction(a, run.z.data(), std::move(v));
        for (int32_t i = 0; i < n; ++i) {
            run.z[i] += move[i];
            if (!run.increments.empty()) run.increments[i] += move[i];
        }
    }
    if (run.jac && run.Jz.cols > 0 && n > 0) {
        const auto& bl = BlasLapack::instance();
        const int32_t jcols = run.Jz.cols;
        Matrix cxJ(r, jcols, 0.0);
        bl.gemm(false, false, r, jcols, n, 1.0, a.cons.x.ptr(), n, run.Jz.ptr(), jcols, 0.0, cxJ.ptr(), jcols);
        bl.gemm(false, false, n, jcols, r, -1.0, a.cons.P.ptr(), r, cxJ.ptr(), jcols, 1.0, run.Jz.ptr(), jcols);
    }
}

// the state arrives on the manifold of configuration a, just propagated, to the rounding of one step: that is checked, not
// repaired; the strict projection onto the constraints of configuration an follows (python: integrate.enter_constraints)
void enter_constraints(Run& run, const Alg& a, const Alg& an, const Allowance& allowance) {
    if (!an.cons.any()) return;
    run.context.check_arrival(a, run.z.data());
    project_state(run, an, true, allowance);
}

// (diag) the energy of the constraints of configuration a that a jump of the inputs violates (python:
// integrate.report_source_jump)
void report_source_jump(Run& run, const Alg& a) {
    if (!a.cons.any()) return;
    std::vector<double> v, scale;
    constraint_residual(a, run.z.data(), v, &scale);
    bool big = false;
    for (size_t i = 0; i < v.size(); ++i) big = big || std::abs(v[i]) > SOURCE_JUMP_REPORT_RTOL * (scale[i] + 1e-300);
    if (big) run.source_jumps.emplace_back(run.t, 0.5 * dot_n(static_cast<int32_t>(v.size()), v.data(), v.data()));
}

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

// propagate configuration alg_ptr on the grid of dyn_ptr from the state of the run to t_b or to the first state event: a scan of
// the steps, the dyadic remainder and binary powers of the step where no guard is watched.  end is filled with what the
// interval returns; the run keeps its state, its sensitivity goes on.  base_ptr: the configuration's base propagator, dyn_ptr
// or the one it is a coarser grid of (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on
// (python: integrate.propagate_interval)
template<bool precise>
static void propagate_interval(Run& run, const std::shared_ptr<const Alg>& alg_ptr, const std::shared_ptr<const Dyn>& dyn_ptr,
                               const std::shared_ptr<const Dyn>& base_ptr, double t_b, bool same_piece, IntervalResult& end) {
    const CompiledNet& net = run.context.net;
    const std::vector<TriggerDef>& triggers = run.context.triggers;
    const RunOptions& opts = run.context.opts;
    const double time_tol = run.context.timing.tolerance, t_a = run.t;
    StateScales& scales = run.context.scales;
    IntegrateStats& stats = run.context.stats;
    IntegratorWorkspace& ws = run.ws;
    const std::vector<double>& z_a = run.z;
    Matrix* Jz = run.sensitivity();
    RecorderSink* rec = run.rec;
    const Carry& carry = run.carry;
    const int32_t n = net.n;
    const int32_t N = net.N;
    const Alg& a = *alg_ptr;
    const Dyn& d = *dyn_ptr;
    const auto& bl = BlasLapack::instance();

    timers::Scoped tm_pi(timers::PI_START);
    std::vector<double>&z_end = end.z, &dz_end_out = end.dz;
    EventCrossing& ev_out = end.ev;
    std::vector<int32_t>& path_out = end.path;
    ev_out.precise_z.clear();
    ev_out.field_z.clear();
    const PairState* handed = carry.unrounded(z_a);
    const std::vector<uint8_t>& carried = carry.armed;
    const bool continued = carry.since == Carry::Since::Continued;
    end.hit = false;
    end.armed.clear();
    end.pair.clear();
    dz_end_out.assign(N, 0.0);
    path_out.clear();

    double T_int = t_b - t_a;
    if (T_int <= 0.0) {
        // no time passes: what is handed in is the end (python: propagate_interval)
        end.t = t_a;
        end.armed = carried;
        if (handed) end.pair = *handed;
        z_end = z_a;
        return;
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
    const bool need_grid = (rec != nullptr) && rec->needs_step_grid(static_cast<int32_t>(std::min<int64_t>(K, 1000000000LL)), t_a, t_b);

    PairState record_start;
    int64_t ksteps = 0;
    bool has_ev = false;

    if (need_grid) {
        ws.grid_store.resize(N);
        std::memcpy(ws.grid_store.data(), z_a.data(), static_cast<size_t>(N) * sizeof(double));
    }

    if (nev > 0) {
        const double* viq = scales.has_viq ? scales.viq.data() : nullptr;
        const double* cap_ptr = guard_knees(scales, a, ws.evcap);
        GuardReading& opening = ws.opening;
        opening.read(a, z_a.data(), viq, cap_ptr);

        bool dtr = scales.track_diode && !a.ev_irows.empty();

        const PreciseFlow* precise_flow = nullptr;
        PairState precise_origin, precise_opening;
        if constexpr (precise) {
            // the precise flow: the pair state handed over by the previous interval, or the binary64 start
            precise_flow = &precise_flow_of(net, a, d, triggers);
            precise_origin = handed ? *handed : PairState(z_a.data(), N);
            precise_opening = precise_origin;
            precise_flow->project(precise_opening);
            precise_flow->observe(precise_opening, opening.value.data(), nullptr, opening.scale.data());
            opening.set_tolerance(viq, cap_ptr);
        }
        const std::vector<double>&g0 = opening.value, &S0 = opening.scale;
        ws.tolc = opening.floor;
        ws.armed.resize(nev);
        for (int32_t i = 0; i < nev; ++i) ws.armed[i] = opening.point_armed(i) ? 1 : 0;
        if (static_cast<int32_t>(carried.size()) == nev) {
            // Across a smooth re-anchor the diode guard is still approaching
            // the same crossing when its derivative points towards it.
            for (int32_t i = 0; i < nev; ++i) {
                if (!carried[i] || ws.armed[i]) continue;
                if (continued) {
                    ws.armed[i] = 1;
                    continue;
                }
                const bool diode = a.ev_kind[i] == EV_DON || a.ev_kind[i] == EV_DOFF;
                if ((a.ev_kind[i] == EV_TRIG || (carry.since == Carry::Since::SameFlow && diode)) && opening.approaching(i))
                    ws.armed[i] = 1;
            }
        }

        if (cap_ptr) {
            for (int32_t i = 0; i < nev; ++i) {
                if (opening.tolerance[i] < EVENT_RELATIVE_TOLERANCE * S0[i] + ws.tolc[i]) {
                    ++stats.near_ideal;
                    break;
                }
            }
        }

        ws.supp.assign(nev, 0);
        bool has_supp = false;
        for (const auto& fid : run.suppress) {
            auto it = a.ev_row.find(fid);
            if (it != a.ev_row.end()) {
                ws.supp[it->second] = 1;
                has_supp = true;
            }
        }

        bool any_above = false;
        std::vector<uint8_t>& above = ws.pi_above;
        above.assign(nev, 0);
        for (int32_t i = 0; i < nev; ++i) {
            if (opening.above(i)) {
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
                scales.track(point.z.hi.data());
                if (dtr) track_diode_currents(scales.diode_maximum, a, point.value.data(), 1);
            }
            const PairState& last = scan.current().z;
            z_end = last.hi;
            for (int32_t c = 0; c < N; ++c) {
                const DD diff = two_sum(last.hi[c], -precise_origin.hi[c]);
                dz_end_out[c] = diff.hi + (diff.lo + (last.lo[c] - precise_origin.lo[c]));
            }
            if (rec) record_start = precise_origin;
            end.pair = last;
        } else {
        scales.state_scale_vector(net, ws.state_scale);

        auto run_bisect = [&](const double* z_lo, const std::vector<int32_t>& p_lo, int32_t lev_lo,
                              const double* z_hi, const std::vector<int32_t>& p_hi,
                              const uint8_t* arm_use, const double* dz_lo, const double* dz_hi,
                              double cap_val) {
            timers::Scoped tm_bi(timers::PI_BISECT);
            if (ksteps > 0) scales.state_scale_vector(net, ws.state_scale);      // with the steps passed since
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
                scales.track(ws.Z.data(), kev, N);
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
            scales.track(ws.Z.data(), kc, N);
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
        end.armed = has_ev ? ev_out.armed : ws.armed;
    } else if constexpr (precise) {
        // the precise flow without guards: pair steps, beyond OBSERVED_STEPS (without a step grid) by doublings of the
        // base step; the sensitivity in binary64 on the high words of the same tables
        const PreciseFlow& flow = precise_flow_of(net, a, d, triggers);
        PairState initial = handed ? *handed : PairState(z_a.data(), N);
        PairState z = initial;
        flow.project(z);
        const int64_t stepped = need_grid ? K : std::min(K, OBSERVED_STEPS);
        for (int64_t k = 0; k < stepped; ++k) {
            z = flow.step(std::move(z), 0);
            if (Jz) apply_E_top_jac(bl, n, N, d.E(0).ptr(), *Jz);
            if (need_grid) ws.grid_store.insert(ws.grid_store.end(), z.hi.begin(), z.hi.end());
            if (StateScales::observed_step(k + 1)) scales.track(z.hi.data());
        }
        if (K > stepped) {
            int32_t b = 0;
            const std::vector<double> from = z.hi;
            std::vector<double> inc(static_cast<size_t>(n)), sample(static_cast<size_t>(N));
            for (int64_t count = K - stepped; count; count >>= 1, ++b) {
                const auto power = d.pair_power(b);
                apply_E_top_vec(bl, n, N, power->rows.hi.ptr(), from.data(), inc.data(), sample.data());
                scales.track(sample.data());                     // 2^b steps from there (observed_step)
                if (!(count & 1)) continue;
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
        end.pair = std::move(z);
        if (rec) record_start = std::move(initial);
    } else {
        // ---- no event functions: base steps in chunks, beyond OBSERVED_STEPS (without a step grid) by doublings
        auto& zk = z_end;
        auto& dk = dz_end_out;
        zk = z_a;
        const int64_t stepped = need_grid ? K : std::min(K, OBSERVED_STEPS);
        const int32_t width = std::max<int32_t>(1, d.get_power_width());
        auto advance = [&](const double* inc) {
            for (int32_t c = 0; c < n; ++c) {
                dk[c] += inc[c];
                zk[c] = z_a[c] + dk[c];
            }
        };
        for (int64_t kdone = 0; kdone < stepped;) {
            const int32_t kc = static_cast<int32_t>(std::min<int64_t>(width, stepped - kdone));
            auto pblk = d.get_powers(kc);
            ws.inc.resize(static_cast<size_t>(kc) * n);
            ws.Z.resize(static_cast<size_t>(kc) * N);
            if (n > 0) bl.gemv(false, kc * n, N, 1.0, pblk->row_block(0), zk.data(), 0.0, ws.inc.data());
            for (int32_t s = 0; s < kc; ++s) {
                const double* inc_s = ws.inc.data() + static_cast<size_t>(s) * n;
                double* Z_s = ws.Z.data() + static_cast<size_t>(s) * N;
                for (int32_t c = 0; c < n; ++c) Z_s[c] = zk[c] + inc_s[c];
                for (int32_t c = n; c < N; ++c) Z_s[c] = zk[c];
                if (StateScales::observed_step(kdone + s + 1)) scales.track(Z_s);
            }
            if (need_grid) ws.grid_store.insert(ws.grid_store.end(), ws.Z.begin(), ws.Z.end());
            advance(ws.inc.data() + static_cast<size_t>(kc - 1) * n);
            if (Jz) apply_E_top_jac(bl, n, N, pblk->row_block(kc - 1), *Jz);
            kdone += kc;
        }
        if (K > stepped && n > 0) {
            Matrix power = d.E_top[0];                 // of 2^b steps, (n x N)
            Matrix acc = Matrix::zeros(n, N);          // of the steps of the bits of the count passed
            Matrix tmp(n, N);
            std::vector<double> sample(N), inc(n);
            for (int64_t count = K - stepped; count;) {
                apply_E_top_vec(bl, n, N, power.ptr(), zk.data(), inc.data(), sample.data());
                scales.track(sample.data());           // 2^b steps from there (observed_step)
                if (count & 1) {
                    // acc = acc + power + acc[:, :n] @ power
                    for (size_t i = 0; i < acc.size(); ++i) tmp.data[i] = power.data[i] + acc.data[i];
                    bl.gemm(false, false, n, N, n, 1.0, acc.ptr(), N, power.ptr(), N, 1.0, tmp.ptr(), N);
                    acc.data.swap(tmp.data);
                }
                count >>= 1;
                if (count) {
                    // power = 2 * power + power[:, :n] @ power
                    std::memcpy(tmp.ptr(), power.ptr(), power.nbytes());
                    bl.gemm(false, false, n, N, n, 1.0, power.ptr(), N, power.ptr(), N, 2.0, tmp.ptr(), N);
                    power.data.swap(tmp.data);
                }
            }
            bl.gemv(false, n, N, 1.0, acc.ptr(), zk.data(), 0.0, inc.data());
            advance(inc.data());
            if (Jz) apply_E_top_jac(bl, n, N, acc.ptr(), *Jz);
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
    }

    if (rec != nullptr) {
        const double* gptr = need_grid ? ws.grid_store.data() : nullptr;
        if (need_grid && has_ev && ksteps == 0) {
            std::memcpy(ws.grid_store.data(), z_a.data(), static_cast<size_t>(N) * sizeof(double));
        }
        rec->on_piece(alg_ptr, dyn_ptr, base_ptr, same_piece, t_a, t_end, z_a.data(), z_end.data(), gptr,
                      static_cast<int32_t>(ksteps), path_out, std::move(record_start), end.pair);
    }
    end.t = t_end;
    end.hit = has_ev;
}

// ============================================================================
// An instant: sensed gates, simultaneous changes, jumps
// ============================================================================
// the arming of the guards where an interval opens at the state of the reading: that of a point, and the triggers that the
// arming handed in (carried) holds armed below zero or rising (python: integrate.opening_arming)
std::vector<uint8_t> opening_arming(const GuardReading& reading, const std::vector<uint8_t>& carried) {
    std::vector<uint8_t> armed = reading.all(&GuardReading::point_armed);
    for (int32_t i = 0; !carried.empty() && i < reading.size(); ++i)
        if (carried[static_cast<size_t>(i)] && reading.a->ev_kind[i] == EV_TRIG && reading.approaching(i))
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
            const auto [value, tol] = read_guard(a, row->second, z, viq);
            turned = value <= tol;
        }
        it = turned ? suppress.erase(it) : std::next(it);
    }
}

// the triggers whose function in configuration a stands above the unarmed band at z: a run that starts there has their
// crossing behind it, and they wait for their function to come back to zero like one that fired in the run (python:
// integrate.standing_above)
std::vector<EventId> standing_above(const Alg& a, const double* z, const double* viq) {
    std::vector<EventId> out;
    for (size_t i = 0; i < a.ev_id.size(); ++i) {
        if (a.ev_id[i].kind != EV_TRIG) continue;
        const auto [value, tolerance] = read_guard(a, static_cast<int32_t>(i), z, viq);
        if (value > UNARMED_THRESHOLD_FACTOR * tolerance) out.push_back(a.ev_id[i]);
    }
    return out;
}

// the suppressed triggers a run that starts at z in configuration a has to be told: not those whose function has risen
// well above the unarmed band (a trigger that fired unarmed stands at its edge), which it finds by itself.  The
// discrete state of an orbit holds this set, at both ends of the period (python: integrate.stated_suppression)
template <class Events>
std::vector<EventId> stated_suppression(const Events& suppress, const Alg& a, const double* z, const double* viq) {
    std::vector<EventId> out;
    for (const EventId& id : suppress) {
        if (id.kind != EV_TRIG) continue;
        const auto row = a.ev_row.find(id);
        if (row != a.ev_row.end()) {
            const auto [value, tolerance] = read_guard(a, row->second, z, viq);
            if (value > 2.0 * UNARMED_THRESHOLD_FACTOR * tolerance) continue;
        }
        out.push_back(id);
    }
    return out;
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
        const double band = UNARMED_THRESHOLD_FACTOR * read_guard(a, first, z, viq).second;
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

// the last column of a matrix, taken off it
static std::vector<double> take_column(Matrix& J) {
    Matrix Jn(J.rows, J.cols - 1, 0.0);
    std::vector<double> column(static_cast<size_t>(J.rows));
    for (int32_t i = 0; i < J.rows; ++i) {
        std::memcpy(Jn.row(i), J.row(i), static_cast<size_t>(Jn.cols) * sizeof(double));
        column[static_cast<size_t>(i)] = J(i, Jn.cols);
    }
    J = std::move(Jn);
    return column;
}

// the last column of the sensitivity, the field before a timed jump carried through its projections, minus the field after it
// in configuration a, times the time gradient of the jump
void close_saltation(Run& run, const Alg& a, const std::vector<double>& gradient) {
    const std::vector<double> before = take_column(run.Jz);
    apply_saltation(run.Jz, before, run.flow(a), gradient);
}

// the comparator bits nv read from their inputs (a bit changes where its input contradicts it by more than the guard's event
// tolerance; one whose delayed write is still to come in the schedule stands); returns whether any changed (python:
// integrate._comparator_reading)
static bool comparator_reading(const RunContext& context, const GuardReading& reading, std::vector<int32_t>& nv,
                               const Schedule* schedule = nullptr) {
    const std::vector<TriggerDef>& triggers = context.triggers;
    const Alg& a = *reading.a;
    std::vector<double> margin(triggers.size(), 0.0);
    for (size_t i = 0; i < a.ev_id.size(); ++i)
        if (a.ev_id[i].kind == EV_TRIG) margin[static_cast<size_t>(a.ev_id[i].el)] = reading.tolerance[i];
    for (size_t i = 0; schedule && i < triggers.size(); ++i)
        if (triggers[i].delay > 0.0 && schedule->waits(triggers[i].gate, triggers[i].value)) margin[i] = INF;
    return context.timing.discrete->comparator_levels(triggers, a, reading.z, nv, &margin);
}

// the comparator bits from their inputs where an input contradicts its bit by more than the
// guard's event tolerance; gv0 / held0: the bits at the start of the instant and their reading there (a comparator
// whose bit is still its starting one and whose input already contradicted it at the start is left to the
// propagation); a comparator without delay takes the level now, a delayed one gets its write scheduled (unless
// pending); returns the event ids of the triggers that act (python: integrate.reread_comparators)
static std::vector<EventId> reread_comparators(const RunContext& context, const GuardReading& reading,
                                               const std::vector<int32_t>& gv0, const std::vector<int32_t>& held0,
                                               std::vector<int32_t>& gv, double t, Schedule& schedule,
                                               const std::vector<double>* delay_grad) {
    const DiscreteNet& d = *context.timing.discrete;
    std::vector<int32_t> nv = gv;
    std::vector<EventId> out;
    if (!comparator_reading(context, reading, nv)) return out;
    for (size_t k = 0; k < d.comparators.size(); ++k) {
        const int32_t bit = d.comparators[k];
        // a comparator whose bit is still its starting one and whose input already contradicted it at the start of
        // the instant is left to the propagation (a crossing of the flow inside its arming band)
        if (nv[bit] == gv[bit] || (gv[bit] == gv0[bit] && held0[bit] != gv0[bit])) continue;
        const int32_t idx = nv[bit] == 1 ? static_cast<int32_t>(2 * k) : static_cast<int32_t>(2 * k + 1);
        const auto& tr = context.triggers[static_cast<size_t>(idx)];
        const EventId fid{EV_TRIG, idx, tr.direction > 0 ? 1 : -1};
        if (tr.delay > 0.0) {
            if (schedule.waits(bit, nv[bit])) continue;
            schedule.add(t, tr.delay, bit, nv[bit], delay_grad);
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

// what the sensed gates settled on: the configuration, the triggers that fired and the arming of its guards
struct Settled {
    ConfigKey key;
    std::vector<EventId> fired;
    std::vector<uint8_t> armed;
};

// directed jumps of sensed outputs at the state of the run, from configuration before_in to key_in on (python:
// integrate.settle_sensed_gates).  gv, schedule: the gates and the actions ahead that the triggers and the logic network
// (null: no discrete layer) write, those of the run or of a trial.
// armed: the arming of the guards of 'before' at the left limit from the propagation (empty: no history, the rule of an
// interval start applies); the one returned is that of the configuration settled on (empty where it was and nothing
// changed).  allowance: that of the transition the instant makes.
// z_left: the state before a scheduled jump of z itself (a source event); the left values are the
// guards of 'before' at z_left and the jump is judged also when the configuration does not change.  gv_left: the bits before
// the scheduled changes of the
// instant (already in gv): the first settlement of the logic network acts on them together with the
// comparators judged across the jump.  gv_start: the bits before the instant (null: those at the call)
static Settled settle_sensed_gates(
    Run& run, const std::shared_ptr<const Alg>& before_in, const ConfigKey& key_in, std::vector<int32_t>& gv,
    std::vector<uint8_t> armed, Schedule& schedule, LogicHook* logic, const std::vector<double>* delay_grad_or_null,
    const Allowance& allowance, const double* z_left_or_null = nullptr, const std::vector<int32_t>* gv_left = nullptr,
    const std::vector<int32_t>* gv_start = nullptr) {
    const RunContext& context = run.context;
    const std::vector<TriggerDef>& triggers = context.triggers;
    const double* viq = context.viq();
    const double* z = run.z.data();
    const double t = run.t;
    GuardReading& reading = run.ws.instant;

    std::vector<EventId> fired;
    std::shared_ptr<const Alg> before = before_in;
    ConfigKey key = key_in;
    // the state the instant started from (python: key0, gv0; gv_start: the bits before the instant)
    const ConfigKey key0 = before_in->key;
    const std::vector<int32_t> gv0 = gv_start ? *gv_start : (gv_left ? *gv_left : gv);
    const bool history = !armed.empty();
    const Decision decision{.allowance = allowance};

    const bool jumped = (z_left_or_null != nullptr);
    const bool bits_in = gv_left != nullptr && *gv_left != gv;
    if (triggers.empty() || (key == before->key && !jumped)) {
        if (bits_in && logic) {
            // no guard to judge: the logic network acts on the scheduled bit changes of the instant
            std::vector<int32_t> gv_before = gv;
            logic->settle(t, *gv_left, gv, delay_grad_or_null);
            if (gv != gv_before) {
                key = context.resolve(z, context.scheduled_key(key, gv), decision);
                if (!triggers.empty())
                    return settle_sensed_gates(run, before_in, key, gv, std::move(armed), schedule, logic, delay_grad_or_null,
                                               allowance);
            }
        }
        return {key, fired, armed};
    }
    const double* zl = jumped ? z_left_or_null : z;

    const int32_t N = context.net.N;
    const bool comparators = logic && !logic->d->comparators.empty();
    reading.read(*before, zl, viq);
    if (!history) armed = reading.all(&GuardReading::point_armed);
    // a guard within its zero band is on the side of its exact derivative: one that lands on zero and leaves
    // downward is below zero (no crossing), and a later jump of the same instant that lifts it fires
    std::vector<uint8_t> left = reading.all(&GuardReading::below), on_zero(left.size(), 0);
    for (int32_t i = 0; i < before->Cev.rows; ++i) {
        // a jump that lifts a guard sitting on zero crosses zero whatever its arming when the guard is not rising
        // (falling, or stationary: a held register on its threshold) or its trigger's gate does not hold the
        // trigger's value yet (python: settle_sensed_gates)
        // without a jump: a guard on zero armed by its propagation (history, not the arming of a point) whose
        // trigger's gate does not hold the trigger's value yet has its crossing due at this instant as well.
        // A guard that rests on zero (not moved by the jump beyond its tolerance, not rising after it) crosses
        // nothing: the comparator keeps its bit
        const double value = reading.value[i], tolerance = reading.tolerance[i];
        if ((jumped || (history && armed[i])) && !left[i] && std::abs(value) <= tolerance &&
            before->ev_kind[i] == EV_TRIG) {
            const auto& tr_ = triggers[before->ev_el[i]];
            const bool moved = jumped && std::abs(dot_n(N, before->Cev.row(i), z) - value) > tolerance;
            const double rate_left = reading.rate(i);
            const double rate_right = jumped ? dot_n(N, before->CevM.row(i), z) : rate_left;
            const bool due = gv[tr_.gate] != tr_.value;
            if ((moved && (rate_left <= 0.0 || due)) || (due && rate_right > 0.0)) left[i] = 1;
        }
        if (jumped && left[i] && value >= -tolerance) on_zero[i] = 1;
    }

    std::unordered_set<ConfigKey, ConfigKeyHash> visited;
    std::vector<std::pair<ConfigKey, std::vector<EventId>>> rounds;   // (key, the triggers fired from it) per round
    bool first = jumped;
    while (first || key != before->key) {
        first = false;
        if (visited.count(key)) {
            size_t j0 = 0;
            while (j0 < rounds.size() && rounds[j0].first != key) ++j0;
            auto ak = run.configuration(key);
            reading.read(*ak, z, viq);
            bool on_zero_all = true, single = true;
            for (size_t j = j0; j < rounds.size(); ++j) {
                single = single && rounds[j].second.size() == 1;
                for (const auto& f : rounds[j].second) {
                    const int32_t row = ak->ev_row.at(f);
                    on_zero_all = on_zero_all && std::abs(reading.value[row]) <= reading.tolerance[row];
                }
            }
            const bool reread = comparators && single;
            if (sliding_cycle(rounds, j0, triggers, *before) && (reread || on_zero_all)) {
                // the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                // functions on zero: the instant continues a sliding motion; it settles in the configuration the cycle
                // closes on (reread: one comparator whose input jumps with its own switching is judged below; python:
                // settle_sensed_gates)
                armed = reading.all(&GuardReading::clear_below);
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
        auto after = run.configuration(key);
        const std::vector<int32_t> gv_of_key = gv;   // the gates the configuration stands for
        const std::vector<int32_t> gv_before = gv_left ? *gv_left : gv;
        gv_left = nullptr;
        reading.read(*after, z, viq);
        std::vector<uint8_t> following = reading.all(&GuardReading::clear_below);
        std::vector<uint8_t> below_a = reading.all(&GuardReading::below);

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
                schedule.add(t, trg.delay, trg.gate, trg.value, delay_grad_or_null);
            } else {
                gv[trg.gate] = trg.value;
            }
        }
        if (logic) logic->settle(t, gv_before, gv, delay_grad_or_null);
        before = std::move(after);
        armed = std::move(following);
        left = std::move(below_a);
        on_zero.assign(left.size(), 0);
        if (gv == gv_of_key) break;
        key = context.resolve(z, context.scheduled_key(key, gv), decision);
    }

    if (comparators && (jumped || key != key0)) {
        // the comparators read their inputs in the configuration the instant settled on (event iteration on the
        // relations); back at the state the instant started from: refused (python: settle_sensed_gates)
        std::set<std::pair<std::vector<int32_t>, std::vector<int32_t>>> seen;
        seen.insert({key0.vals, gv0});
        std::vector<int32_t> held0 = gv0;
        reading.read(*before_in, zl, viq);
        comparator_reading(context, reading, held0);
        for (;;) {
            auto a_ = run.configuration(key);
            std::vector<int32_t> gv_b = gv;
            reading.read(*a_, z, viq);
            std::vector<EventId> changed = reread_comparators(context, reading, gv0, held0, gv, t, schedule,
                                                              delay_grad_or_null);
            if (changed.empty()) break;
            fired.insert(fired.end(), changed.begin(), changed.end());
            logic->settle(t, gv_b, gv, delay_grad_or_null);
            key = context.resolve(z, context.scheduled_key(key, gv), decision);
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
            auto ak = run.configuration(key);
            reading.read(*ak, z, viq);
            armed = reading.all(&GuardReading::clear_below);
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
        if (!at_end) at_end = run.configuration(key);
        const auto row = at_end->ev_row.find(f);
        if (row == at_end->ev_row.end() || !(dot_n(N, at_end->CevM.row(row->second), z) > 0.0)) continue;
        const auto [value, tolerance] = read_guard(*at_end, row->second, z, viq);
        if (!(std::abs(value) <= tolerance)) continue;
        const auto partner = trigger_partner(*at_end, f, z, viq, triggers);
        if (partner && std::find(fired.begin(), fired.end(), *partner) != fired.end())
            armed[static_cast<size_t>(row->second)] = 1;
    }
    return {key, fired, armed};
}

// one step of a simultaneous transition: the guards `rows` of one common time, or the gate writes of one time gradient
struct TransitionStep {
    bool is_guard = false;
    std::vector<int32_t> rows = {};
    std::vector<std::pair<int32_t, int32_t>> writes = {};
    bool has_grad = false;
    std::vector<double> grad = {};
};

struct UnorderedStep : std::exception {};

static std::vector<PendingAction> effective_writes(const std::vector<PendingAction>& writes,
                                               const std::vector<int32_t>& gv_old) {
    std::unordered_map<int32_t, int32_t> cnt;
    for (const auto& w : writes) ++cnt[w.gate];
    std::vector<PendingAction> out;
    for (const auto& w : writes) {
        if (w.value != gv_old[w.gate] || cnt[w.gate] > 1) out.push_back(w);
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

static std::vector<TransitionStep> write_steps(const std::vector<PendingAction>& writes) {
    std::vector<TransitionStep> steps;
    for (const auto& w : writes) {
        bool grouped = false;
        for (auto& st : steps) {
            if (!w.has_dtdx && !st.has_grad) {
                st.writes.emplace_back(w.gate, w.value);
                grouped = true;
                break;
            }
            if (w.has_dtdx && st.has_grad && w.dtdx == st.grad) {
                st.writes.emplace_back(w.gate, w.value);
                grouped = true;
                break;
            }
        }
        if (!grouped) {
            TransitionStep st;
            st.is_guard = false;
            st.writes.emplace_back(w.gate, w.value);
            st.has_grad = w.has_dtdx;
            st.grad = w.dtdx;
            steps.push_back(std::move(st));
        }
    }
    return steps;
}

// a gradient that moves the time (python: gradient is not None and np.any(gradient))
bool moves_time(const std::vector<double>* gradient) {
    return gradient && std::any_of(gradient->begin(), gradient->end(), [](double g) { return g != 0.0; });
}

// the time gradient of an instant whose writes have the steps `steps`: that of the only step, null where there are several or
// it is not known
const std::vector<double>* single_gradient(const std::vector<TransitionStep>& steps) {
    return steps.size() == 1 && steps[0].has_grad ? &steps[0].grad : nullptr;
}

// a jump of the state together with gate writes of different time gradients has no sensitivity (python:
// integrate.mark_jump_times)
void mark_jump_times(Run& run, const std::vector<TransitionStep>& steps) {
    if (run.jac && steps.size() > 1 &&
        std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return s.has_grad && moves_time(&s.grad); }))
        run.jacobian_bad = true;
}

EventList event_list(const std::vector<EventId>& fired) {
    EventList out;
    for (const auto& e : fired) out.emplace_back(e.kind, e.el);
    return out;
}

// what the orders of a simultaneous transition say of its sensitivity: they agree, they disagree (the realized order), or
// some order is not represented
enum class Composition { Smooth, OneSided, Undefined };

// where a simultaneous transition starts
struct TransitionStart {
    const ConfigKey& key;
    const std::vector<int32_t>& gv;
    const std::vector<uint8_t>& armed;
};

// a set of steps of a simultaneous transition passed: the configuration reached, the sensitivity composed and its size
struct PassedSteps {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::vector<uint8_t> armed;
    std::shared_ptr<const Alg> alg;
    Matrix J;
    Matrix size;
};

// one step of a simultaneous transition from the steps passed (python: integrate.advance_step)
static PassedSteps advance_step(Run& run, const Alg& a, const TransitionStep& step, const PassedSteps& from,
                                const ConfigKey& target, const Allowance& allowance) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    std::vector<int32_t> gv = from.gv;
    ConfigKey candidate = from.key;
    for (int32_t row : step.rows) {
        const EventId& id = a.ev_id[row];
        if (id.kind == EV_TRIG) {
            if (context.triggers[id.el].delay == 0.0) gv[context.triggers[id.el].gate] = context.triggers[id.el].value;
        } else if (id.kind != EV_IRR) {
            const int32_t first = id.kind == EV_CQUP || id.kind == EV_CQDN ? net.nsw + net.nd
                                  : is_mode_event(id.kind)                 ? net.moff()
                                                                           : net.nsw;
            candidate.vals[first + id.el] = target.vals[first + id.el];
        }
    }
    for (const auto& [gate, value] : step.writes) gv[gate] = value;
    const ConfigKey key = run.resolve(context.scheduled_key(candidate, gv), {.allowance = allowance});
    Schedule trial;
    Settled settled = settle_sensed_gates(run, from.alg, key, gv, from.armed, trial, nullptr, nullptr, allowance);
    if (!trial.pending.empty()) throw UnorderedStep();
    if (settled.key == from.alg->key)
        return {std::move(settled.key), std::move(gv), std::move(settled.armed), from.alg, from.J, from.size};
    auto following = run.configuration(settled.key);
    if (settled.key != target && constraints_violated(*following, run.z.data()))
        throw PwlException(PWL_ERR_CONSISTENCY, "intermediate configuration violates constraints");
    const std::vector<double> flow = run.flow(*from.alg), flow_new = run.flow(*following);
    std::vector<double> gradient = step.grad;
    if (step.is_guard) {
        const auto row = from.alg->ev_row.find(a.ev_id[step.rows[0]]);
        if (row == from.alg->ev_row.end()) throw UnorderedStep();
        auto timing = crossing_time_gradient(from.alg->Cev.row(row->second), flow, from.J);
        if (!timing) throw UnorderedStep();        // a tangent guard
        gradient = std::move(*timing);
    }
    PassedSteps to{std::move(settled.key), std::move(gv), std::move(settled.armed), std::move(following), from.J, from.size};
    apply_saltation(to.J, flow, flow_new, gradient);
    for (int32_t i = 0; i < net.n; ++i)
        for (int32_t c = 0; c < to.size.cols; ++c) to.size(i, c) += std::abs((flow[i] - flow_new[i]) * gradient[c]);
    return to;
}

// the sensitivity of simultaneous changes at one instant (state fixed), out of configuration a: every order of the steps,
// given in the realized order, is composed over the subsets of steps (python: integrate.compose_simultaneous)
static std::pair<Matrix, Composition> compose_simultaneous(
    Run& run, const std::shared_ptr<const Alg>& a, const std::vector<TransitionStep>& steps, const TransitionStart& start,
    const ConfigKey& target, const Allowance& allowance) {
    const Matrix& Jz = run.Jz;
    const int32_t count = static_cast<int32_t>(steps.size());
    if (count > SIMULTANEOUS_STEP_LIMIT) return {Jz, Composition::Undefined};
    const uint32_t full = (1u << count) - 1u;

    Matrix absJz(Jz.rows, Jz.cols);
    for (size_t i = 0; i < Jz.size(); ++i) absJz.data[i] = std::abs(Jz.data[i]);

    std::unordered_map<uint32_t, PassedSteps> reached;
    reached.emplace(0u, PassedSteps{start.key, start.gv, start.armed, a, Jz, std::move(absJz)});

    Composition status = Composition::Smooth;
    bool blocked = false;

    std::vector<uint32_t> masks(full);
    std::iota(masks.begin(), masks.end(), 0u);
    std::stable_sort(masks.begin(), masks.end(), [](uint32_t x, uint32_t y) {
        return std::popcount(x) < std::popcount(y);
    });

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);

    for (uint32_t mask : masks) {
        auto it = reached.find(mask);
        if (it == reached.end()) continue;
        const PassedSteps from = it->second; // copy because reached might rehash

        for (int32_t s = 0; s < count; ++s) {
            uint32_t bit = (1u << s);
            if (mask & bit) continue;
            try {
                PassedSteps to = advance_step(run, *a, steps[s], from, target, allowance);
                const auto known = reached.find(mask | bit);
                if (known == reached.end()) {
                    reached.emplace(mask | bit, std::move(to));
                } else {
                    const PassedSteps& other = known->second;
                    bool agree = other.key == to.key;
                    for (size_t e = 0; agree && e < to.J.size(); ++e)
                        agree = std::abs(other.J.data[e] - to.J.data[e]) <=
                                sqrt_eps * std::max(other.size.data[e], to.size.data[e]);
                    if (!agree) status = Composition::OneSided;
                }
            } catch (const UnorderedStep&) {
                return {Jz, Composition::Undefined};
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
        if (!all_writes || steps.empty()) return {Jz, Composition::Undefined};
        std::vector<double> mean(static_cast<size_t>(Jz.cols), 0.0);
        for (const auto& st : steps)
            for (size_t c = 0; c < mean.size(); ++c) mean[c] += st.grad[c];
        for (double& g : mean) g *= 1.0 / static_cast<double>(steps.size());
        Matrix J = Jz;
        apply_saltation(J, run.flow(*a), run.flow(*run.configuration(target)), mean);
        return {std::move(J), Composition::Smooth};
    }

    if (fit->second.key != target) return {Jz, Composition::Undefined};
    return {std::move(fit->second.J), blocked ? Composition::Undefined : status};
}

// the sensitivity a composition gives, with its status (python: integrate.record_composition)
void record_composition(Run& run, std::pair<Matrix, Composition> composed) {
    run.Jz = std::move(composed.first);
    if (composed.second == Composition::Undefined) run.jacobian_bad = true;
    if (composed.second == Composition::OneSided) run.jacobian_nonsmooth = true;
}

// apply the clock edges and delayed actions due at the time of the run to its gates (Schedule::take_gates, whose writes it
// returns); an action without a time gradient marks the sensitivity (python: integrate.collect_due_gates)
std::vector<PendingAction> collect_due_gates(Run& run) {
    std::vector<PendingAction> writes = run.schedule.take_gates(run.t, run.gv, run.fixed_gradient());
    for (const auto& w : writes)
        if (run.jac && !w.has_dtdx) run.jacobian_bad = true;
    return writes;
}

struct Saltation {                       // of a jump at a time that moves (input_jump)
    std::vector<double> before;          // R f-
    std::vector<double> gradient;
};

// a jump of the input part of the state at a fixed instant (a source step, a register write), in configuration a, z_left the
// state before it: project the constraints of configuration a, re-resolve as an impulsive input, fire the armed triggers
// whose guards jumped across zero, enforce a new configuration's constraints.  armed: the arming of the guards of a at the
// left limit (empty: no history); returns that of the guards of the new configuration.  saltation: the jump happens at a
// time with this gradient g (a register write at a crossing): Jz += (R f- - f+) g with R f- carried through the projections
// as an extra column.  gradient: that of the delayed actions the instant starts.  gv_left: the bits before the scheduled bit
// changes of the instant (already in run.gv).  rec: what records the event (python: integrate.input_jump)
std::vector<uint8_t> input_jump(Run& run, const std::shared_ptr<const Alg>& a, const std::vector<double>& z_left,
                                std::vector<uint8_t> armed, const Saltation* saltation, const std::vector<double>* gradient,
                                RecorderSink* rec, bool record_jump = false, const std::vector<int32_t>* gv_left = nullptr) {
    const Allowance allowance{a->cons.rounding};
    if (run.jac && saltation) append_column(run.Jz, saltation->before);
    const std::vector<int32_t> gv_old = gv_left ? *gv_left : run.gv;
    report_source_jump(run, *a);
    project_state(run, *a, false);
    // a source step is an impulsive input: the solver decides the configuration including the jumps it
    // needs, and the jump into the new configuration is reported like the projection of the current one
    ConfigKey key_new = run.resolve(run.scheduled_key(run.key), {.jump = true, .allowance = allowance});
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, std::move(armed), run.schedule, run.logic_hook(), gradient,
                                          allowance, z_left.data(), gv_left);
    key_new = std::move(settled.key);
    const auto an = run.configuration(key_new);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (key_new != run.key) {
        report_source_jump(run, *an);
        project_state(run, *an, false);
    }
    if (run.jac && saltation) close_saltation(run, *an, saltation->gradient);
    if (rec && (key_new != run.key || !settled.fired.empty() || run.gv != gv_old || record_jump))
        rec->on_event(run.t, true, a, run.key, key_new, run.z.data(), gv_old.data(), run.gv.data(), event_list(settled.fired));
    run.key = std::move(key_new);
    return std::move(settled.armed);
}

// the register writes of the blocks the settlements of the instant clocked, round by round: a write is a jump of its own
// (input_jump), after which the logic network may clock others.  gradient: that of the time of the instant (null: not known,
// or a fixed time); armed: the arming of the guards of the configuration at the instant (empty: no history), carried through
// the writes and returned; rec: what records the events (python: integrate.flush)
std::vector<uint8_t> flush(Run& run, const std::vector<double>* gradient, std::vector<uint8_t> armed, RecorderSink* rec) {
    while (!run.logic.clocked.empty()) {
        const std::vector<int32_t> blocks = std::exchange(run.logic.clocked, {});
        const auto a = run.configuration(run.key);
        const bool timed = run.jac && moves_time(gradient);
        const std::vector<double> z_left = run.z;
        std::vector<std::vector<double>> vectors;
        if (timed) vectors.push_back(run.flow(*a));
        run.write_registers(blocks, *a, vectors);
        std::optional<Saltation> saltation;
        if (timed) saltation = Saltation{std::move(vectors[0]), *gradient};
        armed = input_jump(run, a, z_left, std::move(armed), saltation ? &*saltation : nullptr, gradient, rec, true);
        run.context.scales.update(run.context.net, run.z.data());
    }
    return armed;
}

// whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge /
// delayed write that clocks a sampled block (python: integrate.instant_jumps)
bool instant_jumps(const Run& run, double t) {
    if (run.schedule.has_source && run.schedule.source.jump_due(t)) return true;
    const DiscreteNet* disc = run.discrete();
    if (!disc || disc->blocks.empty()) return false;
    std::vector<int32_t> clocked;
    disc->clocked_blocks(run.gv, run.schedule.preview_gates(t, run.gv), clocked);
    return !clocked.empty();
}

// ============================================================================
// Sliding segments
// ============================================================================
// the sensitivity where a segment ends at the zero of the guard `row`, as the run goes on from it in configuration a, one
// side of the switching: the motion changes there from the mean motion (rate) to the field of a, at a time with the
// gradient (row Jz) / (row rate) = (row J') / (row M_a z).  The crossing of the guard, taken with the field of a, and
// every time gradient read from it are then those of the mean motion (python: integrate.leave_mean_motion)
void leave_mean_motion(Run& run, const Alg& a, const std::vector<double>& rate, const double* z,
                       const std::vector<double>& row) {
    if (const auto gradient = crossing_time_gradient(row.data(), rate, run.Jz))
        apply_saltation(run.Jz, rate, flow_rate(a, z), *gradient);
    else
        run.jacobian_bad = true;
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
    return std::sqrt(dot_n(static_cast<int32_t>(v.size()), v.data(), v.data()));
}

// v without its part in the span of the orthonormal rows (twice: to rounding)
void remove_span(std::vector<double>& v, const std::vector<std::vector<double>>& span) {
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& q : span) {
            const double c = dot_n(static_cast<int32_t>(v.size()), v.data(), q.data());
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

bool earlier_id(const EventId& x, const EventId& y) {
    return std::make_tuple(x.kind, x.el, x.sign) < std::make_tuple(y.kind, y.el, y.sign);
}

// the sliding segment on the surfaces cand after the step last, or none and the reason why (python:
// integrate._sliding_segment)
std::optional<SlidingSegment> sliding_segment(Run& run, const SlidingStep& last, const std::vector<SlidingWatch::Surface>& cand,
                                              std::string& why) {
    const CompiledNet& net = run.context.net;
    const int32_t n = net.n, N = net.N, k = static_cast<int32_t>(cand.size());
    SlidingSegment seg;
    std::set<int32_t> used_k, used_g;
    for (const auto& sf : cand) {
        const SlidingStep& st = *sf.step;
        bool coupled = false;
        for (const auto& e : st.flip.k) coupled = !used_k.insert(e[0]).second || coupled;
        for (const auto& e : st.flip.g) coupled = !used_g.insert(e[0]).second || coupled;
        if (coupled) {
            why = "the switchings of the chattering comparators change the same element or gate: the "
                  "surfaces are coupled and the field on their intersection is not determined by the "
                  "circuit";
            return std::nullopt;
        }
        // the surface's row: the pair's trigger of rising direction (sign +1; else the lower trigger index);
        // side A the one it fires from
        auto rank = [](const EventId& e) { return std::make_pair(e.sign, -e.el); };
        SurfaceSides s;
        s.pair = sf.pair;
        s.fid = rank(s.pair.a) > rank(s.pair.b) ? s.pair.a : s.pair.b;
        const bool fires = st.id == s.fid;
        for (const auto& e : st.flip.k) {
            (fires ? s.kA : s.kB).emplace_back(e[0], e[1]);
            (fires ? s.kB : s.kA).emplace_back(e[0], e[2]);
        }
        for (const auto& e : st.flip.g) {
            (fires ? s.gA : s.gB).emplace_back(e[0], e[1]);
            (fires ? s.gB : s.gA).emplace_back(e[0], e[2]);
        }
        s.entry = sf.entry;
        s.last = sf.step;
        seg.surf.push_back(std::move(s));
    }
    for (int32_t b = 0; b < (1 << k); ++b) {
        ConfigKey key = last.key_after;
        std::vector<int32_t> gv = last.gv;
        for (int32_t i = 0; i < k; ++i) {
            const SurfaceSides& s = seg.surf[i];
            const bool B = (b >> i) & 1;
            for (const auto& [position, value] : B ? s.kB : s.kA) key[static_cast<size_t>(position)] = value;
            for (const auto& [position, value] : B ? s.gB : s.gA) gv[static_cast<size_t>(position)] = value;
        }
        try {
            seg.configs.push_back(run.configuration(key));
        } catch (const PwlException& err) {
            if (err.info.status != PWL_ERR_SINGULAR) throw;
            why = "a combination of the chattering switchings has no solution (singular configuration)";
            return std::nullopt;
        }
        seg.keys.push_back(std::move(key));
        seg.gvs.push_back(std::move(gv));
    }
    // the surface: the middle of the pair's thresholds (they differ by a hysteresis below the unarmed band, or coincide)
    Matrix C(k, N, 0.0);
    for (int32_t i = 0; i < k; ++i) {
        const SurfaceSides& s = seg.surf[i];
        const Alg& first = *seg.configs[0];
        const auto r0 = first.ev_row.find(s.fid), rp = first.ev_row.find(s.pair.a == s.fid ? s.pair.b : s.pair.a);
        bool same = r0 != first.ev_row.end() && rp != first.ev_row.end();
        for (size_t b = 1; b < seg.configs.size() && same; ++b) {
            const auto rb = seg.configs[b]->ev_row.find(s.fid);
            same = rb != seg.configs[b]->ev_row.end() &&
                   std::equal(first.Cev.row(r0->second), first.Cev.row(r0->second) + N, seg.configs[b]->Cev.row(rb->second));
        }
        if (!same) {
            why = "the comparator input is not the same function of the state in the configurations of "
                  "the alternation (an algebraic input that jumps with the switching): no single sliding "
                  "surface";
            return std::nullopt;
        }
        for (int32_t j = 0; j < N; ++j) C(i, j) = 0.5 * (first.Cev(r0->second, j) - first.Cev(rp->second, j));
    }
    // the segment starts where the last of its surfaces was reached.  One that a segment left held was reached at
    // its 'since', and its step only records that it still holds: a new surface reached later has the state and
    // sensitivity
    const SlidingStep *entry = seg.surf[0].entry.get(), *reached = nullptr;
    for (const auto& s : seg.surf) {
        const SlidingStep& e = *s.entry;
        if (e.t > entry->t || (e.t == entry->t && entry->carried && !e.carried)) entry = &e;
        if (!e.carried && (!reached || e.t > reached->t)) reached = &e;
    }
    if (entry->carried && reached && std::all_of(seg.surf.begin(), seg.surf.end(), [&](const SurfaceSides& s) {
            return !s.entry->carried || s.entry->since <= reached->t;
        }))
        entry = reached;
    seg.t = entry->t;
    for (auto& s : seg.surf) s.since = s.entry->has_since ? s.entry->since : entry->t;
    std::vector<Matrix> Ms;
    for (const auto& a : seg.configs) {
        Matrix M(N, N, 0.0);
        std::copy_n(a->M_top.ptr(), a->M_top.size(), M.ptr());
        Ms.push_back(std::move(M));
    }
    // the state scale vector (absolute tolerance of a numerically integrated segment)
    std::vector<double> scale;
    run.context.scales.state_scale_vector(net, scale);
    for (double& s : scale) s = std::max(s, 1e-300);
    scale.resize(static_cast<size_t>(N), 1.0);
    if (!seg.mode.init(Ms, C, entry->z, scale, run.context.timing.period, why)) return std::nullopt;
    seg.z = entry->z;
    seg.mode.project(seg.z);
    const std::string left_out = broken_constraints(seg.mode, seg.configs, seg.z.data(), n);
    if (!left_out.empty()) {
        why = "the mean motion leaves the constraint on " + left_out + " that one of the alternating "
              "configurations sets: a branch (a diode) conducts in part of every switching, which is "
              "not integrated as a segment";
        return std::nullopt;
    }
    if (!seg.mode.attractive(seg.z.data())) {
        std::vector<double> l(k), gn(k);
        seg.mode.lam(seg.z.data(), l.data());
        seg.mode.gains(seg.z.data(), gn.data());
        std::ostringstream os;
        os << "the surfaces are not attractive from both sides (shares [";
        for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::g(l[i], 3);
        os << "], c_i D_i z = [";
        for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::e(gn[i], 3);
        os << "])";
        why = os.str();
        return std::nullopt;
    }
    if (run.jac) {
        // a retained surface has no crossing of its own: the sensitivity of the run, whose part along the
        // switchings is the side the run was left on
        const Matrix S = seg.mode.saltation(seg.z);
        const Matrix& Jin = entry->has_J ? entry->Jz : run.Jz;
        seg.Jz = Matrix(N, Jin.cols, 0.0);
        for (int32_t i = 0; i < N; ++i)
            for (int32_t q = 0; q < N; ++q) {
                const double siq = S(i, q);
                if (siq == 0.0) continue;
                for (int32_t c = 0; c < Jin.cols; ++c) seg.Jz(i, c) += siq * Jin(q, c);
            }
    }
    for (const auto& s : seg.surf) seg.pair_ids.insert(seg.pair_ids.end(), {s.pair.a, s.pair.b});
    seg.suppress = last.suppress;
    // the functions watched along the segment: every guard of the configurations other than the surfaces' pairs, with the
    // event loop's arming: a guard below its tolerance band is armed and fires at zero; one within or above it is unarmed and
    // fires above UNARMED_THRESHOLD_FACTOR times its tolerance (unless suppressed: it fired and keeps rising), until it has
    // been below the band: armed from there on, it fires at zero
    auto watch_function = [&](std::vector<double> row, double offset, const EventId& id, int32_t arm = -1) {
        seg.rows.push_back(std::move(row));
        seg.offsets.push_back(offset);
        seg.watched.push_back(id);
        seg.arms.push_back(arm);
    };
    std::set<std::pair<std::tuple<int32_t, int32_t, int32_t>, std::vector<double>>> seen;
    GuardReading& reading = run.ws.instant;
    for (const auto& a : seg.configs) {
        reading.read(*a, seg.z.data(), run.context.viq());
        for (int32_t r = 0; r < a->Cev.rows; ++r) {
            const EventId& e = a->ev_id[static_cast<size_t>(r)];
            if (std::find(seg.pair_ids.begin(), seg.pair_ids.end(), e) != seg.pair_ids.end()) continue;
            const std::vector<double> row(a->Cev.row(r), a->Cev.row(r) + N);
            if (!seen.insert({std::make_tuple(e.kind, e.el, e.sign), row}).second) continue;
            const double tolerance = reading.tolerance[static_cast<size_t>(r)];
            std::vector<double> neg(row);
            for (double& x : neg) x = -x;
            if (!reading.clear_below(r)) {
                if (!seg.suppress.count(e)) watch_function(neg, UNARMED_THRESHOLD_FACTOR * tolerance, e);
                watch_function(row, tolerance, e, static_cast<int32_t>(seg.rows.size()) + 1);
            }
            watch_function(std::move(neg), 0.0, e);
        }
    }
    return seg;
}

// the sliding segment of the chattering surfaces of the watch: the ready surface with every other surface that chatters in
// the same stretch, then alone; none where neither can be formed, the watch then holds the reason (python:
// integrate.enter_sliding)
std::optional<SlidingSegment> enter_sliding(Run& run, const std::vector<double>& scale) {
    const auto found = run.sliding.surfaces(scale);
    const std::shared_ptr<SlidingStep> last = run.sliding.last;
    std::optional<SlidingSegment> seg = sliding_segment(run, *last, found, run.sliding.reason);
    if (!seg && found.size() > 1) seg = sliding_segment(run, *last, {found[0]}, run.sliding.reason);
    return seg;
}

// the segment that goes on after an event at the end of one, on the surfaces it left held.  What the switching of a
// surface changes is read by firing the trigger of its pair whose gate does not hold the trigger's value yet: the logic
// network settles and the configuration is resolved at the state, which does not move.  None where a surface is not on
// zero any more, where its switching changes nothing, starts a delayed action or clocks a register, or where no segment
// is formed: the alternation of the comparators then decides (python: integrate.resume_sliding)
std::optional<SlidingSegment> resume_sliding(Run& run, const std::vector<std::pair<SlidingGroup, double>>& held) {
    const auto& triggers = run.context.triggers;
    const auto a = run.configuration(run.key);
    SlidingStep now;
    now.key_before = now.key_after = run.key;
    now.gv_before = now.gv = run.gv;
    now.suppress = run.suppress;
    now.z = run.z;
    now.t = run.t;
    now.has_J = run.jac;
    now.Jz = run.Jz;
    std::vector<SlidingWatch::Surface> cand;
    for (const auto& [pair, since] : held) {
        std::array<EventId, 2> ids{pair.a, pair.b};
        if (earlier_id(ids[1], ids[0])) std::swap(ids[0], ids[1]);
        const auto fires = std::find_if(ids.begin(), ids.end(), [&](const EventId& e) {
            return run.gv[triggers[e.el].gate] != triggers[e.el].value;
        });
        if (fires == ids.end() || triggers[fires->el].delay > 0.0 ||
            !SlidingWatch::on_surface(pair, *a, run.z.data(), run.context.viq()))
            return std::nullopt;
        auto step = std::make_shared<SlidingStep>(now);
        step->gv[triggers[fires->el].gate] = triggers[fires->el].value;
        std::vector<int32_t> clocked;
        try {
            if (run.discrete()) {
                Schedule trial = run.schedule;
                run.discrete()->settle(run.t, run.gv, step->gv, trial, nullptr, clocked);
                if (trial.pending.size() != run.schedule.pending.size()) return std::nullopt;
            }
            step->key_after = run.resolve(run.context.scheduled_key(run.key, step->gv), {});
        } catch (const PwlException&) {
            return std::nullopt;
        }
        step->set_flip();
        if (!clocked.empty() || step->flip.empty()) return std::nullopt;
        step->has_id = true;
        step->id = *fires;
        step->has_since = true;
        step->since = since;
        cand.push_back({pair, step, step});
    }
    std::string why;
    return sliding_segment(run, now, cand, why);
}

// the time gradient of the delayed actions due at t_stop, null where they have none (a fixed time); marks the
// sensitivity where actions of different gradients are due together (python: integrate.due_gradient)
const std::vector<double>* due_gradient(Run& run, double t_stop) {
    std::vector<const PendingAction*> due;
    for (const auto& p : run.schedule.pending)
        if (p.t <= t_stop + run.schedule.width) due.push_back(&p);
    if (std::none_of(due.begin(), due.end(), [](const PendingAction* p) { return p->has_dtdx && moves_time(&p->dtdx); }))
        return nullptr;
    if (run.schedule.edge_due(t_stop) || std::any_of(due.begin(), due.end(), [&](const PendingAction* p) {
            return !p->has_dtdx || p->dtdx != due[0]->dtdx;
        })) {
        run.jacobian_bad = true;
        return nullptr;
    }
    return &due[0]->dtdx;
}

// propagate the sliding segment seg, which replaces the alternation after its entry and the interval that opened there, to
// its exit, at most the next stop of the schedule; record it.  All sides of a surface that holds stand for the same motion,
// so the state alone chooses them, and one that returns after a period has the same bits: lam_i = 1 leaves surface i into
// its side B, a guard goes on from the first sides on which its function rises (it rises along their mean), every other
// surface is on its side A.  The surfaces' triggers are not suppressed at the exit; those of a surface left at lam_i = 0 / 1
// are armed.  A guard that ended the segment is the event there (located_event) (python: integrate.slide_segment)
void slide_segment(Run& run, SlidingSegment& seg) {
    const int32_t N = run.context.net.N;
    if (auto* log = run.border_log)
        while (!log->empty() && (log->back().t > seg.t || (log->back().kind == BorderEntry::Interval && log->back().t == seg.t)))
            log->pop_back();
    run.shift(seg.z);
    const double t_stop = run.schedule.next_stop(seg.t);
    Matrix E(static_cast<int32_t>(seg.rows.size()), N, 0.0);
    for (size_t r = 0; r < seg.rows.size(); ++r) std::copy(seg.rows[r].begin(), seg.rows[r].end(), E.row(static_cast<int32_t>(r)));
    // the sensitivity from the entry (through the saltation of the first crossing), not the chattering's
    SlidingMode::Segment exit = seg.mode.propagate(seg.z, std::max(t_stop - seg.t, 0.0), E, seg.offsets, seg.arms,
                                                   run.jac ? &seg.Jz : nullptr);
    run.shift(exit.z);
    run.t = seg.t + exit.tau;
    if (run.rec) {
        std::vector<std::pair<std::string, std::string>> names;
        for (const auto& s : seg.surf) {
            const bool ordered = earlier_id(s.pair.a, s.pair.b);
            names.emplace_back(run.sliding.name(ordered ? s.pair.a : s.pair.b), run.sliding.name(ordered ? s.pair.b : s.pair.a));
        }
        run.rec->on_sliding(seg.mode, seg.configs, seg.t, run.t, seg.z.data(), run.z.data(), exit.flow, exit.times, names);
    }
    const bool at_stop = exit.reason == 0, by_guard = exit.reason == 3;
    const int32_t left = exit.reason == 1 || exit.reason == 2 ? exit.which : -1;
    const EventId guard = by_guard ? seg.watched[static_cast<size_t>(exit.which)] : EventId{};
    std::vector<double> guard_row;
    size_t b = exit.reason == 2 ? size_t{1} << left : 0;
    if (by_guard) {
        guard_row = seg.rows[static_cast<size_t>(exit.which)];
        for (double& x : guard_row) x = -x;
        for (size_t side = 0; side < seg.configs.size(); ++side) {
            const Alg& c = *seg.configs[side];
            const auto found = c.ev_row.find(guard);
            if (found == c.ev_row.end() || !std::equal(guard_row.begin(), guard_row.end(), c.Cev.row(found->second))) continue;
            if (dot_n(N, guard_row.data(), flow_rate(c, exit.z.data()).data()) > 0.0) {
                b = side;
                break;
            }
        }
    }
    const Alg& a = *seg.configs[b];
    const std::vector<double> rate = seg.mode.motion(exit.z.data(), seg.z.data());
    if (run.jac) {
        run.Jz = std::move(seg.Jz);
        if (by_guard) {
            leave_mean_motion(run, a, rate, exit.z.data(), guard_row);
        } else if (at_stop) {
            if (const std::vector<double>* due = due_gradient(run, t_stop))
                apply_saltation(run.Jz, rate, flow_rate(a, exit.z.data()), *due);
        } else if (seg.mode.grip_lost(exit.z.data(), seg.z.data())) {
            run.jacobian_bad = true;   // the field jumps where the switchings no longer move the surfaces
        }
    }
    run.suppress = std::move(seg.suppress);
    for (const auto& e : seg.pair_ids) run.suppress.erase(e);
    std::vector<EventId> armed;              // the guards that have been below their band, and the one that ended the segment
    for (size_t r = 0; r < exit.armed.size(); ++r)
        if (exit.armed[r]) armed.push_back(seg.watched[r]);
    for (const auto& e : armed) run.suppress.erase(e);
    if (by_guard) armed.push_back(guard);
    release_turned(run.suppress, a, exit.z.data(), run.context.viq(), rate.data());
    // at a scheduled instant every surface sits on its threshold; armed, its trigger is judged at the instant by the field
    // after it (settle_sensed_gates: a guard on zero with its crossing due), the Filippov decision of the instant
    for (size_t i = 0; i < seg.surf.size(); ++i)
        if (at_stop || static_cast<int32_t>(i) == left) armed.insert(armed.end(), {seg.surf[i].pair.a, seg.surf[i].pair.b});
    run.carry = Carry();
    run.carry.armed.assign(static_cast<size_t>(a.Cev.rows), 0);
    for (const auto& e : armed) {
        const auto row = a.ev_row.find(e);
        if (row != a.ev_row.end()) run.carry.armed[static_cast<size_t>(row->second)] = 1;
    }
    run.key = std::move(seg.keys[b]);
    run.gv = std::move(seg.gvs[b]);
    run.context.scales.update(run.context.net, run.z.data());
    if (by_guard) run.exit_guard = guard;
    std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>> keep;
    std::vector<SlidingGroup> pairs;
    for (size_t i = 0; i < seg.surf.size(); ++i) {
        const SurfaceSides& s = seg.surf[i];
        pairs.push_back(s.pair);
        if (static_cast<int32_t>(i) == left) continue;
        auto step = std::make_shared<SlidingStep>(*s.last);
        step->has_since = true;
        step->since = s.since;
        keep.push_back({s.pair, std::move(step)});
    }
    run.sliding.carry(keep, pairs, run.t, run.z, rate, run.key, run.gv);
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
// carries no event-location error (a section start is a located crossing: not exact) (python: integrate.consistent_start)
void consistent_start(Run& run, bool exact) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    const Decision decision{.jump = true, .exact = exact};
    const ConfigKey key_in = run.key;
    run.key = run.resolve(run.key, decision);
    auto a = run.configuration(run.key);
    if (!a->cons.any()) return;
    const std::vector<double> x_b(run.z.begin(), run.z.begin() + net.n);
    std::vector<double> v, allowed, scale;
    constraint_residual(*a, run.z.data(), v);
    context.jump_allowance(*a, run.z.data(), {}, allowed, scale);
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

// the state with the generators at their left limits at the start of the run where they differ (t0 is a source knot that the
// run before left to this one), else empty (python: integrate.left_sources)
std::vector<double> left_sources(const Run& run) {
    const GateTiming& timing = run.context.timing;
    std::vector<double> left;
    if (timing.sources && timing.sources->any_active()) {
        left = run.z;
        timing.sources->left_into(left.data(), run.t, timing.tolerance, BOUNDARY_RTOL * timing.period);
        if (left == run.z) left.clear();
    }
    return left;
}

// the comparator bits of a gate vector given with a start state, at the left limit z of the start: a bit its input
// contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
// solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start; key follows the
// bits (python: integrate.correct_comparators)
void correct_comparators(Run& run, ConfigKey& key, const double* z, std::vector<int32_t>& gv) {
    const auto a = run.configuration(key);
    run.ws.instant.read(*a, z, run.context.viq());
    const std::vector<int32_t> before = gv;
    if (!comparator_reading(run.context, run.ws.instant, gv, &run.schedule)) return;
    run.logic.settle(run.t, before, gv, run.fixed_gradient());
    key = run.context.scheduled_key(key, gv);
}

// the left limit of a fresh start (returned): the gates of the run with the edges at t0 undone, their combinational outputs,
// the comparator levels at the state in the configuration of those bits, the outputs again; the gates of the run take the
// levels and the outputs of that left limit (python: integrate.left_limit_bits)
std::vector<int32_t> left_limit_bits(Run& run) {
    const DiscreteNet& disc = *run.discrete();
    std::vector<int32_t> prev = run.gv;
    for (const auto& [gate, value] : run.context.timing.edges_at(run.t)) prev[gate] = 1 - value;
    disc.fresh_start(prev);
    const auto a = run.configuration(run.context.scheduled_key(run.key, prev));
    if (disc.comparator_levels(run.context.triggers, *a, run.z.data(), prev)) disc.fresh_start(prev);
    for (int32_t bit : disc.comparators) run.gv[bit] = prev[bit];
    for (const auto& node : disc.nodes)
        for (int32_t bit : node.outs) run.gv[bit] = prev[bit];
    return prev;
}

// The instant a continued run starts at (key0 given): the left limit and the changes scheduled there (python:
// integrate.StartInstant).
// Left limit: key, gv, a (its configuration, looked up when it is needed), z (the given state, generator states at their left
// limits where t0 is a source knot).  A gate stood where its switch stands in key0, whatever the schedule says (a trigger may
// have switched it before): one that the given gates hold at the other level changes at t0, with or without a scheduled edge.
// A gate that drives no switch stood at the other level where it has an edge.  The bits of the discrete layer stand as given,
// the comparators where their inputs are at this limit; where these bits move a switch away from key0 its diodes are resolved
// for them.
// Changes: the gates after them and the delayed actions due at t0 are left in run.gv; bits (they differ), clocked (the sampled
// blocks these edges clock), jump (z jumps: a source event or a register write), steps (the effective writes, one per time
// gradient), gradient() (that of the only step; zeros where everything is at the fixed time t0) and timed (it is not zero).
// z_given, Jz_given: the given state with the generators as the run before it left them, and its sensitivity.
struct StartInstant {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::shared_ptr<const Alg> a;
    std::vector<double> z, z_given;
    Matrix Jz_given;
    bool bits = false, jump = false, timed = false;
    std::vector<int32_t> clocked;
    std::vector<TransitionStep> steps;

    StartInstant(Run& run, const ConfigKey& key0) {
        const RunContext& context = run.context;
        const DiscreteNet* disc = run.discrete();
        const std::vector<int32_t> given = run.gv;
        const size_t ngates = given.size();
        z_given = run.z;
        z = left_sources(run);
        const bool source = !z.empty();
        if (!source) z = run.z;
        gv = given;
        std::vector<uint8_t> scheduled(ngates, 0), stands(ngates, 0);
        if (disc) {
            for (const auto& c : disc->clocks) stands[c.bit] = 1;
            for (const auto& node : disc->nodes)
                for (int32_t bit : node.outs) stands[bit] = 1;
            for (int32_t bit : disc->comparators) stands[bit] = 1;
        }
        for (const auto& [gate, value] : context.timing.edges_at(run.t)) {
            gv[gate] = 1 - value;
            scheduled[gate] = 1;
            stands[gate] = 0;
        }
        for (int32_t j = context.net.nsw - 1; j >= 0; --j)               // of several switches of a gate the first one counts
            if (!stands[context.net.sw_gate[j]]) gv[context.net.sw_gate[j]] = key0[j];
        for (size_t i = 0; i < ngates; ++i)
            if (gv[i] != given[i]) scheduled[i] = 1;
        // the configuration with the switches at the gates of the left limit: key where they stand there, otherwise its
        // diodes and modes are resolved for them
        auto standing = [&](const ConfigKey& from) {
            ConfigKey forced = context.scheduled_key(from, gv);
            return forced == from ? forced : context.resolve(z.data(), forced, {.jump = true});
        };
        key = standing(key0);
        if (disc && !disc->comparators.empty()) {
            ConfigKey corrected = key;
            correct_comparators(run, corrected, z.data(), gv);
            key = standing(key);
        }
        run.gv = gv;
        std::vector<PendingAction> writes;
        for (size_t i = 0; i < ngates; ++i)
            if (scheduled[i]) {
                run.gv[i] = given[i];
                writes.push_back({run.t, static_cast<int32_t>(i), given[i], run.jac, run.fixed});
            }
        run.schedule.take_actions(run.t, run.gv, writes);
        bits = run.gv != gv;
        if (bits) steps = write_steps(effective_writes(writes, gv));
        timed = run.jac && !steps.empty() && moves_time(single_gradient(steps));
        if (disc && bits) disc->clocked_blocks(gv, run.gv, clocked);
        jump = source || !clocked.empty();
    }
    const std::vector<double>* gradient(const Run& run) const {
        return steps.empty() ? run.fixed_gradient() : single_gradient(steps);
    }
    const std::shared_ptr<const Alg>& configuration(const Run& run) {
        if (!a) a = run.configuration(key);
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

// The instant a continued run starts at, from its left limit (start) to the configuration and the state that consistent_start
// resolved after the scheduled changes: the
// register writes of the blocks they clock, which read the left limit after the source events, then the guards
// judged across the instant, the logic network and the comparators (the rule of an instant inside a run; the left
// limit has the arming of a point), and the constraints of the configuration they lead to.  Where the start itself
// moved the state (a constraint the given state violates) the left value of a guard is the one before that move.  rec: what
// holds its event.  Returns the arming of the guards (python: integrate.start_transition)
std::vector<uint8_t> start_transition(Run& run, StartInstant& start, RecorderSink* rec) {
    const auto a = start.configuration(run);
    const std::vector<double>* gradient = start.gradient(run);
    const Allowance allowance{a->cons.rounding};
    ConfigKey key_new = run.key;
    if (!start.clocked.empty()) {
        std::vector<double> written = start.z_given;
        std::vector<std::vector<double>> vectors;
        run.discrete()->write(start.clocked, *a, written, run.jac ? &start.Jz_given : nullptr, vectors, &run.register_rounding);
        for (int32_t q : run.discrete()->reg_index) {
            run.z[q] = written[q];
            run.written(q);
            if (run.jac) std::copy_n(start.Jz_given.row(q), run.Jz.cols, run.Jz.row(q));
        }
        if (run.jac && !gradient) run.jacobian_bad = true;   // registers written without one time gradient
        key_new = run.resolve(run.scheduled_key(run.key), {.jump = true, .allowance = allowance});
    }
    if (start.jump) mark_jump_times(run, start.steps);
    const bool moved = start.jump || !run.start_jumps.empty() || !run.start_projections.empty();
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, {}, run.schedule, run.logic_hook(), gradient, allowance,
                                          moved ? start.z.data() : nullptr, start.jump && start.bits ? &start.gv : nullptr);
    key_new = std::move(settled.key);
    const auto an = run.configuration(key_new);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (run.jac && !start.jump && start.steps.size() > 1 && key_new != start.key)
        record_composition(run, compose_simultaneous(run, a, start.steps, {start.key, start.gv, {}}, key_new, allowance));
    if (key_new != run.key || !start.clocked.empty()) {
        if (start.jump) report_source_jump(run, *an);
        project_state(run, *an, !start.jump, allowance);
    }
    if (start.timed) close_saltation(run, *an, *gradient);
    run.logic.written(start.clocked);
    if (start.jump) run.context.scales.update(run.context.net, run.z.data());
    run.key = std::move(key_new);
    if (rec && (start.bits || run.key != start.key || !settled.fired.empty() || run.gv != start.gv))
        rec->on_event(run.t, true, a, start.key, run.key, run.z.data(), start.gv.data(), run.gv.data(), event_list(settled.fired));
    return std::move(settled.armed);
}

// the discrete layer at the start of a run that is not continued: the scheduled edges at t0 act at the start of the run
// (start-inclusive: x0 holds the registers at t0-); a fresh start builds its left limit first (left_limit_bits); the edges
// at t0 then propagate through the logic network as at any instant.  z_left: the state with the generators at their left
// limits where t0 is a source knot, else empty (python: integrate.start_logic)
void start_logic(Run& run, bool fresh, const std::vector<double>& z_left) {
    std::vector<int32_t> before;
    if (fresh) {
        before = left_limit_bits(run);
    } else {
        if (!run.discrete()->comparators.empty() && run.section < 0)
            correct_comparators(run, run.key, z_left.empty() ? run.z.data() : z_left.data(), run.gv);
        if (!z_left.empty())
            // given gates at a source knot: the comparators take the knot's jump and the logic network settles
            // before the edges at t0 act
            run.key = settle_sensed_gates(run, run.configuration(run.key), run.key, run.gv, {}, run.schedule, &run.logic,
                                          run.fixed_gradient(), {}, z_left.data()).key;
        before = run.gv;
        for (const auto& [gate, value] : run.context.timing.edges_at(run.t)) before[gate] = 1 - value;
    }
    run.logic.settle(run.t, before, run.gv, run.fixed_gradient());
    run.key = run.scheduled_key(run.key);
}

// from the arguments of run_core to the state and configuration the first interval starts from (python: integrate.start_run)
void start_run(Run& run, const RunRequest& request) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    const bool continued = request.key0 && run.section < 0, fresh = !request.gv0;
    context.scales.init_for_run(net, context.opts, run.z.data());
    std::optional<StartInstant> start;
    std::vector<double> z_left;
    if (continued) {
        if (run.logic.d && fresh) left_limit_bits(run);
        start.emplace(run, *request.key0);
        if (run.logic.d && !start->jump) run.logic.settle(run.t, start->gv, run.gv, start->gradient(run));
        run.key = run.scheduled_key(start->key);
        // the field before an action due at t0, carried through the projections of the start (the reset-map
        // saltation of input_jump)
        if (start->timed) append_column(run.Jz, run.flow(*start->configuration(run)));
        if (!start->clocked.empty()) start->Jz_given = run.Jz;
    } else {
        // a start from given gates at a source knot: the knot's jump is an instant of this run (the previous run ended at its
        // left limit), its trigger crossings are judged from the generators' left limits
        if (!fresh) z_left = left_sources(run);
        if (run.logic.d) {
            start_logic(run, fresh, z_left);
            z_left.clear();                     // the logic network has judged the knot
        }
    }
    consistent_start(run, run.section < 0);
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
        armed = start_transition(run, *start, sink);
    }
    if (!run.logic.clocked.empty()) {
        const std::vector<double>* gradient = start ? start->gradient(run) : nullptr;
        if (start && run.jac && !gradient) run.jacobian_bad = true;
        armed = flush(run, gradient, std::move(armed), sink);
    }
    if (!z_left.empty()) {
        std::vector<double> left = run.z;
        for (const auto& g : context.timing.sources->gens) std::copy_n(z_left.begin() + g.offset, g.dim, left.begin() + g.offset);
        armed = input_jump(run, run.configuration(run.key), left, {}, nullptr, run.fixed_gradient(), nullptr);
    }
    if (run.logic.d && fresh && !continued) {
        // a fresh start: the comparators read their inputs after the start's register writes (the configuration
        // follows their bits)
        const std::vector<int32_t> before = run.gv;
        const auto a = run.configuration(run.key);
        if (run.discrete()->comparator_levels(context.triggers, *a, run.z.data(), run.gv)) {
            run.logic.settle(run.t, before, run.gv, run.fixed_gradient());
            const std::vector<double> z_here = run.z;
            armed = flush(run, nullptr, input_jump(run, a, z_here, {}, nullptr, run.fixed_gradient(), nullptr), nullptr);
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
    ev.armed = opening_arming(run.ws.opening, run.carry.armed);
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
// instant, from its left limit to its right limit (apply_instant), not as a state event before it; a passive diode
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
            run.ws.opening.read(*a, run.z.data(), context.viq(), guard_knees(context.scales, *a, run.ws.evcap));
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
        (d->extended ? propagate_interval<true> : propagate_interval<false>)(run, a, d, d_base, t_part, same_piece, end);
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

// a state event at a source corner (a knot due within the time tolerance whose re-anchoring leaves every guard value of the
// configuration unchanged to rounding: the source law's derivative changes, its value does not): the
// generators take their right-limit law first, so that the derivative ladder of the instantaneous solver
// decides the configuration with the law that follows the corner.  A value step keeps its order (the
// source event follows with its projection and trigger jump crossing).  pair: the unrounded state, which takes the
// re-anchored generator states too (python: integrate.anchor_source_corner)
void anchor_source_corner(Run& run, const Alg& a, PairState& pair) {
    const SourceSet& sources = *run.context.timing.sources;
    const int32_t N = run.context.net.N;
    std::vector<double> z = run.z;
    sources.anchor_into(z.data(), run.t, run.schedule.width);
    if (z == run.z) return;
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        const double* c = a.Cev.row(i);
        double change = 0.0;
        for (int32_t q = 0; q < N; ++q) change += c[q] * (z[q] - run.z[q]);
        if (std::abs(change) > 1e-12 * abs_dot_n(N, c, run.z.data())) return;
    }
    const bool unrounded = !pair.empty() && pair.hi == run.z;
    run.z = std::move(z);
    for (const auto& g : sources.gens) {
        run.written(g);
        for (int32_t q = g.offset; unrounded && q < g.offset + g.dim; ++q) {
            pair.hi[q] = run.z[q];
            pair.lo[q] = 0.0;
        }
    }
}

// the actions of the guards `rows` of configuration a that crossed: the modes they change in the key returned, the gate
// writes of the triggers (in run.gv) or their delayed actions (python: integrate.apply_state_actions)
ConfigKey apply_state_actions(Run& run, const Alg& a, const std::vector<int32_t>& rows) {
    const CompiledNet& net = run.context.net;
    ConfigKey newkey = run.key;
    for (int32_t i : rows) {
        const int32_t kind = a.ev_kind[i], el = a.ev_el[i];
        if (kind == EV_DON) newkey.vals[net.nsw + el] = 1;
        else if (kind == EV_DOFF || kind == EV_QOFF) newkey.vals[net.nsw + el] = 0;
        else if (kind == EV_CQUP) newkey.vals[net.nsw + net.nd + el] += 1;
        else if (kind == EV_CQDN) newkey.vals[net.nsw + net.nd + el] -= 1;
        else if (is_mode_event(kind)) newkey.vals[net.moff() + el] = mode_target(a.ev_id[i]);
        else if (kind == EV_TRIG) {
            const TriggerDef& trigger = run.context.triggers[el];
            const bool at_section = run.section >= 0 && el == run.section && run.t > run.t0 && ++run.hits >= run.nsec;
            if (trigger.delay > 0.0) {
                std::optional<std::vector<double>> gradient;
                if (run.jac) {
                    gradient = crossing_time_gradient(a.Cev.row(i), run.flow(a), run.Jz);
                    if (!gradient) run.jacobian_bad = true;
                }
                run.schedule.add(run.t, trigger.delay, trigger.gate, trigger.value, gradient ? &*gradient : nullptr);
            } else if (!at_section) {
                run.gv[trigger.gate] = trigger.value;
            }
            if (at_section) run.section_hit = {i, el};
        }
    }
    return newkey;
}

// the sensitivity of the state at the section, the zero of guard `row` of configuration a, at the time it is reached; the
// times of the pending actions relative to the section (python: integrate.project_section_crossing)
void project_section_crossing(Run& run, const Alg& a, int32_t row) {
    if (!run.jac) return;
    const std::vector<double> flow = run.flow(a);
    const auto gradient = crossing_time_gradient(a.Cev.row(row), flow, run.Jz);
    if (!gradient) {
        run.jacobian_bad = true;
        return;
    }
    apply_saltation(run.Jz, flow, std::vector<double>(flow.size(), 0.0), *gradient);
    for (auto& p : run.schedule.pending)
        for (size_t c = 0; p.has_dtdx && c < p.dtdx.size(); ++c) p.dtdx[c] -= (*gradient)[c];
}

// the run ends at its section, in configuration a: the sensitivity is projected onto it.  An action of the section
// trigger without delay belongs to the section instant: its gate write and, with a discrete layer, the settlement of the
// logic network and the register writes it clocks (an integrator reset by the section comparator); the projected state
// carries the section's time dependence, so the writes and the actions they schedule have no further time gradient (python:
// integrate.section_instant)
void section_instant(Run& run, const Alg& a) {
    project_section_crossing(run, a, run.section_hit->first);
    const TriggerDef& trigger = run.context.triggers[run.section_hit->second];
    if (trigger.delay > 0.0) return;
    const std::vector<int32_t> before = run.gv;
    run.gv[trigger.gate] = trigger.value;
    if (!run.logic.d) return;
    run.logic.settle(run.t, before, run.gv, run.fixed_gradient());
    flush(run, nullptr, {}, run.rec);
}

struct CrossingGroup {
    std::vector<double> timing;          // the time gradient of the crossings
    std::vector<int32_t> members;        // the guards
};

// the crossings of one time are one group; a fixed time has the gradient zero.  Two times are one where their gradients agree
// to sqrt(eps), or differ by a shift that, for a change of the start state by its scale (of a pending time by its own shift),
// moves the states at their largest rates by less than their rounding (python: integrate.join_equal_times)
std::vector<CrossingGroup> join_equal_times(std::vector<CrossingGroup> groups, const std::vector<double>& f_old,
                                            const std::vector<double>& f_new, const std::vector<double>& scale) {
    const size_t n = scale.size();
    double speed = 0.0;
    for (size_t i = 0; i < n; ++i)
        if (scale[i] > 0.0) speed = std::max(speed, std::max(std::abs(f_old[i]), std::abs(f_new[i])) / scale[i]);
    auto nothing = [&](const std::vector<double>& shift) {
        double states = 0.0, times = 0.0;
        for (size_t c = 0; c < shift.size(); ++c) (c < n ? states : times) += std::abs(shift[c]) * (c < n ? scale[c] : 1.0);
        return speed * states + times <= 4.0 * static_cast<double>(f_old.size()) * MACHINE_EPSILON;
    };
    std::vector<CrossingGroup> joined;
    for (auto& g : groups) {
        if (nothing(g.timing)) std::fill(g.timing.begin(), g.timing.end(), 0.0);
        const auto to = std::find_if(joined.begin(), joined.end(), [&](const CrossingGroup& other) {
            std::vector<double> shift(g.timing.size());
            for (size_t c = 0; c < shift.size(); ++c) {
                const double d = g.timing[c] - other.timing[c];
                const double size = std::max(std::abs(g.timing[c]), std::abs(other.timing[c]));
                shift[c] = std::abs(d) <= std::sqrt(MACHINE_EPSILON) * size ? 0.0 : d;
            }
            return nothing(shift);
        });
        if (to == joined.end()) joined.push_back(std::move(g));
        else to->members.insert(to->members.end(), g.members.begin(), g.members.end());
    }
    return joined;
}

// the configuration change of the state event end.ev in configuration a: newkey, the key with the modes its guards `rows`
// change; gv_old, the gates before the event; writes, the scheduled gate changes of the same instant (both in run.gv
// already).  The configuration is resolved and the sensed gates settle, the sensitivity passes the change, the state is
// projected onto the constraints of the new configuration (python: integrate.project_event_transition)
Settled project_event_transition(Run& run, const std::shared_ptr<const Alg>& a, const EventCrossing& ev,
                                 const std::vector<int32_t>& rows, const ConfigKey& newkey, const std::vector<int32_t>& gv_old,
                                 const std::vector<PendingAction>& writes) {
    const std::vector<double> z = run.z;                         // of the event: the right end of the bracket
    const Allowance allowance{a->cons.rounding, ev.zlo.data(), z.data()};
    ConfigKey key_new;
    {
        timers::Scoped tm_rs(timers::EV_RESOLVE);
        Decision decision{.allowance = allowance};
        std::vector<int32_t> root_diodes;
        if (!ev.precise_z.empty() && ev.z == z) {
            for (int32_t row : rows)
                if (a->ev_kind[row] == EV_DON || a->ev_kind[row] == EV_DOFF) root_diodes.push_back(a->ev_el[row]);
            decision.precise_z = &ev.precise_z;
            decision.precise_crossing = true;
            decision.root_diodes = &root_diodes;
            if (rows.size() == 1 && rows.front() == ev.bracketed_guard && root_diodes.size() == 1)
                decision.contact_key = &a->key;
        } else if (!ev.field_z.empty()) {
            // the Lie fields of the crossing's stiff candidates on the pair state of the crossing
            decision.field_z = &ev.field_z;
        }
        key_new = run.resolve(run.scheduled_key(newkey), decision);
    }
    // functions that cross at this event are actions of the event, not jumps of a sensed value
    std::vector<uint8_t> armed(ev.armed.size());
    for (size_t i = 0; i < armed.size(); ++i) armed[i] = ev.armed[i] && !ev.crossed[i];
    timers::Scoped tm_se(timers::EV_SETTLE);
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, armed, run.schedule, run.logic_hook(), nullptr, allowance,
                                          nullptr, nullptr, &gv_old);
    if (run.jac && std::any_of(settled.fired.begin(), settled.fired.end(),
                               [&](const EventId& e) { return run.context.triggers[e.el].delay > 0.0; }))
        run.jacobian_bad = true;
    if (settled.key == run.key) return settled;
    const auto an = run.configuration(settled.key);
    if (run.jac && (!writes.empty() ||
                    !field_continuous(run.context.net.n, run.context.net.N, a->M_top, an->M_top, z.data()))) {
        const std::vector<double> f_old = run.flow(*a), f_new = run.flow(*an);
        std::vector<CrossingGroup> groups;                       // in the order the crossings were realized
        for (int32_t row : timing_guards(*a, ev, rows, z.data())) {
            auto timing = crossing_time_gradient(a->Cev.row(row), f_old, run.Jz);
            if (!timing) {
                run.jacobian_bad = true;
                continue;
            }
            const auto same = std::find_if(groups.begin(), groups.end(), [&](const CrossingGroup& g) {
                for (size_t c = 0; c < timing->size(); ++c) {
                    const double size = std::max(std::abs((*timing)[c]), std::abs(g.timing[c]));
                    if (std::abs((*timing)[c] - g.timing[c]) > std::sqrt(MACHINE_EPSILON) * size) return false;
                }
                return true;
            });
            if (same == groups.end()) groups.push_back({std::move(*timing), {row}});
            else same->members.push_back(row);
        }
        bool all_fixed = false;
        if (!writes.empty() || groups.size() > 1) {
            std::vector<double> scale;
            run.context.scales.state_scale_vector(run.context.net, scale);
            groups = join_equal_times(std::move(groups), f_old, f_new, scale);
            all_fixed = std::none_of(groups.begin(), groups.end(), [](const CrossingGroup& g) { return moves_time(&g.timing); }) &&
                        std::all_of(writes.begin(), writes.end(),
                                    [](const PendingAction& w) { return w.has_dtdx && !moves_time(&w.dtdx); });
        }
        if (all_fixed) {
            // everything at one fixed time: the sensitivity does not change
        } else if (!writes.empty() || groups.size() > 1) {
            std::vector<TransitionStep> steps;
            for (auto& g : groups) steps.push_back({.is_guard = true, .rows = std::move(g.members)});
            for (auto& step : write_steps(writes)) steps.push_back(std::move(step));
            if (std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return !s.is_guard && !s.has_grad; }))
                run.jacobian_bad = true;                         // a write without a time gradient
            else if (steps.size() == 1)
                apply_saltation(run.Jz, f_old, f_new, steps[0].grad);
            else
                record_composition(run, compose_simultaneous(run, a, steps, {run.key, gv_old, armed}, settled.key, allowance));
        } else if (!groups.empty()) {
            apply_saltation(run.Jz, f_old, f_new, groups[0].timing);
        }
    }
    enter_constraints(run, *a, *an, allowance);
    return settled;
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
    if (run.schedule.source_due(run.t)) anchor_source_corner(run, *a, end.pair);
    const std::vector<int32_t>& gv_old = before->gv_before;
    const ConfigKey newkey = apply_state_actions(run, *a, rows);
    if (run.section_hit) {
        section_instant(run, *a);
        return false;
    }
    std::vector<PendingAction> writes;
    if (run.schedule.gates_due(run.t)) {
        const std::vector<int32_t> gv_state = run.gv;
        writes = effective_writes(collect_due_gates(run), gv_state);
    }
    std::optional<std::vector<double>> gradient;      // of the time of the event, for what the logic network does there
    if (run.logic.d) {
        if (run.jac)
            gradient = crossing_time_gradient(a->Cev.row(timing_guards(*a, ev, rows, run.z.data()).front()), run.flow(*a),
                                              run.Jz);
        run.logic.settle(run.t, gv_old, run.gv, gradient ? &*gradient : nullptr);
    }
    Settled settled = project_event_transition(run, a, ev, rows, newkey, gv_old, writes);
    // cycling between configurations at one instant (a zero-hysteresis comparator, inconsistent devices); monotone cascades
    // through distinct configurations do not count
    if (run.cluster.enter(settled.key, run.gv) && run.cluster.rep > context.opts.max_same) {
        std::ostringstream os;
        os << "chattering at t = " << pyfmt::g(run.t, 12) << " s: " << (run.cluster.same + 1) << " events at one instant, "
           << run.cluster.rep << " of them re-entering a configuration already visited at that instant, last ones "
           << run.cluster.last_ones() << " [" << context.net.describe_key(run.key) << "]" << run.cluster.kind();
        throw PwlException(PWL_ERR_CHATTERING, os.str());
    }
    suppress_fired(run.suppress, settled.fired, settled.armed, *run.configuration(settled.key));
    if (run.rec) {
        EventList events;
        for (int32_t i : rows) events.emplace_back(a->ev_kind[i], a->ev_el[i]);
        for (const auto& e : settled.fired) events.emplace_back(e.kind, e.el);
        run.rec->on_event(run.t, !writes.empty(), a, run.key, settled.key, run.z.data(), gv_old.data(), run.gv.data(), events);
    }
    run.key = std::move(settled.key);
    if (!run.logic.clocked.empty()) {
        if (run.jac && !gradient) run.jacobian_bad = true;   // sampling without a defined time
        settled.armed = flush(run, gradient ? &*gradient : nullptr, std::move(settled.armed), run.rec);
    }
    run.carry.armed = std::move(settled.armed);
    run.carry.since = Carry::Since::Instant;
    std::swap(run.carry.pair, end.pair);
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

// the scheduled changes of an instant at the end of an interval in configuration a, applied together before any comparator or
// logic node acts on them (source events, edges, delayed actions, the register writes they
// clock), then once the projection, resolution, jump-crossing of the guards from the left limit of
// the instant and the logic network on all bit changes; writes of blocks clocked by logic outputs follow in
// flush.  Returns the arming of the guards of the resulting configuration (python: integrate.apply_instant)
struct InstantOutcome {
    std::vector<uint8_t> armed;
    std::optional<std::vector<double>> gradient;    // of the time of the instant
    bool same_flow = false;                         // nothing changed but the anchors of the generators
};

InstantOutcome apply_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end) {
    const RunContext& context = run.context;
    std::vector<double> z_left;                     // the state before a jump
    bool jump = false;
    if (run.schedule.source_due(run.t)) {
        z_left = run.z;
        std::vector<int32_t> applied;
        jump = run.schedule.source.apply(run.t, run.z.data(), applied);
        for (int32_t k : applied) run.written(context.timing.sources->gens[k]);
    }
    const std::vector<int32_t> gv_old = run.gv;
    const std::vector<PendingAction> writes = collect_due_gates(run);
    const bool bits = run.gv != gv_old;
    std::vector<TransitionStep> steps;
    std::vector<int32_t> clocked;
    if (bits) {
        steps = write_steps(effective_writes(writes, gv_old));
        if (run.discrete()) run.discrete()->clocked_blocks(gv_old, run.gv, clocked);
    }
    InstantOutcome out;
    const std::vector<double>* gradient = single_gradient(steps);
    if (gradient) out.gradient = *gradient;
    std::optional<Saltation> saltation;             // of a jump at a time that moves
    if (run.jac && moves_time(gradient)) saltation.emplace(std::vector<double>(), *gradient);
    if (!clocked.empty()) {
        if (run.jac && !gradient) run.jacobian_bad = true;   // registers written without one time gradient
        if (z_left.empty()) z_left = run.z;
        std::vector<std::vector<double>> vectors;
        if (saltation) vectors.push_back(run.flow(*a));
        run.write_registers(clocked, *a, vectors);
        if (saltation) saltation->before = std::move(vectors[0]);
        jump = true;
    }
    if (jump) {
        if (saltation && clocked.empty()) saltation->before = run.flow(*a);
        mark_jump_times(run, steps);
        out.armed = input_jump(run, a, z_left, std::move(end.armed), saltation ? &*saltation : nullptr, gradient, run.rec,
                               !clocked.empty(), bits ? &gv_old : nullptr);
        run.logic.written(clocked);
        context.scales.update(context.net, run.z.data());
        return out;
    }
    if (!bits) {
        out.armed = std::move(end.armed);
        out.same_flow = true;
        return out;
    }
    if (run.logic.d) run.logic.settle(run.t, gv_old, run.gv, gradient);
    const Allowance allowance{a->cons.rounding};
    Decision decision{.allowance = allowance};
    std::vector<int32_t> blocking;
    if (!end.pair.empty() && end.pair.hi == run.z) {
        // the current of a conducting pair of finite resistance is read from the state through its conductance:
        // at a gate edge after an extended interval it is decided on the unrounded state.  A blocking pair's
        // voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a
        // constraint projected in binary64: both keep the banded verdicts of the binary64 state.
        for (int32_t j = 0; j < context.net.nd; ++j)
            if (!run.key[context.net.nsw + j] || !context.net.d_ni[j]) blocking.push_back(j);
        decision.precise_z = &end.pair;
        decision.banded_pairs = &blocking;
    }
    ConfigKey key_new;
    try {
        key_new = run.resolve(run.scheduled_key(run.key), decision);
    } catch (const PwlException& e) {
        // the configuration the edges of this instant need is singular: the message names the instant
        if (e.info.status != PWL_ERR_SINGULAR) throw;
        throw PwlException(PWL_ERR_SINGULAR, e.info.message + " (at the gate edges at t = " + pyfmt::g(run.t, 12) + ")");
    }
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, end.armed, run.schedule, run.logic_hook(), gradient,
                                          allowance);
    const auto an = run.configuration(settled.key);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (settled.key != run.key) {
        if (run.jac && std::all_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return s.has_grad; })) {
            if (steps.size() > 1)
                record_composition(run, compose_simultaneous(run, a, steps, {run.key, gv_old, end.armed}, settled.key, allowance));
            else if (saltation)
                apply_saltation(run.Jz, run.flow(*a), run.flow(*an), *gradient);
        }
        enter_constraints(run, *a, *an, allowance);
    }
    if (run.rec)
        run.rec->on_event(run.t, true, a, run.key, settled.key, run.z.data(), gv_old.data(), run.gv.data(),
                          event_list(settled.fired));
    run.key = std::move(settled.key);
    out.armed = std::move(settled.armed);
    return out;
}

// the interval in configuration a ended at a scheduled instant: its changes together (apply_instant), then the writes of the
// blocks clocked by logic outputs; the arming of the guards is carried through these later jumps (python:
// integrate.scheduled_instant)
void scheduled_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end) {
    InstantOutcome out = apply_instant(run, a, end);
    if (!run.logic.clocked.empty()) {
        if (run.jac && !out.gradient) run.jacobian_bad = true;
        out.armed = flush(run, out.gradient ? &*out.gradient : nullptr, std::move(out.armed), run.rec);
    }
    run.carry.armed = std::move(out.armed);
    run.carry.since = out.same_flow ? Carry::Since::SameFlow : Carry::Since::Instant;
    std::swap(run.carry.pair, end.pair);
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
        const SourceSet& sources = *context.timing.sources;
        sources.anchor_into(run.z.data(), run.t, context.timing.tolerance);
        for (const auto& g : sources.gens) run.written(g);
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
