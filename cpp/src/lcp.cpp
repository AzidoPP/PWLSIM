// The configuration at an instant: one complementarity solver.  python: src/pwlsim/lcp.py (the
// module docstring there states the formulation; this file follows it rule by rule, in the same order).
#include "pwlsim/lcp.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>

namespace pwlsim {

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

std::string name_list(const CompiledNet& net, const std::vector<int32_t>& idx) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < idx.size(); ++i) {
        if (i > 0) os << ", ";
        os << "'" << net.d_names[idx[i]] << "'";
    }
    os << "]";
    return os.str();
}

[[noreturn]] void raise_consistency(const CompiledNet& net, PwlStatus status, const std::string& msg,
                                    const ConfigKey& key, const std::vector<int32_t>& idx) {
    ErrorInfo err;
    err.status = status;
    err.message = msg;
    for (int32_t j : idx) err.diodes.push_back(net.d_names[j]);
    err.key = key.vals;
    err.idx = idx;
    throw PwlException(std::move(err));
}

constexpr int32_t ST_SINGULAR = 0;
constexpr int32_t ST_JUMP = 1;
constexpr int32_t ST_OK = 2;

struct Evaluation {
    int32_t status = ST_SINGULAR;
    std::shared_ptr<const Alg> a;
    std::vector<double> zc;
    std::vector<int32_t> sign, level;
    std::vector<double> exit;
};

struct MemoKey {
    ConfigKey key;
    std::vector<int32_t> res;
    bool operator==(const MemoKey& o) const noexcept { return key == o.key && res == o.res; }
};
struct MemoKeyHash {
    size_t operator()(const MemoKey& m) const noexcept {
        size_t h = ConfigKeyHash{}(m.key);
        for (int32_t v : m.res) h = h * 1315423911ULL + static_cast<size_t>(v + 7);
        return h;
    }
};

// constraint residual test (LCP_CONSTRAINT_RTOL)
bool constraints_violated(const CompiledNet& net, const Alg& a, const double* z) {
    if (!a.cons.valid || a.cons.x.rows == 0) return false;
    const int32_t n = net.n, m = net.m;
    for (int32_t i = 0; i < a.cons.x.rows; ++i) {
        const double* cx = a.cons.x.row(i);
        const double* cu = a.cons.u.row(i);
        double res = 0.0, sc = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            res += cx[j] * z[j];
            sc += std::abs(cx[j]) * std::abs(z[j]);
        }
        for (int32_t j = 0; j < m; ++j) {
            res += cu[j] * z[n + j];
            sc += std::abs(cu[j]) * std::abs(z[n + j]);
        }
        if (std::abs(res) > LCP_CONSTRAINT_RTOL * std::max(sc, 1e-300)) return true;
    }
    return false;
}

// z+ = W-orthogonal projection onto the constraints of a (two passes, no side effects)
void project_preview(const CompiledNet& net, const Alg& a, const double* z, std::vector<double>& zp) {
    const int32_t n = net.n, m = net.m, N = net.N;
    const int32_t r = a.cons.x.rows;
    const auto& bl = BlasLapack::instance();
    zp.assign(z, z + N);
    std::vector<double> v(r), d1(n, 0.0), d2(n, 0.0), xt(n);
    for (int32_t i = 0; i < r; ++i) v[i] = dot_n(n, a.cons.x.row(i), z) + dot_n(m, a.cons.u.row(i), z + n);
    if (n > 0) bl.gemv(false, n, r, 1.0, a.cons.P.ptr(), v.data(), 0.0, d1.data());
    for (int32_t i = 0; i < n; ++i) xt[i] = z[i] - d1[i];
    for (int32_t i = 0; i < r; ++i) v[i] = dot_n(n, a.cons.x.row(i), xt.data()) + dot_n(m, a.cons.u.row(i), z + n);
    if (n > 0) bl.gemv(false, n, r, 1.0, a.cons.P.ptr(), v.data(), 0.0, d2.data());
    for (int32_t i = 0; i < n; ++i) zp[i] = z[i] - (d1[i] + d2[i]);
}

bool trajectories_differ(const CompiledNet& net, const Alg& a1, const std::vector<double>& z1, const Alg& a2,
                         const std::vector<double>& z2) {
    const int32_t n = net.n, N = net.N;
    const double tol = RESOLUTION_RELATIVE_TOLERANCE;
    for (int32_t i = 0; i < n; ++i) {
        if (std::abs(z1[i] - z2[i]) > tol * (std::abs(z1[i]) + std::abs(z2[i])) + 1e-300) return true;
    }
    if (n == 0) return false;
    const auto& bl = BlasLapack::instance();
    std::vector<double> f1(z1), f2(z2), g1(N, 0.0), g2(N, 0.0);
    for (int32_t k = 0; k < N; ++k) {
        bl.gemv(false, n, N, 1.0, a1.M_top.ptr(), f1.data(), 0.0, g1.data());
        bl.gemv(false, n, N, 1.0, a2.M_top.ptr(), f2.data(), 0.0, g2.data());
        for (int32_t i = n; i < N; ++i) g1[i] = g2[i] = 0.0;
        double m1 = 0.0, m2 = 0.0;
        bool any1 = false, any2 = false;
        for (int32_t i = 0; i < n; ++i) {
            m1 = std::max(m1, std::abs(g1[i]));
            m2 = std::max(m2, std::abs(g2[i]));
            any1 |= g1[i] != 0.0;
            any2 |= g2[i] != 0.0;
        }
        for (int32_t i = 0; i < n; ++i) {
            if (std::abs(g1[i] - g2[i]) > tol * (std::abs(g1[i]) + std::abs(g2[i])) + 1e-300 * (1.0 + m1 + m2)) {
                return true;
            }
        }
        if (!any1 && !any2) return false;
        f1.swap(g1);
        f2.swap(g2);
    }
    return false;
}

struct Cycle {
    std::vector<int32_t> pairs;
    bool has_singular = false;     // a singular diagonal target forced an exchange pivot inside the cycle
    ConfigKey singular;
};

// The pair incoming state and the candidate's rows from the exact stamps (pairs) determine its right-hand signs
// (python: lcp._physical_verdicts).
void physical_verdicts(const InstantProblem& problem, const ConfigKey& key, const PairMatrix& M, const PairMatrix& Y,
                       Evaluation& ev) {
    const auto& net = *problem.net;
    const int32_t N = net.N, nd = net.nd, n = net.n;
    const auto& state = *problem.precise_z;
    const auto* roots = problem.root_diodes;
    ev.sign.assign(nd, 0);
    ev.level.assign(nd, N + 1);
    ev.exit.assign(nd, INF);
    // the pair state carries a few units of PAIR_UNIT of its largest energy-coordinate component in every component
    // (the step tables mix the components; pair_envelope), and every product adds PAIR_UNIT per term: the arithmetic
    // band of a basic variable at Lie level k is 4 N PAIR_UNIT (k + 1) |row| |M|^k envelope(z) (python:
    // lcp._physical_verdicts)
    PairState field = state;
    std::vector<double> envelope(N);
    pair_envelope(net, state.hi.data(), envelope.data());
    PairMatrix rows(nd, N);
    for (int32_t j = 0; j < nd; ++j) {
        const int32_t sw = net.nsw + j;
        const bool on = key[sw] != 0;
        const int32_t r = on ? net.swl_irow[sw] : net.swl_vrow[sw];
        for (int32_t i = 0; i < N; ++i) {
            rows.hi(j, i) = on ? Y.hi(r, i) : -Y.hi(r, i);
            rows.lo(j, i) = on ? Y.lo(r, i) : -Y.lo(r, i);
        }
        if (!on) pair_accumulate(rows.hi(j, n + net.ic), rows.lo(j, n + net.ic), net.d_vf[j], 0.0);
        if (on && net.d_xq[j] >= 0 &&
            state.hi[net.d_xq[j]] > (problem.viq ? CIRCUIT_SCALE_FLOOR * problem.viq[2] : 0)) {
            ev.sign[j] = 1;
            ev.level[j] = 0;
        }
    }
    // a pair product of a row with the state is accurate to PAIR_UNIT per term (both backends' unit); each Lie level
    // adds one product with the generator; the root of the crossing is localized in binary64 time
    const double unit = PAIR_UNIT;
    int32_t contact = -1;
    if (problem.contact_key && roots && roots->size() == 1) {
        const int32_t diode = roots->front(), sw = net.nsw + diode;
        const auto& incoming = problem.contact_key->vals;
        bool common = key.vals == incoming;
        if (!common && std::equal(key.vals.begin(), key.vals.begin() + sw, incoming.begin()) &&
            std::equal(key.vals.begin() + sw + 1, key.vals.end(), incoming.begin() + sw + 1)) {
            // At zero current the conducting law gives v=vf. The blocking law
            // shares that point for zero vf or infinite blocking resistance.
            common = net.d_vf[diode] == 0.0 || std::any_of(net.diag_elements.begin(), net.diag_elements.end(),
                [sw](const auto& el) { return el.swl_idx == sw && std::isinf(el.roff); });
        }
        if (common) contact = diode;
    }
    // level 0: a pair whose basic variable is within its slope times the time resolution of the crossing (and its
    // arithmetic band) reaches zero within the resolution of the instant and is decided by its derivatives
    auto read = [&](const PairState& f, const std::vector<double>& env, std::vector<double>& values,
                    std::vector<double>& scales) {
        values.assign(nd, 0.0);
        scales.assign(nd, 0.0);
        for (int32_t j = 0; j < nd; ++j) {
            double low;
            pair_dot(rows.hi.row(j), rows.lo.row(j), f.hi.data(), f.lo.data(), N, values[j], low);
            for (int32_t i = 0; i < N; ++i) scales[j] += std::abs(rows.hi(j, i)) * env[i];
        }
    };
    auto advance = [&](const PairState& f, const std::vector<double>& env, PairState& next,
                       std::vector<double>& upper) {
        next = PairState(N);
        upper.assign(N, 0.0);
        for (int32_t i = 0; i < n; ++i) {
            pair_dot(M.hi.row(i), M.lo.row(i), f.hi.data(), f.lo.data(), N, next.hi[i], next.lo[i]);
            for (int32_t j = 0; j < N; ++j) upper[i] += std::abs(M.hi(i, j)) * env[j];
        }
    };
    std::vector<double> values, scales, next_values, next_scales;
    read(field, envelope, values, scales);
    for (int32_t k = 0; k <= N; ++k) {
        bool tied = false;
        PairState next;
        std::vector<double> upper;
        const bool more = k < N;
        if (more) {
            advance(field, envelope, next, upper);
            read(next, upper, next_values, next_scales);
        }
        for (int32_t j = 0; j < nd; ++j) {
            if (ev.sign[j]) continue;
            if (k == 0 && j == contact) {
                tied = true;
                continue;
            }
            // a root (a pair whose guard located the crossing) is at its threshold in every candidate to the resolution
            // of that location, read through the candidate's own rows: tied at level 0 within 4 N eps of its scale
            const bool root = k == 0 && roots && std::find(roots->begin(), roots->end(), j) != roots->end();
            double band = 4.0 * N * (root ? MACHINE_EPSILON : unit * (k + 1)) * scales[j];
            if (k == 0 && more) band += std::abs(next_values[j]) * problem.precise_dt;
            if (std::abs(values[j]) > band) {
                ev.sign[j] = values[j] > 0 ? 1 : -1;
                ev.level[j] = k;
            } else {
                tied = true;
            }
        }
        if (!tied || !more) break;
        field = std::move(next);
        envelope.swap(upper);
        values.swap(next_values);
        scales.swap(next_scales);
    }
}

class Solver {
public:
    Solver(InstantProblem& p, const double* z) : p_(p), net_(*p.net), z_(z) {}

    const Evaluation& evaluate(const ConfigKey& key, const std::vector<int32_t>* res) {
        MemoKey mk{key, res ? *res : std::vector<int32_t>{}};
        auto it = memo_.find(mk);
        if (it != memo_.end()) return it->second;
        Evaluation ev;
        try {
            ev.a = p_.cache->lookup(key);
        } catch (const PwlException& e) {
            if (e.info.status != PWL_ERR_SINGULAR) throw;
            ev.status = ST_SINGULAR;
            ev.zc.assign(z_, z_ + net_.N);
            return memo_.emplace(std::move(mk), std::move(ev)).first->second;
        }
        ev.status = ST_OK;
        ev.zc.assign(z_, z_ + net_.N);
        std::vector<std::pair<int32_t, double>> charges, fluxes;
        bool has_impulse = false;
        const bool projected = constraints_violated(net_, *ev.a, z_);
        if (projected) {
            project_preview(net_, *ev.a, z_, ev.zc);
            if (p_.jump_ok && !(*p_.jump_ok)(*ev.a, z_)) {
                // a jump beyond the allowance: decided here at a run start / source step (impulses in the conducting
                // direction), not admissible during a run (ST_JUMP, its verdicts with the impulses: the jump an instant
                // needs, reported by the projection)
                impulse_charges(net_, key, z_, ev.zc.data(), charges);
                impulse_fluxes(net_, key, z_, ev.zc.data(), fluxes);
                has_impulse = !charges.empty() || !fluxes.empty();
                if (!p_.allow_jump) ev.status = ST_JUMP;
            }
        }
        if (net_.nd > 0) {
            if (p_.precise_z && !projected) {
                if (!flows_) flows_.emplace();
                auto it = flows_->find(key);
                if (it == flows_->end()) it = flows_->emplace(key, p_.cache->precise_rows(*ev.a)).first;
                physical_verdicts(p_, key, *it->second.first, *it->second.second, ev);
                if (p_.banded_pairs && !p_.banded_pairs->empty()) {
                    // these pairs keep the banded verdicts of the binary64 state
                    std::vector<int32_t> sign, level;
                    std::vector<double> exit;
                    pair_verdicts(net_, *ev.a, p_.viq, p_.time_tol, ev.zc.data(), key,
                                  res && !res->empty() ? res->data() : nullptr, sign, level, exit);
                    for (int32_t j : *p_.banded_pairs) {
                        ev.sign[j] = sign[j];
                        ev.level[j] = level[j];
                        ev.exit[j] = exit[j];
                    }
                }
            } else {
                // a stiff candidate at a crossing on tables from the exact stamps: its Lie fields in pair arithmetic
                const auto generator = p_.field_z && !projected ? p_.cache->field_generator(*ev.a) : nullptr;
                pair_verdicts(net_, *ev.a, p_.viq, p_.time_tol, ev.zc.data(), key,
                              res && !res->empty() ? res->data() : nullptr, ev.sign, ev.level, ev.exit,
                              generator.get(), generator ? p_.field_z : nullptr);
            }
            if (has_impulse) {
                // level -1: charge impulses forward through conducting ideal pairs, flux impulses reverse across
                // blocking ones; each kind relative to its total
                for (int32_t part = 0; part < 2; ++part) {
                    const auto& v = part == 0 ? charges : fluxes;
                    const double orient = part == 0 ? 1.0 : -1.0;
                    double qs = 0.0;
                    for (const auto& [j, q] : v) qs += std::abs(q);
                    for (const auto& [j, q] : v) {
                        if (std::abs(q) > RESOLUTION_RELATIVE_TOLERANCE * qs) {
                            ev.sign[j] = orient * q > 0.0 ? 1 : -1;
                            ev.level[j] = -1;
                        }
                    }
                }
            }
        }
        return memo_.emplace(std::move(mk), std::move(ev)).first->second;
    }

    int32_t status(const ConfigKey& key) { return evaluate(key, nullptr).status; }

    static ConfigKey flip(const ConfigKey& key, int32_t nsw, std::initializer_list<int32_t> js) {
        ConfigKey k = key;
        for (int32_t j : js) k.vals[nsw + j] ^= 1;
        return k;
    }

    // least single flip (of `pivot` only when >= 0), else least pair flip (containing pivot), with status >= minimum
    bool first_admissible(const ConfigKey& key, int32_t minimum, int32_t pivot, ConfigKey& out,
                          std::vector<int32_t>& flipped) {
        const int32_t nsw = net_.nsw, nd = net_.nd;
        if (pivot >= 0) {
            ConfigKey c = flip(key, nsw, {pivot});
            if (status(c) >= minimum) { out = c; flipped = {pivot}; return true; }
            for (int32_t s = 0; s < nd; ++s) {
                if (s == pivot) continue;
                ConfigKey c2 = flip(key, nsw, {pivot, s});
                if (status(c2) >= minimum) { out = c2; flipped = {pivot, s}; return true; }
            }
            return false;
        }
        for (int32_t r = 0; r < nd; ++r) {
            ConfigKey c = flip(key, nsw, {r});
            if (status(c) >= minimum) { out = c; flipped = {r}; return true; }
        }
        for (int32_t r = 0; r < nd; ++r) {
            for (int32_t s = r + 1; s < nd; ++s) {
                ConfigKey c = flip(key, nsw, {r, s});
                if (status(c) >= minimum) { out = c; flipped = {r, s}; return true; }
            }
        }
        return false;
    }

    // one pass of the least-index criss-cross; throws Cycle
    ConfigKey criss_cross(const ConfigKey& start, const std::vector<int32_t>& resolution, const Evaluation** out_ev) {
        const int32_t nsw = net_.nsw, nd = net_.nd, ncq = net_.ncq, nmode = net_.nmode();
        InstantStats& st = *p_.stats;
        ConfigKey key = start;
        std::unordered_map<ConfigKey, size_t, ConfigKeyHash> seen;
        std::vector<int32_t> trail;
        const int32_t budget = lcp_pivot_budget(nd);
        int32_t cq_moves = 0;
        std::unordered_map<ConfigKey, int32_t, ConfigKeyHash> mode_seen;
        bool any_res = std::any_of(resolution.begin(), resolution.end(), [](int32_t v) { return v != 0; });
        const std::vector<int32_t>* res = any_res ? &resolution : nullptr;
        std::vector<std::pair<int32_t, int32_t>> deps;
        std::vector<std::pair<size_t, ConfigKey>> forced;    // (trail position, singular diagonal target)
        auto cycle_from = [&](size_t pos) {
            std::set<int32_t> s(trail.begin() + static_cast<std::ptrdiff_t>(pos), trail.end());
            Cycle c;
            c.pairs.assign(s.begin(), s.end());
            for (const auto& [p, k] : forced) {
                if (p >= pos) {
                    c.has_singular = true;
                    c.singular = k;
                    break;
                }
            }
            return c;
        };
        while (true) {
            const Evaluation& ev = evaluate(key, res);
            if (ev.status != ST_OK) {
                ConfigKey nxt;
                std::vector<int32_t> fl;
                bool found = first_admissible(key, ST_OK, -1, nxt, fl);
                if (!found && ev.status == ST_SINGULAR) found = first_admissible(key, ST_JUMP, -1, nxt, fl);
                if (found) {
                    auto it = seen.find(key);
                    if (it != seen.end()) throw cycle_from(it->second);
                    seen.emplace(key, trail.size());
                    key = std::move(nxt);
                    trail.insert(trail.end(), fl.begin(), fl.end());
                    ++st.pivots;
                    continue;
                }
                if (ev.status == ST_SINGULAR) {
                    // no pair state within two pivots makes it regular (python lcp._criss_cross): the configurations
                    // of all pairs by fewest changes; only when none is consistent the singularity is not the pairs'
                    // and the configuration's own SingularConfigError names its elements
                    if (nd > 0 && nd <= LCP_SEARCH_PAIRS) {
                        std::vector<int32_t> all(nd);
                        std::iota(all.begin(), all.end(), 0);
                        ConfigKey k2;
                        const Evaluation* ev2 = nullptr;
                        if (search(key, all, resolution, k2, &ev2)) {
                            *out_ev = ev2;
                            return k2;
                        }
                    }
                    try {
                        p_.cache->lookup(key);
                    } catch (const PwlException& e) {
                        if (e.info.status == PWL_ERR_SINGULAR) {
                            throw PwlException(PWL_ERR_SINGULAR,
                                               e.info.message + " (no configuration of the pairs within two pivots of [" +
                                                   net_.describe_key(key) + "] is non-singular)");
                        }
                        throw;
                    }
                }
            }
            if ((ncq > 0 || nmode > 0) && cq_moves < 4 * (ncq + nmode) + 8) {
                if (ncq > 0) charge_departures(*ev.a, ev.zc.data(), deps);
                else deps.clear();
                if (!deps.empty()) {
                    for (const auto& [c, dir] : deps) key.vals[nsw + nd + c] += dir;
                    ++cq_moves;
                    continue;
                }
                if (nmode > 0) mode_departures(net_, *ev.a, ev.zc.data(), p_.time_tol, deps);
                if (!deps.empty()) {
                    std::vector<std::string> names;
                    for (const auto& [j, mode] : deps) {
                        key.vals[net_.moff() + j] = mode;
                        names.push_back(net_.seg[j].name);
                    }
                    if (mode_seen.count(key)) {
                        throw PwlException(PWL_ERR_CHATTERING, "the modes of " + pyfmt::str_list(names) +
                                                                   " cycle at this instant [" +
                                                                   net_.describe_key(key) + "]");
                    }
                    mode_seen.emplace(key, 1);
                    ++cq_moves;
                    continue;
                }
            }
            if (nd == 0) {
                *out_ev = &evaluate(key, res);
                return key;
            }
            // least violated index; a violation of the impulse level first (the jump problem leads the lexicographic one)
            for (int32_t j = 0; j < nd; ++j) {
                if (ev.sign[j] != 0) st.max_level = std::max<int64_t>(st.max_level, ev.level[j]);
            }
            int32_t r = -1;
            for (int32_t j = 0; j < nd; ++j) {
                if (ev.sign[j] < 0 && ev.level[j] < 0) { r = j; break; }
            }
            if (r < 0) {
                for (int32_t j = 0; j < nd; ++j) {
                    if (ev.sign[j] < 0) { r = j; break; }
                }
            }
            if (r < 0) {
                *out_ev = &ev;
                return key;
            }
            auto it = seen.find(key);
            if (it != seen.end()) throw cycle_from(it->second);
            seen.emplace(key, trail.size());
            if (static_cast<int32_t>(seen.size()) > budget) throw cycle_from(0);
            ConfigKey nxt;
            std::vector<int32_t> fl;
            bool found = first_admissible(key, ST_OK, r, nxt, fl);
            if (found && fl.size() == 1) {
                // a degenerate diagonal (criss-cross: m_rr = 0): r stays violated after its own flip -> the exchange
                // pivot with the least s that leaves r satisfied, if there is one
                const Evaluation& ed = evaluate(nxt, res);
                if (!ed.sign.empty() && ed.sign[r] < 0) {
                    for (int32_t s2 = 0; s2 < nd; ++s2) {
                        if (s2 == r) continue;
                        ConfigKey cand = flip(key, nsw, {r, s2});
                        const Evaluation& ec = evaluate(cand, res);
                        if (ec.status == ST_OK && ec.sign[r] >= 0) {
                            nxt = std::move(cand);
                            fl = {r, s2};
                            break;
                        }
                    }
                }
            }
            if (!found) found = first_admissible(key, ST_JUMP, r, nxt, fl);
            if (found && fl.size() > 1) {
                ConfigKey diag = flip(key, nsw, {r});
                if (status(diag) == ST_SINGULAR) forced.emplace_back(trail.size(), std::move(diag));
            }
            if (!found) {
                // every pivot on r gives a singular configuration: the configuration the instant needs is singular
                // (python: the same, SingularConfigError with the lookup's message)
                try {
                    p_.cache->lookup(flip(key, nsw, {r}));
                } catch (const PwlException& e) {
                    if (e.info.status == PWL_ERR_SINGULAR) {
                        throw PwlException(PWL_ERR_SINGULAR,
                                           e.info.message + " (the instantaneous solver needs it: " + net_.d_names[r] +
                                               " is violated in [" + net_.describe_key(key) +
                                               "] and no diagonal or exchange pivot on it gives a non-singular "
                                               "configuration)");
                    }
                    throw;
                }
                raise_consistency(net_, PWL_ERR_CONSISTENCY,
                                  "no consistent configuration at this state: " + net_.d_names[r] + " is violated in [" +
                                      net_.describe_key(key) + "] and no diagonal or exchange pivot on it gives a "
                                      "non-singular configuration",
                                  key, {r});
            }
            key = std::move(nxt);
            trail.insert(trail.end(), fl.begin(), fl.end());
            ++st.pivots;
            if (fl.size() > 1) ++st.exchanges;
        }
    }

    // last stage (python: lcp._search): the configurations of the cycling pairs, then of all pairs (at most
    // LCP_SEARCH_PAIRS), in the order of fewest changes from the starting key; the first one whose own verdicts show no
    // violated pair (resolution reached, then every searched pair at 'window') and no pending charge-segment departure;
    // when none is admissible, the first one that needs a state jump during the run and is consistent at its projected
    // state (the run's strict projection reports that required jump)
    bool search(const ConfigKey& start, const std::vector<int32_t>& pairs, const std::vector<int32_t>& resolution,
                ConfigKey& out, const Evaluation** out_ev) {
        const int32_t nd = net_.nd;
        ++p_.stats->searched;
        std::vector<std::vector<int32_t>> sets;
        std::vector<int32_t> sp(pairs);
        std::sort(sp.begin(), sp.end());
        sets.push_back(sp);
        if (static_cast<int32_t>(pairs.size()) < nd) {
            std::vector<int32_t> all(nd);
            std::iota(all.begin(), all.end(), 0);
            sets.push_back(std::move(all));
        }
        std::vector<std::pair<int32_t, int32_t>> deps;
        for (int32_t wanted : {ST_OK, ST_JUMP})
        for (const auto& pool : sets) {
            const int32_t m = static_cast<int32_t>(pool.size());
            if (m == 0 || m > LCP_SEARCH_PAIRS) continue;
            for (int32_t widen = 0; widen < 2; ++widen) {
                std::vector<int32_t> res = resolution;
                if (widen) for (int32_t j : pool) res[j] = RES_WINDOW;
                const bool any_res = std::any_of(res.begin(), res.end(), [](int32_t v) { return v != 0; });
                for (int32_t size = 0; size <= m; ++size) {
                    std::vector<int32_t> idx(size);
                    std::iota(idx.begin(), idx.end(), 0);
                    while (true) {
                        ConfigKey cand = start;
                        for (int32_t i : idx) cand.vals[net_.nsw + pool[i]] ^= 1;
                        const Evaluation& ev = evaluate(cand, any_res ? &res : nullptr);
                        bool ok = ev.status == wanted;
                        for (int32_t j = 0; ok && j < nd; ++j) if (ev.sign[j] < 0) ok = false;
                        if (ok && net_.ncq > 0) {
                            charge_departures(*ev.a, ev.zc.data(), deps);
                            ok = deps.empty();
                        }
                        if (ok && net_.nmode() > 0) {
                            mode_departures(net_, *ev.a, ev.zc.data(), p_.time_tol, deps);
                            ok = deps.empty();
                        }
                        if (ok) {
                            out = cand;
                            *out_ev = &ev;
                            return true;
                        }
                        if (size == 0) break;
                        int32_t i = size - 1;
                        while (i >= 0 && idx[i] == i + m - size) --i;
                        if (i < 0) break;
                        ++idx[i];
                        for (int32_t j = i + 1; j < size; ++j) idx[j] = idx[j - 1] + 1;
                    }
                }
            }
        }
        // python lcp._search: no configuration consistent without a jump and none needing one with consistent verdicts
        // at its projected state: the first configuration of the pools that needs a state jump during the run (fewest
        // changes); the run's strict projection reports the required jump, whatever the pair verdicts after it
        for (const auto& pool : sets) {
            const int32_t m = static_cast<int32_t>(pool.size());
            if (m == 0 || m > LCP_SEARCH_PAIRS) continue;
            for (int32_t size = 0; size <= m; ++size) {
                std::vector<int32_t> idx(size);
                std::iota(idx.begin(), idx.end(), 0);
                while (true) {
                    ConfigKey cand = start;
                    for (int32_t i : idx) cand.vals[net_.nsw + pool[i]] ^= 1;
                    const Evaluation& ev = evaluate(cand, nullptr);
                    if (ev.status == ST_JUMP) {
                        out = cand;
                        *out_ev = &ev;
                        return true;
                    }
                    if (size == 0) break;
                    int32_t i = size - 1;
                    while (i >= 0 && idx[i] == i + m - size) --i;
                    if (i < 0) break;
                    ++idx[i];
                    for (int32_t j = i + 1; j < size; ++j) idx[j] = idx[j - 1] + 1;
                }
            }
        }
        return false;
    }

    void check_unique(const ConfigKey& key, const Evaluation& ev) {
        const int32_t nsw = net_.nsw, nd = net_.nd;
        std::vector<double> roff(nd, INF);
        for (const auto& de : net_.diag_elements) {
            if (de.kind == 7 && de.swl_idx >= nsw) roff[de.swl_idx - nsw] = de.roff;
        }
        for (int32_t j = 0; j < nd; ++j) {
            // certificate (python: lcp._port_passive): d_self = -1 / (R_mode + R_th) < 0 and R_other + R_th >= 0
            bool certified = false;
            if (!ev.a->d_self.empty() && ev.sign[j] != 0 && ev.a->d_self[j] < 0.0) {
                const bool on = key[nsw + j] != 0;
                const double r_mode = on ? net_.d_ron[j] : roff[j];
                const double r_other = on ? roff[j] : net_.d_ron[j];
                certified = !std::isfinite(r_other) || r_other + (-1.0 / ev.a->d_self[j] - r_mode) >= 0.0;
            }
            if (certified) continue;
            ConfigKey cand = flip(key, nsw, {j});
            const Evaluation& eb = evaluate(cand, nullptr);
            if (eb.status != ST_OK) continue;
            bool viol = false;
            for (int32_t s : eb.sign) if (s < 0) { viol = true; break; }
            if (viol) continue;
            ++p_.stats->checks;
            if (trajectories_differ(net_, *ev.a, ev.zc, *eb.a, eb.zc)) {
                raise_consistency(net_, PWL_ERR_NONUNIQUE,
                                  "non-unique configuration at this state: " + net_.d_names[j] +
                                      " is consistent in both modes with different trajectories ([" +
                                      net_.describe_key(key) + "] and [" + net_.describe_key(cand) +
                                      "]); the port of " + net_.d_names[j] +
                                      " is active (negative or undetermined self-sensitivity) and the network "
                                      "equations at this instant do not decide it",
                                  key, {j});
            }
        }
    }

private:
    InstantProblem& p_;
    const CompiledNet& net_;
    const double* z_;
    std::optional<std::unordered_map<ConfigKey, PreciseRows, ConfigKeyHash>> flows_;
    std::unordered_map<MemoKey, Evaluation, MemoKeyHash> memo_;
};

} // namespace

void pair_verdicts(const CompiledNet& net, const Alg& alg, const double* viq, double time_tol, const double* z,
                   const ConfigKey& key, const int32_t* resolution, std::vector<int32_t>& sign,
                   std::vector<int32_t>& level, std::vector<double>& exit_out, const PairMatrix* field_M,
                   const PairState* field_z) {
    const int32_t nd = net.nd, nsw = net.nsw, n = net.n, N = net.N;
    sign.assign(nd, 0);
    level.assign(nd, 0);
    exit_out.assign(nd, INF);
    if (nd == 0) return;
    const auto& bl = BlasLapack::instance();
    std::vector<double> f(n, 0.0);
    // the pair Lie field (field_M, field_z): f_k = M^k z with every product in pair arithmetic, the state part only
    // after the first (the inputs are constant)
    PairState field;
    if (field_M && field_z) {
        field = PairState(n);
        for (int32_t i = 0; i < n; ++i)
            pair_dot(field_M->hi.row(i), field_M->lo.row(i), field_z->hi.data(), field_z->lo.data(), N, field.hi[i],
                     field.lo[i]);
        f = field.hi;
    } else if (n > 0) {
        bl.gemv(false, n, N, 1.0, alg.M_top.ptr(), z, 0.0, f.data());
    }
    const double sv0 = viq ? viq[0] : 0.0;
    const double sv1 = viq ? viq[1] : 0.0;
    const double capi = viq ? 1e-6 * sv1 : 0.0;
    const double capv = viq ? 1e-6 * sv0 : 0.0;
    const double fl_i = CIRCUIT_SCALE_FLOOR * sv1;
    const double fl_v = CIRCUIT_SCALE_FLOOR * sv0;
    const double fl_q = viq ? CIRCUIT_SCALE_FLOOR * viq[2] : 0.0;
    const double arith = LCP_ARITH_FACTOR * static_cast<double>(N) * MACHINE_EPSILON;
    std::vector<double> y0(nd), b0(nd);
    std::vector<uint8_t> on(nd), tied(nd, 0);
    bool any_tied = false;
    for (int32_t j = 0; j < nd; ++j) {
        on[j] = key[nsw + j] != 0 ? 1 : 0;
        const double* ydi = alg.Ydi.row(j);
        const double* ydv = alg.Ydv.row(j);
        const double* ydia = alg.Ydi_abs.row(j);
        const double* ydva = alg.Ydv_abs.row(j);
        const double di = dot_n(N, ydi, z);
        const double dv = dot_n(N, ydv, z);
        const double did = dot_n(n, ydi, f.data());
        const double dvd = dot_n(n, ydv, f.data());
        const double ti = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, ydia, z) + fl_i;
        const double tv = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, ydva, z) + fl_v;
        const double bv = tv + std::min(std::abs(dvd) * time_tol, capv);
        const double bi = std::max(ti + std::min(std::abs(did) * time_tol, capi), bv * alg.d_sens[j]);
        y0[j] = on[j] ? di : -dv;
        b0[j] = on[j] ? bi : bv;
        if (resolution && resolution[j] == RES_EXACT) b0[j] = arith * abs_dot_n(N, on[j] ? ydia : ydva, z);
        const bool rec = net.d_xq[j] >= 0 && z[net.d_xq[j]] > fl_q;
        if (on[j] && rec) {
            sign[j] = 1;
        } else if (y0[j] > b0[j]) {
            sign[j] = 1;
        } else if (y0[j] < -b0[j]) {
            sign[j] = -1;
        } else {
            tied[j] = 1;
            any_tied = true;
        }
    }
    int32_t k = 1;
    std::vector<double> fk = f, fn(n, 0.0);
    while (any_tied && k <= N) {
        any_tied = false;
        for (int32_t j = 0; j < nd; ++j) {
            if (!tied[j]) continue;
            const double* c = on[j] ? alg.Ydi.row(j) : alg.Ydv.row(j);
            const double* ca = on[j] ? alg.Ydi_abs.row(j) : alg.Ydv_abs.row(j);
            double yk = dot_n(n, c, fk.data());
            if (!on[j]) yk = -yk;
            const double ak = abs_dot_n(n, ca, fk.data());
            const double bk = (resolution && resolution[j] == RES_EXACT) ? arith * ak
                                                                            : RESOLUTION_RELATIVE_TOLERANCE * ak;
            if (yk > bk) {
                sign[j] = 1;
                level[j] = k;
                tied[j] = 0;
            } else if (yk < -bk) {
                sign[j] = -1;
                level[j] = k;
                tied[j] = 0;
                const double room = std::max(y0[j] + b0[j], 0.0);
                double fact = 1.0;
                for (int32_t q = 2; q <= k; ++q) fact *= q;
                const double e = std::pow(fact * room / -yk, 1.0 / k);
                exit_out[j] = std::isfinite(e) ? e : INF;
            } else {
                any_tied = true;
            }
        }
        if (!any_tied) break;
        if (!field.empty()) {
            PairState next(n);
            for (int32_t i = 0; i < n; ++i)
                pair_dot(field_M->hi.row(i), field_M->lo.row(i), field.hi.data(), field.lo.data(), n, next.hi[i],
                         next.lo[i]);
            field = std::move(next);
            fn = field.hi;
        } else if (n > 0) {
            bl.gemv(false, n, n, 1.0, alg.A.ptr(), fk.data(), 0.0, fn.data());
        }
        fk.swap(fn);
        ++k;
    }
    for (int32_t j = 0; j < nd; ++j) {
        if (tied[j]) level[j] = k;
    }
    if (resolution) {
        for (int32_t j = 0; j < nd; ++j) {
            if (resolution[j] == RES_WINDOW && sign[j] < 0 && level[j] >= 1 && exit_out[j] >= LCP_WINDOW_FACTOR * time_tol) {
                sign[j] = 0;
            }
        }
    }
}

void violated_pairs(const CompiledNet& net, const Alg& alg, const double* viq, double time_tol, const double* z,
                    const ConfigKey& key, std::vector<int32_t>& idx_out) {
    idx_out.clear();
    if (net.nd == 0) return;
    std::vector<int32_t> sign, level;
    std::vector<double> ex;
    pair_verdicts(net, alg, viq, time_tol, z, key, nullptr, sign, level, ex);
    for (int32_t j = 0; j < net.nd; ++j) {
        if (sign[j] < 0) idx_out.push_back(j);
    }
}

void charge_departures(const Alg& alg, const double* z, std::vector<std::pair<int32_t, int32_t>>& dep_out) {
    dep_out.clear();
    const int32_t nev = alg.Cev.rows;
    const int32_t N = alg.Cev.cols;
    const int32_t n = alg.A.rows;
    if (nev == 0 || N == 0 || n == 0) return;
    std::vector<int32_t> candidates;
    for (int32_t i = 0; i < nev; ++i) {
        int32_t k = alg.ev_kind[i];
        if (k != EV_CQUP && k != EV_CQDN) continue;
        double g = dot_n(N, alg.Cev.row(i), z);
        double sc = abs_dot_n(N, alg.Cabs.row(i), z);
        double unc = (4.0 * static_cast<double>(N) * MACHINE_EPSILON) * sc;
        if (std::abs(g) <= unc) candidates.push_back(i);
    }
    if (candidates.empty()) return;
    double norm = alg.M_top.norm1();
    if (norm == 0.0) return;
    const double inv_norm = 1.0 / norm;
    std::vector<double> deriv(static_cast<size_t>(N)), next(static_cast<size_t>(N));
    for (int32_t row_idx : candidates) {
        std::memcpy(deriv.data(), alg.Cev.row(row_idx), static_cast<size_t>(N) * sizeof(double));
        for (int32_t step = 0; step < N; ++step) {
            BlasLapack::instance().gemv(true, n, N, inv_norm, alg.M_top.ptr(), deriv.data(), 0.0, next.data());
            deriv.swap(next);
            double slope = dot_n(N, deriv.data(), z);
            double abs_d = 0.0;
            for (int32_t j = 0; j < N; ++j) abs_d += std::abs(deriv[j]) * std::abs(z[j]);
            double err = (4.0 * static_cast<double>(N) * MACHINE_EPSILON) * abs_d;
            if (std::abs(slope) > err) {
                if (slope > 0.0) {
                    int32_t dir = (alg.ev_kind[row_idx] == EV_CQUP) ? 1 : -1;
                    dep_out.emplace_back(alg.ev_el[row_idx], dir);
                }
                break;
            }
        }
    }
}

ConfigKey solve_instant(InstantProblem& problem, const double* z, const ConfigKey& start_key) {
    const CompiledNet& net = *problem.net;
    const int32_t nsw = net.nsw, nd = net.nd, ncq = net.ncq;
    InstantStats local;
    InstantProblem p = problem;
    if (!p.stats) p.stats = &local;
    InstantStats& st = *p.stats;
    ++st.solves;
    ConfigKey key = start_key;
    for (int32_t c = 0; c < ncq; ++c) {
        const auto& cq = net.cq_els[c];
        double q = z[cq.x_idx];
        double max_q = 0.0;
        for (double qv : cq.q) max_q = std::max(max_q, std::abs(qv));
        double qs = 1e-12 * std::max(std::abs(q), max_q);
        key.vals[nsw + nd + c] = cq.segment(q, key.vals[nsw + nd + c], qs);
    }
    for (int32_t j = 0; j < net.nmode(); ++j) {
        if (net.seg[j].kind == MODE_CLAMP) key.vals[net.moff() + j] = clamp_mode(net.seg[j], z[net.seg[j].x]);
    }
    if (nd == 0 && ncq == 0 && net.nmode() == 0) return key;
    Solver solver(p, z);
    // an exact state (a run start) is decided with the arithmetic bound from the first stage: a crossing ahead of it
    // within the event-time tolerance is a later instant, located by its event function (python: lcp.solve_instant)
    std::vector<int32_t> resolution(nd, p.exact ? RES_EXACT : RES_INSTANT);
    const std::vector<int32_t> stages = p.exact ? std::vector<int32_t>{RES_EXACT, RES_WINDOW}
                                                : std::vector<int32_t>{RES_INSTANT, RES_EXACT, RES_WINDOW};
    for (int32_t stage : stages) {
        const Evaluation* ev = nullptr;
        ConfigKey k;
        try {
            k = solver.criss_cross(key, resolution, &ev);
        } catch (const Cycle& cyc) {
            if (cyc.has_singular) {
                // the cycle runs through exchange pivots forced by a singular diagonal target: the configuration this
                // instant needs is that singular one
                try {
                    p.cache->lookup(cyc.singular);
                } catch (const PwlException& e) {
                    if (e.info.status == PWL_ERR_SINGULAR) {
                        throw PwlException(PWL_ERR_SINGULAR,
                                           e.info.message + " (the instantaneous solver needs it: the pivoting among " +
                                               name_list(net, cyc.pairs) +
                                               " cycles through exchanges forced by this singular configuration)");
                    }
                    throw;
                }
            }
            if (stage == RES_WINDOW || cyc.pairs.empty()) {
                if (!solver.search(key, cyc.pairs, resolution, k, &ev)) {
                    raise_consistency(net, PWL_ERR_CONSISTENCY,
                                      "the configuration at this instant is undecidable: the pivoting cycles among " +
                                          name_list(net, cyc.pairs) +
                                          " under every resolution of the instant (instant bands, exact, time window) "
                                          "and no configuration of these pairs is consistent",
                                      key, cyc.pairs);
                }
            } else {
                if (stage == RES_INSTANT) ++st.exact;
                else ++st.window;
                for (int32_t j : cyc.pairs) resolution[j] = stage + 1;
                continue;
            }
        }
        if (p.active && nd > 0) solver.check_unique(k, *ev);
        if (p.allow_jump && ev->a && k != key && constraints_violated(net, *ev->a, z)) ++st.jumps;
        return k;
    }
    throw PwlException(PWL_ERR_INTERNAL, "solve_instant: unreachable");
}

} // namespace pwlsim
