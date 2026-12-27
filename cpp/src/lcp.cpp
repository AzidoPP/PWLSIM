// The configuration at an instant: one complementarity solver.  python: src/pwlsim/lcp.py (the
// module docstring there states the formulation; this file follows it rule by rule, in the same order).
#include "pwlsim/lcp.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/small_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>

namespace pwlsim {

void constraint_residual(const Alg& a, const double* z, std::vector<double>& v, std::vector<double>* scale) {
    const int32_t n = a.cons.x.cols, m = a.cons.u.cols;
    v.resize(static_cast<size_t>(a.cons.x.rows));
    if (scale) scale->resize(v.size());
    for (int32_t i = 0; i < a.cons.x.rows; ++i) {
        const double* cx = a.cons.x.row(i);
        const double* cu = a.cons.u.row(i);
        v[static_cast<size_t>(i)] = dot_n(n, cx, z) + dot_n(m, cu, z + n);
        if (scale) (*scale)[static_cast<size_t>(i)] = abs_dot_n(n, cx, z) + abs_dot_n(m, cu, z + n);
    }
}

bool constraints_violated(const Alg& a, const double* z) {
    if (!a.cons.any()) return false;
    std::vector<double> v, scale;
    constraint_residual(a, z, v, &scale);
    for (size_t i = 0; i < v.size(); ++i)
        if (std::abs(v[i]) > LCP_CONSTRAINT_RTOL * std::max(scale[i], 1e-300)) return true;
    return false;
}

std::vector<double> constraint_correction(const Alg& a, const double* z) {
    const Matrix &P = a.onto.P.hi, &K = a.onto.K.hi;
    std::vector<double> once(z, z + K.cols), v(static_cast<size_t>(K.rows)), move(static_cast<size_t>(P.rows), 0.0);
    for (int pass = 0; pass < 2; ++pass) {                         // the second pass: rounding level
        for (int32_t i = 0; i < K.rows; ++i) v[static_cast<size_t>(i)] = dot_n(K.cols, K.row(i), once.data());
        for (int32_t i = 0; i < P.rows; ++i) {
            const double step = dot_n(K.rows, P.row(i), v.data());
            once[static_cast<size_t>(i)] -= step;
            move[static_cast<size_t>(i)] -= step;
        }
    }
    return move;
}

namespace {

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
    bool projected = false;        // zc is not the state itself: the constraints of a do not hold there
    Behind behind;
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
void physical_verdicts(const InstantProblem& problem, const ConfigKey& key, const PairOperator& generator,
                       const PairMatrix& Y, const Behind* behind, const std::vector<int32_t>* resolution, Evaluation& ev) {
    const PairMatrix& M = generator.rows;
    const auto& net = *problem.net;
    const int32_t N = net.N, nd = net.nd, n = net.n;
    const auto& state = *problem.precise_z;
    // behind transients the guard that located the crossing is not on zero any more (a diode of small resistance between two
    // capacitors carries their charging current then), and the slow motion lags by up to the time resolution
    const auto* roots = behind ? nullptr : problem.root_diodes;
    const double time_tol = behind || problem.precise_crossing ? problem.time_tol : 0.0;
    ev.sign.assign(nd, 0);
    ev.level.assign(nd, N + 1);
    ev.exit.assign(nd, INF);
    // the bands of the pair state (python: lcp._physical_verdicts), below; envelope: pair_envelope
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
    // a root (a pair whose guard located the crossing), read through a candidate's own rows: at its threshold to
    // LCP_ARITH_FACTOR N eps of its scale (the binary64 evaluation bound of the guard rows the location used)
    const double root_error = LCP_ARITH_FACTOR * N * MACHINE_EPSILON;
    int32_t contact = -1;
    // a diode that interrupts a winding, or closes a loop of capacitors, adds a constraint to those of the configuration left:
    // its voltage (its current) jumps at the crossing and is judged by its value.  One that releases a winding takes one away:
    // its current leaves zero at the rate (v - vf) / L, on zero as v - vf is (python: InstantProblem.added_constraints)
    auto constraints = [](const Alg& a) { return a.cons.any() ? a.cons.x.rows : 0; };
    const int32_t added = roots && problem.contact_key
                              ? constraints(*ev.a) - constraints(*problem.cache->lookup(*problem.contact_key)) : 0;
    const int32_t root_levels = added < 0 ? 2 : 1;
    if (roots && problem.contact_key && roots->size() == 1 && added == 0) {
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
    // level k: 4 N PAIR_UNIT (k + 1) |row| |M|^k envelope(z) (the pair state carries a few units of PAIR_UNIT of its largest
    // energy-coordinate component in every component, every product adds PAIR_UNIT per term); level 0 at a located
    // crossing also the time resolution of the instant,
    // min(|slope| time_tol, 1e-6 of the circuit's current / voltage scale), as for binary64 states: a pair that reaches
    // its threshold within the timing tolerance of the crossing is decided at it by its derivatives (none at a scheduled
    // instant, whose time is exact, and for a pair at the resolution 'exact' or 'window', whose crossing is a separate
    // instant; python: lcp._physical_verdicts)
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
        pair_apply(generator, n, N, f.hi.data(), f.lo.data(), next.hi.data(), next.lo.data());
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < N; ++j) upper[i] += std::abs(M.hi(i, j)) * env[j];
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
            const bool root = k < root_levels && roots && std::find(roots->begin(), roots->end(), j) != roots->end();
            double band = (root ? root_error : 4.0 * N * PAIR_UNIT * (k + 1)) * scales[j];
            if (k == 0 && more && !(resolution && !resolution->empty() && (*resolution)[j])) {
                const double cap = problem.viq ? 1e-6 * (key[net.nsw + j] ? problem.viq[1] : problem.viq[0]) : 0.0;
                band += std::min(std::abs(next_values[j]) * time_tol, cap);
            }
            if (k == 0 && behind) band += (key[net.nsw + j] ? behind->current : behind->voltage)[j];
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
    Solver(InstantProblem& p, const double* z, std::optional<PairState>& reached)
        : p_(p), net_(*p.net), z_(z), reached_(reached), given_z_(z), given_precise_(p.precise_z), given_field_(p.field_z) {
        if (reached_) {
            standing_ = *reached_;
            start_from(*standing_);
        }
        moved_ = false;
    }

    // at the state that stood, judged behind its transients widely or not (python: InstantProblem.back_to)
    void back_to_standing(bool wide) {
        if (!moved_ && wide == wide_) return;
        wide_ = wide;
        if (standing_) {
            start_from(*standing_);
        } else {
            reached_.reset();
            z_ = given_z_;
            p_.precise_z = given_precise_;
            p_.field_z = given_field_;
            first_.reset();
            memo_.clear();
        }
        moved_ = false;
    }

    // whether a configuration evaluated is judged behind its transients only where widely (python: InstantProblem.held)
    bool held() const noexcept { return held_; }

    struct Found {
        ConfigKey key;
        const Evaluation* ev = nullptr;
    };
    // the criss-cross pivoting from key, under the resolutions in turn while it cycles, each from the state as it stood; the
    // search after the last one (python: lcp._decide)
    Found decide(const ConfigKey& key) {
        // an exact state (a run start) is decided with the arithmetic bound from the first stage: a crossing ahead of it
        // within the event-time tolerance is a later instant, located by its event function
        std::vector<int32_t> resolution(net_.nd, p_.exact ? RES_EXACT : RES_INSTANT);
        for (int32_t stage = p_.exact ? RES_EXACT : RES_INSTANT;; ++stage) {
            Found found;
            try {
                found.key = criss_cross(key, resolution, &found.ev);
                return found;
            } catch (const Cycle& cyc) {
                back_to_standing(wide_);
                if (cyc.has_singular) {
                    // the cycle runs through exchange pivots forced by a singular diagonal target: the configuration this
                    // instant needs is that singular one
                    try {
                        p_.cache->lookup(cyc.singular);
                    } catch (const PwlException& e) {
                        if (e.info.status != PWL_ERR_SINGULAR) throw;
                        throw PwlException(PWL_ERR_SINGULAR,
                                           e.info.message + " (the instantaneous solver needs it: the pivoting among " +
                                               name_list(net_, cyc.pairs) +
                                               " cycles through exchanges forced by this singular configuration)");
                    }
                }
                if (stage == RES_WINDOW || cyc.pairs.empty()) {
                    if (search(key, cyc.pairs, resolution, found.key, &found.ev)) return found;
                    raise_consistency(net_, PWL_ERR_CONSISTENCY,
                                      "the configuration at this instant is undecidable: the pivoting cycles among " +
                                          name_list(net_, cyc.pairs) +
                                          " under every resolution of the instant (instant bands, exact, time window) "
                                          "and no configuration of these pairs is consistent",
                                      key, cyc.pairs);
                }
                if (stage == RES_INSTANT) ++p_.stats->exact;
                else ++p_.stats->window;
                for (int32_t j : cyc.pairs) resolution[j] = stage + 1;
            }
        }
    }

    // the state as a pair state (python: InstantProblem.pair)
    PairState pair() const {
        const PairState* given = p_.precise_z ? p_.precise_z : p_.field_z;
        return given ? *given : PairState(z_, net_.N);
    }

    // the solver goes on from a pair state (python: InstantProblem.start_from)
    void start_from(PairState state) {
        reached_ = std::move(state);
        moved_ = true;
        z_ = reached_->hi.data();
        (p_.precise_z ? p_.precise_z : p_.field_z) = &*reached_;
        first_.reset();
        memo_.clear();
    }

    // whether the configuration found at the state as it stands is consistent there by the values of its pairs (python:
    // InstantProblem.firm)
    bool firm(const ConfigKey& key, const Evaluation& ev) {
        if (!ev.behind.held) return true;
        const std::vector<int32_t> exact(net_.nd, RES_EXACT);
        std::vector<int32_t> all(net_.nd);
        std::iota(all.begin(), all.end(), 0);
        const auto* roots = std::exchange(p_.root_diodes, &all);
        const std::vector<int32_t>& sign = evaluate(key, &exact).sign;
        p_.root_diodes = roots;
        return std::none_of(sign.begin(), sign.end(), [](int32_t s) { return s < 0; });
    }

    // the violated pair that switches first, and the share of the transients that have passed then (python:
    // InstantProblem.next_switch); -1: no pair is violated
    std::pair<int32_t, double> next_switch(const ConfigKey& key, const Evaluation& ev) const {
        const int32_t nd = net_.nd, N = net_.N;
        for (int32_t j = 0; j < nd; ++j)
            if (ev.sign[j] < 0 && ev.level[j] < 0) return {j, 1.0};
        std::pair<int32_t, double> first{-1, 1.0};
        for (int32_t j = 0; j < nd; ++j) {
            if (ev.sign[j] >= 0) continue;
            double share = 1.0;
            if (ev.behind.passage && ev.level[j] == 0) {
                const bool on = key[net_.nsw + j] != 0;
                auto value = [&](const Alg& a) {
                    return on ? dot_n(N, a.Ydi.row(j), ev.zc.data()) : -dot_n(N, a.Ydv.row(j), ev.zc.data());
                };
                const double before = value(*ev.a), after = value(*ev.behind.passage->slow);
                if (!(before > 0.0)) share = 0.0;
                else if (after < 0.0) share = before / (before - after);
            }
            if (first.first < 0 || share < first.second) first = {j, share};
        }
        return first;
    }

    // the state goes the way of the configuration of an evaluation (python: InstantProblem.follow)
    void follow(const Evaluation& ev, double share = 1.0, bool last = false) {
        if (!reached_ && !ev.behind.passage && (last || !ev.projected)) return;
        const Alg& a = *ev.a;
        PairState state = pair();
        if (a.cons.any() && ((*p_.jump_ok)(a, z_) || (last && p_.allow_jump))) {
            pair_project(a.onto, state);
        }
        if (ev.behind.passage) state = ev.behind.passage->behind(state, share);
        start_from(std::move(state));
    }

    const Evaluation& evaluate(const ConfigKey& key, const std::vector<int32_t>* res) {
        MemoKey mk{key, res ? *res : std::vector<int32_t>{}};
        // The initial candidate needs no hash table. Keep its reference stable across pivots.
        if (first_ && first_->first == mk) return first_->second;
        if (auto it = memo_.find(mk); it != memo_.end()) return it->second;
        Evaluation ev;
        auto save = [&]() -> const Evaluation& {
            if (!first_) return first_.emplace(std::move(mk), std::move(ev)).second;
            return memo_.emplace(std::move(mk), std::move(ev)).first->second;
        };
        ev.a = p_.cache->lookup_candidate(key);
        if (!ev.a) {
            ev.status = ST_SINGULAR;
            ev.zc.assign(z_, z_ + net_.N);
            return save();
        }
        ev.status = ST_OK;
        ev.zc.assign(z_, z_ + net_.N);
        std::vector<std::pair<int32_t, double>> charges, fluxes;
        bool has_impulse = false;
        const bool projected = ev.projected = constraints_violated(*ev.a, z_);
        if (projected) {
            const std::vector<double> move = constraint_correction(*ev.a, z_);
            for (size_t i = 0; i < move.size(); ++i) ev.zc[i] += move[i];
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
        if (p_.passage) {
            ev.behind = (*p_.passage)(*ev.a, projected ? PairState(ev.zc.data(), net_.N) : pair(), wide_);
            held_ = held_ || ev.behind.held;
        }
        if (net_.nd > 0) {
            const Passage* passage = ev.behind.passage.get();
            const Alg& judged = passage ? *passage->slow : *ev.a;
            const Behind* floors = passage ? &ev.behind : nullptr;
            if (p_.precise_z && !projected) {
                const auto rows = passage ? PreciseRows{passage->generator, passage->output} : p_.cache->precise_rows(*ev.a);
                physical_verdicts(p_, key, *rows.first, *rows.second, floors, res, ev);
                if (p_.banded_pairs && !p_.banded_pairs->empty()) {
                    // these pairs keep the banded verdicts of the binary64 state
                    std::vector<int32_t> sign, level;
                    std::vector<double> exit;
                    pair_verdicts(net_, judged, p_.viq, p_.time_tol, ev.zc.data(), key,
                                  res && !res->empty() ? res->data() : nullptr, sign, level, exit, nullptr, nullptr, floors);
                    for (int32_t j : *p_.banded_pairs) {
                        ev.sign[j] = sign[j];
                        ev.level[j] = level[j];
                        ev.exit[j] = exit[j];
                    }
                }
            } else {
                // a stiff candidate at a crossing on tables from the exact stamps: its Lie fields in pair arithmetic
                const auto generator = !p_.field_z || projected ? nullptr
                                       : passage                ? passage->generator
                                                                : p_.cache->field_generator(*ev.a);
                pair_verdicts(net_, judged, p_.viq, p_.time_tol, ev.zc.data(), key,
                              res && !res->empty() ? res->data() : nullptr, ev.sign, ev.level, ev.exit,
                              generator.get(), generator ? p_.field_z : nullptr, floors);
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
        return save();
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
            for (int32_t j = 0; j < nd; ++j) {
                if (ev.sign[j] != 0) st.max_level = std::max<int64_t>(st.max_level, ev.level[j]);
            }
            const auto [r, share] = next_switch(key, ev);
            if (r < 0) {
                *out_ev = &ev;
                return key;
            }
            auto it = seen.find(key);
            if (it != seen.end()) throw cycle_from(it->second);
            seen.emplace(key, trail.size());
            if (static_cast<int32_t>(seen.size()) > budget) throw cycle_from(0);
            follow(ev, share);                                     // the evaluations before it are gone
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
    std::optional<PairState>& reached_;                            // the state the pivots have moved to, that z_ reads then
    std::optional<PairState> standing_;                            // the one another solve handed over
    const double* const given_z_;                                  // the state that stands without it, as the caller gave it
    const PairState *const given_precise_, *const given_field_;
    bool moved_ = false;                                           // the pivots have moved the state
    bool wide_ = false, held_ = false;                             // python: InstantProblem.wide, held
    std::optional<std::pair<MemoKey, Evaluation>> first_;
    std::unordered_map<MemoKey, Evaluation, MemoKeyHash> memo_;
};

} // namespace

void pair_verdicts(const CompiledNet& net, const Alg& alg, const double* viq, double time_tol, const double* z,
                   const ConfigKey& key, const int32_t* resolution, std::vector<int32_t>& sign,
                   std::vector<int32_t>& level, std::vector<double>& exit_out, const PairOperator* field_M,
                   const PairState* field_z, const Behind* floors) {
    const int32_t nd = net.nd, nsw = net.nsw, n = net.n, N = net.N;
    sign.assign(nd, 0);
    level.assign(nd, 0);
    exit_out.assign(nd, INF);
    if (nd == 0) return;
    const auto& bl = BlasLapack::instance();
    std::vector<double> f;
    // the pair Lie field (field_M, field_z): f_k = M^k z with every product in pair arithmetic, the state part only
    // after the first (the inputs are constant)
    PairState field;
    if (field_M && field_z) {
        field = PairState(n);
        pair_apply(*field_M, n, N, field_z->hi.data(), field_z->lo.data(), field.hi.data(), field.lo.data());
        f = field.hi;
    } else {
        f = flow_rate(alg, z);
    }
    const double sv0 = viq ? viq[0] : 0.0;
    const double sv1 = viq ? viq[1] : 0.0;
    const double capi = viq ? 1e-6 * sv1 : 0.0;
    const double capv = viq ? 1e-6 * sv0 : 0.0;
    const double fl_q = viq ? CIRCUIT_SCALE_FLOOR * viq[2] : 0.0;
    const double arith = LCP_ARITH_FACTOR * static_cast<double>(N) * MACHINE_EPSILON;
    // A zero sign denotes an unresolved pair until the Lie derivative sequence ends.
    std::vector<double> room;
    bool any_tied = false;
    for (int32_t j = 0; j < nd; ++j) {
        const bool on = key[nsw + j] != 0;
        if (on && net.d_xq[j] >= 0 && z[net.d_xq[j]] > fl_q) {
            sign[j] = 1;
            continue;
        }
        const double* y = on ? alg.Ydi.row(j) : alg.Ydv.row(j);
        const double* ya = on ? alg.Ydi_abs.row(j) : alg.Ydv_abs.row(j);
        double y0 = dot_n(N, y, z);
        if (!on) y0 = -y0;
        const double fl_i = floors ? floors->current[j] : CIRCUIT_SCALE_FLOOR * sv1;
        const double fl_v = floors ? floors->voltage[j] : CIRCUIT_SCALE_FLOOR * sv0;
        double b0;
        if (resolution && resolution[j] == RES_EXACT) {
            b0 = arith * abs_dot_n(N, ya, z);
        } else {
            const double dvd = dot_n(n, alg.Ydv.row(j), f.data());
            const double tv = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, alg.Ydv_abs.row(j), z) + fl_v;
            const double bv = tv + std::min(std::abs(dvd) * time_tol, capv);
            if (on) {
                const double ti = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, ya, z) + fl_i;
                const double did = dot_n(n, y, f.data());
                b0 = std::max(ti + std::min(std::abs(did) * time_tol, capi), bv * alg.d_sens[j]);
            } else {
                b0 = bv;
            }
        }
        if (y0 > b0) {
            sign[j] = 1;
        } else if (y0 < -b0) {
            sign[j] = -1;
        } else {
            if (!any_tied) room.resize(nd);
            room[j] = std::max(y0 + b0, 0.0);
            any_tied = true;
        }
    }
    int32_t k = 1;
    std::vector<double> fk = std::move(f), fn;
    while (any_tied && k <= N) {
        any_tied = false;
        for (int32_t j = 0; j < nd; ++j) {
            if (sign[j] != 0) continue;
            const bool on = key[nsw + j] != 0;
            const double* c = on ? alg.Ydi.row(j) : alg.Ydv.row(j);
            const double* ca = on ? alg.Ydi_abs.row(j) : alg.Ydv_abs.row(j);
            double yk = dot_n(n, c, fk.data());
            if (!on) yk = -yk;
            const double ak = abs_dot_n(n, ca, fk.data());
            const double bk = (resolution && resolution[j] == RES_EXACT) ? arith * ak
                                                                            : RESOLUTION_RELATIVE_TOLERANCE * ak;
            if (yk > bk) {
                sign[j] = 1;
                level[j] = k;
            } else if (yk < -bk) {
                sign[j] = -1;
                level[j] = k;
                double fact = 1.0;
                for (int32_t q = 2; q <= k; ++q) fact *= q;
                const double e = std::pow(fact * room[j] / -yk, 1.0 / k);
                exit_out[j] = std::isfinite(e) ? e : INF;
            } else {
                any_tied = true;
            }
        }
        if (!any_tied) break;
        if (!field.empty()) {
            PairState next(n);
            pair_apply(*field_M, n, n, field.hi.data(), field.lo.data(), next.hi.data(), next.lo.data());
            field = std::move(next);
            fn = field.hi;
        } else if (n > 0) {
            fn.resize(n);
            bl.gemv(false, n, n, 1.0, alg.A.ptr(), fk.data(), 0.0, fn.data());
        }
        fk.swap(fn);
        ++k;
    }
    for (int32_t j = 0; j < nd; ++j) {
        if (sign[j] == 0) level[j] = k;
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
            double err = (4.0 * static_cast<double>(N) * MACHINE_EPSILON) * abs_dot_n(N, deriv.data(), z);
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

ConfigKey solve_instant(InstantProblem& problem, const double* z, const ConfigKey& start_key, std::optional<PairState>& reached) {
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
    Solver solver(p, z, reached);
    Solver::Found found;
    if (p.passage) {
        try {
            found.key = solver.criss_cross(key, std::vector<int32_t>(nd, RES_INSTANT), &found.ev);
            if (!solver.firm(found.key, *found.ev)) found.ev = nullptr;
        } catch (const Cycle&) {
            found.ev = nullptr;
        }
        if (!found.ev && solver.held()) {
            // the state as it stands gives no answer, or one that takes its transients for passed: behind them
            solver.back_to_standing(true);
            try {
                found = solver.decide(key);
                if (found.ev->status != ST_OK) found.ev = nullptr;
            } catch (const PwlException& e) {
                if (e.info.status != PWL_ERR_CONSISTENCY && e.info.status != PWL_ERR_SINGULAR) throw;
                found.ev = nullptr;
            }
        }
        if (!found.ev) solver.back_to_standing(false);
    }
    if (!found.ev) found = solver.decide(key);
    const auto& [k, ev] = found;
    if (p.active && nd > 0) solver.check_unique(k, *ev);
    if (p.allow_jump && ev->a && k != key && constraints_violated(*ev->a, z)) ++st.jumps;
    if (ev->a) solver.follow(*ev, 1.0, true);
    return k;
}

} // namespace pwlsim
