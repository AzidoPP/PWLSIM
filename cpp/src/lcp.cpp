// The configuration at an instant: one complementarity solver; lcp.hpp states the formulation.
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
    // the verdicts of the pairs: +1 consistent, -1 violated, 0 resting on its threshold; the level that decided
    std::vector<int32_t> sign, level;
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

// Two readings give the pairs of a configuration level by level: the values y^(k) = c M^k z of their basic variables, their bands,
// and whether a violation counts as resting all the same.  judge decides the pairs `open` on one of them: a conducting diode with
// stored charge is consistent, every other pair takes the sign of its first value outside its band; one without any rests on
// its threshold (sign 0)
struct Reading {
    double value = 0.0, band = 0.0;
};

template <class PairReading>
void judge(const CompiledNet& net, const ConfigKey& key, const double* viq, const double* z, PairReading& reading,
           std::vector<int32_t> open, Evaluation& ev) {
    std::erase_if(open, [&](int32_t j) {
        const bool recovering = key[net.nsw + j] && net.d_xq[j] >= 0 && z[net.d_xq[j]] > CIRCUIT_SCALE_FLOOR * viq[2];
        if (recovering) ev.sign[j] = 1;
        return recovering;
    });
    for (int32_t level = 0;; ++level) {
        std::erase_if(open, [&](int32_t j) {
            const Reading y = reading.at(j);
            if (!(std::abs(y.value) > y.band)) return false;
            ev.sign[j] = y.value > 0.0 ? 1 : reading.rests(j, y.value) ? 0 : -1;
            ev.level[j] = level;
            return true;
        });
        if (open.empty() || level == net.N) return;
        reading.advance();
    }
}

// The pairs of configuration a at the binary64 state z.  Bands: level 0 InstantBands, at the resolution 'exact' the arithmetic
// bound; levels >= 1 the rounding band (or the arithmetic bound).  generator, state: the derivatives M^k z in pair arithmetic on
// the unrounded state with the generator from the exact stamps, in place of the binary64 one on z
class Binary64Reading {
public:
    Binary64Reading(const CompiledNet& net, const Alg& a, const double* viq, double time_tol, const double* z,
                    const std::vector<int32_t>& resolution, const Behind* floors = nullptr, const PairOperator* generator = nullptr,
                    const PairState* state = nullptr)
        : net_(net), a_(a), time_tol_(time_tol), z_(z), resolution_(resolution), generator_(generator),
          pair_(generator ? net.n : 0), pair_next_(generator ? net.n : 0),
          rate_(generator ? rate_on(*generator, *state) : flow_rate(a, z)), next_(rate_.size()), room_(net.nd),
          bands_(a, viq, time_tol, z, rate_, floors) {}

    Reading at(int32_t j) {
        const bool on = a_.key[net_.nsw + j] != 0, exact = resolved(j) == RES_EXACT;
        const double *row = (on ? a_.Ydi : a_.Ydv).row(j), *size = (on ? a_.Ydi_abs : a_.Ydv_abs).row(j);
        const int32_t count = level_ ? net_.n : net_.N;
        const double* x = level_ ? rate_.data() : z_;
        const double y = dot_n(count, row, x);
        Reading out{on ? y : -y, 0.0};
        if (exact || level_)
            out.band = (exact ? LCP_ARITH_FACTOR * net_.N * MACHINE_EPSILON : RESOLUTION_RELATIVE_TOLERANCE) * abs_dot_n(count, size, x);
        else
            out.band = on ? bands_.current(j) : bands_.voltage(j);
        if (!level_) room_[j] = std::max(out.value + out.band, 0.0);
        return out;
    }

    // a violation at a derivative, of a pair at the resolution 'window', that needs longer to leave the band of the value
    bool rests(int32_t j, double value) const {
        if (!level_ || resolved(j) != RES_WINDOW) return false;
        double factorial = 1.0;
        for (int32_t q = 2; q <= level_; ++q) factorial *= q;
        const double leaves = std::pow(factorial * room_[j] / -value, 1.0 / level_);
        return !std::isfinite(leaves) || leaves >= LCP_WINDOW_FACTOR * time_tol_;
    }

    void advance() {
        if (level_++ == 0) return;                                  // the first derivative stands
        const int32_t n = net_.n;
        if (generator_) {
            pair_apply(*generator_, n, n, pair_.hi.data(), pair_.lo.data(), pair_next_.hi.data(), pair_next_.lo.data());
            std::swap(pair_, pair_next_);
            std::copy(pair_.hi.begin(), pair_.hi.end(), rate_.begin());
        } else if (n > 0) {
            BlasLapack::instance().gemv(false, n, n, 1.0, a_.A.ptr(), rate_.data(), 0.0, next_.data());
            rate_.swap(next_);
        }
    }

private:
    std::vector<double> rate_on(const PairOperator& generator, const PairState& state) {
        pair_apply(generator, net_.n, net_.N, state.hi.data(), state.lo.data(), pair_.hi.data(), pair_.lo.data());
        return pair_.hi;
    }
    int32_t resolved(int32_t j) const { return resolution_.empty() ? RES_INSTANT : resolution_[j]; }
    const CompiledNet& net_;
    const Alg& a_;
    double time_tol_;
    const double* z_;
    const std::vector<int32_t>& resolution_;
    const PairOperator* generator_;
    PairState pair_, pair_next_;                     // M^level z (level >= 1) in pair arithmetic, with a generator
    std::vector<double> rate_, next_;                // M^level z (level >= 1)
    std::vector<double> room_;                       // the distance of the values from the far side of their bands
    InstantBands bands_;
    int32_t level_ = 0;
};

// The pairs of the configuration `key` at an unrounded state, through its rows from the exact stamps.  Bands: level k
// 4 N PAIR_UNIT (k + 1) |row| |M|^k envelope(z) (the pair state carries a few units of PAIR_UNIT of its largest energy-coordinate
// component in every component, every product adds PAIR_UNIT per term); level 0 at a located crossing also the time resolution of
// the instant as for the binary64 state: a pair that reaches its threshold within the timing tolerance of the crossing is decided
// at it by its derivatives (none at a scheduled instant, whose time is exact, and for a pair at the resolution 'exact' or
// 'window', whose crossing is a separate instant); behind transients also what they leave (behind).  A root (a pair whose guard
// located the crossing), read through a candidate's own rows, is at its threshold to LCP_ARITH_FACTOR N eps of its scale (the
// binary64 evaluation bound of the guard rows the location used)
class UnroundedReading {
public:
    // root_levels: the levels at which a root is on its threshold; contact: a pair on its threshold exactly (-1: none)
    UnroundedReading(const CompiledNet& net, const ConfigKey& key, const PreciseRows& rows, const PairState& z, const double* viq,
                     double time_tol, const std::vector<int32_t>& resolution, const Behind* behind, const std::vector<int32_t>& roots,
                     int32_t root_levels, int32_t contact)
        : net_(net), key_(key), generator_(*rows.first), viq_(viq), time_tol_(time_tol), resolution_(resolution), behind_(behind),
          roots_(roots), root_levels_(root_levels), contact_(contact), rows_(net.nd, net.N), z_(z), next_(net.N), size_(net.N),
          next_size_(net.N) {
        const PairMatrix& Y = *rows.second;
        for (int32_t j = 0; j < net.nd; ++j) {
            const int32_t sw = net.nsw + j;
            const bool on = key[sw] != 0;
            const int32_t r = on ? net.swl_irow[sw] : net.swl_vrow[sw];
            for (int32_t i = 0; i < net.N; ++i) {
                rows_.hi(j, i) = on ? Y.hi(r, i) : -Y.hi(r, i);
                rows_.lo(j, i) = on ? Y.lo(r, i) : -Y.lo(r, i);
            }
            if (!on) pair_accumulate(rows_.hi(j, net.n + net.ic), rows_.lo(j, net.n + net.ic), net.d_vf[j], 0.0);
        }
        pair_envelope(net, z.hi.data(), size_.data());
        differentiate();
    }

    Reading at(int32_t j) const {
        if (level_ == 0 && j == contact_) return {0.0, INF};
        const bool root = level_ < root_levels_ && std::find(roots_.begin(), roots_.end(), j) != roots_.end();
        double scale = 0.0;
        for (int32_t i = 0; i < net_.N; ++i) scale += std::abs(rows_.hi(j, i)) * size_[i];
        Reading out{value(j, z_), (root ? LCP_ARITH_FACTOR * net_.N * MACHINE_EPSILON : 4.0 * net_.N * PAIR_UNIT * (level_ + 1)) * scale};
        if (level_ == 0) {
            const bool on = key_[net_.nsw + j] != 0;
            if (resolution_.empty() || resolution_[j] == RES_INSTANT)
                out.band += std::min(std::abs(value(j, next_)) * time_tol_, INSTANT_BAND_CAP * viq_[on]);
            if (behind_) out.band += (on ? behind_->current : behind_->voltage)[j];
        }
        return out;
    }

    bool rests(int32_t, double) const { return false; }

    void advance() {
        if (level_++ > 0) differentiate();
        std::swap(z_, next_);
        std::swap(size_, next_size_);
    }

private:
    double value(int32_t j, const PairState& z) const {
        double high, low;
        pair_dot(rows_.hi.row(j), rows_.lo.row(j), z.hi.data(), z.lo.data(), net_.N, high, low);
        return high;
    }
    // next = M z, with its envelope |M| size
    void differentiate() {
        const int32_t n = net_.n, N = net_.N;
        const Matrix& M = generator_.rows.hi;
        pair_apply(generator_, n, N, z_.hi.data(), z_.lo.data(), next_.hi.data(), next_.lo.data());
        std::fill(next_.hi.begin() + n, next_.hi.end(), 0.0);
        std::fill(next_.lo.begin() + n, next_.lo.end(), 0.0);
        std::fill(next_size_.begin(), next_size_.end(), 0.0);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < N; ++j) next_size_[i] += std::abs(M(i, j)) * size_[j];
    }
    const CompiledNet& net_;
    const ConfigKey& key_;
    const PairOperator& generator_;
    const double* viq_;
    double time_tol_;
    const std::vector<int32_t>& resolution_;
    const Behind* behind_;
    const std::vector<int32_t>& roots_;
    int32_t root_levels_, contact_;
    int32_t level_ = 0;
    PairMatrix rows_;                         // the basic variables of the pairs over z
    PairState z_, next_;                      // M^level z and M^(level + 1) z
    std::vector<double> size_, next_size_;    // their componentwise bounds
};

class Solver {
public:
    Solver(const InstantProblem& p, const double* z, std::optional<PairState>& reached)
        : p_(p), net_(p.net), z_(z), unrounded_(p.unrounded.z), roots_(&p.unrounded.roots), reached_(reached), given_z_(z) {
        if (reached_) {
            standing_ = *reached_;
            start_from(*standing_);
        }
        moved_ = false;
    }

    // at the state that stood, judged behind its transients widely or not
    void back_to_standing(bool wide) {
        if (!moved_ && wide == wide_) return;
        wide_ = wide;
        if (standing_) {
            start_from(*standing_);
        } else {
            reached_.reset();
            z_ = given_z_;
            unrounded_ = p_.unrounded.z;
            first_.reset();
            memo_.clear();
        }
        moved_ = false;
    }

    // whether a configuration evaluated is judged behind its transients only where widely
    bool held() const noexcept { return held_; }

    struct Found {
        ConfigKey key;
        const Evaluation* ev = nullptr;
    };
    // the criss-cross pivoting from key, under the resolutions in turn while it cycles, each from the state as it stood; the
    // search after the last one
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
                        p_.cache.lookup(cyc.singular);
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
                if (stage == RES_INSTANT) ++p_.stats.exact;
                else ++p_.stats.window;
                for (int32_t j : cyc.pairs) resolution[j] = stage + 1;
            }
        }
    }

    // the state as a pair state
    PairState pair() const {
        return unrounded_ ? *unrounded_ : PairState(z_, net_.N);
    }

    // the solver goes on from a pair state
    void start_from(PairState state) {
        reached_ = std::move(state);
        moved_ = true;
        z_ = reached_->hi.data();
        unrounded_ = &*reached_;
        first_.reset();
        memo_.clear();
    }

    // whether the configuration found at the state as it stands is consistent there by the values of its pairs
    bool firm(const ConfigKey& key, const Evaluation& ev) {
        if (!ev.behind.held) return true;
        const std::vector<int32_t> exact(net_.nd, RES_EXACT);
        std::vector<int32_t> all(net_.nd);
        std::iota(all.begin(), all.end(), 0);
        const auto* roots = std::exchange(roots_, &all);
        const std::vector<int32_t>& sign = evaluate(key, exact).sign;
        roots_ = roots;
        return std::none_of(sign.begin(), sign.end(), [](int32_t s) { return s < 0; });
    }

    // the violated pair that switches first, and the share of the transients that have passed then; -1: no pair is violated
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

    // the state goes the way of the configuration of an evaluation
    void follow(const Evaluation& ev, double share = 1.0, bool last = false) {
        if (!reached_ && !ev.behind.passage && (last || !ev.projected)) return;
        const Alg& a = *ev.a;
        PairState state = pair();
        if (a.cons.any() && (p_.jump_ok(a, z_) || (last && p_.allow_jump))) {
            pair_project(a.onto, state);
        }
        if (ev.behind.passage) state = ev.behind.passage->behind(state, share);
        start_from(std::move(state));
    }

    // resolution: per pair RES_INSTANT / RES_EXACT / RES_WINDOW; empty: RES_INSTANT
    const Evaluation& evaluate(const ConfigKey& key, const std::vector<int32_t>& resolution) {
        MemoKey mk{key, resolution};
        // The initial candidate needs no hash table. Keep its reference stable across pivots.
        if (first_ && first_->first == mk) return first_->second;
        if (auto it = memo_.find(mk); it != memo_.end()) return it->second;
        Evaluation ev;
        auto save = [&]() -> const Evaluation& {
            if (!first_) return first_.emplace(std::move(mk), std::move(ev)).second;
            return memo_.emplace(std::move(mk), std::move(ev)).first->second;
        };
        ev.a = p_.cache.lookup_candidate(key);
        ev.zc.assign(z_, z_ + net_.N);
        if (!ev.a) return save();
        ev.status = ST_OK;
        std::vector<std::pair<int32_t, double>> charges, fluxes;
        ev.projected = constraints_violated(*ev.a, z_);
        if (ev.projected) {
            const std::vector<double> move = constraint_correction(*ev.a, z_);
            for (size_t i = 0; i < move.size(); ++i) ev.zc[i] += move[i];
            if (!p_.jump_ok(*ev.a, z_)) {
                // a jump beyond the allowance: decided here at a run start / source step (impulses in the conducting
                // direction), not admissible during a run (ST_JUMP, its verdicts with the impulses: the jump an instant
                // needs, reported by the projection)
                impulse_charges(net_, key, z_, ev.zc.data(), charges);
                impulse_fluxes(net_, key, z_, ev.zc.data(), fluxes);
                if (!p_.allow_jump) ev.status = ST_JUMP;
            }
        }
        if (p_.passage) {
            ev.behind = p_.passage(*ev.a, ev.projected ? PairState(ev.zc.data(), net_.N) : pair(), wide_);
            held_ = held_ || ev.behind.held;
        }
        ev.sign.assign(net_.nd, 0);
        ev.level.assign(net_.nd, 0);
        read_pairs(key, mk.res, ev);
        // level -1: charge impulses forward through conducting ideal pairs, flux impulses reverse across
        // blocking ones; each kind relative to its total
        for (const auto* impulses : {&charges, &fluxes}) {
            const double orient = impulses == &charges ? 1.0 : -1.0;
            double total = 0.0;
            for (const auto& [j, q] : *impulses) total += std::abs(q);
            for (const auto& [j, q] : *impulses) {
                if (std::abs(q) > RESOLUTION_RELATIVE_TOLERANCE * total) {
                    ev.sign[j] = orient * q > 0.0 ? 1 : -1;
                    ev.level[j] = -1;
                }
            }
        }
        return save();
    }

    // the signs of the pairs of an evaluation: on the unrounded state where that is what its instant reads and the constraints of
    // the configuration hold at it, else, and for the banded pairs, on the binary64 state
    void read_pairs(const ConfigKey& key, const std::vector<int32_t>& resolution, Evaluation& ev) {
        const UnroundedState& given = p_.unrounded;
        const Passage* passage = ev.behind.passage.get();
        const Behind* behind = passage ? &ev.behind : nullptr;
        std::vector<int32_t> open(net_.nd);
        std::iota(open.begin(), open.end(), 0);
        if (given.use != UnroundedState::Rates && !ev.projected) {
            std::erase_if(open, [&](int32_t j) { return std::find(given.banded.begin(), given.banded.end(), j) != given.banded.end(); });
            const auto rows = passage ? PreciseRows{passage->generator, passage->output} : p_.cache.precise_rows(*ev.a);
            // behind transients the guard that located the crossing is not on zero any more (a diode of small resistance between
            // two capacitors carries their charging current then), and the slow motion lags by up to the time resolution
            static const std::vector<int32_t> none;
            const auto [levels, contact] = passage ? std::pair{0, -1} : threshold(key, *ev.a);
            UnroundedReading reading(net_, key, rows, *unrounded_, p_.viq, passage || given.use == UnroundedState::Crossing ? p_.time_tol : 0.0,
                                     resolution, behind, passage ? none : *roots_, levels, contact);
            judge(net_, key, p_.viq, unrounded_->hi.data(), reading, std::move(open), ev);
            open = given.banded;
        }
        if (open.empty()) return;
        // a stiff candidate at a crossing on tables from the exact stamps: its derivatives in pair arithmetic
        const bool rates = unrounded_ && given.use == UnroundedState::Rates && !ev.projected;
        const auto generator = !rates ? nullptr : passage ? passage->generator : p_.cache.field_generator(*ev.a);
        Binary64Reading reading(net_, passage ? *passage->slow : *ev.a, p_.viq, p_.time_tol, ev.zc.data(), resolution, behind,
                                generator.get(), unrounded_);
        judge(net_, key, p_.viq, ev.zc.data(), reading, std::move(open), ev);
    }

    // where the pairs that located a crossing stand in configuration a: the levels at which a root is on its threshold, and the pair
    // that is on it exactly (-1: none).
    // A diode that interrupts a winding, or closes a loop of capacitors, adds a constraint to those of the configuration left:
    // its voltage (its current) jumps at the crossing and is judged by its value.  One that releases a winding takes one away:
    // its current leaves zero at the rate (v - vf) / L, on zero as v - vf is
    std::pair<int32_t, int32_t> threshold(const ConfigKey& key, const Alg& a) const {
        const Alg* left = p_.unrounded.left;
        if (!left) return {1, -1};
        auto constraints = [](const Alg& of) { return of.cons.any() ? of.cons.x.rows : 0; };
        const int32_t added = constraints(a) - constraints(*left);
        if (added < 0) return {2, -1};
        if (added > 0 || roots_->size() != 1) return {1, -1};
        // At zero current the conducting law gives v = vf. The blocking law shares that point for zero vf or infinite
        // blocking resistance.
        const int32_t diode = roots_->front();
        const bool shared = net_.d_vf[diode] == 0.0 || std::isinf(net_.d_roff[diode]);
        return {1, key == left->key || (shared && key == flip(left->key, net_.nsw, {diode})) ? diode : -1};
    }

    int32_t status(const ConfigKey& key) { return evaluate(key, {}).status; }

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
        InstantStats& st = p_.stats;
        ConfigKey key = start;
        std::unordered_map<ConfigKey, size_t, ConfigKeyHash> seen;
        std::vector<int32_t> trail;
        const int32_t budget = lcp_pivot_budget(nd);
        int32_t cq_moves = 0;
        std::unordered_map<ConfigKey, int32_t, ConfigKeyHash> mode_seen;
        bool any_res = std::any_of(resolution.begin(), resolution.end(), [](int32_t v) { return v != 0; });
        const std::vector<int32_t> res = any_res ? resolution : std::vector<int32_t>();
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
                    // no pair state within two pivots makes it regular: the configurations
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
                        p_.cache.lookup(key);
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
                try {
                    p_.cache.lookup(flip(key, nsw, {r}));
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

    // last stage: the configurations of the cycling pairs, then of all pairs (at most
    // LCP_SEARCH_PAIRS), in the order of fewest changes from the starting key; the first one whose own verdicts show no
    // violated pair (resolution reached, then every searched pair at 'window') and no pending charge-segment departure;
    // when none is admissible, the first one that needs a state jump during the run and is consistent at its projected
    // state (the run's strict projection reports that required jump)
    bool search(const ConfigKey& start, const std::vector<int32_t>& pairs, const std::vector<int32_t>& resolution,
                ConfigKey& out, const Evaluation** out_ev) {
        const int32_t nd = net_.nd;
        ++p_.stats.searched;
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
                        const Evaluation& ev = evaluate(cand, any_res ? res : std::vector<int32_t>());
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
        // no configuration consistent without a jump and none needing one with consistent verdicts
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
                    const Evaluation& ev = evaluate(cand, {});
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
        for (int32_t j = 0; j < nd; ++j) {
            // certificate: d_self = -1 / (R_mode + R_th) < 0 and R_other + R_th >= 0
            bool certified = false;
            if (!ev.a->d_self.empty() && ev.sign[j] != 0 && ev.a->d_self[j] < 0.0) {
                const bool on = key[nsw + j] != 0;
                const double r_mode = on ? net_.d_ron[j] : net_.d_roff[j];
                const double r_other = on ? net_.d_roff[j] : net_.d_ron[j];
                certified = !std::isfinite(r_other) || r_other + (-1.0 / ev.a->d_self[j] - r_mode) >= 0.0;
            }
            if (certified) continue;
            ConfigKey cand = flip(key, nsw, {j});
            const Evaluation& eb = evaluate(cand, {});
            if (eb.status != ST_OK) continue;
            bool viol = false;
            for (int32_t s : eb.sign) if (s < 0) { viol = true; break; }
            if (viol) continue;
            ++p_.stats.checks;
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
    const InstantProblem& p_;
    const CompiledNet& net_;
    const double* z_;
    const PairState* unrounded_;                                   // the state z_ is the binary64 value of (null: not known)
    const std::vector<int32_t>* roots_;                            // the pairs whose guards located the crossing
    std::optional<PairState>& reached_;                            // the state the pivots have moved to, that z_ reads then
    std::optional<PairState> standing_;                            // the one another solve handed over
    const double* const given_z_;                                  // the state that stands without it, as the caller gave it
    bool moved_ = false;                                           // the pivots have moved the state
    bool wide_ = false, held_ = false;                            // what back_to_standing was given; held: held()
    std::optional<std::pair<MemoKey, Evaluation>> first_;
    std::unordered_map<MemoKey, Evaluation, MemoKeyHash> memo_;
};

} // namespace

double InstantBands::band(const Matrix& row, const Matrix& size, int32_t j, double floor, double scale) const {
    const double rounding = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(size.cols, size.row(j), z_) + floor;
    return rounding + std::min(std::abs(dot_n(a_.A.rows, row.row(j), rate_.data())) * time_tol_, INSTANT_BAND_CAP * scale);
}

double InstantBands::voltage(int32_t j) const {
    return band(a_.Ydv, a_.Ydv_abs, j, floors_ ? floors_->voltage[j] : CIRCUIT_SCALE_FLOOR * viq_[0], viq_[0]);
}

double InstantBands::current(int32_t j) const {
    return std::max(band(a_.Ydi, a_.Ydi_abs, j, floors_ ? floors_->current[j] : CIRCUIT_SCALE_FLOOR * viq_[1], viq_[1]),
                    voltage(j) * a_.d_sens[j]);
}

std::vector<int32_t> violated_pairs(const CompiledNet& net, const Alg& a, const double* viq, double time_tol, const double* z) {
    Evaluation ev;
    ev.sign.assign(net.nd, 0);
    ev.level.assign(net.nd, 0);
    std::vector<int32_t> all(net.nd), out;
    std::iota(all.begin(), all.end(), 0);
    const std::vector<int32_t> resolution;
    Binary64Reading reading(net, a, viq, time_tol, z, resolution);
    judge(net, a.key, viq, z, reading, all, ev);
    std::copy_if(all.begin(), all.end(), std::back_inserter(out), [&](int32_t j) { return ev.sign[j] < 0; });
    return out;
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
    const double norm = alg.norm;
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

ConfigKey solve_instant(const InstantProblem& p, const double* z, const ConfigKey& start_key, std::optional<PairState>& reached) {
    const CompiledNet& net = p.net;
    const int32_t nsw = net.nsw, nd = net.nd, ncq = net.ncq;
    ++p.stats.solves;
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
    if (net.active_elements && nd > 0) solver.check_unique(k, *ev);
    if (p.allow_jump && ev->a && k != key && constraints_violated(*ev->a, z)) ++p.stats.jumps;
    if (ev->a) solver.follow(*ev, 1.0, true);
    return k;
}

} // namespace pwlsim
