#include "pwlsim/events.hpp"
#include "pwlsim/precise_flow.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pwlsim {

namespace {

double polyval(const double* c, int32_t count, double u) {
    double v = c[count];
    for (int32_t k = count - 1; k >= 0; --k) v = v * u + c[k];
    return v;
}

double polyder(const double* c, int32_t count, double u) {
    double v = count * c[count];
    for (int32_t k = count - 1; k >= 1; --k) v = v * u + k * c[k];
    return count >= 1 ? v : 0.0;
}

double polyder2(const double* c, int32_t count, double u) {
    double v = 0.0;
    for (int32_t k = count; k >= 2; --k) v = v * u + double(k) * (k - 1) * c[k];
    return v;
}

// A tile of the Taylor level: the pair Taylor terms of its state and the guard
// polynomials in its unit time u, read at the points j / grid of the grid of level L inside it.
class TaylorTile {
public:
    TaylorTile(const PreciseFlow& flow, const PairState& left, int32_t level, int32_t L)
        : flow_(flow), terms_(flow.series(left, level)), bits_(L - level), grid_(int64_t{1} << (L - level)) {
        const int32_t nev = flow.guard_count(), K = count(), N = flow.size();
        scale_.assign(nev, 0.0);
        // pair rounding of the coefficients: the unit per product and sum over the size, per term, of the envelope of
        // each term (the pair states mix their components, pair_envelope)
        std::vector<double> envelope(N, 0.0), one(N);
        for (int32_t k = 0; k <= K; ++k) {
            flow.envelope(terms_[k].hi.data(), one.data());
            for (int32_t c = 0; c < N; ++c) envelope[c] += one[c];
        }
        flow.observe_terms(terms_, hi_, lo_);
        for (int32_t i = 0; i < nev; ++i) {
            double spread = 0.0;
            for (int32_t c = 0; c < N; ++c) spread += flow.guard_abs()(i, c) * envelope[c];
            scale_[i] = (K + 1) * N * PAIR_UNIT * spread;
        }
    }

    int32_t count() const { return static_cast<int32_t>(terms_.size()) - 1; }
    int64_t grid() const { return grid_; }

    PairState state(int64_t j) const { return flow_.combine(terms_, std::ldexp(static_cast<double>(j), -bits_)); }

    // the grid point before the first minimum of the polynomial of guard i below `level`, up to the grid point `limit`; -1: none
    int64_t minimum(int32_t i, int64_t limit, double level) const {
        constexpr int32_t P = 16;
        const double* c = hi_.row(i);
        const int32_t K = count();
        const double end = std::ldexp(static_cast<double>(limit), -bits_);
        for (int32_t p = 0; p < P; ++p) {
            double a = end * p / P, b = end * (p + 1) / P;
            if (!(polyder(c, K, a) < 0.0 && polyder(c, K, b) > 0.0)) continue;
            for (int32_t it = 0; it < 53; ++it) {
                const double u = 0.5 * (a + b);
                (polyder(c, K, u) < 0.0 ? a : b) = u;
            }
            if (polyval(c, K, a) < level) return static_cast<int64_t>(std::ldexp(a, bits_));
        }
        return -1;
    }

    // the first grid point j (1 .. grid) at which crossed_at(j) holds, searched where the polynomials of the guards
    // rows can reach their targets; -1 where the bounds exclude every crossing
    template <class Crossed>
    int64_t first_crossing(const std::vector<int32_t>& rows, const std::vector<double>& target, Crossed crossed_at) {
        const int32_t K = count();
        const int32_t r = static_cast<int32_t>(rows.size());
        c_.resize(r, K + 1);
        error_.assign(r, 0.0);
        curvature_.assign(r, 0.0);
        goal_.assign(r, 0.0);
        for (int32_t a = 0; a < r; ++a) {
            const int32_t i = rows[a];
            double absolute = 0.0, low = 0.0;
            for (int32_t k = 0; k <= K; ++k) {
                c_(a, k) = hi_(i, k);
                absolute += std::abs(hi_(i, k));
                low += std::abs(lo_(i, k));
                curvature_[a] += double(k) * (k - 1) * std::abs(hi_(i, k));
            }
            // binary64 evaluation of a polynomial value (Horner, K + 1 terms), the low words left out, the pair
            // rounding of the coefficients
            error_[a] = 4 * (K + 2) * MACHINE_EPSILON * absolute + low + scale_[i];
            goal_[a] = target[i];
        }
        std::vector<uint8_t> all(r, 1);
        return search(all, 0.0, 1.0, crossed_at);
    }

private:
    // the cells of [a, b] in time order: a cell where a polynomial of the rows in mask
    // can reach its target is searched in its own cells, down to a width of 2^-26 or to where those polynomials stay
    // within their evaluation error of the target; there the grid points are read after the most likely first
    // crossing (probe) and bisected.  At a cell width of 2^-26 the curvature term (width^2 / 8) |g''| is below
    // eps |g''| / 8, under the binary64 evaluation error itself: binary64 values cannot separate finer cells
    template <class Crossed>
    int64_t search(const std::vector<uint8_t>& mask, double a, double b, Crossed& crossed_at) const {
        const int32_t r = static_cast<int32_t>(mask.size()), K = count();
        constexpr int32_t P = 64;
        const double delta = (b - a) / P;
        std::vector<double> u(P + 1);
        for (int32_t p = 0; p <= P; ++p) u[p] = a + (b - a) * p / P;
        u[P] = b;
        std::vector<double> values(static_cast<size_t>(r) * (P + 1), 0.0);
        std::vector<uint8_t> flat(r, 0);
        for (int32_t q = 0; q < r; ++q) {
            if (!mask[q]) continue;
            bool within = true;
            for (int32_t p = 0; p <= P; ++p) {
                const double v = polyval(c_.row(q), K, u[p]);
                values[static_cast<size_t>(q) * (P + 1) + p] = v;
                within &= std::abs(v - goal_[q]) <= error_[q];
            }
            flat[q] = within;
        }
        for (int32_t p = 0; p < P; ++p) {
            std::vector<uint8_t> possible(r, 0);
            bool any = false, any_flat = false;
            for (int32_t q = 0; q < r; ++q) {
                if (!mask[q]) continue;
                const double* v = values.data() + static_cast<size_t>(q) * (P + 1);
                const double upper = std::max(v[p], v[p + 1]) + (delta * delta / 8) * curvature_[q] + error_[q];
                if (upper >= goal_[q]) {
                    possible[q] = 1;
                    any = true;
                    any_flat |= flat[q] != 0;
                }
            }
            if (!any) continue;
            const double x = u[p], y = u[p + 1];
            if (delta > 0x1p-26 && !any_flat) {
                const int64_t found = search(possible, x, y, crossed_at);
                if (found >= 0) return found;
                continue;
            }
            int64_t lo = static_cast<int64_t>(std::floor(std::ldexp(x, bits_)));
            int64_t hi = std::min(grid_, std::max(lo + 1, static_cast<int64_t>(std::ceil(std::ldexp(y, bits_)))));
            const int64_t probe = this->probe(possible, x, y);
            if (probe > lo && probe < hi && crossed_at(probe)) {
                hi = probe;
            } else if (crossed_at(hi)) {
                if (probe > lo && probe < hi) lo = probe;
            } else {
                continue;
            }
            while (hi - lo > 1) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (crossed_at(mid)) hi = mid;
                else lo = mid;
            }
            return hi;
        }
        return -1;
    }

    // the grid point inside [x, y] where a polynomial is most likely to have crossed first
    int64_t probe(const std::vector<uint8_t>& inside, double x, double y) const {
        const int32_t K = count();
        double best = std::numeric_limits<double>::infinity();
        for (int32_t q = 0; q < static_cast<int32_t>(inside.size()); ++q) {
            if (!inside[q]) continue;
            const double* c = c_.row(q);
            const double gx = polyval(c, K, x) - goal_[q], gy = polyval(c, K, y) - goal_[q];
            double u;
            bool stationary = false;
            if (gx < 0 && 0 <= gy) {
                u = x - gx * (y - x) / (gy - gx);
            } else if (polyder(c, K, x) > 0 && 0 > polyder(c, K, y)) {
                u = 0.5 * (x + y);
                stationary = true;
            } else {
                continue;
            }
            for (int32_t it = 0; it < 4; ++it) {
                const double f = stationary ? polyder(c, K, u) : polyval(c, K, u) - goal_[q];
                const double d = stationary ? polyder2(c, K, u) : polyder(c, K, u);
                if (d == 0) break;
                u = std::min(y, std::max(x, u - f / d));
            }
            best = std::min(best, u);
        }
        if (!std::isfinite(best)) return -1;
        return static_cast<int64_t>(std::ceil(std::ldexp(best, bits_)));
    }

    const PreciseFlow& flow_;
    std::vector<PairState> terms_;
    int32_t bits_;
    int64_t grid_;
    Matrix hi_, lo_, c_;
    std::vector<double> scale_, error_, curvature_, goal_;
};

} // namespace

// ---- the precise flow of a configuration

PreciseFlow::PreciseFlow(const CompiledNet& net, const Alg& alg, const Dyn& dyn,
                         const std::vector<TriggerDef>& triggers)
    : dyn_(dyn), n_(net.n), N_(net.N), guards_(alg.Cev.rows, net.N), slopes_(alg.Cev.rows, net.N), net_(net),
      guard_abs_(alg.Cev.rows, net.N), slope_abs_(alg.Cev.rows, net.N) {
    const auto& Y = *dyn.exact.output;
    const auto& M = dyn.exact.generator->rows;
    for (int32_t i = 0; i < guards_.rows(); ++i) {
        const int32_t kind = alg.ev_kind[i], el = alg.ev_el[i];
        double* gh = guards_.hi.row(i);
        double* gl = guards_.lo.row(i);
        std::copy_n(alg.Cev.row(i), N_, gh);
        if (kind == EV_TRIG) {
            const auto& trigger = triggers[el];
            std::fill_n(gh, N_, 0.0);
            gh[n_ + net.ic] = trigger.cnst;
            for (int32_t k = 0; k < static_cast<int32_t>(trigger.coef.size()); ++k) {
                if (trigger.coef[k] == 0) continue;
                for (int32_t c = 0; c < N_; ++c) {
                    double ph = Y.hi(k, c), pl = Y.lo(k, c);
                    pair_scale(ph, pl, trigger.coef[k]);
                    pair_accumulate(gh[c], gl[c], ph, pl);
                }
            }
            if (alg.ev_id[i].sign < 0)
                for (int32_t c = 0; c < N_; ++c) {
                    gh[c] = -gh[c];
                    gl[c] = -gl[c];
                }
        } else if (kind == EV_DON || kind == EV_DOFF || kind == EV_IRR) {
            const PairMatrix& pairs = *dyn.exact.pairs;               // the guard rises where the basic variable falls
            for (int32_t c = 0; c < N_; ++c) {
                gh[c] = -pairs.hi(el, c);
                gl[c] = -pairs.lo(el, c);
            }
        }
        for (int32_t c = 0; c < N_; ++c) {
            guard_abs_(i, c) = std::abs(gh[c]);
            // slope row: guard[:n] @ M[:n]
            double s = 0.0, e = 0.0;
            for (int32_t k = 0; k < n_; ++k) {
                if (gh[k] == 0.0 && gl[k] == 0.0) continue;
                const DD p = exact_product(gh[k], M.hi(k, c));
                const DD t = two_sum(s, p.hi);
                s = t.hi;
                e += t.lo + p.lo + (gh[k] * M.lo(k, c) + gl[k] * M.hi(k, c));
            }
            const DD r = two_sum(s, e);
            slopes_.hi(i, c) = r.hi;
            slopes_.lo(i, c) = r.lo;
            slope_abs_(i, c) = std::abs(r.hi);
        }
    }
    const int32_t nev = guards_.rows();
    PairMatrix stacked(2 * nev, N_);
    guard_abs_columns_.resize(N_, nev);
    slope_abs_columns_.resize(N_, nev);
    for (int32_t i = 0; i < nev; ++i) {
        std::copy_n(guards_.hi.row(i), N_, stacked.hi.row(i));
        std::copy_n(guards_.lo.row(i), N_, stacked.lo.row(i));
        std::copy_n(slopes_.hi.row(i), N_, stacked.hi.row(nev + i));
        std::copy_n(slopes_.lo.row(i), N_, stacked.lo.row(nev + i));
        for (int32_t c = 0; c < N_; ++c) {
            guard_abs_columns_(c, i) = guard_abs_(i, c);
            slope_abs_columns_(c, i) = slope_abs_(i, c);
        }
    }
    observer_ = PairOperator(std::move(stacked));
    roots_ = energy_roots(net);
}

const PreciseFlow& precise_flow_of(const CompiledNet& net, const Alg& alg, const Dyn& d,
                                   const std::vector<TriggerDef>& triggers) {
    std::lock_guard<std::mutex> lk(d.precise_mtx);
    if (!d.flow) {
        auto flow = std::make_shared<const PreciseFlow>(net, alg, d, triggers);
        // guard and slope rows (pairs), their absolute values, stacked with the transposes
        const int64_t rows = static_cast<int64_t>(flow->guard_count()) * flow->size();
        d.charge(static_cast<int64_t>(sizeof(double)) * 16 * rows);
        d.flow = std::move(flow);
    }
    return *d.flow;
}

void PreciseFlow::project(PairState& z) const { pair_project(*dyn_.precise_proj, z); }

PairState PreciseFlow::step(PairState z, int32_t level) const {
    pair_step(dyn_.precise_table(level), z);
    return z;
}

PairState PreciseFlow::advance(PairState z, const std::vector<int32_t>& levels) const {
    double fine = 0.0;
    for (int32_t level : levels) {
        if (level <= top()) z = step(std::move(z), level);
        else fine += std::ldexp(1.0, top() - level);
    }
    if (fine == 0.0) return z;
    return combine(series(z, top()), fine);
}

std::vector<PairState> PreciseFlow::series(const PairState& z, int32_t level) const {
    return pair_series(*dyn_.exact.generator, n_, std::ldexp(dyn_.h, -level), z, SERIES_TERMS);
}

double PreciseFlow::curvature(const PairState& z, int32_t guard) const {
    thread_local PairState rate;
    rate = PairState(N_);
    pair_apply(*dyn_.exact.generator, n_, N_, z.hi.data(), z.lo.data(), rate.hi.data(), rate.lo.data());
    return dot_n(n_, slopes_.hi.row(guard), rate.hi.data());
}

void PreciseFlow::envelope(const double* z, double* out) const { pair_envelope(roots_, n_, N_, z, out); }

PairState PreciseFlow::combine(const std::vector<PairState>& terms, double u) const {
    return pair_combine(terms, u);
}

// sum_c a(c, i) x[c] of the transposed absolute rows a (N x rows) for every row i, each sum in the order of c
static void absolute_rows(const Matrix& columns, const double* x, double* out) {
    const int32_t rows = columns.cols;
    std::fill_n(out, rows, 0.0);
    for (int32_t c = 0; c < columns.rows; ++c) {
        const double* a = columns.row(c);
        const double v = x[c];
        for (int32_t i = 0; i < rows; ++i) out[i] += a[i] * v;
    }
}

void PreciseFlow::spread(const PairState& z, double* guard, double* slope) const {
    thread_local std::vector<double> envelope;
    envelope.resize(N_);
    pair_envelope(roots_, n_, N_, z.hi.data(), envelope.data());
    absolute_rows(guard_abs_columns_, envelope.data(), guard);
    if (slope) absolute_rows(slope_abs_columns_, envelope.data(), slope);
}

void PreciseFlow::observe(const PairState& z, double* value, double* slope, double* scale) const {
    const int32_t nev = guards_.rows();
    thread_local std::vector<double> read;
    read.resize(4 * static_cast<size_t>(nev));
    double* hi = read.data();
    double* lo = hi + 2 * nev;
    // the guard rows, and with them the slope rows, of the pair state (pair_dot of each row)
    pair_apply(observer_, slope ? 2 * nev : nev, N_, z.hi.data(), z.lo.data(), hi, lo);
    std::copy_n(hi, nev, value);
    if (slope) std::copy_n(hi + nev, nev, slope);
    if (scale) {
        thread_local std::vector<double> magnitude;
        magnitude.resize(N_);
        for (int32_t c = 0; c < N_; ++c) magnitude[c] = std::abs(z.hi[c]);
        absolute_rows(guard_abs_columns_, magnitude.data(), scale);
    }
}

void PreciseFlow::observe_terms(const std::vector<PairState>& terms, Matrix& hi, Matrix& lo) const {
    const int32_t nev = guards_.rows(), K = static_cast<int32_t>(terms.size());
    hi.resize(nev, K);
    lo.resize(nev, K);
    thread_local std::vector<double> read;
    read.resize(2 * static_cast<size_t>(nev));
    for (int32_t k = 0; k < K; ++k) {
        pair_apply(observer_, nev, N_, terms[k].hi.data(), terms[k].lo.data(), read.data(), read.data() + nev);
        for (int32_t i = 0; i < nev; ++i) {
            hi(i, k) = read[i];
            lo(i, k) = read[nev + i];
        }
    }
}

double precise_guard_roundoff(const PreciseFlow& flow) {
    // the pair unit of the precise flow over the products and steps that made a state
    const auto& d = flow.dyn();
    return flow.size() * PAIR_UNIT * std::max({1., d.normM * d.h, static_cast<double>(d.L)});
}

// ---- the scan

PreciseScan::PreciseScan(const PreciseFlow& flow, const Alg& alg, bool near_ideal, bool hump, const double* tolc,
                         const double* cap, const uint8_t* suppressed, std::vector<uint8_t>& armed, int32_t L)
    : flow_(flow), alg_(alg), hump_(hump), tolc_(tolc), cap_(cap), supp_(suppressed), armed_(armed), L_(L),
      noise_(precise_guard_roundoff(flow)) {
    current_guard_.resize(flow.guard_count());
    for (int32_t i = 0; i < flow.guard_count(); ++i)
        current_guard_[i] = near_ideal && (alg.ev_kind[i] == EV_DOFF || alg.ev_kind[i] == EV_IRR);
}

PreciseGuardPoint PreciseScan::sample(PairState z) const {
    PreciseGuardPoint p;
    const int32_t nev = flow_.guard_count();
    p.z = std::move(z);
    p.value.resize(nev);
    p.slope.resize(nev);
    p.scale.resize(nev);
    p.tolerance.resize(nev);
    flow_.observe(p.z, p.value.data(), p.slope.data(), p.scale.data());
    p.spread.resize(nev);
    p.slope_spread.resize(nev);
    flow_.spread(p.z, p.spread.data(), p.slope_spread.data());
    if (tolc_) compute_event_tolerance(nev, p.scale.data(), tolc_, cap_, p.tolerance.data());
    return p;
}

void PreciseScan::open(PreciseGuardPoint start) {
    previous_ = std::move(start);
    // resolved forward conduction arms the current zero crossing even when its two terminal voltages nearly cancel
    // in the conducting branch equation
    for (int32_t i = 0; i < flow_.guard_count(); ++i)
        if (current_guard_[i] && previous_.value[i] < -noise_ * previous_.spread[i]) armed_[i] = 1;
}

void PreciseScan::crossing(const PreciseGuardPoint& p, std::vector<uint8_t>& crossed) const {
    const int32_t nev = flow_.guard_count();
    crossed.assign(nev, 0);
    for (int32_t i = 0; i < nev; ++i)
        crossed[i] = armed_[i] ? p.value[i] >= 0.0
                               : ((!supp_ || !supp_[i]) && p.value[i] > UNARMED_THRESHOLD_FACTOR * p.tolerance[i]);
}

void PreciseScan::arm(const PreciseGuardPoint& p) {
    for (int32_t i = 0; i < flow_.guard_count(); ++i)
        if (p.value[i] < -p.tolerance[i] ||
            (current_guard_[i] && p.value[i] < -noise_ * p.spread[i])) armed_[i] = 1;
}

void PreciseScan::make_event(const PreciseGuardPoint& left, const PreciseGuardPoint& right,
                             EventCrossing& event) const {
    crossing(right, event.crossed);
    event.armed = armed_;
    event.bracketed_guard = -1;
    if (std::count(event.crossed.begin(), event.crossed.end(), uint8_t(1)) == 1) {
        const auto row = static_cast<int32_t>(std::find(event.crossed.begin(), event.crossed.end(), uint8_t(1)) -
                                              event.crossed.begin());
        if (left.value[row] <= 0.0 && right.value[row] >= 0.0) event.bracketed_guard = row;
    }
    event.zlo = left.z.hi;
    event.z = right.z.hi;
    event.precise_z = right.z;
    event.precise_zlo = left.z;
}

bool PreciseScan::maximum_can_cross(const PreciseGuardPoint& left, int32_t level,
                                    const std::vector<uint8_t>& maximum) const {
    const auto& d = flow_.dyn();
    const int32_t N = flow_.size(), F = flow_.top();
    const double inflation = 1. + (N + 2) * MACHINE_EPSILON;
    const auto& M = d.exact.generator->rows;
    if (envelope_.empty()) {
        for (int32_t c = 0; c < N; ++c) {
            double col = 0.;
            for (int32_t r = 0; r < M.rows(); ++r) col += std::abs(M.hi(r, c));
            norm_m_ = std::max(norm_m_, col * inflation);
        }
        // each t in [0, h_l] is a sum of optional finer dyadic times and a residual at most h_F
        envelope_.resize(F + 1);
        envelope_[F] = std::exp(std::ldexp(norm_m_ * d.h, -F));
        for (int32_t j = F; j > 0; --j) {
            const Matrix& e = d.E(j);
            double norm = 1.;
            for (int32_t c = 0; c < N; ++c) {
                double col = c >= e.rows ? 1. : 0.;
                for (int32_t r = 0; r < e.rows; ++r) col += std::abs(e(r, c) + (r == c ? 1.0 : 0.0));
                norm = std::max(norm, col * inflation);
            }
            envelope_[j - 1] = envelope_[j] * norm * inflation;
        }
    }
    const int32_t n = flow_.dyn().n;
    PairState field(N), second(N);
    pair_apply(*d.exact.generator, n, N, left.z.hi.data(), left.z.lo.data(), field.hi.data(), field.lo.data());
    pair_apply(*d.exact.generator, n, N, field.hi.data(), field.lo.data(), second.hi.data(), second.lo.data());
    double curvature = 0., magnitude = 0.;
    for (int32_t i = 0; i < n; ++i) curvature += std::abs(second.hi[i]);
    for (int32_t i = 0; i < N; ++i) magnitude += std::abs(left.z.hi[i]);
    const double arithmetic = (2 * N + 2) * PAIR_UNIT;
    curvature += arithmetic * norm_m_ * norm_m_ * magnitude;
    const double dt = std::ldexp(d.h, -level);
    for (int32_t i = 0; i < flow_.guard_count(); ++i) {
        if (!maximum[i]) continue;
        double row_norm = 0.;
        for (int32_t c = 0; c < N; ++c) row_norm = std::max(row_norm, flow_.guard_abs()(i, c));
        const double slope_error = arithmetic * row_norm * norm_m_ * magnitude;
        // Taylor remainder with z''(t) = exp(M t) M^2 z(0)
        const double upper = left.value[i] + noise_ * left.spread[i] +
            dt * (std::max(0., left.slope[i] + slope_error) + .5 * dt * envelope_[level] * curvature * row_norm);
        if (!(upper < 0.)) return true;
    }
    return false;
}

bool PreciseScan::resolve(const PreciseGuardPoint& left, std::vector<int32_t>& path, EventCrossing& event,
                          int64_t limit, PreciseGuardPoint* end, int64_t passed) {
    const int32_t F = flow_.top(), nev = flow_.guard_count();
    TaylorTile tile(flow_, left.z, F, L_);
    std::vector<int32_t> rows;
    std::vector<double> target(nev, 0.0);
    for (int32_t i = 0; i < nev; ++i) {
        if (supp_ && supp_[i] && !armed_[i]) continue;
        rows.push_back(i);
        target[i] = armed_[i] ? 0.0 : UNARMED_THRESHOLD_FACTOR * left.tolerance[i];
    }
    std::vector<std::pair<int64_t, PreciseGuardPoint>> samples;
    std::vector<uint8_t> crossed;
    // the grid points are read with the event tolerances of the tile's left end (the band of the tile)
    auto at = [&](int64_t j) -> const PreciseGuardPoint& {
        for (const auto& s : samples)
            if (s.first == j) return s.second;
        PreciseGuardPoint p = sample(tile.state(j));
        p.tolerance = left.tolerance;
        samples.emplace_back(j, std::move(p));
        return samples.back().second;
    };
    auto crossed_at = [&](int64_t j) {
        crossing(at(j), crossed);
        return std::find(crossed.begin(), crossed.end(), uint8_t(1)) != crossed.end();
    };
    const int64_t j = rows.empty() ? -1 : tile.first_crossing(rows, target, crossed_at);
    // the first minimum at which a waiting trigger is armed, before any crossing: the search goes on from there
    std::pair<int64_t, int32_t> dip{j >= 1 && j <= limit ? j : limit, -1};
    for (int32_t i = 0; i < nev; ++i) {
        if (!waits(i)) continue;
        const int64_t low = tile.minimum(i, limit, -left.tolerance[i]);
        if (low >= 1 && low < dip.first) dip = {low, i};
    }
    if (dip.second >= 0) {
        const PreciseGuardPoint low = sample(tile.state(dip.first));
        arm(low);
        armed_[static_cast<size_t>(dip.second)] = 1;
        return resolve(low, path, event, limit - dip.first, end, passed + dip.first);
    }
    if (j >= 1 && j <= limit) {
        const PreciseGuardPoint right = at(j);
        const PreciseGuardPoint before = j > 1 ? sample(tile.state(j - 1)) : left;
        arm(before);
        make_event(before, right, event);
        // the grid point j of the tile: the dyadic bits of j at levels F + 1 .. L, or the whole tile
        const int64_t point = passed + j;
        if (point == tile.grid()) {
            path.push_back(F);
        } else {
            for (int32_t b = L_ - F - 1; b >= 0; --b)
                if (point & (int64_t{1} << b)) path.push_back(L_ - b);
        }
        previous_ = right;
        return true;
    }
    if (end) {
        // no crossing up to the grid point limit: the state there
        *end = sample(tile.state(limit));
        arm(*end);
    }
    return false;
}

bool PreciseScan::search(const PreciseGuardPoint& left, const PreciseGuardPoint& right, int32_t level,
                         std::vector<int32_t>& path, EventCrossing& event) {
    const int32_t F = flow_.top(), nev = flow_.guard_count();
    std::vector<uint8_t> crossed;
    crossing(right, crossed);
    const bool hit = std::find(crossed.begin(), crossed.end(), uint8_t(1)) != crossed.end();
    std::vector<uint8_t> maximum(nev, 0);
    bool candidate = false;
    for (int32_t i = 0; i < nev; ++i) {
        // a guard rising at the left end and falling at the right end beyond the arithmetic uncertainty of the slopes
        maximum[i] = hump_ && left.slope[i] > noise_ * left.slope_spread[i] &&
                     right.slope[i] < -noise_ * right.slope_spread[i] && (armed_[i] || !supp_ || !supp_[i]);
        candidate |= maximum[i] != 0;
    }
    const bool maybe = candidate && !hit ? maximum_can_cross(left, level, maximum) : candidate;
    // a minimum that can arm a waiting trigger, and an extremum of a guard that turns twice (its second derivative changes its
    // sign between the ends)
    bool turns = false;
    const double dt = std::ldexp(flow_.dyn().h, -level);
    for (int32_t i = 0; hump_ && !hit && !maybe && i < nev && !turns; ++i) {
        const double g0 = left.value[i], g1 = right.value[i], d0 = left.slope[i], d1 = right.slope[i];
        const bool dip = waits(i) && can_turn(-1.0, g0, g1, d0, d1, dt, -left.tolerance[i]);
        if (d0 * d1 > 0.0)
            turns = (dip || ((armed_[i] || !supp_ || !supp_[i]) && can_turn(1.0, g0, g1, d0, d1, dt, 0.0))) &&
                    d0 * flow_.curvature(left.z, i) < 0.0 && d0 * flow_.curvature(right.z, i) > 0.0;
        else
            turns = dip;
    }
    if (hit || maybe || turns) {
        if (level < F) {
            const auto before = path.size();
            const PreciseGuardPoint mid = sample(flow_.step(left.z, level + 1));
            if (search(left, mid, level + 1, path, event)) return true;
            if (search(mid, right, level + 1, path, event)) return true;
            path.resize(before);
            path.push_back(level);
            return false;
        }
        const auto before = path.size();
        if (resolve(left, path, event, int64_t{1} << (L_ - F), nullptr)) return true;
        path.resize(before);
        if (hit) {
            // the tile's end has crossed on the table step: its last grid point
            arm(left);
            make_event(left, right, event);
            path.push_back(F);
            previous_ = right;
            return true;
        }
    }
    arm(right);
    path.push_back(level);
    return false;
}

bool PreciseScan::block(const std::vector<int32_t>& levels_in, bool opening, std::vector<int32_t>& path,
                        EventCrossing& event) {
    const int32_t F = flow_.top();
    std::vector<int32_t> levels = levels_in;
    if (opening && !levels.empty() && levels.front() <= F) {
        // the first block opens on a change of configuration: its exponential layer is read on tiles doubling away
        // from the opening (0 .. h 2^-F, then to h 2^-last), every tile end from the opening state
        const int32_t last = levels.front();
        const PreciseGuardPoint base = previous_;
        PreciseGuardPoint left = base;
        for (int32_t level = F, index = 0; level >= last; --level, ++index) {
            PreciseGuardPoint right = sample(flow_.step(base.z, level));
            const int32_t width = index == 0 ? F : level + 1;
            if (search(left, right, width, path, event)) return true;
            left = std::move(right);
        }
        previous_ = std::move(left);
        levels.erase(levels.begin());
    }
    double fine_sum = 0.0;
    int64_t fine = 0;
    for (int32_t level : levels) {
        if (level > F) {
            fine += int64_t{1} << (L_ - level);
            fine_sum += 1;
            continue;
        }
        PreciseGuardPoint right = sample(flow_.step(previous_.z, level));
        if (search(previous_, right, level, path, event)) return true;
        previous_ = std::move(right);
    }
    if (fine_sum > 0) {
        // the bits below the Taylor level: one point of the grid of a Taylor tile, every point up to it searched
        PreciseGuardPoint end;
        const auto before = path.size();
        if (resolve(previous_, path, event, fine, &end)) return true;
        path.resize(before);
        for (int32_t level : levels)
            if (level > F) path.push_back(level);
        previous_ = std::move(end);
    }
    return false;
}

// ---- contacts

void precise_contacts(const PreciseFlow& flow, const EventCrossing& event, double limit,
                      std::vector<int32_t>& contacts) {
    contacts.clear();
    const auto& d = flow.dyn();
    const int32_t nev = flow.guard_count(), top = flow.top();
    const double factor = precise_guard_roundoff(flow);
    std::vector<double> g0(nev), slope0(nev), scale(nev);
    flow.observe(event.precise_z, g0.data(), slope0.data(), scale.data());
    std::vector<double> spread(nev);
    flow.spread(event.precise_z, spread.data(), nullptr);
    const double fine = std::ldexp(d.h, -d.L);
    std::vector<double> value(nev), slope(nev);
    for (int32_t i = 0; i < nev; ++i) {
        const double uncertainty = factor * spread[i];
        if (!event.crossed[i] || g0[i] > uncertainty) continue;
        if (slope0[i] <= 0.) {
            // the crossing bracket is one tile of the finest grid: its left tangent bounds the unresolved height
            flow.observe(event.precise_zlo, value.data(), slope.data(), nullptr);
            if (std::max(g0[i], value[i] + std::max(0., slope[i]) * fine) <= uncertainty) contacts.push_back(i);
            continue;
        }
        // inside the Taylor tile that starts at the crossing (its polynomial), then on tiles doubling away from it:
        // a rising guard beyond its band establishes a real excursion
        const auto terms = flow.series(event.precise_z, top);
        const int32_t K = static_cast<int32_t>(terms.size()) - 1;
        std::vector<double> c(K + 1);
        for (int32_t k = 0; k <= K; ++k) {
            double h, l;
            pair_dot(flow.guards().hi.row(i), flow.guards().lo.row(i), terms[k].hi.data(), terms[k].lo.data(),
                     flow.size(), h, l);
            c[k] = h;
        }
        const double width = std::ldexp(d.h, -top);
        const double span = width > 0 ? std::min(1.0, limit / width) : 1.0;
        bool exceeds = false, turns = false;
        for (int32_t p = 0; p <= 64; ++p) {
            const double u = span * p / 64;
            exceeds |= polyval(c.data(), K, u) > uncertainty;
            turns |= polyder(c.data(), K, u) <= 0.;
        }
        if (exceeds) continue;
        if (turns || span < 1.0) {
            contacts.push_back(i);
            continue;
        }
        PairState prev = flow.combine(terms, 1.0);
        double elapsed = width;
        for (int32_t level = top; level > 0; --level) {
            const double step = std::ldexp(d.h, -level);
            if (elapsed + step > limit) break;
            PairState next = flow.step(prev, level);
            flow.observe(next, value.data(), slope.data(), nullptr);
            if (value[i] > uncertainty) break;
            if (slope[i] <= 0.) {
                // the peak inside the last tile: finer steps on its rising side, then its Taylor tile
                bool resolved = false;
                PairState lo = prev;
                for (int32_t finer = level + 1; finer <= top && !resolved; ++finer) {
                    PairState mid = flow.step(lo, finer);
                    flow.observe(mid, value.data(), slope.data(), nullptr);
                    if (value[i] > uncertainty) resolved = true;
                    else if (slope[i] > 0.) lo = std::move(mid);
                }
                if (!resolved) {
                    const auto t = flow.series(lo, top);
                    std::vector<double> q(K + 1);
                    for (int32_t k = 0; k <= K; ++k) {
                        double h, l;
                        pair_dot(flow.guards().hi.row(i), flow.guards().lo.row(i), t[k].hi.data(), t[k].lo.data(),
                                 flow.size(), h, l);
                        q[k] = h;
                    }
                    for (int32_t p = 0; p <= 64 && !resolved; ++p) resolved = polyval(q.data(), K, p / 64.0) > uncertainty;
                }
                if (!resolved) contacts.push_back(i);
                break;
            }
            prev = std::move(next);
            elapsed += step;
        }
    }
}

} // namespace pwlsim
