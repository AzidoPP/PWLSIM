#include "pwlsim/record.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/small_linalg.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace pwlsim {

namespace {

inline qreal qdot_n(int32_t len, const double* a, const double* b) noexcept {
    qreal s = qreal(0);
    for (int32_t i = 0; i < len; ++i) {
        s += static_cast<qreal>(a[i]) * static_cast<qreal>(b[i]);
    }
    return s;
}

} // namespace

// The table of dk uniform steps by binary exponentiation of the step table: Phi^dk - I (top rows).
const Matrix& StepPowers::get(int64_t dk) {
    for (const auto& [steps, table] : powers_)
        if (steps == dk) return table;
    const auto& bl = BlasLapack::instance();
    const int32_t n = E0_.rows, N = E0_.cols;
    Matrix power = E0_, out(n, N, 0.0), next(n, N);
    for (int64_t rem = dk; rem > 0;) {
        if (rem & 1LL) {
            // out + power + power[:, :n] @ out
            for (size_t i = 0; i < out.size(); ++i) next.data[i] = out.data[i] + power.data[i];
            bl.gemm(false, false, n, N, n, 1.0, power.ptr(), N, out.ptr(), N, 1.0, next.ptr(), N);
            out.data.swap(next.data);
        }
        rem >>= 1;
        if (rem > 0) {
            // 2 power + power[:, :n] @ power
            for (size_t i = 0; i < power.size(); ++i) next.data[i] = 2.0 * power.data[i];
            bl.gemm(false, false, n, N, n, 1.0, power.ptr(), N, power.ptr(), N, 1.0, next.ptr(), N);
            power.data.swap(next.data);
        }
    }
    powers_.emplace_back(dk, std::move(out));
    return powers_.back().second;
}

void StepPowers::advance(int64_t dk, double* z) {
    const int32_t n = E0_.rows, N = E0_.cols;
    if (dk <= 0 || n <= 0) return;
    std::vector<double> dz(static_cast<size_t>(n));
    BlasLapack::instance().gemv(false, n, N, 1.0, get(dk).ptr(), z, 0.0, dz.data());
    for (int32_t i = 0; i < n; ++i) z[i] += dz[static_cast<size_t>(i)];
}

namespace {

// Visit the set bits of a nonnegative step count, from the largest step through level L.
template<class Step>
void sample_dyadics(double fraction, int32_t L, Step step) {
    int exponent = 0;
    constexpr int digits = std::numeric_limits<double>::digits;
    uint64_t bits = static_cast<uint64_t>(std::ldexp(std::frexp(fraction, &exponent), digits));
    while (bits) {
        const int high = static_cast<int>(std::bit_width(bits)) - 1;
        const int level = digits - exponent - high;
        if (level > L) break;
        step(level);
        bits ^= uint64_t{1} << high;
    }
}

} // namespace

// ============================================================================
// Expression
// ============================================================================
Expression::Expression(const CompiledNet& net, const double* coef, double c0, int32_t extras)
    : net_(net), coef_(coef, coef + net.n_out), c0_(c0), extras_(extras) {}

const std::vector<double>& Expression::row(const Alg& alg) const {
    auto [it, fresh] = rows_.try_emplace(&alg);
    std::vector<double>& r = it->second;
    if (fresh) {
        r.assign(static_cast<size_t>(net_.N), 0.0);
        for (int32_t j = 0; j < net_.n_out; ++j) {
            if (coef_[j] == 0.0) continue;
            const double* yr = alg.Y.row(j);
            for (int32_t c = 0; c < net_.N; ++c) r[c] += coef_[j] * yr[c];
        }
        r[net_.n + net_.ic] += c0_;
    }
    return r;
}

const Expression::Slopes& Expression::slopes(const Alg& alg) const {
    auto [it, fresh] = slopes_.try_emplace(&alg);
    Slopes& s = it->second;
    if (fresh) {
        s.first.assign(static_cast<size_t>(net_.N), 0.0);
        s.second = s.first;
        if (net_.n > 0) {
            const auto& bl = BlasLapack::instance();
            bl.gemv(true, net_.n, net_.N, 1.0, alg.M_top.ptr(), row(alg).data(), 0.0, s.first.data());
            bl.gemv(true, net_.n, net_.N, 1.0, alg.M_top.ptr(), s.first.data(), 0.0, s.second.data());
        }
        s.curved = std::any_of(s.second.begin(), s.second.end(), [](double v) { return v != 0.0; });
    }
    return s;
}

const PairState& Expression::pair_row(const PairMatrix& Y) const {
    // every column j pair_dot of the output rows' column j with the coefficients (low
    // words zero), then the constant added at the constant column (the accurate pair sum on every entry)
    auto [it, fresh] = pairs_.try_emplace(&Y);
    PairState& row = it->second;
    if (fresh) {
        const int32_t N = Y.cols(), m = Y.rows();
        row = PairState(N);
        std::vector<double> low(m, 0.0), yh(m), yl(m);
        for (int32_t j = 0; j < N; ++j) {
            for (int32_t i = 0; i < m; ++i) {
                yh[i] = Y.hi(i, j);
                yl[i] = Y.lo(i, j);
            }
            pair_dot(yh.data(), yl.data(), coef_.data(), low.data(), m, row.hi[j], row.lo[j]);
            pair_accumulate(row.hi[j], row.lo[j], j == net_.n + net_.ic ? c0_ : 0.0, 0.0);
        }
    }
    return row;
}

const Expression::PairSlopes& Expression::pair_slopes(const PairMatrix& Y, const PairMatrix& M) const {
    auto [it, fresh] = pair_slopes_.try_emplace(&Y);
    PairSlopes& s = it->second;
    if (fresh) {
        auto derivative = [&](const PairState& row) {
            PairMatrix head(1, net_.n);
            std::copy_n(row.hi.begin(), net_.n, head.hi.row(0));
            std::copy_n(row.lo.begin(), net_.n, head.lo.row(0));
            const PairMatrix product = pair_matmul(head, M, 1, net_.n);
            PairState out(product.cols());
            std::copy_n(product.hi.row(0), product.cols(), out.hi.begin());
            std::copy_n(product.lo.row(0), product.cols(), out.lo.begin());
            return out;
        };
        s.first = derivative(pair_row(Y));
        s.second = derivative(s.first);
        s.rounded = {s.first.hi, s.second.hi, std::any_of(s.second.hi.begin(), s.second.hi.end(), [](double v) { return v != 0.0; })};
    }
    return s;
}

// ============================================================================
// RecordedPiece
// ============================================================================
RecordedPiece::RecordedPiece(std::shared_ptr<const CompiledNet> net_, std::vector<std::shared_ptr<const Alg>> configurations,
                             double ta_, double tb_, const double* za_, const double* zb_)
    : net(std::move(net_)), algs(std::move(configurations)), ta(ta_), tb(tb_), za(za_, za_ + net->N), zb(zb_, zb_ + net->N) {}

double RecordedPiece::value(const Expression& y, bool at_end) const {
    const double offset = at_end ? duration() : 0.0;
    double out;
    values(y, &offset, (at_end ? zb : za).data(), 1, &out);
    return out;
}

void RecordedPiece::diode_readings(const double*, const double* states, int32_t count, std::vector<Diodes>& out) const {
    const int32_t N = net->N, nd = net->nd;
    for (const auto& a : algs) {
        out.push_back({a.get(), std::vector<double>(static_cast<size_t>(count) * nd)});
        double* value = out.back().values.data();
        for (int32_t s = 0; s < count; ++s)
            for (int32_t j = 0; j < nd; ++j)
                *value++ = dot_n(N, (a->key[net->nsw + j] ? a->Ydi : a->Ydv).row(j), states + static_cast<size_t>(s) * N);
    }
}

// ============================================================================
// OrdinaryPiece
// ============================================================================
OrdinaryPiece::OrdinaryPiece(std::shared_ptr<const CompiledNet> net_, std::shared_ptr<const Alg> alg_, double ta_, double tb_,
                             const double* za_, const double* zb_, double h_)
    : RecordedPiece(std::move(net_), {std::move(alg_)}, ta_, tb_, za_, zb_), alg(algs.front()), h(h_) {}

void OrdinaryPiece::extend(double tb_new, const double* zb_new) {
    std::lock_guard<std::mutex> lk(mtx_);
    tb = tb_new;
    zb.assign(zb_new, zb_new + zb.size());
    // the moments over the duration (the increment flow and its quad form depend on the start only)
    moments_.reset();
    first_.reset();
    refined_mean_.reset();
    rotated_.clear();
    sizes_.clear();
}

void OrdinaryPiece::states(const double* offsets, int32_t count, PeakSearch& search, double* out) const {
    std::vector<double> z;
    for (int32_t i = 0; i < count; ++i) {
        search.state(*this, offsets[i], z);
        std::copy(z.begin(), z.end(), out + static_cast<size_t>(i) * z.size());
    }
}

void OrdinaryPiece::observe(const double* row, double* out) const {
    const BalancedFlow& bf = alg->get_balanced_flow();
    const size_t na = bf.active.size();
    for (size_t i = 0; i < na; ++i) out[i] = row[bf.active[i]] * bf.scale[i];
    out[na] = BlasLapack::instance().dot(net->N, row, za.data());
    out[na + 1] = 0.0;
}

const Matrix& OrdinaryPiece::increment_locked() const {
    if (!flow_) {
        flow_ = std::make_unique<Matrix>(increment_flow(alg->M, za.data(), alg->get_balanced_flow()));
        flow_norm_ = flow_->norm1();
    }
    return *flow_;
}

const IncrementMoments& OrdinaryPiece::moments_locked() const {
    if (!moments_) {
        timers::Scoped tm_(timers::P_BASIS);
        moments_ = std::make_unique<IncrementMoments>(increment_moments(increment_locked(), std::max(0.0, duration()), true));
    }
    return *moments_;
}

const std::vector<double>& OrdinaryPiece::mean_locked() const {
    if (moments_) return moments_->mean;
    if (!first_) {
        timers::Scoped tm_(timers::P_MEAN);
        // the same first moments as with the factor (the mean does not depend on it)
        first_ = std::make_unique<std::vector<double>>(
            increment_moments(increment_locked(), std::max(0.0, duration()), false).mean);
    }
    return *first_;
}

const QMatrix& OrdinaryPiece::quad_flow_locked() const {
    if (qflow_) return *qflow_;
    timers::Scoped tm_(timers::P_QFLOW);
    const Matrix& flow = increment_locked();
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size()), k = flow.rows;
    qflow_ = std::make_unique<QMatrix>();
    QMatrix& q = *qflow_;
    q.resize(k, k);
    for (int32_t r = 0; r < k; ++r)
        for (int32_t c = 0; c < k; ++c) q(r, c) = static_cast<qreal>(flow(r, c));
    if (alg->cons.any()) return q;
    // the physical quotients C dv/dt = i, L di/dt = v of the lumped storages
    for (int32_t idx = 0; idx < na; ++idx) {
        const int32_t lump = bf.active[idx];
        if (lump >= static_cast<int32_t>(net->storage_out_row.size()) || net->storage_out_row[lump] < 0) continue;
        const double* yrow = alg->Y.row(net->storage_out_row[lump]);
        const qreal denom = static_cast<qreal>(net->storage_mass[lump]) * static_cast<qreal>(bf.scale[idx]);
        if (denom == qreal(0)) continue;
        for (int32_t c = 0; c < na; ++c)
            q(idx, c) = static_cast<qreal>(yrow[bf.active[c]]) * static_cast<qreal>(bf.scale[c]) / denom;
        q(idx, na) = qdot_n(net->N, yrow, za.data()) / denom;
        q(idx, na + 1) = qreal(0);
    }
    return q;
}

const std::vector<qreal>& OrdinaryPiece::refined_mean_locked() const {
    if (!refined_mean_) {
        timers::Scoped tm_(timers::P_QMEAN);
        refined_mean_ = std::make_unique<std::vector<qreal>>(
            refined_increment_mean(quad_flow_locked(), std::max(0.0, duration())));
    }
    return *refined_mean_;
}

// the output with the index of its largest dynamic coordinate alone, as the rotated coordinates leave it
static void align_output(const double* output, int32_t k, std::vector<double>& aligned) {
    int32_t first = 0;
    for (int32_t i = 1; i < k - 2; ++i)
        if (std::abs(output[i]) > std::abs(output[first])) first = i;
    aligned.assign(static_cast<size_t>(k), 0.0);
    aligned[first] = output[first];
    aligned[k - 2] = output[k - 2];
    aligned[k - 1] = output[k - 1];
}

// The increment flow with an output and its independent derivative directions as coordinates, the output there and the
// transforms (none: the output has no dynamic coordinate, or the flow is as it was)
Matrix OrdinaryPiece::output_basis_locked(const double* output, int32_t k, bool refined, std::vector<double>& aligned,
                                          std::vector<CoordTransform>& transforms) const {
    timers::Scoped tm_(timers::P_OBASIS);
    transforms.clear();
    align_output(output, k, aligned);
    if (std::all_of(output, output + k - 2, [](double v) { return v == 0.0; })) return increment_locked();
    if (!refined || alg->cons.any() || net->storage_out_row.empty()) {
        Matrix flow = increment_locked();
        observable_coordinates(flow, output, k, transforms);
        return flow;
    }
    QMatrix q = quad_flow_locked();
    const std::vector<qreal> qout(output, output + k);
    observable_coordinates_quad(q, qout.data(), k, transforms);
    Matrix flow(k, k);
    for (int32_t r = 0; r < k; ++r)
        for (int32_t c = 0; c < k; ++c) flow(r, c) = static_cast<double>(q(r, c));
    return flow;
}

const OrdinaryPiece::Rotated& OrdinaryPiece::rotated_locked(const double* output, int32_t k, bool refined) const {
    auto [it, fresh] = rotated_.try_emplace({refined, std::vector<double>(output, output + k)});
    Rotated& r = it->second;
    if (fresh) {
        const Matrix flow = output_basis_locked(output, k, refined, r.aligned, r.transforms);
        if (!r.transforms.empty()) {
            timers::Scoped tm_(timers::QROW_ROTATED);
            r.projection = increment_moments(flow, std::max(0.0, duration()), true).factor;
        }
    }
    return r;
}

// int (row z) dt of every row
void OrdinaryPiece::linear_rows(const Rows& rows, bool refine, double* out) const {
    timers::Scoped tm_(timers::P_LIN);
    std::fill_n(out, rows.size(), 0.0);
    const double dur = duration();
    if (rows.empty() || dur <= 0.0) return;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size()), k = na + 2, N = net->N;
    std::lock_guard<std::mutex> lk(mtx_);
    const std::vector<double>& mean = mean_locked();
    const double amplification = std::max(1.0, flow_norm_ * dur);
    std::vector<double> obs(k);
    for (size_t r = 0; r < rows.size(); ++r) {
        observe(rows[r], obs.data());
        double average = BlasLapack::instance().dot(k, obs.data(), mean.data());
        const double scale = abs_dot_n(k, obs.data(), mean.data());
        if (refine && scale > 32.0 * std::abs(average) &&
            amplification * MACHINE_EPSILON * scale > 1e-10 * std::abs(average)) {
            const std::vector<qreal>& qmean = refined_mean_locked();
            qreal q = qdot_n(N, rows[r], za.data());
            for (int32_t i = 0; i < na; ++i)
                q += static_cast<qreal>(rows[r][bf.active[i]]) * static_cast<qreal>(bf.scale[i]) * qmean[i];
            average = static_cast<double>(q);
        }
        out[r] = average * dur;
    }
}

// int (a z)(b z) dt of every pair of rows (b null: the squares)
void OrdinaryPiece::product_rows(const Rows& a, const Rows* b, bool refine, double* out) const {
    timers::Scoped tm_(timers::P_QUAD);
    const double dur = duration();
    std::fill_n(out, a.size(), 0.0);
    if (dur <= 0.0) return;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t N = net->N, k = static_cast<int32_t>(bf.active.size()) + 2;
    // a row without dynamic coordinates (a DC source's voltage, a constant input) is constant over the interval:
    // int c y dt = c int y dt from the first moments, not through the second-moment factor (whose rounding in stiff
    // intervals is not that of the first moments)
    auto constant = [&](const double* r) {
        return std::none_of(bf.active.begin(), bf.active.end(), [&](int32_t i) { return r[i] != 0.0; });
    };
    Rows moving, left_rows, right_rows;
    std::vector<size_t> at_level, at_factor;
    std::vector<double> level;
    for (size_t r = 0; r < a.size(); ++r) {
        const double *ra = a[r], *rb = b ? (*b)[r] : ra;
        const bool first = constant(ra);
        if (first || constant(rb)) {
            at_level.push_back(r);
            level.push_back(dot_n(N, first ? ra : rb, za.data()));
            moving.push_back(first ? rb : ra);
        } else {
            at_factor.push_back(r);
            left_rows.push_back(ra);
            right_rows.push_back(rb);
        }
    }
    if (!moving.empty()) {
        std::vector<double> linear(moving.size());
        linear_rows(moving, refine, linear.data());
        for (size_t i = 0; i < moving.size(); ++i) out[at_level[i]] = level[i] * linear[i];
    }
    if (at_factor.empty()) return;

    const auto& bl = BlasLapack::instance();
    const int32_t rows = static_cast<int32_t>(at_factor.size());
    std::lock_guard<std::mutex> lk(mtx_);
    const Matrix& factor = moments_locked().factor;
    const int32_t fcols = factor.cols;
    if (fcols <= 0) return;
    Matrix magnitudes = factor;
    for (double& v : magnitudes.data) v = std::abs(v);
    // the rows in the coordinates of the moments, their projection on the factor, and per row the largest entry of the
    // projection and of the sum of the terms' magnitudes behind it
    struct Side {
        Matrix observed, projected;
        std::vector<double> scale, signal;
    };
    auto project = [&](const Rows& of) {
        Side s{Matrix(rows, k), Matrix(rows, fcols), std::vector<double>(rows, 0.0), std::vector<double>(rows, 0.0)};
        for (int32_t r = 0; r < rows; ++r) observe(of[r], s.observed.row(r));
        bl.gemm(false, false, rows, fcols, k, 1.0, s.observed.ptr(), k, factor.ptr(), fcols, 0.0, s.projected.ptr(), fcols);
        Matrix sizes = s.observed, terms(rows, fcols);
        for (double& v : sizes.data) v = std::abs(v);
        bl.gemm(false, false, rows, fcols, k, 1.0, sizes.ptr(), k, magnitudes.ptr(), fcols, 0.0, terms.ptr(), fcols);
        for (int32_t r = 0; r < rows; ++r)
            for (int32_t c = 0; c < fcols; ++c) {
                s.scale[r] = std::max(s.scale[r], terms(r, c));
                s.signal[r] = std::max(s.signal[r], std::abs(s.projected(r, c)));
            }
        return s;
    };
    const Side left = project(left_rows);
    const Side other = b ? project(right_rows) : Side{};
    const Side& right = b ? other : left;
    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
    std::vector<double> turned, pa, pb;
    for (int32_t r = 0; r < rows; ++r) {
        double value = dot_n(fcols, left.projected.row(r), right.projected.row(r));
        // where the projection substantially amplifies the rounding of the shared factor: in the coordinates of the
        // output itself
        const double ls = left.scale[r], lsig = left.signal[r], rs = right.scale[r], rsig = right.signal[r];
        if (refine && (ls > 32.0 * lsig || rs > 32.0 * rsig)) {
            const double *first = left.observed.row(r), *second = right.observed.row(r);
            if (ls * rsig < rs * lsig) std::swap(first, second);
            const Rotated& own = rotated_locked(first, k, ls * sqrt_eps > lsig || rs * sqrt_eps > rsig);
            const int32_t cols = own.projection.cols;
            if (!own.transforms.empty() && cols > 0) {
                pa.resize(cols);
                bl.gemv(true, k, cols, 1.0, own.projection.ptr(), own.aligned.data(), 0.0, pa.data());
                pb = pa;
                if (b) {
                    turned.assign(second, second + k);
                    for (const auto& t : own.transforms) {
                        const double pivot = turned[t.pivot];
                        for (int32_t j = 0; j < k; ++j) turned[j] -= pivot * t.change[j];
                    }
                    bl.gemv(true, k, cols, 1.0, own.projection.ptr(), turned.data(), 0.0, pb.data());
                }
                value = dot_n(cols, pa.data(), pb.data());
            }
        }
        out[at_factor[r]] = value * dur;
    }
}

void OrdinaryPiece::integrals(int32_t extras, std::vector<double>& out) const {
    Rows rows(net->n_out);
    for (int32_t i = 0; i < net->n_out; ++i) rows[i] = alg->Y.row(i);
    out.resize(rows.size());
    linear_rows(rows, (extras & EXTRA_REFINE_MOMENTS) != 0, out.data());
}

void OrdinaryPiece::products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t extras,
                             std::vector<double>& out) const {
    Rows ra, rb;
    for (int32_t i : a) ra.push_back(alg->Y.row(i));
    if (b) for (int32_t i : *b) rb.push_back(alg->Y.row(i));
    out.resize(a.size());
    product_rows(ra, b ? &rb : nullptr, (extras & EXTRA_REFINE_MOMENTS) != 0, out.data());
}

double OrdinaryPiece::linear(const Expression& y) const {
    double out;
    linear_rows({y.row(*alg).data()}, y.refine_moments(), &out);
    return out;
}

double OrdinaryPiece::product(const Expression& a, const Expression* b) const {
    double out;
    const Rows second{b ? b->row(*alg).data() : nullptr};
    product_rows({a.row(*alg).data()}, b ? &second : nullptr, a.refine_moments(), &out);
    return out;
}

void OrdinaryPiece::parts(int32_t v_row, int32_t i_row, int32_t extras, std::vector<Part>& out) const {
    const bool refine = (extras & EXTRA_REFINE_MOMENTS) != 0;
    const Rows v{alg->Y.row(v_row)}, i{alg->Y.row(i_row)};
    Part p{alg.get(), duration(), 0.0, 0.0, 0.0};
    linear_rows(i, refine, &p.i);
    product_rows(i, nullptr, refine, &p.ii);
    product_rows(v, &i, refine, &p.vi);
    out.push_back(p);
}

void OrdinaryPiece::conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const {
    Rows rows;
    for (int32_t j : diodes) rows.push_back(alg->Ydi.row(j));
    out.push_back({alg.get(), std::vector<double>(rows.size())});
    linear_rows(rows, true, out.back().values.data());
}

void OrdinaryPiece::partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const {
    // int_0^dt zeta, zeta(s) = e^{F s} zeta0, zeta0 = [0; 1; 1] (increment_flow layout).  The first offset of an
    // ascending run takes its first moments (increment_moments) and zeta(dt) from its exponential; each
    // later offset continues by the augmented propagator of the step s:
    //     d/dt [I; zeta] = [zeta; F zeta]  ->  [I; zeta](dt + s) = [I; zeta](dt) + P(s) [I; zeta](dt),
    // P(s) = e^{A s} - I, cached for up to 4 step sizes per call (a step within 2 ulps of a cached one reuses it).
    out.assign(offsets.size(), 0.0);
    if (offsets.empty()) return;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t k = static_cast<int32_t>(bf.active.size()) + 2;
    const int32_t m = 2 * k;
    std::vector<double> obs(k);
    observe(y.row(*alg).data(), obs.data());
    Matrix flow;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        flow = increment_locked();
    }
    const auto& bl = BlasLapack::instance();
    // augmented state v = [I (k); zeta (k)]; rows 0..m-3 dynamic, the two constant zeta words last
    Matrix A = Matrix::zeros(m, m);
    for (int32_t i = 0; i < k; ++i) A(i, k + i) = 1.0;
    for (int32_t r = 0; r < k - 2; ++r)
        for (int32_t c = 0; c < k; ++c) A(k + r, k + c) = flow(r, c);
    Matrix gen(m, m), genf(k, k);
    std::vector<std::pair<double, Matrix>> steps;
    std::vector<double> v(static_cast<size_t>(m), 0.0), dv(static_cast<size_t>(m), 0.0);
    double dt_prev = -1.0;
    for (size_t i = 0; i < offsets.size(); ++i) {
        const double dt = offsets[i];
        if (dt <= 0.0) {
            dt_prev = -1.0;
            continue;
        }
        const Matrix* P = nullptr;
        if (dt_prev > 0.0 && dt > dt_prev) {
            const double s = dt - dt_prev;
            for (const auto& st : steps) {
                if (std::abs(st.first - s) <= 2.0 * MACHINE_EPSILON * s) { P = &st.second; break; }
            }
            if (P == nullptr && steps.size() < 4) {
                for (size_t e = 0; e < A.size(); ++e) gen.data[e] = A.data[e] * s;
                auto Es = expm_e_top(gen, m - 2, 1.0);
                steps.emplace_back(s, std::move(Es[0]));
                P = &steps.back().second;
            }
        }
        if (P != nullptr) {
            bl.gemv(false, m - 2, m, 1.0, P->ptr(), v.data(), 0.0, dv.data());
            for (int32_t q = 0; q < m - 2; ++q) v[q] += dv[q];
        } else {
            IncrementMoments mom = increment_moments(flow, dt, false);
            for (int32_t q = 0; q < k; ++q) v[q] = dt * mom.mean[q];
            for (size_t e = 0; e < flow.size(); ++e) genf.data[e] = flow.data[e] * dt;
            auto Ez = expm_e_top(genf, k - 2, 1.0);
            for (int32_t r = 0; r < k - 2; ++r) v[k + r] = Ez[0](r, k - 2) + Ez[0](r, k - 1);
            v[2 * k - 2] = 1.0;
            v[2 * k - 1] = 1.0;
        }
        dt_prev = dt;
        out[i] = dot_n(k, obs.data(), v.data());
    }
}

// the values row . z of states (rows of N), and which of them cancel, |terms| > 32 |value|: the rounding of the state reaches
// the value by more than 32 eps; severe: one by more than 1 / sqrt(eps)
static std::vector<int32_t> cancelling(const std::vector<double>& row, const double* states, int32_t count, double* out,
                                       bool* severe = nullptr) {
    const int32_t N = static_cast<int32_t>(row.size());
    std::vector<int32_t> found;
    for (int32_t i = 0; i < count; ++i) {
        const double* z = states + static_cast<size_t>(i) * N;
        double value = 0.0, magnitude = 0.0;
        for (int32_t j = 0; j < N; ++j) {
            value += z[j] * row[j];
            magnitude += std::abs(z[j]) * std::abs(row[j]);
        }
        out[i] = value;
        if (!(magnitude > 32.0 * std::abs(value))) continue;
        found.push_back(i);
        if (severe && magnitude * std::sqrt(MACHINE_EPSILON) > std::abs(value)) *severe = true;
    }
    return found;
}

// w(dt) = (e^{F dt} - I) v on the top rows, v = e_{k-2} + e_{k-1}: the increments of a flow in dt
static void increments(const Matrix& flow, double dt, std::vector<double>& w) {
    const int32_t k = flow.rows, top = k - 2;
    w.assign(static_cast<size_t>(top), 0.0);
    if (dt <= 0.0 || top == 0) return;
    Matrix scaled = flow;
    for (double& entry : scaled.data) entry *= dt;
    const Matrix E = std::move(expm_e_top(scaled, top, 1.0)[0]);
    for (int32_t r = 0; r < top; ++r) w[r] = E(r, k - 2) + E(r, k - 1);
}

void OrdinaryPiece::values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const {
    const std::vector<double>& row = y.row(*alg);
    if (!y.refine_samples()) {
        for (int32_t i = 0; i < count; ++i) out[i] = dot_n(net->N, row.data(), states + static_cast<size_t>(i) * net->N);
        return;
    }
    bool refined = false;
    const std::vector<int32_t> sens = cancelling(row, states, count, out, &refined);
    if (sens.empty()) return;
    const int32_t k = static_cast<int32_t>(alg->get_balanced_flow().active.size()) + 2;

    timers::Scoped tm_refine(timers::OUTVAL_REFINE);
    std::vector<double> obs(k), aligned;
    observe(row.data(), obs.data());
    Matrix flow_rot;
    std::vector<CoordTransform> trs;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        flow_rot = output_basis_locked(obs.data(), k, refined, aligned, trs);
    }

    const int32_t n_top = std::max<int32_t>(0, k - 2);
    if (n_top == 0) {
        for (int32_t idx : sens) out[idx] = aligned[0];
        return;
    }

    // y(dt) = aligned[k-2] + sum_r aligned[r] w_r(dt), w(dt) = (e^{F dt} - I) v on the top rows, v = e_{k-2} + e_{k-1}
    // (the rows k-2, k-1 of the E-form vanish).  A sample whose dt follows the previous one by the step of an
    // earlier pair (to 2 ulps) continues from it, w(dt + s) = w(dt) + G(s) [w(dt); 1; 1] with G(s) = e^{F s} - I;
    // otherwise w(dt) comes from its own exponential.  Uniform sample grids then cost one exponential per step
    // size instead of one per sample.
    Matrix gen(k, k);
    std::vector<double> w(static_cast<size_t>(n_top), 0.0), u(static_cast<size_t>(k), 1.0), dw(static_cast<size_t>(n_top));
    std::vector<std::pair<double, Matrix>> steps;   // (step, G(step)) seen in this call
    auto exp_top = [&](double tau) -> Matrix {
        for (size_t e = 0; e < flow_rot.size(); ++e) gen.data[e] = flow_rot.data[e] * tau;
        auto Es = expm_e_top(gen, n_top, 1.0);
        return std::move(Es[0]);
    };
    const auto& bl = BlasLapack::instance();
    double dt_prev = -1.0;
    for (int32_t idx : sens) {
        const double dt = offsets[idx];
        bool stepped = false;
        if (dt_prev > 0.0 && dt > dt_prev) {
            const double s = dt - dt_prev;
            const Matrix* G = nullptr;
            int32_t reps = 1;
            for (const auto& st : steps) {
                if (std::abs(st.first - s) <= 2.0 * MACHINE_EPSILON * s) { G = &st.second; break; }
            }
            if (G == nullptr) {
                // a gap of m (<= 16) cached steps (sensitive samples interleaved with plain ones on a uniform grid)
                for (const auto& st : steps) {
                    const double mf = std::nearbyint(s / st.first);
                    if (mf >= 2.0 && mf <= 16.0 && std::abs(s - mf * st.first) <= 4.0 * mf * MACHINE_EPSILON * s) {
                        G = &st.second;
                        reps = static_cast<int32_t>(mf);
                        break;
                    }
                }
            }
            if (G == nullptr && steps.size() < 4) {
                steps.emplace_back(s, exp_top(s));
                G = &steps.back().second;
            }
            if (G != nullptr) {
                for (int32_t rep = 0; rep < reps; ++rep) {
                    for (int32_t r = 0; r < n_top; ++r) u[r] = w[r];
                    bl.gemv(false, n_top, k, 1.0, G->ptr(), u.data(), 0.0, dw.data());
                    for (int32_t r = 0; r < n_top; ++r) w[r] += dw[r];
                }
                stepped = true;
            }
        }
        if (!stepped) increments(flow_rot, dt, w);
        dt_prev = dt;
        double acc = aligned[k - 2];
        for (int32_t r = 0; r < n_top; ++r) {
            if (aligned[r] != 0.0) acc += w[r] * aligned[r];
        }
        out[idx] = acc;
    }
}

namespace {

// Brent's root finder matching scipy.optimize.brentq on f(lo)*f(hi) < 0
template <typename Fn>
double cpp_brentq(Fn&& f, double xa, double xb, double fa, double fb, double xtol, double rtol, int maxiter = 100) {
    if (fa == 0.0) return xa;
    if (fb == 0.0) return xb;
    double xpre = xa, xcur = xb;
    double fpre = fa, fcur = fb;
    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;

    for (int iter = 0; iter < maxiter; ++iter) {
        if (fpre * fcur < 0.0) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::abs(fblk) < std::abs(fcur)) {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        const double delta = (xtol + rtol * std::abs(xcur)) * 0.5;
        const double sbis = (xblk - xcur) * 0.5;
        if (fcur == 0.0 || std::abs(sbis) < delta) return xcur;

        if (std::abs(spre) > delta && std::abs(fcur) < std::abs(fpre)) {
            double stry = 0.0;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                double dpre = (fpre - fcur) / (xpre - xcur);
                double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * std::abs(stry) < std::min(std::abs(spre), 3.0 * std::abs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (std::abs(scur) > delta) {
            xcur += scur;
        } else {
            xcur += (sbis > 0.0 ? delta : -delta);
        }
        fcur = f(xcur);
    }
    return xcur;
}

} // namespace

std::vector<std::pair<double, double>> extrema_mesh(const Alg& alg, double duration) {
    std::vector<std::pair<double, double>> points;
    alg.ensure_eigvals();
    const double omega = alg.eig_omega_max, decay = alg.eig_decay_max;
    const double width = omega == 0.0 ? duration : std::min(duration, 3.14159265358979323846 / (4.0 * omega));
    double step = decay == 0.0 ? width : std::min(width, 0.25 / decay);
    double cur = 0.0;
    while (cur < duration) {
        double end = std::min(duration, cur + step);
        double used = end == cur + step ? step : 0.0;
        if (end <= cur) {
            end = std::min(duration, std::nextafter(cur, INF));
            used = 0.0;
        }
        points.emplace_back(end, used);
        cur = end;
        step = std::min(width, 2.0 * step);
    }
    return points;
}

std::function<double(double)> OrdinaryPiece::slope_reader(const Expression& y) const {
    const int32_t k = static_cast<int32_t>(alg->get_balanced_flow().active.size()) + 2;
    std::vector<double> observed(k), output;
    observe(y.row(*alg).data(), observed.data());
    std::vector<CoordTransform> transforms;
    Matrix flow;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        flow = output_basis_locked(observed.data(), k, true, output, transforms);
    }
    std::vector<double> rate(k, 0.0);
    for (int32_t r = 0; r < k; ++r)
        if (output[r] != 0.0)
            for (int32_t c = 0; c < k; ++c) rate[c] += output[r] * flow(r, c);
    return [flow = std::move(flow), rate = std::move(rate), k, w = std::vector<double>()](double offset) mutable {
        increments(flow, offset, w);
        return dot_n(k - 2, rate.data(), w.data()) + (rate[k - 2] + rate[k - 1]);
    };
}

void OrdinaryPiece::extrema(const Expression& y, PeakSearch& search, std::vector<double>& times,
                            std::vector<double>& found) const {
    const int32_t n = net->n, N = net->N;
    const auto& bl = BlasLapack::instance();
    const Expression::Slopes& rows = slopes(y);
    const std::vector<double>&rd = rows.first, &curvature = rows.second;
    const double duration = this->duration();
    std::vector<double> states_flat;
    if (duration <= 0.0 || !rows.curved) {
        times = {0.0, duration};
        states_flat = za;
        states_flat.insert(states_flat.end(), zb.begin(), zb.end());
    } else {
        std::shared_ptr<const PeakSearch::Grid> mg;
        {
            timers::Scoped tm_mesh(timers::PEAK_MESH);
            mg = search.grid(*this);
        }
        const std::vector<double>& mesh = mg->mesh;
        const std::vector<double>& grid = mg->states;
        const size_t nm = mesh.size();
        std::vector<double> rates(nm), second(nm);
        std::vector<double> z_tmp;
        for (size_t i = 0; i < nm; ++i) {
            rates[i] = dot_n(N, rd.data(), grid.data() + i * N);
            second[i] = dot_n(N, curvature.data(), grid.data() + i * N);
        }
        // The cells in which the rounding of y' = rd . z matters: it reaches the sign of y' at an end or y' has a root there,
        // and it moves the stationary value by more of y than binary64 is taken to hold (the criterion of a configuration's
        // arithmetic).  An error d of a slope that goes from r0 to r1 in a cell of width h moves it by h d^2 / (|r0| + |r1|),
        // at most h d.  The slope is read by the reader there
        std::vector<char> rough(nm - 1, 0);
        std::function<double(double)> read;
        if (y.refine_samples()) {
            const std::vector<double>& row = output(y);
            std::vector<double> noise(nm), size(nm);
            for (size_t i = 0; i < nm; ++i) {
                noise[i] = MACHINE_EPSILON * abs_dot_n(N, rd.data(), grid.data() + i * N);
                size[i] = std::abs(rates[i]);
            }
            auto sign = [](double v) { return (v > 0.0) - (v < 0.0); };
            bool any = false;
            for (size_t i = 0; i + 1 < nm; ++i) {
                if (!(32.0 * noise[i] > size[i] || 32.0 * noise[i + 1] > size[i + 1] || sign(rates[i]) != sign(rates[i + 1])))
                    continue;
                const double largest = std::max(noise[i], noise[i + 1]);
                const double moved = (mesh[i + 1] - mesh[i]) * largest *
                                     (largest / (size[i] + size[i + 1] + largest + std::numeric_limits<double>::min()));
                const double value = std::max(std::abs(dot_n(N, row.data(), grid.data() + i * N)),
                                              std::abs(dot_n(N, row.data(), grid.data() + (i + 1) * N)));
                if (!(moved > EVENT_RELATIVE_TOLERANCE * value)) continue;
                rough[i] = 1;
                any = true;
            }
            if (any) {
                read = slope_reader(y);
                for (size_t i = 0; i < nm; ++i)
                    if ((i + 1 < nm && rough[i]) || (i > 0 && rough[i - 1])) rates[i] = read(mesh[i]);
            }
        }
        timers::Scoped tm_roots(timers::PEAK_ROOTS);
        std::vector<double> roots;
        for (size_t i = 1; i + 1 < nm; ++i) {
            if (rates[i] == 0.0) roots.push_back(mesh[i]);
        }
        const double xtol = std::max(std::nextafter(duration, INF) - duration,
                                     std::numeric_limits<double>::min());
        const double rtol = 4.0 * MACHINE_EPSILON;
        auto opposite = [](double a, double b) {
            return (a < 0. && b > 0.) || (a > 0. && b < 0.);
        };
        auto solve = [&](double lo, double hi, double left, double right, bool in_rough) {
            auto evaluate = [&](double t) -> double {
                if (t == lo) return left;
                if (t == hi) return right;
                if (in_rough) return read(t);
                search.state(*this, t, z_tmp);
                return dot_n(N, rd.data(), z_tmp.data());
            };
            ++search.roots;
            return cpp_brentq(evaluate, lo, hi, left, right, xtol, rtol);
        };
        // The turning point of the derivative in the cell i: from the cell's left mesh
        // state, steps of the propagator tables (h 2^-l, l = 0 .. L: the base step repeated, then each finer level
        // once) are taken while the curvature row keeps the sign it has at the left end and the step stays inside
        // the cell: the last grid point of level L before its sign change, one table product per step.  mid: its
        // time, slope: the derivative there.
        auto turning_point = [&](size_t i, double& mid, double& slope) {
            const Dyn& d = search.tables(*this);
            const double cap = mesh[i + 1] - mesh[i];
            const bool negative = second[i] < 0.0;
            std::vector<double> z(grid.begin() + static_cast<std::ptrdiff_t>(i * N),
                                   grid.begin() + static_cast<std::ptrdiff_t>((i + 1) * N));
            std::vector<double> zm(z.size()), inc(static_cast<size_t>(n));
            double off = 0.0;
            for (int32_t l = 0; l <= d.L; ++l) {
                const double step = std::ldexp(d.h, -l);
                const Matrix& E = d.E(l);
                while (off + step < cap) {
                    bl.gemv(false, n, N, 1.0, E.ptr(), z.data(), 0.0, inc.data());
                    zm = z;
                    for (int32_t q = 0; q < n; ++q) zm[q] += inc[q];
                    ++search.states;
                    const double c = dot_n(N, curvature.data(), zm.data());
                    if (!(negative ? c < 0.0 : c > 0.0)) break;
                    z.swap(zm);
                    off += step;
                    if (l > 0) break;            // a finer level is taken at most once
                }
            }
            mid = mesh[i] + off;
            slope = dot_n(N, rd.data(), z.data());
        };
        for (size_t i = 0; i + 1 < nm; ++i) {
            const double lo = mesh[i], hi = mesh[i+1], left = rates[i], right = rates[i+1];
            if (opposite(left, right)) {
                roots.push_back(solve(lo, hi, left, right, rough[i]));
            } else if ((second[i] < 0. && second[i+1] > 0. && left >= 0. && right >= 0.) ||
                       (second[i] > 0. && second[i+1] < 0. && left <= 0. && right <= 0.)) {
                // A derivative extremum can separate two stationary points: the derivative there, at the turning
                // point (the sign change of the curvature row) located on the cell's own dyadic grid
                double mid, slope;
                turning_point(i, mid, slope);
                if (mid <= lo || mid >= hi) continue;
                if (rough[i]) slope = read(mid);
                if (slope == 0.) roots.push_back(mid);
                if (opposite(left, slope)) roots.push_back(solve(lo, mid, left, slope, rough[i]));
                if (opposite(slope, right)) roots.push_back(solve(mid, hi, slope, right, rough[i]));
            }
        }
        std::sort(roots.begin(), roots.end());
        times.reserve(roots.size() + 2);
        times.push_back(0.0);
        times.insert(times.end(), roots.begin(), roots.end());
        times.push_back(duration);

        const size_t nt = times.size();
        states_flat.resize(nt * N);
        std::memcpy(states_flat.data(), za.data(), static_cast<size_t>(N) * sizeof(double));
        for (size_t i = 1; i + 1 < nt; ++i) {
            search.state(*this, times[i], z_tmp);
            std::memcpy(states_flat.data() + i * N, z_tmp.data(), static_cast<size_t>(N) * sizeof(double));
        }
        std::memcpy(states_flat.data() + (nt - 1) * N, zb.data(), static_cast<size_t>(N) * sizeof(double));
    }
    timers::Scoped tm_vals(timers::PEAK_VALUES);
    found.resize(times.size());
    values(y, times.data(), states_flat.data(), static_cast<int32_t>(times.size()), found.data());
}

bool OrdinaryPiece::sampled_extremum(const Expression& y, double sign, double lo, double hi, PeakSearch& search,
                                     double& offset, double& value) const {
    const std::vector<double>& slope = slopes(y).first;
    std::vector<double> z;
    auto rate = [&](double t) {
        search.state(*this, t, z);
        return sign * dot_n(net->N, slope.data(), z.data());
    };
    const double rising = rate(lo), falling = rate(hi);
    if (!(rising > 0.0 && falling < 0.0)) return false;
    ++search.roots;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (hi - lo <= 1e-15 * std::max(std::abs(ta + mid), 1e-300)) break;
        (rate(mid) > 0.0 ? lo : hi) = mid;
    }
    offset = 0.5 * (lo + hi);
    search.state(*this, offset, z);
    values(y, &offset, z.data(), 1, &value);
    return true;
}

std::vector<double> OrdinaryPiece::mean_squares() const {
    std::vector<double> out(za);
    for (double& v : out) v *= v;
    std::lock_guard<std::mutex> lk(mtx_);
    const Matrix& factor = moments_locked().factor;         // of the increments in the coordinates of the balanced flow
    const BalancedFlow& bf = alg->get_balanced_flow();
    const size_t na = bf.active.size();
    for (size_t i = 0; i < na; ++i) {
        double sum = 0.0;
        for (int32_t c = 0; c < factor.cols; ++c) {
            const double part = bf.scale[i] * factor(static_cast<int32_t>(i), c) + za[bf.active[i]] * factor(static_cast<int32_t>(na), c);
            sum += part * part;
        }
        out[bf.active[i]] = sum;
    }
    return out;
}

std::vector<double> OrdinaryPiece::sizes() const {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!sizes_.empty()) return sizes_;
    }
    std::vector<double> out = mean_squares();
    for (size_t c = 0; c < out.size(); ++c)
        out[c] = std::max(0.5 * (std::abs(za[c]) + std::abs(zb[c])), std::sqrt(std::max(out[c], 0.0)));
    std::lock_guard<std::mutex> lk(mtx_);
    return sizes_ = std::move(out);
}

double OrdinaryPiece::terms(const Expression& y) const {
    return duration() * abs_dot_n(net->N, output(y).data(), sizes().data());
}

double OrdinaryPiece::phase_error() const {
    alg->ensure_eigvals();
    return 2.0 * MACHINE_EPSILON * alg->eig_omega_max * duration();
}

OrdinaryPiece::Chained OrdinaryPiece::chain(const Expression& y, const std::vector<double>& w) const {
    // the complex E-form of [[M - j w, za / s], [0, 0]], s a power of 2 near max |za|
    const int32_t N = net->N;
    const Matrix& M = generator();
    const std::vector<double>& row = output(y);
    double largest = 0.0;
    for (int32_t i = 0; i < N; ++i) largest = std::max(largest, std::abs(za[i]));
    const double unit = largest > 0.0 ? std::exp2(std::round(std::log2(largest))) : 1.0;
    Chained out;
    for (const double rate : w) out.bounds.push_back(chain_bound(y, rate));
    CMatrix augmented;
    for (const double rate : w) {
        augmented.resize(N + 1, N + 1);
        std::fill(augmented.data.begin(), augmented.data.end(), std::complex<double>(0.0, 0.0));
        for (int32_t i = 0; i < N; ++i) {
            for (int32_t j = 0; j < N; ++j) augmented(i, j) = std::complex<double>(M(i, j), i == j ? -rate : 0.0);
            augmented(i, N) = std::complex<double>(za[i] / unit, 0.0);
        }
        const CMatrix E = expm_e_complex(augmented, duration());
        std::complex<double> sum(0.0, 0.0);
        for (int32_t i = 0; i < N; ++i) sum += (E(i, N) * unit) * row[i];
        out.terms.push_back(sum);
    }
    return out;
}

double OrdinaryPiece::chain_bound(const Expression& y, double w) const {
    return (MACHINE_EPSILON * (0.1 * (generator().norm1() + std::abs(w)) * duration() + net->N + 2) + phase_error()) * terms(y);
}

// by the resolvent, or by the doubling chain where its error bound asks for it
void OrdinaryPiece::transform(const Expression& y, double at, FourierIntegrals& query) const {
    const int32_t N = net->N, nk = static_cast<int32_t>(query.kw.size());
    const auto& bl = BlasLapack::instance();
    const double tau = duration(), g = static_cast<double>(N + 2) * MACHINE_EPSILON;
    const Matrix& M = generator();
    const std::vector<double>& r = output(y);
    const std::vector<double> size_of = sizes();
    const double turned = phase_error();           // of the state at the end, relative to the sizes
    const std::vector<std::complex<double>> rc_buf(r.begin(), r.end());
    std::vector<std::complex<double>> rhs(N), X(N), W(N), terms(nk);
    std::vector<int32_t> chained;                  // the frequencies left to the chain
    auto& factors = query.factors[&M];
    factors.resize(static_cast<size_t>(nk));
    auto finite = [](const std::vector<std::complex<double>>& v) {
        return std::all_of(v.begin(), v.end(), [](const std::complex<double>& c) { return std::isfinite(c.real()) && std::isfinite(c.imag()); });
    };
    // the term by the solve, and whether it is accepted
    auto resolvent = [&](int32_t ki) {
        const double w_k = query.kw[ki];
        FourierIntegrals::Factor& fac = factors[static_cast<size_t>(ki)];
        if (fac.lu.empty()) {
            fac.lu.resize(static_cast<size_t>(N) * N);     // column-major M - j w_k
            for (int32_t col = 0; col < N; ++col)
                for (int32_t row = 0; row < N; ++row)
                    fac.lu[static_cast<size_t>(col) * N + row] = std::complex<double>(M(row, col), row == col ? -w_k : 0.0);
            fac.valid = bl.zgetrf_col(N, N, fac.lu.data(), N, fac.pivots) == 0;
        }
        if (!fac.valid) return false;
        const std::complex<double> turn(std::cos(-w_k * tau), std::sin(-w_k * tau));
        for (int32_t i = 0; i < N; ++i) rhs[i] = turn * zb[i] - za[i];
        X = rhs;
        W = rc_buf;                                        // the adjoint: the transpose, not conjugated
        if (bl.zgetrs_col('N', N, 1, fac.lu.data(), N, fac.pivots, X.data(), N) != 0 ||
            bl.zgetrs_col('T', N, 1, fac.lu.data(), N, fac.pivots, W.data(), N) != 0 || !finite(X) || !finite(W))
            return false;
        std::complex<double> sum(0.0, 0.0);
        double size = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            sum += X[i] * r[i];
            size += std::abs(X[i]) * std::abs(r[i]);
        }
        if (!std::isfinite(sum.real()) || !std::isfinite(sum.imag())) return false;
        terms[ki] = sum;
        if (query.method != 0) return true;
        double bound = g * size;
        for (int32_t row = 0; row < N; ++row) {
            std::complex<double> ax(0.0, 0.0);
            double abs_ax = 0.0;
            for (int32_t col = 0; col < N; ++col) {
                const std::complex<double> entry(M(row, col), row == col ? -w_k : 0.0);
                ax += entry * X[col];
                abs_ax += std::abs(entry) * std::abs(X[col]);
            }
            bound += std::abs(W[row]) *
                     (std::abs(rhs[row] - ax) + g * (abs_ax + std::abs(rhs[row]) + std::abs(za[row]) + std::abs(zb[row])) +
                      turned * size_of[row]);
        }
        if (!(bound <= std::max(query.limit, chain_bound(y, w_k)))) return false;
        query.bound[ki] += bound;
        return true;
    };
    for (int32_t ki = 0; ki < nk; ++ki)
        if (query.method == 2 || !resolvent(ki)) chained.push_back(ki);
    if (!chained.empty()) {
        std::vector<double> w;
        for (const int32_t ki : chained) w.push_back(query.kw[ki]);
        const Chained found = chain(y, w);
        for (size_t i = 0; i < chained.size(); ++i) {
            terms[chained[i]] = found.terms[i];
            query.bound[chained[i]] += found.bounds[i];
        }
        query.eform += static_cast<int32_t>(chained.size());
    }
    for (int32_t ki = 0; ki < nk; ++ki) {
        const double angle = -query.kw[ki] * at;
        query.out[ki] += std::complex<double>(std::cos(angle), std::sin(angle)) * terms[ki];
    }
}

// ============================================================================
// PrecisePiece
// ============================================================================
namespace {
// the pair row i of the output rows from the exact stamps
PairState output_row(const PairMatrix& Y, int32_t i) {
    PairState row(Y.cols());
    std::copy_n(Y.hi.row(i), Y.cols(), row.hi.begin());
    std::copy_n(Y.lo.row(i), Y.cols(), row.lo.begin());
    return row;
}

// pair_dot of a pair row and a pair state (the binary64 value is .hi)
DD row_dot(const PairState& row, const PairState& z) {
    DD out;
    pair_dot(row.hi.data(), row.lo.data(), z.hi.data(), z.lo.data(), row.size(), out.hi, out.lo);
    return out;
}

// (a pair) times a binary64 factor, its binary64 value (pair_times)
double times(DD a, double f) {
    double h, l;
    pair_times(a.hi, a.lo, f, h, l);
    return h;
}
} // namespace

PrecisePiece::PrecisePiece(std::shared_ptr<const CompiledNet> net_, std::shared_ptr<const Alg> alg_, double ta_, double tb_,
                           const double* za_, const double* zb_, double h_, const Dyn& d, double duration, PairState start_,
                           const PairState& end_)
    : OrdinaryPiece(std::move(net_), std::move(alg_), ta_, tb_, za_, zb_, h_),
      start(start_.empty() ? PairState(za_, net->N) : std::move(start_)), end(end_), extended(d.extended),
      duration_(duration), top_(d.precise_top), M_(d.precise_M), map_(d.precise_proj), Y_(d.precise_Y) {
    const PairMatrix& M = M_->rows;
    for (int32_t i = 0; i < net->n; ++i) {
        bool zero = true;
        for (int32_t j = 0; j < M.cols() && zero; ++j) zero = M.hi(i, j) == 0.0 && M.lo(i, j) == 0.0;
        if (!zero) active_.push_back(i);
    }
}

const PairState& PrecisePiece::mean() const {
    std::lock_guard<std::mutex> lock(pair_mtx_);
    if (mean_.empty()) mean_ = pair_mean(M_->rows, start, duration_);
    return mean_;
}

// int (row z) dt: the row at the pair mean times the duration, in pair arithmetic
double PrecisePiece::integral(const PairState& row) const {
    return duration_ > 0.0 ? times(row_dot(row, mean()), duration_) : 0.0;
}

double PrecisePiece::magnitude(const Expression& y) const {
    const double offsets[2] = {0.0, duration_};
    std::vector<double> ends = za;
    ends.insert(ends.end(), zb.begin(), zb.end());
    double found[2];
    values(y, offsets, ends.data(), 2, found);
    return std::max(duration_ * 0.5 * (std::abs(found[0]) + std::abs(found[1])),
                    std::sqrt(std::max(duration_ * product(y, nullptr), 0.0)));
}

std::vector<double> PrecisePiece::mean_squares() const {
    const PairMatrix& squares = gramian();
    std::vector<double> out(static_cast<size_t>(net->N));
    for (int32_t i = 0; i < net->N; ++i) out[i] = squares.hi(i, i);
    return out;
}

const PairMatrix& PrecisePiece::gramian() const {
    std::lock_guard<std::mutex> lock(pair_mtx_);
    if (gramian_.rows() == 0) gramian_ = pair_gramian(M_->rows, start, duration_);
    return gramian_;
}

// the errors: those of the pair chain on the terms of y, and of y the rounding of the storage values in the generator, of the
// frequency, the duration and the result
OrdinaryPiece::Chained PrecisePiece::chain(const Expression& y, const std::vector<double>& w) const {
    const int32_t N = net->N, K = static_cast<int32_t>(w.size());
    const PairMatrix mean = pair_transform(M_->rows, start, duration_, w);
    const PairState& row = y.pair_row(*Y_);
    PairState column(N);
    auto part = [&](int32_t k) {
        for (int32_t i = 0; i < N; ++i) {
            column.hi[i] = mean.hi(i, k);
            column.lo[i] = mean.lo(i, k);
        }
        return times(row_dot(row, column), duration_);
    };
    const double size = terms(y), whole = magnitude(y);
    const double norm = generator().norm1();
    Chained out;
    for (int32_t k = 0; k < K; ++k) {
        out.terms.emplace_back(part(k), part(K + k));
        out.bounds.push_back(PAIR_UNIT * (N + (norm + std::abs(w[k])) * duration_) * size +
                             (MACHINE_EPSILON + phase_error()) * whole);
    }
    return out;
}

double PrecisePiece::pair_product(const PairState& a, const PairState& b) const {
    // a row that reads only states the configuration keeps constant (zero generator rows)
    // multiplies the other row's first moment; otherwise a^T W b times the duration, W the pair mean of z z^T
    auto constant = [&](const PairState& r) {
        return std::none_of(active_.begin(), active_.end(), [&](int32_t i) { return r.hi[i] != 0.0 || r.lo[i] != 0.0; });
    };
    const bool constant_a = constant(a);
    if (constant_a || constant(b)) {
        const DD value = row_dot(constant_a ? a : b, start), linear = row_dot(constant_a ? b : a, mean());
        DD p;
        pair_mul(value.hi, value.lo, linear.hi, linear.lo, p.hi, p.lo);
        return times(p, duration_);
    }
    const PairMatrix& squares = gramian();
    const int32_t N = squares.rows();
    PairState projected(N);
    for (int32_t i = 0; i < N; ++i)
        pair_dot(squares.hi.row(i), squares.lo.row(i), b.hi.data(), b.lo.data(), N, projected.hi[i], projected.lo[i]);
    return times(row_dot(a, projected), duration_);
}

void PrecisePiece::integrals(int32_t, std::vector<double>& out) const {
    out.resize(static_cast<size_t>(net->n_out));
    for (int32_t i = 0; i < net->n_out; ++i) out[i] = integral(output_row(*Y_, i));
}

void PrecisePiece::products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t,
                            std::vector<double>& out) const {
    out.resize(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        const PairState row = output_row(*Y_, a[i]);
        out[i] = pair_product(row, b ? output_row(*Y_, (*b)[i]) : row);
    }
}

double PrecisePiece::linear(const Expression& y) const { return integral(y.pair_row(*Y_)); }

double PrecisePiece::product(const Expression& a, const Expression* b) const {
    return pair_product(a.pair_row(*Y_), (b ? *b : a).pair_row(*Y_));
}

void PrecisePiece::partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const {
    const PairState& row = y.pair_row(*Y_);
    out.assign(offsets.size(), 0.0);
    for (size_t i = 0; i < offsets.size(); ++i)
        if (offsets[i] > 0.0) out[i] = times(row_dot(row, pair_mean(M_->rows, start, offsets[i])), offsets[i]);
}

void PrecisePiece::parts(int32_t v_row, int32_t i_row, int32_t, std::vector<Part>& out) const {
    const PairState v = output_row(*Y_, v_row), i = output_row(*Y_, i_row);
    out.push_back({alg.get(), duration_, integral(i), pair_product(i, i), pair_product(v, i)});
}

void PrecisePiece::conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const {
    out.push_back({alg.get(), {}});
    for (int32_t j : diodes) out.back().values.push_back(integral(output_row(*Y_, net->swl_irow[net->nsw + j])));
}

const PairState& PrecisePiece::Sampler::state(double offset) {
    const int32_t n = piece_.net->n;
    if (offset <= 0.0 && !piece_.map_->valid()) return piece_.start;
    if (offset >= piece_.duration_ && !piece_.end.empty()) return piece_.end;
    if (base_.empty()) {
        // a new configuration reads the right limit on its constraint manifold
        base_ = piece_.start;
        pair_project(*piece_.map_, base_);
    }
    if (offset <= 0.0) return base_;
    if (powers_.empty() && !cached_power_) {
        cached_ = piece_.dyn_weak.lock();
        if (!cached_ || cached_->precise_M != piece_.M_ || cached_->h != piece_.h || cached_->precise_top != piece_.top_) {
            for (const auto& level : physical_levels(piece_.M_->rows, n, piece_.h, piece_.top_))
                restored_.emplace_back(pair_projected_table(level, *piece_.map_));
        }
        if (restored_.empty()) cached_power_ = true;
        else powers_.push_back(restored_[0]);
    }
    // whole steps by doublings of the base step, the fraction by table steps down to the Taylor level and one point
    // of the Taylor series below it: the step tables map any state onto the constraint manifold; the series from a state
    // on it stays there
    const PairState* z = &base_;
    size_t index = 0;
    double fine = 0.0;
    sample_dyadics(offset / piece_.h, std::numeric_limits<int32_t>::max(), [&](int level) {
        if (level > piece_.top_) {
            fine += std::ldexp(1.0, piece_.top_ - level);
            return;
        }
        if (index < prefix_.size() && prefix_[index].first == level) {
            z = &prefix_[index++].second;
            return;
        }
        prefix_.resize(index);
        if (tile_length_ > index) tile_valid_ = false;
        PairState next = *z;
        if (level > 0) {
            pair_step(cached_power_ ? cached_->precise_table(level) : restored_[static_cast<size_t>(level)], next);
        } else {
            const size_t bit = static_cast<size_t>(-level);
            if (cached_power_) {
                // the powers of the configuration's tables are kept with them
                pair_step(*cached_->pair_power(static_cast<int32_t>(bit)), next);
            } else {
                while (powers_.size() <= bit) powers_.emplace_back(pair_doubled(powers_.back().rows));
                pair_step(powers_[bit], next);
            }
        }
        prefix_.emplace_back(level, std::move(next));
        z = &prefix_.back().second;
        ++index;
    });
    if (fine <= 0.0) return *z;
    if (!tile_valid_ || tile_length_ != index) {
        tile_ = pair_series(*piece_.M_, n, std::ldexp(piece_.h, -piece_.top_), *z, 16);
        tile_length_ = index;
        tile_valid_ = true;
    }
    sample_ = pair_combine(tile_, fine);
    return sample_;
}

// From the recorded binary64 states where the output does not cancel there, on the pair trajectory where it does (e.g. a
// current read across a small resistance).  The row is the one from the exact stamps (rounded once): the binary64 output
// rows of a stiff configuration carry the condition of its solve
void PrecisePiece::values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const {
    if (!y.refine_samples()) return OrdinaryPiece::values(y, offsets, states, count, out);
    const PairState& row = y.pair_row(*Y_);
    Sampler sampler(*this);
    for (int32_t i : cancelling(row.hi, states, count, out)) out[i] = row_dot(row, sampler.state(offsets[i])).hi;
}

// on the pair trajectory (the binary64 state carries the rounding of the stepping)
double PrecisePiece::value(const Expression& y, bool at_end) const {
    if (!y.refine_samples()) return RecordedPiece::value(y, at_end);
    return row_dot(y.pair_row(*Y_), Sampler(*this).state(at_end ? duration_ : 0.0)).hi;
}

// The states of the precise flow on the pair trajectory; those of binary64 stepping (also on tables from the exact stamps)
// as they are: the criterion of the configuration holds its current readout within the event tolerance (config.cpp dynamics)
void PrecisePiece::diode_readings(const double* offsets, const double* states, int32_t count, std::vector<Diodes>& out) const {
    if (!extended) return RecordedPiece::diode_readings(offsets, states, count, out);
    const int32_t nd = net->nd, constant = net->n + net->ic;
    std::vector<PairState> rows;
    for (int32_t j = 0; j < nd; ++j) {
        const bool on = alg->key[net->nsw + j] != 0;
        rows.push_back(output_row(*Y_, (on ? net->swl_irow : net->swl_vrow)[net->nsw + j]));
        if (!on) pair_accumulate(rows.back().hi[constant], rows.back().lo[constant], -net->d_vf[j], 0.0);
    }
    out.push_back({alg.get(), {}});
    Sampler sampler(*this);
    for (int32_t s = 0; s < count; ++s) {
        const PairState& z = sampler.state(offsets[s]);
        for (const PairState& row : rows) out.back().values.push_back(row_dot(row, z).hi);
    }
}

const Expression::Slopes& PrecisePiece::slopes(const Expression& y) const {
    return y.refine_samples() ? y.pair_slopes(*Y_, M_->rows).rounded : OrdinaryPiece::slopes(y);
}

std::function<double(double)> PrecisePiece::slope_reader(const Expression& y) const {
    const PairState& rate = y.pair_slopes(*Y_, M_->rows).first;
    return [&rate, sampler = std::make_shared<Sampler>(*this)](double offset) { return row_dot(rate, sampler->state(offset)).hi; };
}

bool PrecisePiece::hidden(const Expression& y, PeakSearch& search) const {
    std::vector<double> ends = za;
    ends.insert(ends.end(), zb.begin(), zb.end());
    double unused[2];
    if (!cancelling(y.pair_row(*Y_).hi, ends.data(), 2, unused).empty()) return true;
    const Expression::Slopes& rows = slopes(y);
    if (duration_ <= 0.0 || !rows.curved) return false;
    const auto grid = search.grid(*this);
    const int32_t N = net->N;
    for (size_t i = 0; i < grid->mesh.size(); ++i) {
        const double* z = grid->states.data() + i * static_cast<size_t>(N);
        if (abs_dot_n(N, rows.first.data(), z) * 32.0 * MACHINE_EPSILON > std::abs(dot_n(N, rows.first.data(), z))) return true;
    }
    return false;
}

// On the pair trajectory where binary64 states hide the output or its slope: the points of the mesh, and the stationary points
// between them, the derivative bisected in local time to adjacent offsets.  An output whose second derivative row is zero
// is read at the ends only
void PrecisePiece::extrema(const Expression& y, PeakSearch& search, std::vector<double>& offsets,
                           std::vector<double>& found) const {
    if (!y.refine_samples() || !hidden(y, search)) return OrdinaryPiece::extrema(y, search, offsets, found);
    Sampler sampler(*this);
    const PairState &row = y.pair_row(*Y_), &rate = y.pair_slopes(*Y_, M_->rows).first;
    const bool curved = slopes(y).curved;
    auto observe = [&](double offset, double& value, double& slope) {
        const PairState& state = sampler.state(offset);
        value = row_dot(row, state).hi;
        slope = row_dot(rate, state).hi;
    };
    auto record = [&](double offset, double value) {
        offsets.push_back(offset);
        found.push_back(value);
    };
    double left = 0.0, value, before;
    observe(left, value, before);
    record(left, value);
    if (!curved || duration_ <= 0.0) {
        observe(duration_, value, before);
        return record(duration_, value);
    }
    for (const auto& [right, step] : extrema_mesh(*alg, duration_)) {
        double at_right, after;
        observe(right, at_right, after);
        if ((before < 0 && 0 < after) || (before > 0 && 0 > after)) {
            // An early extremum can be much closer to the opening than one
            // ulp of the entire interval. Bisect in local time until adjacent.
            double lo = left, hi = right, mid, candidate, slope;
            for (;;) {
                mid = lo + (hi - lo) * 0.5;
                observe(mid, candidate, slope);
                if (mid == lo || mid == hi || slope == 0) break;
                ((slope > 0) == (before > 0) ? lo : hi) = mid;
            }
            record(mid, candidate);
        }
        record(right, at_right);
        left = right;
        before = after;
    }
}

// ============================================================================
// SlidingPiece
// ============================================================================
namespace {
constexpr int32_t SLIDING_QUAD_POINTS = 8;
constexpr double SLIDING_EXTREMUM_RTOL = 1e-13;
constexpr double PEAK_HEIGHT_MARGIN = 4.0;   // height of a peak over its node, times that of the parabola through the nodes
constexpr double PEAK_END_STEP = 1e-4;       // of the gap to the next node: offset at which the slope at an end is read
void gauss_legendre8(double* x, double* w) {
    static const double xs[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    static const double ws[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    for (int i = 0; i < 4; ++i) {
        x[3 - i] = -xs[i];
        w[3 - i] = ws[i];
        x[4 + i] = xs[i];
        w[4 + i] = ws[i];
    }
}

// the intervals between the nodes ts (values vs of f there) in which a stationary point of sgn f can exceed the largest of
// the values
std::vector<std::pair<double, double>> peak_brackets(const std::vector<double>& ts, const std::vector<double>& vs,
                                                     double sgn, const std::function<double(double)>& f) {
    double top = -INF, size = 0.0;
    for (double v : vs) {
        top = std::max(top, sgn * v);
        size = std::max(size, std::abs(v));
    }
    const double rounding = 16.0 * MACHINE_EPSILON * size;
    std::vector<std::pair<double, double>> out;
    for (size_t i = 1; i + 1 < ts.size(); ++i) {
        const double up = sgn * (vs[i] - vs[i - 1]), down = sgn * (vs[i] - vs[i + 1]);
        if (!(up > 0.0 && down >= 0.0)) continue;
        const double hl = ts[i] - ts[i - 1], hr = ts[i + 1] - ts[i];
        const double curvature = (up / hl + down / hr) / (hl + hr), slope = up / hl - curvature * hl;
        if (sgn * vs[i] + PEAK_HEIGHT_MARGIN * slope * slope / (4.0 * curvature) > top && std::max(up, down) > rounding)
            out.push_back({ts[i - 1], ts[i + 1]});
    }
    const size_t last = ts.size() - 1;
    for (const auto& [end, inner] : {std::pair<size_t, size_t>{0, 1}, {last, last - 1}}) {
        if (ts[end] == ts[inner] || !(sgn * vs[end] >= sgn * vs[inner])) continue;
        const double rise = sgn * (f(ts[end] + PEAK_END_STEP * (ts[inner] - ts[end])) - vs[end]);
        if (rise > rounding && sgn * vs[end] + rise / PEAK_END_STEP > top)
            out.push_back({std::min(ts[end], ts[inner]), std::max(ts[end], ts[inner])});
    }
    return out;
}
} // namespace

SlidingPiece::SlidingPiece(std::shared_ptr<const CompiledNet> net_, std::vector<std::shared_ptr<const Alg>> configurations,
                           SlidingMode mode_, double ta_, double tb_, const double* za_, const double* zb_, SlidingFlow flow_)
    : RecordedPiece(std::move(net_), std::move(configurations), ta_, tb_, za_, zb_), mode(std::move(mode_)),
      flow(std::move(flow_)), edges_(sliding_panels(mode, tb - ta, flow)), nodes_(on_panels(edges_)) {}

void SlidingPiece::states(const double* offsets, int32_t count, PeakSearch&, double* out) const {
    for (int32_t i = 0; i < count; ++i) flow(offsets[i], out + static_cast<size_t>(i) * za.size());
}

SlidingPiece::Nodes SlidingPiece::on_panels(const std::vector<double>& edges) const {
    double x[8], w[8];
    gauss_legendre8(x, w);
    std::vector<double> points;
    for (double xi : x) points.push_back(0.5 * (xi + 1.0));
    Nodes nodes;
    for (size_t s = 0; s + 1 < edges.size(); ++s) {
        const double h = edges[s + 1] - edges[s];
        for (int i = 0; i < SLIDING_QUAD_POINTS; ++i) {
            nodes.offsets.push_back(edges[s] + h * points[static_cast<size_t>(i)]);
            nodes.weights.push_back(0.5 * h * w[i]);
        }
    }
    nodes.states = sliding_states(mode, edges, points, flow);
    const int32_t count = static_cast<int32_t>(nodes.offsets.size());
    nodes.shares = Matrix(count, mode.k, 0.0);
    nodes.mix = Matrix(count, 1 << mode.k, 0.0);
    for (int32_t q = 0; q < count; ++q) {
        mode.lam(nodes.states.row(q), nodes.shares.row(q));
        sliding_mix_weights(nodes.shares.row(q), mode.k, nodes.mix.row(q));
    }
    return nodes;
}

template <class F>
double SlidingPiece::integrated(const Nodes& nodes, F&& f) const {
    double sum = 0.0;
    for (int32_t q = 0; q < nodes.states.rows; ++q) {
        double y = 0.0;
        for (size_t b = 0; b < algs.size(); ++b) y += nodes.mix(q, static_cast<int32_t>(b)) * f(b, nodes.states.row(q));
        sum += nodes.weights[static_cast<size_t>(q)] * y;
    }
    return sum;
}

std::vector<const double*> SlidingPiece::rows(const Expression& y) const {
    std::vector<const double*> out;
    for (const auto& a : algs) out.push_back(y.row(*a).data());
    return out;
}

void SlidingPiece::integrals(int32_t, std::vector<double>& out) const {
    out.resize(static_cast<size_t>(net->n_out));
    for (int32_t i = 0; i < net->n_out; ++i)
        out[i] = integrated(nodes_, [&](size_t b, const double* z) { return dot_n(net->N, algs[b]->Y.row(i), z); });
}

void SlidingPiece::products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t,
                            std::vector<double>& out) const {
    out.resize(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = integrated(nodes_, [&](size_t c, const double* z) {
            const double first = dot_n(net->N, algs[c]->Y.row(a[i]), z);
            return first * (b ? dot_n(net->N, algs[c]->Y.row((*b)[i]), z) : first);
        });
}

double SlidingPiece::linear(const Expression& y) const {
    const auto r = rows(y);
    return integrated(nodes_, [&](size_t b, const double* z) { return dot_n(net->N, r[b], z); });
}

double SlidingPiece::product(const Expression& a, const Expression* b) const {
    const auto ra = rows(a), rb = rows(b ? *b : a);
    return integrated(nodes_, [&](size_t c, const double* z) { return dot_n(net->N, ra[c], z) * dot_n(net->N, rb[c], z); });
}

void SlidingPiece::partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const {
    const auto r = rows(y);
    out.assign(offsets.size(), 0.0);
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (offsets[i] <= 0.0) continue;
        std::vector<double> part;
        for (double e : edges_)
            if (e < offsets[i]) part.push_back(e);
        part.push_back(offsets[i]);
        out[i] = integrated(on_panels(part), [&](size_t b, const double* z) { return dot_n(net->N, r[b], z); });
    }
}

void SlidingPiece::parts(int32_t v_row, int32_t i_row, int32_t, std::vector<Part>& out) const {
    for (size_t b = 0; b < algs.size(); ++b) {
        Part p{algs[b].get(), 0.0, 0.0, 0.0, 0.0};
        for (int32_t q = 0; q < nodes_.states.rows; ++q) {
            const double w = nodes_.weights[static_cast<size_t>(q)] * nodes_.mix(q, static_cast<int32_t>(b));
            const double i = dot_n(net->N, p.alg->Y.row(i_row), nodes_.states.row(q));
            p.time += w;
            p.i += w * i;
            p.ii += w * i * i;
            p.vi += w * i * dot_n(net->N, p.alg->Y.row(v_row), nodes_.states.row(q));
        }
        out.push_back(p);
    }
}

void SlidingPiece::conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const {
    for (size_t b = 0; b < algs.size(); ++b) {
        out.push_back({algs[b].get(), {}});
        for (int32_t j : diodes)
            out.back().values.push_back(integrated(nodes_, [&](size_t c, const double* z) {
                return c == b ? dot_n(net->N, algs[b]->Ydi.row(j), z) : 0.0;
            }));
    }
}

double SlidingPiece::averaged(const std::vector<const double*>& rows, const double* z, const double* weights) const {
    double y = 0.0;
    for (size_t b = 0; b < rows.size(); ++b) y += weights[b] * dot_n(net->N, rows[b], z);
    return y;
}

std::vector<double> SlidingPiece::at_nodes(const Expression& y) const {
    const auto r = rows(y);
    std::vector<double> out;
    for (int32_t q = 0; q < nodes_.states.rows; ++q) out.push_back(averaged(r, nodes_.states.row(q), nodes_.mix.row(q)));
    return out;
}

void SlidingPiece::values(const Expression& y, const double*, const double* states, int32_t count, double* out) const {
    const auto r = rows(y);
    std::vector<double> weights(algs.size());
    for (int32_t i = 0; i < count; ++i) {
        const double* z = states + static_cast<size_t>(i) * net->N;
        mode.weights(z, weights.data());
        out[i] = averaged(r, z, weights.data());
    }
}

// the times t and values v of the least and the largest value of f over [0, duration]: the ends, the quadrature nodes (f there:
// at_nodes) and the stationary points they bracket (golden section to SLIDING_EXTREMUM_RTOL of the piece)
void SlidingPiece::extremes(const std::function<double(double)>& f, const std::vector<double>& at_nodes, double t[2],
                            double v[2]) const {
    const double tau = duration();
    std::vector<double> ts{0.0}, vs{f(0.0)};
    ts.insert(ts.end(), nodes_.offsets.begin(), nodes_.offsets.end());
    vs.insert(vs.end(), at_nodes.begin(), at_nodes.end());
    ts.push_back(tau);
    vs.push_back(f(tau));
    for (int s = 0; s < 2; ++s) {
        const double sgn = s == 0 ? -1.0 : 1.0;
        size_t ib = 0;
        for (size_t i = 1; i < ts.size(); ++i)
            if (sgn * vs[i] > sgn * vs[ib]) ib = i;
        double tbest = ts[ib], vbest = vs[ib];
        for (const auto& [low, high] : peak_brackets(ts, vs, sgn, f)) {
            const double g = 0.5 * (std::sqrt(5.0) - 1.0);
            double a = low, b = high;
            double c = b - g * (b - a), d = a + g * (b - a);
            double fc = sgn * f(c), fd = sgn * f(d);
            const double tol = SLIDING_EXTREMUM_RTOL * std::max(tau, 1e-300);
            while (b - a > tol) {
                if (fc >= fd) {
                    b = d; d = c; fd = fc;
                    c = b - g * (b - a);
                    fc = sgn * f(c);
                } else {
                    a = c; c = d; fc = fd;
                    d = a + g * (b - a);
                    fd = sgn * f(d);
                }
            }
            const double tm = 0.5 * (a + b), vm = f(tm);
            if (sgn * vm > sgn * vbest) {
                tbest = tm;
                vbest = vm;
            }
        }
        t[s] = tbest;
        v[s] = vbest;
    }
}

void SlidingPiece::extrema(const Expression& y, PeakSearch&, std::vector<double>& offsets, std::vector<double>& found) const {
    std::vector<double> z(za.size());
    offsets.resize(2);
    found.resize(2);
    extremes([&](double s) {
        flow(s, z.data());
        double value;
        values(y, nullptr, z.data(), 1, &value);
        return value;
    }, at_nodes(y), offsets.data(), found.data());
}

void SlidingPiece::lam_range(std::vector<double>& lo, std::vector<double>& hi) const {
    std::vector<double> z(za.size()), lam(static_cast<size_t>(mode.k)), at_nodes(nodes_.offsets.size());
    for (int32_t i = 0; i < mode.k; ++i) {
        for (size_t q = 0; q < at_nodes.size(); ++q) at_nodes[q] = nodes_.shares(static_cast<int32_t>(q), i);
        double t[2], v[2];
        extremes([&](double s) {
            flow(s, z.data());
            mode.lam(z.data(), lam.data());
            return lam[static_cast<size_t>(i)];
        }, at_nodes, t, v);
        lo.push_back(v[0]);
        hi.push_back(v[1]);
    }
}

double SlidingPiece::magnitude(const Expression& y) const {
    const std::vector<double> values = at_nodes(y);
    double sum = 0.0;
    for (size_t q = 0; q < values.size(); ++q) sum += nodes_.weights[q] * std::abs(values[q]);
    return sum;
}

void SlidingPiece::transform(const Expression& output, double at, FourierIntegrals& query) const {
    const std::vector<double> y = at_nodes(output), &edges = edges_, &kw = query.kw;
    // Integrate the Legendre interpolant on each panel using
    // integral_{-1}^1 P_l(x) exp(-iax) dx = 2 (-i)^l j_l(a).
    constexpr int n = SLIDING_QUAD_POINTS;
    const size_t panels = edges.size() - 1;
    std::vector<std::array<double, n>> coeff(panels);
    for (auto& c : coeff) c.fill(0.0);
    double x[n], w[n];
    gauss_legendre8(x, w);
    for (int q = 0; q < n; ++q) {
        double prev = 0., cur = 1.;
        for (int l = 0; l < n; ++l) {
            const double weight = (l + 0.5) * w[q] * cur;
            for (size_t j = 0; j < panels; ++j) coeff[j][static_cast<size_t>(l)] += weight * y[j * n + static_cast<size_t>(q)];
            const double next = ((2 * l + 1) * x[q] * cur - l * prev) / (l + 1);
            prev = cur;
            cur = next;
        }
    }
    for (size_t k = 0; k < kw.size(); ++k) {
        std::complex<double> moments[n], total;
        double held = -1.0;                     // the panel width the moments hold for
        for (size_t j = 0; j < panels; ++j) {
            const double width = edges[j + 1] - edges[j];
            if (width != held) {
                std::complex<double> factor(1., 0.);
                for (int l = 0; l < n; ++l) {
                    // the spherical Bessel functions of the library take non-negative arguments: j_l(-a) = (-1)^l j_l(a)
                    const double arg = kw[k] * width / 2;
                    moments[l] = factor * (arg < 0.0 && l % 2 ? -1.0 : 1.0) * std::sph_bessel(l, std::abs(arg));
                    factor *= std::complex<double>(0., -1.);
                }
                held = width;
            }
            std::complex<double> value(0., 0.);
            for (int l = 0; l < n; ++l) value += coeff[j][static_cast<size_t>(l)] * moments[l];
            total += std::polar(width, -kw[k] * 0.5 * (edges[j] + edges[j + 1])) * value;
        }
        query.out[k] += std::polar(1.0, -kw[k] * at) * total;
    }
}

// ============================================================================
// Recorder
// ============================================================================
Recorder::Recorder(std::shared_ptr<const CompiledNet> net_,
                   std::shared_ptr<ConfigurationCache> cache_,
                   std::vector<TriggerDef> triggers_,
                   std::vector<double> sample_times)
    : net(std::move(net_)),
      cache(std::move(cache_)),
      triggers(std::move(triggers_)),
      ts(std::move(sample_times)) {}

void Recorder::set_audit_info(const std::vector<double>& viq, bool has_viq, bool near_ideal_) {
    viq_audit = viq;
    has_viq_audit = has_viq;
    near_ideal = near_ideal_;
}

void Recorder::on_begin(double t0_, double t1_, const double* z0_, const ConfigKey& key0_,
                        const int32_t* gv0_) {
    t0 = t0_;
    t1 = t1_;
    const int32_t N = net->N;
    const int32_t ngates = static_cast<int32_t>(net->gate_names.size());
    z0.assign(z0_, z0_ + N);
    z1 = z0;
    key_start = key0_;
    final_key = key0_;
    if (gv0_ && ngates > 0) gv0.assign(gv0_, gv0_ + ngates);
    else gv0.clear();
    ip = 0;
    pieces.clear();
    samples.clear();
    events.clear();
    irr_.clear();

    if (cache && net->nd > 0) {
        auto a = cache->lookup(key0_);
        const auto& bl = BlasLapack::instance();
        std::vector<double> iv(net->nd, 0.0);
        bl.gemv(false, net->nd, N, 1.0, a->Ydi.ptr(), z0_, 0.0, iv.data());
        for (int32_t di = 0; di < net->nd; ++di) {
            int32_t qrow = net->d_q_out_row[di];
            if (key0_[net->nsw + di] && net->d_xq[di] >= 0 && qrow >= 0) {
                double qv = dot_n(N, a->Y.row(qrow), z0_);
                if (qv > 0.0 && iv[di] < 0.0) {
                    irr_.emplace(di, IrrTrack{t0_, 0.0});
                }
            }
        }
    }
}

// an interval of more steps hands no grid of its step states: its samples are reached by binary powers of the step table
static constexpr int32_t STEP_GRID_MAX = 2048;

bool Recorder::needs_step_grid(int32_t K, double /*t_a*/, double t_b) const {
    if (ip >= ts.size() || ts[ip] >= t_b) return false;
    return K <= STEP_GRID_MAX;
}

void Recorder::on_piece(
    const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
    const std::shared_ptr<const Dyn>& base, bool continued,
    double t_a, double t_b, const double* z_a, const double* z_b,
    const double* Zg_or_null, int32_t ksteps,
    const std::vector<int32_t>& path, PairState&& precise_start,
    const PairState& precise_end) {
    timers::Scoped tm_(timers::REC_PIECE);
    const int32_t n = net->n;
    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    // a part on a coarser grid continues the piece of the part before it (the same flow, no event between): the piece
    // is the configuration interval, its moments and state queries those of its base propagator from its start
    auto last = continued && !d->precise_M && !pieces.empty() ? std::dynamic_pointer_cast<OrdinaryPiece>(pieces.back()) : nullptr;
    const bool extend = last && !dynamic_cast<PrecisePiece*>(last.get()) && last->alg == a && last->tb == t_a;
    if (extend) {
        last->extend(t_b, z_b);
    } else {
        // the piece does not pin the cache's propagator (power tables are the largest objects of a record);
        // queries fetch it from the cache again (PeakSearch::tables)
        if (d->precise_M) {
            // the local duration h ksteps + sum h 2^-l correctly rounded (the product's exact error included)
            ExactSum steps;
            const DD whole = exact_product(d->h, static_cast<double>(ksteps));
            steps.add(whole.hi);
            steps.add(whole.lo);
            for (int32_t level : path) steps.add(std::ldexp(d->h, -level));
            last = std::make_shared<PrecisePiece>(net, a, t_a, t_b, z_a, z_b, base->h, *d, steps.sum(), std::move(precise_start),
                                                  precise_end);
        } else {
            last = std::make_shared<OrdinaryPiece>(net, a, t_a, t_b, z_a, z_b, base->h);
        }
        last->dyn_weak = base;
        pieces.push_back(last);
    }

    // reverse-recovery charge: the piece's integral replaces the one of its earlier parts
    for (auto& [diode, recovery] : irr_) {
        std::vector<RecordedPiece::Diodes> charge;
        last->conduction({diode}, charge);
        const double share = charge[0].values[0];
        recovery.charge += share - (extend ? recovery.piece : 0.0);
        recovery.piece = share;
    }

    const double h = d->h;
    const int32_t L = d->L;
    // Even a positive interval shorter than an ulp of the clock owns its opening sample.
    auto first = ts.begin() + static_cast<ptrdiff_t>(ip);
    const bool same_tick = t_a == t_b && d->precise_M && last->duration() > 0;
    auto it_end = same_tick ? std::upper_bound(first, ts.end(), t_b) : std::lower_bound(first, ts.end(), t_b);
    const size_t i1 = static_cast<size_t>(it_end - ts.begin());
    if (i1 <= ip) return;

    timers::Scoped tm_samples_(timers::REC_SAMPLES);
    const int32_t nsamp = static_cast<int32_t>(i1 - ip);
    SampleBlock blk;
    blk.piece_idx = static_cast<int32_t>(pieces.size()) - 1;
    blk.t.assign(ts.begin() + static_cast<ptrdiff_t>(ip), ts.begin() + static_cast<ptrdiff_t>(i1));
    blk.Z.resize(nsamp, N);
    // the grid state before each sample and the fraction of a step beyond it
    std::vector<double> frac(static_cast<size_t>(nsamp));
    if (Zg_or_null != nullptr) {
        for (int32_t s = 0; s < nsamp; ++s) {
            const double dl = blk.t[s] - t_a;
            const int32_t k = std::clamp(static_cast<int32_t>(std::floor(dl / h)), 0, ksteps);
            frac[static_cast<size_t>(s)] = std::clamp((dl - static_cast<double>(k) * h) / h, 0.0, 1.0 - 1e-16);
            std::memcpy(blk.Z.row(s), Zg_or_null + static_cast<size_t>(k) * N, static_cast<size_t>(N) * sizeof(double));
        }
    } else {
        // without the grid states: whole steps by binary powers of the step table (one per distinct step count of
        // the call, StepPowers)
        const int64_t k_max = std::max<int64_t>(0, static_cast<int64_t>(std::floor((t_b - t_a) / h)));
        int64_t k_cur = 0;
        std::vector<double> z_k(z_a, z_a + N);
        StepPowers powers(d->E_top[0]);
        for (int32_t s = 0; s < nsamp; ++s) {
            const double dl = blk.t[s] - t_a;
            const int64_t k = std::clamp<int64_t>(static_cast<int64_t>(std::floor(dl / h)), 0, k_max);
            frac[static_cast<size_t>(s)] = std::clamp((dl - static_cast<double>(k) * h) / h, 0.0, 1.0 - 1e-16);
            if (k > k_cur) {
                powers.advance(k - k_cur, z_k.data());
                k_cur = k;
            }
            std::memcpy(blk.Z.row(s), z_k.data(), static_cast<size_t>(N) * sizeof(double));
        }
    }
    // the dyadic levels of the fractions: per level one product for all samples whose bit is set
    std::vector<int32_t> rows;
    Matrix sub, prod;
    for (int32_t l = 1; l <= L && n > 0; ++l) {
        rows.clear();
        bool any = false;
        for (int32_t s = 0; s < nsamp; ++s) {
            double& f = frac[static_cast<size_t>(s)];
            f *= 2.0;
            if (f >= 1.0) {
                f -= 1.0;
                rows.push_back(s);
            }
            any = any || f != 0.0;
        }
        const int32_t m = static_cast<int32_t>(rows.size());
        if (m > 0) {
            sub.resize(m, N);
            prod.resize(m, n);
            for (int32_t r = 0; r < m; ++r)
                std::memcpy(sub.row(r), blk.Z.row(rows[static_cast<size_t>(r)]),
                            static_cast<size_t>(N) * sizeof(double));
            bl.gemm(false, true, m, n, N, 1.0, sub.ptr(), N, d->E(l).ptr(), N, 0.0, prod.ptr(), n);
            for (int32_t r = 0; r < m; ++r) {
                double* zr = blk.Z.row(rows[static_cast<size_t>(r)]);
                for (int32_t j = 0; j < n; ++j) zr[j] += prod(r, j);
            }
        }
        if (!any) break;
    }
    samples.push_back(std::move(blk));
    ip = i1;
}

void Recorder::on_event(
    double t, bool is_gate, const std::shared_ptr<const Alg>& a_old,
    const ConfigKey& key_old, const ConfigKey& key_new, const double* z,
    const int32_t* gv_old_or_null, const int32_t* gv_new,
    const std::vector<std::pair<int32_t, int32_t>>& triggered_ke) {
    timers::Scoped tm_ev_(timers::REC_EVENT);
    auto a_new = cache->lookup(key_new);
    const int32_t N = net->N;
    const int32_t nsw = net->nsw;
    const int32_t nd = net->nd;
    const int32_t ns = nsw + nd;

    RecordedEvent ev;
    ev.t = t;
    ev.kind = is_gate ? "gate" : "state";
    ev.piece_idx = static_cast<int32_t>(pieces.size());

    for (int32_t j = 0; j < ns; ++j) {
        if (key_old[j] != key_new[j]) {
            ev.changes.push_back({net->swl_names[j], key_old[j], key_new[j]});
        }
    }
    for (int32_t c = 0; c < net->ncq; ++c) {
        int32_t jj = nsw + nd + c;
        if (key_old[jj] != key_new[jj]) {
            ev.changes.push_back({net->cq_els[c].name, key_old[jj], key_new[jj]});
        }
    }
    for (int32_t j = 0; j < net->nmode(); ++j) {
        int32_t jj = net->moff() + j;
        if (key_old[jj] != key_new[jj]) {
            ev.changes.push_back({net->seg[j].name, key_old[jj], key_new[jj]});
        }
    }
    if (gv_old_or_null && gv_new) {
        for (size_t gi = 0; gi < net->gate_names.size(); ++gi) {
            if (gv_old_or_null[gi] != gv_new[gi]) {
                ev.changes.push_back({"gate:" + net->gate_names[gi], gv_old_or_null[gi], gv_new[gi]});
            }
        }
    }

    ev.triggered.reserve(triggered_ke.size());
    for (const auto& ke : triggered_ke) {
        std::string ename;
        if (ke.first == EV_DON || ke.first == EV_DOFF || ke.first == EV_QOFF || ke.first == EV_IRR) {
            if (ke.second >= 0 && ke.second < nd) ename = net->d_names[ke.second];
        } else if (ke.first == EV_CQUP || ke.first == EV_CQDN) {
            if (ke.second >= 0 && ke.second < net->ncq) ename = net->cq_els[ke.second].name;
        } else if (is_mode_event(ke.first)) {
            if (ke.second >= 0 && ke.second < net->nmode()) ename = net->seg[ke.second].name;
        } else if (ke.second >= 0 && ke.second < static_cast<int32_t>(triggers.size())) {
            ename = triggers[ke.second].name;
        }
        ev.triggered.emplace_back(event_kind_name(ke.first), std::move(ename));
    }

    if (ns > 0) {
        ev.v_before.resize(ns);
        ev.i_before.resize(ns);
        ev.v_after.resize(ns);
        ev.i_after.resize(ns);
        ev.didt_before.resize(ns);
        ev.dvdt_before.resize(ns);

        const std::vector<double> fo = flow_rate(*a_old, z);
        for (int32_t j = 0; j < ns; ++j) {
            int32_t vr = net->swl_vrow[j];
            int32_t ir = net->swl_irow[j];
            ev.v_before[j] = dot_n(N, a_old->Y.row(vr), z);
            ev.i_before[j] = dot_n(N, a_old->Y.row(ir), z);
            ev.v_after[j] = dot_n(N, a_new->Y.row(vr), z);
            ev.i_after[j] = dot_n(N, a_new->Y.row(ir), z);
            ev.didt_before[j] = dot_n(N, a_old->Y.row(ir), fo.data());
            ev.dvdt_before[j] = dot_n(N, a_old->Y.row(vr), fo.data());
        }
    }

    for (int32_t di = 0; di < nd; ++di) {
        int32_t qrow = net->d_q_out_row[di];
        if (key_new[nsw + di] && net->d_xq[di] >= 0 && qrow >= 0) {
            double qv = dot_n(N, a_new->Y.row(qrow), z);
            double iv = dot_n(N, a_new->Ydi.row(di), z);
            if (qv > 0.0 && iv < 0.0) {
                irr_.emplace(di, IrrTrack{t, 0.0});
            }
        }
    }

    for (const auto& ke : triggered_ke) {
        if (ke.first == EV_IRR) {
            irr_.emplace(ke.second, IrrTrack{t, 0.0});
        } else if (ke.first == EV_QOFF) {
            auto it = irr_.find(ke.second);
            if (it != irr_.end()) {
                ev.qrr.push_back({net->d_names[ke.second], -it->second.charge, t - it->second.t_start});
                irr_.erase(it);
            } else {
                ev.qrr.push_back({net->d_names[ke.second], 0.0, 0.0});
            }
        }
    }

    events.push_back(std::move(ev));
}

void Recorder::on_sliding(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs,
                          double t_a, double t_b, const double* z_a, const double* z_b,
                          const SlidingFlow& flow, const std::vector<std::pair<std::string, std::string>>& surfaces) {
    const int32_t N = net->N;
    // the segment starts at the first crossing of the alternation: the pieces and samples recorded after it and the
    // firings of its surfaces (the chattering reversals within the event resolution) are replaced by the segment; what
    // else happened meanwhile (another comparator's crossing, a scheduled instant) stays
    while (!pieces.empty() && pieces.back()->ta >= t_a) pieces.pop_back();
    while (!samples.empty() && samples.back().piece_idx >= static_cast<int32_t>(pieces.size())) samples.pop_back();
    auto of_surface = [&](const RecordedEvent& e) {
        if (e.kind == "sliding") return true;
        if (e.kind != "state" || e.triggered.empty()) return false;
        const std::string& name = e.triggered.front().second;
        for (const auto& pair : surfaces)
            if (name == pair.first || name == pair.second) return true;
        return false;
    };
    std::vector<RecordedEvent> before, at_entry, after;
    for (auto& e : events) {
        if (e.t < t_a) {
            before.push_back(std::move(e));
        } else if (!of_surface(e)) {
            e.piece_idx = std::min(e.piece_idx, static_cast<int32_t>(pieces.size()));
            (e.t == t_a ? at_entry : after).push_back(std::move(e));
        }
    }
    events = std::move(before);
    for (auto& e : at_entry) events.push_back(std::move(e));
    ip = 0;
    while (ip < ts.size() && ts[ip] < t_a) ++ip;
    const auto p = std::make_shared<SlidingPiece>(net, configs, mode, t_a, t_b, z_a, z_b, flow);
    pieces.push_back(p);
    const int32_t pidx = static_cast<int32_t>(pieces.size()) - 1;
    RecordedEvent ev;
    ev.t = t_a;
    ev.kind = "sliding";
    ev.piece_idx = pidx;
    ev.t_end = t_b;
    ev.surfaces = surfaces;
    p->lam_range(ev.lam_min, ev.lam_max);
    ev.numeric = !mode.affine;
    events.push_back(std::move(ev));
    for (auto& e : after) events.push_back(std::move(e));
    // samples inside the segment
    size_t i1 = ip;
    while (i1 < ts.size() && ts[i1] < t_b) ++i1;
    if (i1 > ip) {
        SampleBlock blk;
        blk.piece_idx = pidx;
        blk.t.assign(ts.begin() + static_cast<std::ptrdiff_t>(ip), ts.begin() + static_cast<std::ptrdiff_t>(i1));
        blk.Z = Matrix(static_cast<int32_t>(blk.t.size()), N, 0.0);
        for (size_t k = 0; k < blk.t.size(); ++k) flow(blk.t[k] - t_a, blk.Z.row(static_cast<int32_t>(k)));
        samples.push_back(std::move(blk));
        ip = i1;
    }
}

void Recorder::on_end(double t, const double* z, const ConfigKey& key) {
    t1 = t;
    const int32_t N = net->N;
    z1.assign(z, z + N);
    final_key = key;
}

} // namespace pwlsim
