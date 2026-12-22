#include "pwlsim/record.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>

namespace pwlsim {

namespace {

inline double dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline qreal qdot_n(int32_t len, const double* a, const double* b) noexcept {
    qreal s = qreal(0);
    for (int32_t i = 0; i < len; ++i) {
        s += static_cast<qreal>(a[i]) * static_cast<qreal>(b[i]);
    }
    return s;
}

inline double matrix_norm1(const Matrix& A) noexcept {
    if (A.rows == 0 || A.cols == 0) return 0.0;
    std::vector<double> col_sum(A.cols, 0.0);
    for (int32_t r = 0; r < A.rows; ++r) {
        const double* rp = A.row(r);
        for (int32_t c = 0; c < A.cols; ++c) col_sum[c] += std::abs(rp[c]);
    }
    return *std::max_element(col_sum.begin(), col_sum.end());
}

inline uint64_t hash_doubles(const double* p, int32_t n) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, p + i, sizeof(bits));
        h ^= bits;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

// The tables of dk uniform steps of size h by binary exponentiation of the step table: E = Phi^dk - I and, with the
// first integral of the step, P = int_0^{dk h} Phi(s) ds (top rows); one pair per distinct dk, kept for the calls of
// one owner (the same operations for the same dk).
StepPowers::StepPowers(int32_t n, int32_t N, double h, const Matrix& E0_top, const Matrix* psi0_top_or_null)
    : n_(n), N_(N), h_(h), E0_(&E0_top), psi0_(psi0_top_or_null) {}

const StepPowers::Entry& StepPowers::get(int64_t dk) {
    for (const auto& e : cache_)
        if (e.dk == dk) return e;
    const auto& bl = BlasLapack::instance();
    const int32_t n = n_, N = N_;
    Entry out;
    out.dk = dk;
    Matrix pow_E = *E0_;
    out.E = Matrix::zeros(n, N);
    Matrix tmp_E(n, N);
    Matrix pow_P, tmp_P;
    if (psi0_) {
        pow_P = *psi0_;
        out.P = Matrix::zeros(n, N);
        tmp_P.resize(n, N);
    }
    int64_t rem = dk;
    while (rem > 0) {
        if (rem & 1LL) {
            if (psi0_) {
                // P = P + pow_P + pow_P[:, :n] @ E
                for (size_t i = 0; i < out.P.size(); ++i) tmp_P.data[i] = out.P.data[i] + pow_P.data[i];
                bl.gemm(false, false, n, N, n, 1.0, pow_P.ptr(), N, out.E.ptr(), N, 1.0, tmp_P.ptr(), N);
                out.P.data.swap(tmp_P.data);
            }
            // E = E + pow_E + pow_E[:, :n] @ E
            for (size_t i = 0; i < out.E.size(); ++i) tmp_E.data[i] = out.E.data[i] + pow_E.data[i];
            bl.gemm(false, false, n, N, n, 1.0, pow_E.ptr(), N, out.E.ptr(), N, 1.0, tmp_E.ptr(), N);
            out.E.data.swap(tmp_E.data);
        }
        rem >>= 1;
        if (rem > 0) {
            if (psi0_) {
                // pow_P = 2 * pow_P + pow_P[:, :n] @ pow_E
                for (size_t i = 0; i < pow_P.size(); ++i) tmp_P.data[i] = 2.0 * pow_P.data[i];
                bl.gemm(false, false, n, N, n, 1.0, pow_P.ptr(), N, pow_E.ptr(), N, 1.0, tmp_P.ptr(), N);
                pow_P.data.swap(tmp_P.data);
            }
            // pow_E = 2 * pow_E + pow_E[:, :n] @ pow_E
            for (size_t i = 0; i < pow_E.size(); ++i) tmp_E.data[i] = 2.0 * pow_E.data[i];
            bl.gemm(false, false, n, N, n, 1.0, pow_E.ptr(), N, pow_E.ptr(), N, 1.0, tmp_E.ptr(), N);
            pow_E.data.swap(tmp_E.data);
        }
    }
    cache_.push_back(std::move(out));
    return cache_.back();
}

void StepPowers::advance(int64_t dk, double* z, double* I_or_null) {
    const int32_t n = n_, N = N_;
    if (dk <= 0) return;
    const double dt = static_cast<double>(dk) * h_;
    if (n <= 0) {
        if (I_or_null)
            for (int32_t i = 0; i < N; ++i) I_or_null[i] += dt * z[i];
        return;
    }
    const auto& bl = BlasLapack::instance();
    const Entry& e = get(dk);
    if (I_or_null) {
        if (psi0_) {
            std::vector<double> inc_I(static_cast<size_t>(n), 0.0);
            bl.gemv(false, n, N, 1.0, e.P.ptr(), z, 0.0, inc_I.data());
            for (int32_t i = 0; i < n; ++i) I_or_null[i] += inc_I[static_cast<size_t>(i)];
        }
        for (int32_t i = n; i < N; ++i) I_or_null[i] += dt * z[i];
    }
    std::vector<double> dz(static_cast<size_t>(n), 0.0);
    bl.gemv(false, n, N, 1.0, e.E.ptr(), z, 0.0, dz.data());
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

thread_local bool g_refine_moments = true;
thread_local bool g_refine_samples = true;

// ============================================================================
// FactoredPiece
// ============================================================================
FactoredPiece::FactoredPiece(
    std::shared_ptr<const CompiledNet> net_,
    std::shared_ptr<const Alg> alg_,
    std::shared_ptr<const Dyn> dyn_,
    double ta_, double tb_,
    const double* za_in, const double* zb_in,
    double h_val,
    bool canonical_peaks_,
    int32_t canon_levels_,
    int32_t canon_chunk_)
    : net(std::move(net_)),
      alg(std::move(alg_)),
      dyn(std::move(dyn_)),
      ta(ta_),
      tb(tb_),
      h(h_val),
      canonical_peaks(canonical_peaks_),
      canon_h(h_val),
      canon_levels(canon_levels_),
      canon_chunk(canon_chunk_) {
    const int32_t N = alg->M.rows;
    za.assign(za_in, za_in + N);
    zb.assign(zb_in, zb_in + N);
}

void FactoredPiece::extend(double tb_new, const double* zb_new) {
    std::lock_guard<std::mutex> lk(mtx_);
    tb = tb_new;
    zb.assign(zb_new, zb_new + zb.size());
    // the moments over the duration (the increment flow and its quad form depend on the start only)
    has_basis_ = false;
    basis_ = IncrementMoments{};
    has_mean_ = false;
    mean_.clear();
    has_qmean_ = false;
    refined_mean_.clear();
    rot_cache_.clear();
}

void FactoredPiece::observe_row(const double* row_N, double* out_k) const {
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size());
    const int32_t N = alg->M.rows;
    for (int32_t i = 0; i < na; ++i) {
        out_k[i] = row_N[bf.active[i]] * bf.scale[i];
    }
    out_k[na] = BlasLapack::instance().dot(N, row_N, za.data());
    out_k[na + 1] = 0.0;
}

const Matrix& FactoredPiece::ensure_inc_flow_locked() const {
    if (!has_inc_) {
        inc_flow_ = increment_flow(alg->M, za.data(), alg->get_balanced_flow());
        inc_norm1_ = matrix_norm1(inc_flow_);
        has_inc_ = true;
    }
    return inc_flow_;
}

const IncrementMoments& FactoredPiece::ensure_basis_locked() const {
    if (!has_basis_) {
        timers::Scoped tm_(timers::P_BASIS);
        const Matrix& flow = ensure_inc_flow_locked();
        basis_ = increment_moments(flow, std::max(0.0, duration()), true);
        has_basis_ = true;
    }
    return basis_;
}

const std::vector<double>& FactoredPiece::ensure_mean_locked() const {
    if (has_basis_) return basis_.mean;
    if (!has_mean_) {
        timers::Scoped tm_(timers::P_MEAN);
        // the same first moments as increment_moments with the factor (its mean does not depend on the factor)
        mean_ = increment_moments(ensure_inc_flow_locked(), std::max(0.0, duration()), false).mean;
        has_mean_ = true;
    }
    return mean_;
}

const QMatrix& FactoredPiece::ensure_qflow_locked() const {
    if (!has_qflow_) {
        timers::Scoped tm_(timers::P_QFLOW);
        const Matrix& flow = ensure_inc_flow_locked();
        const BalancedFlow& bf = alg->get_balanced_flow();
        const int32_t na = static_cast<int32_t>(bf.active.size());
        const int32_t k = flow.rows;
        const int32_t N = alg->M.rows;
        qflow_.resize(k, k);
        for (int32_t r = 0; r < k; ++r) {
            for (int32_t c = 0; c < k; ++c) {
                qflow_(r, c) = static_cast<qreal>(flow(r, c));
            }
        }
        const bool has_storage = !(alg->cons.valid && alg->cons.x.rows > 0);
        if (has_storage && net) {

            for (int32_t idx = 0; idx < na; ++idx) {
                int32_t lump = bf.active[idx];
                if (lump < static_cast<int32_t>(net->storage_out_row.size()) &&
                    net->storage_out_row[lump] >= 0) {
                    const double* yrow = alg->Y.row(net->storage_out_row[lump]);
                    qreal denom = static_cast<qreal>(net->storage_mass[lump]) * static_cast<qreal>(bf.scale[idx]);
                    if (denom != qreal(0)) {
                        for (int32_t c = 0; c < na; ++c) {
                            qflow_(idx, c) = static_cast<qreal>(yrow[bf.active[c]]) *
                                              static_cast<qreal>(bf.scale[c]) / denom;
                        }
                        qflow_(idx, na) = qdot_n(N, yrow, za.data()) / denom;
                        qflow_(idx, na + 1) = qreal(0);
                    }
                }
            }
        }
        has_qflow_ = true;
    }
    return qflow_;
}

const std::vector<qreal>& FactoredPiece::ensure_refined_mean_locked() const {
    if (!has_qmean_) {
        timers::Scoped tm_(timers::P_QMEAN);
        refined_mean_ = refined_increment_mean(ensure_qflow_locked(), std::max(0.0, duration()));
        has_qmean_ = true;
    }
    return refined_mean_;
}

bool FactoredPiece::output_basis_direct(
    const double* obs_row, int32_t k, bool refined,
    Matrix& flow_out, std::vector<double>& aligned_out,
    std::vector<CoordTransform>& transforms_out) const {
    timers::Scoped tm_(timers::P_OBASIS);
    transforms_out.clear();
    bool any_dyn = false;
    int32_t first = 0;
    double maxabs = -1.0;
    for (int32_t i = 0; i < k - 2; ++i) {
        double a = std::abs(obs_row[i]);
        if (a > 0.0) any_dyn = true;
        if (a > maxabs) {
            maxabs = a;
            first = i;
        }
    }
    if (!any_dyn) {
        flow_out = ensure_inc_flow_locked();
        aligned_out.assign(obs_row, obs_row + k);
        return false;
    }

    const bool has_storage = !(alg->cons.valid && alg->cons.x.rows > 0) && net &&
                             !net->storage_out_row.empty();
    if (refined && has_storage) {
        QMatrix qf = ensure_qflow_locked();
        std::vector<qreal> qout(k);
        for (int32_t i = 0; i < k; ++i) qout[i] = static_cast<qreal>(obs_row[i]);
        observable_coordinates_quad(qf, qout.data(), k, transforms_out);
        flow_out.resize(k, k);
        for (int32_t r = 0; r < k; ++r) {
            for (int32_t c = 0; c < k; ++c) {
                flow_out(r, c) = static_cast<double>(qf(r, c));
            }
        }
    } else {
        flow_out = ensure_inc_flow_locked();
        observable_coordinates(flow_out, obs_row, k, transforms_out);
    }

    aligned_out.assign(k, 0.0);
    aligned_out[first] = obs_row[first];
    aligned_out[k - 2] = obs_row[k - 2];
    aligned_out[k - 1] = obs_row[k - 1];
    return !transforms_out.empty();
}

std::shared_ptr<const FactoredPiece::RotatedEntry> FactoredPiece::get_rotated_entry_locked(
    const double* obs_row, int32_t k, bool refined) const {
    RotKey key;
    key.refined = refined;
    key.vec.assign(obs_row, obs_row + k);
    key.hash = hash_doubles(obs_row, k);
    auto it = rot_cache_.find(key);
    if (it != rot_cache_.end()) return it->second;

    auto entry = std::make_shared<RotatedEntry>();
    Matrix flow_rot;
    std::vector<double> aligned;
    entry->has_transforms = output_basis_direct(obs_row, k, refined, flow_rot, aligned, entry->transforms);
    if (entry->has_transforms) {
        timers::Scoped tm_(timers::QROW_ROTATED);
        IncrementMoments rot = increment_moments(flow_rot, std::max(0.0, duration()), true);
        // projection = aligned @ rot.factor (1 x k) stored in 1 x k Matrix, or store whole rot.factor?
        // Store whole factor + aligned in projection? No, only factor and aligned are needed if another output uses transforms!
        // Actually storing rot.factor in `projection` lets `quad_rows` compute BOTH `aligned @ rot.factor` and `other @ rot.factor`!
        entry->projection = std::move(rot.factor);
    }
    rot_cache_.emplace(std::move(key), entry);
    return entry;
}

// ---- sliding segments (python: record._SlidingPiece)
namespace {
constexpr int32_t SLIDING_QUAD_INTERVALS = 32;
constexpr int32_t SLIDING_QUAD_POINTS = 8;
constexpr double SLIDING_EXTREMUM_RTOL = 1e-13;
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
void sliding_nodes(double t0, double t1, int32_t m, std::vector<double>& tq, std::vector<double>& wq) {
    double x[8], w[8];
    gauss_legendre8(x, w);
    tq.clear();
    wq.clear();
    const double h = (t1 - t0) / m;
    for (int32_t s = 0; s < m; ++s) {
        const double a = t0 + s * h;
        for (int i = 0; i < SLIDING_QUAD_POINTS; ++i) {
            tq.push_back(a + 0.5 * h * (x[i] + 1.0));
            wq.push_back(0.5 * h * w[i]);
        }
    }
}
}  // namespace

void FactoredPiece::init_sliding(const SlidingMode& m, std::vector<std::shared_ptr<const Alg>> configs,
                                 const std::function<void(double, double*)>& fl) {
    sliding = true;
    numeric = !m.affine;
    mode = m;
    algs = std::move(configs);
    flow = fl;
    const int32_t N = static_cast<int32_t>(za.size());
    const int32_t nm = 1 << mode.k;
    if (tb > ta) sliding_nodes(0.0, tb - ta, SLIDING_QUAD_INTERVALS, tq, wq);
    Zq = Matrix(static_cast<int32_t>(tq.size()), N, 0.0);
    Lq = Matrix(static_cast<int32_t>(tq.size()), mode.k, 0.0);
    Wq = Matrix(static_cast<int32_t>(tq.size()), nm, 0.0);
    for (size_t q = 0; q < tq.size(); ++q) {
        const int32_t r = static_cast<int32_t>(q);
        flow(tq[q], Zq.row(r));
        mode.lam(Zq.row(r), Lq.row(r));
        sliding_mix_weights(Lq.row(r), mode.k, Wq.row(r));
    }
}

std::vector<std::complex<double>> FactoredPiece::sliding_fourier(const std::vector<double>& y,
                                                                 const std::vector<double>& kw) const {
    // Integrate the Legendre interpolant on each panel using
    // integral_{-1}^1 P_l(x) exp(-iax) dx = 2 (-i)^l j_l(a).
    constexpr int n = SLIDING_QUAD_POINTS;
    constexpr int panels = SLIDING_QUAD_INTERVALS;
    const double width = (tb - ta) / panels;
    double x[n], w[n], coeff[panels][n] = {};
    gauss_legendre8(x, w);
    for (int q = 0; q < n; ++q) {
        double prev = 0., cur = 1.;
        for (int l = 0; l < n; ++l) {
            const double weight = (l + 0.5) * w[q] * cur;
            for (int j = 0; j < panels; ++j) coeff[j][l] += weight * y[j * n + q];
            const double next = ((2 * l + 1) * x[q] * cur - l * prev) / (l + 1);
            prev = cur;
            cur = next;
        }
    }
    std::vector<std::complex<double>> result(kw.size());
    for (size_t k = 0; k < kw.size(); ++k) {
        const double phase = kw[k] * width;
        std::complex<double> moments[n], factor(1., 0.);
        for (int l = 0; l < n; ++l) {
            moments[l] = factor * std::sph_bessel(l, phase / 2);
            factor *= std::complex<double>(0., -1.);
        }
        for (int j = 0; j < panels; ++j) {
            std::complex<double> value(0., 0.);
            for (int l = 0; l < n; ++l) value += coeff[j][l] * moments[l];
            result[k] += std::polar(width, -(j + .5) * phase) * value;
        }
    }
    return result;
}

double FactoredPiece::sliding_value(const double* rowmN, const double* z) const {
    const int32_t N = static_cast<int32_t>(za.size());
    const int32_t nm = 1 << mode.k;
    std::vector<double> w(static_cast<size_t>(nm));
    mode.weights(z, w.data());
    double acc = 0.0;
    for (int32_t b = 0; b < nm; ++b) {
        const double* r = rowmN + static_cast<size_t>(b) * N;
        double y = 0.0;
        for (int32_t j = 0; j < N; ++j) y += r[j] * z[j];
        acc += w[b] * y;
    }
    return acc;
}

double FactoredPiece::sliding_lin(const double* rowmN) const {
    const int32_t N = static_cast<int32_t>(za.size());
    const int32_t nm = 1 << mode.k;
    double acc = 0.0;
    for (int32_t q = 0; q < Zq.rows; ++q) {
        const double* zq = Zq.row(q);
        const double* wb = Wq.row(q);
        double y = 0.0;
        for (int32_t b = 0; b < nm; ++b) {
            const double* r = rowmN + static_cast<size_t>(b) * N;
            double yb = 0.0;
            for (int32_t j = 0; j < N; ++j) yb += r[j] * zq[j];
            y += wb[b] * yb;
        }
        acc += wq[q] * y;
    }
    return acc;
}

double FactoredPiece::sliding_quad(const double* amN, const double* bmN) const {
    const int32_t N = static_cast<int32_t>(za.size());
    const int32_t nm = 1 << mode.k;
    if (!bmN) bmN = amN;
    double acc = 0.0;
    for (int32_t q = 0; q < Zq.rows; ++q) {
        const double* zq = Zq.row(q);
        const double* wb = Wq.row(q);
        double y = 0.0;
        for (int32_t b = 0; b < nm; ++b) {
            const double* ra = amN + static_cast<size_t>(b) * N;
            const double* rb = bmN + static_cast<size_t>(b) * N;
            double ya = 0.0, yb = 0.0;
            for (int32_t j = 0; j < N; ++j) {
                ya += ra[j] * zq[j];
                yb += rb[j] * zq[j];
            }
            y += wb[b] * ya * yb;
        }
        acc += wq[q] * y;
    }
    return acc;
}

double FactoredPiece::sliding_partial(const double* rowmN, double dt) const {
    if (dt <= 0.0) return 0.0;
    const int32_t N = static_cast<int32_t>(za.size());
    const int32_t m = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(SLIDING_QUAD_INTERVALS * dt /
                                                                          std::max(tb - ta, 1e-300))));
    std::vector<double> tn, wn, z(N);
    sliding_nodes(0.0, dt, m, tn, wn);
    double acc = 0.0;
    for (size_t q = 0; q < tn.size(); ++q) {
        flow(tn[q], z.data());
        acc += wn[q] * sliding_value(rowmN, z.data());
    }
    return acc;
}

double FactoredPiece::sliding_share(int32_t which) const {
    double acc = 0.0;
    for (int32_t q = 0; q < Wq.rows; ++q) acc += wq[q] * Wq(q, which);
    return acc;
}

// (t_min, f_min, t_max, f_max) of f over [0, tau]: the ends, the quadrature nodes and the stationary points they
// bracket (golden section to SLIDING_EXTREMUM_RTOL of the piece; python _SlidingPiece._extremes); at_nodes: f at the
// quadrature nodes when the caller has them (column "col" of a matrix over the nodes)
void FactoredPiece::sliding_extremes(const std::function<double(double)>& f, double out[4], const Matrix* at_nodes,
                                     int32_t col) const {
    const double tau = tb - ta;
    std::vector<double> ts;
    ts.reserve(tq.size() + 2);
    ts.push_back(0.0);
    for (double x : tq) ts.push_back(x);
    ts.push_back(tau);
    std::vector<double> vs(ts.size());
    for (size_t i = 0; i < ts.size(); ++i)
        vs[i] = (at_nodes && i > 0 && i + 1 < ts.size()) ? (*at_nodes)(static_cast<int32_t>(i - 1), col) : f(ts[i]);
    for (int s = 0; s < 2; ++s) {
        const double sgn = s == 0 ? -1.0 : 1.0;
        size_t ib = 0;
        for (size_t i = 1; i < ts.size(); ++i)
            if (sgn * vs[i] > sgn * vs[ib]) ib = i;
        double tbest = ts[ib], vbest = vs[ib];
        for (ib = 1; ib + 1 < ts.size(); ++ib) {
            if (sgn * vs[ib] <= sgn * vs[ib - 1] || sgn * vs[ib] < sgn * vs[ib + 1]) continue;
            const double g = 0.5 * (std::sqrt(5.0) - 1.0);
            double a = ts[ib - 1], b = ts[ib + 1];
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
        out[2 * s] = tbest;
        out[2 * s + 1] = vbest;
    }
}

void FactoredPiece::sliding_extrema(const double* rowmN, double out[4]) const {
    const int32_t N = static_cast<int32_t>(za.size());
    std::vector<double> z(N);
    sliding_extremes([&](double s) {
        flow(s, z.data());
        return sliding_value(rowmN, z.data());
    }, out);
}

void FactoredPiece::sliding_lam_range(std::vector<double>& lo, std::vector<double>& hi) const {
    const int32_t N = static_cast<int32_t>(za.size());
    std::vector<double> z(N), l(static_cast<size_t>(mode.k));
    lo.assign(mode.k, 0.0);
    hi.assign(mode.k, 0.0);
    for (int32_t i = 0; i < mode.k; ++i) {
        double out[4];
        sliding_extremes([&](double s) {
            flow(s, z.data());
            mode.lam(z.data(), l.data());
            return l[i];
        }, out, &Lq, i);
        lo[i] = out[1];
        hi[i] = out[3];
    }
}
namespace {
// the pair row (Y row i) of the output rows from the exact stamps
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

double FactoredPiece::precise_integral(const PairState& row, double dt) const {
    // the row at the pair mean over [0, dt] times dt, in pair arithmetic (python: _FactoredPiece._precise_linear)
    if (dt <= 0.0) return 0.0;
    PairState partial;
    const PairState* mean = &partial;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (dt == duration()) {
            if (precise->mean.empty()) precise->mean = pair_mean(precise->pair_M->rows, precise->start_pair, dt);
            mean = &precise->mean;
        }
    }
    if (mean == &partial) partial = pair_mean(precise->pair_M->rows, precise->start_pair, dt);
    return times(row_dot(row, *mean), dt);
}

double FactoredPiece::precise_output(int32_t id) const {
    return precise_integral(output_row(*precise->Y, id), duration());
}

PairState FactoredPiece::precise_row(const double* coef, double c0) const {
    // python: PreciseFlow.output_row: every column j pair_dot of the output rows' column j with the coefficients (low
    // words zero), then the constant added at the constant column (the accurate pair sum on every entry)
    const auto& Y = *precise->Y;
    const int32_t N = Y.cols(), m = Y.rows();
    PairState row(N);
    std::vector<double> ch(m, 0.0), cl(m, 0.0), yh(m), yl(m);
    if (coef) std::copy_n(coef, m, ch.begin());
    for (int32_t j = 0; j < N; ++j) {
        for (int32_t i = 0; i < m; ++i) {
            yh[i] = Y.hi(i, j);
            yl[i] = Y.lo(i, j);
        }
        pair_dot(yh.data(), yl.data(), ch.data(), cl.data(), m, row.hi[j], row.lo[j]);
        pair_accumulate(row.hi[j], row.lo[j], j == net->n + net->ic ? c0 : 0.0, 0.0);
    }
    return row;
}

const PairState& FactoredPiece::PreciseSampler::state(double offset) {
    const auto& record = *piece_.precise;
    const int32_t n = piece_.net->n;
    if (!ready_) {
        map_ = manifold_map(piece_.alg->cons, n, piece_.net->m);
        ready_ = true;
    }
    if (offset <= 0.0) {
        if (!map_.valid) return record.start_pair;
        if (opening_.empty()) {
            // a new configuration reads the right limit on its constraint manifold
            opening_ = record.start_pair;
            pair_project(map_, opening_);
        }
        return opening_;
    }
    if (offset >= record.duration && !record.end_pair.empty()) return record.end_pair;
    if (powers_.empty() && !cached_power_) {
        cached_ = piece_.dyn_weak.lock();
        if (!cached_ || cached_->precise_M != record.pair_M || cached_->h != piece_.h ||
            cached_->precise_top != record.top) {
            for (const auto& level : physical_levels(record.pair_M->rows, n, piece_.h, record.top))
                restored_.emplace_back(pair_projected_table(level, map_));
        }
        if (restored_.empty()) cached_power_ = true;
        else powers_.push_back(restored_[0]);
    }
    // whole steps by doublings of the base step, the fraction by table steps down to the Taylor level and one point
    // of the Taylor series below it (python: record._precise_sampler)
    // the step tables map any state onto the constraint manifold; the series from a state on it stays there
    if (base_.size() == 0) {
        base_ = record.start_pair;
        pair_project(map_, base_);
    }
    const PairState* z = &base_;
    size_t index = 0;
    double fine = 0.0;
    sample_dyadics(offset / piece_.h, std::numeric_limits<int32_t>::max(), [&](int level) {
        if (level > record.top) {
            fine += std::ldexp(1.0, record.top - level);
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
        tile_ = pair_series(*record.pair_M, n, std::ldexp(piece_.h, -record.top), *z, 16);
        tile_length_ = index;
        tile_valid_ = true;
    }
    sample_ = pair_combine(tile_, fine);
    return sample_;
}

double FactoredPiece::precise_boundary(const double* coef, double c0, bool at_end) const {
    const auto row = precise_row(coef, c0);
    PreciseSampler sampler(*this);
    return row_dot(row, sampler.state(at_end ? precise->duration : 0.0)).hi;
}

void FactoredPiece::precise_samples(const double* coef, double c0, const double* offsets,
                                    int32_t count, double* out) const {
    const auto row = precise_row(coef, c0);
    // A rounded state can lose the terminal voltage difference of a conducting
    // branch. Apply the physical output row before rounding each sample.
    PreciseSampler sampler(*this);
    for (int32_t i = 0; i < count; ++i) out[i] = row_dot(row, sampler.state(offsets[i])).hi;
}

double FactoredPiece::precise_expression(const double* coef, double c0, double dt) const {
    return precise_integral(precise_row(coef, c0), dt);
}

double FactoredPiece::precise_product(const PairState& a, const PairState& b) const {
    // python: _FactoredPiece._physical_products: a row that reads only states the configuration keeps constant (zero
    // generator rows) multiplies the other row's first moment; otherwise a^T W b times the duration, W the pair mean
    // of z z^T
    const double dur = duration();
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (precise->active.empty() && precise->pair_M) {
            const auto& M = precise->pair_M->rows;
            for (int32_t i = 0; i < net->n; ++i) {
                bool zero = true;
                for (int32_t j = 0; j < M.cols() && zero; ++j) zero = M.hi(i, j) == 0.0 && M.lo(i, j) == 0.0;
                if (!zero) precise->active.push_back(i);
            }
        }
    }
    auto constant = [&](const PairState& r) {
        for (int32_t i : precise->active)
            if (r.hi[i] != 0.0 || r.lo[i] != 0.0) return false;
        return true;
    };
    const bool constant_a = constant(a);
    if (constant_a || constant(b)) {
        const DD value = row_dot(constant_a ? a : b, precise->start_pair);
        const PairState* mean;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (precise->mean.empty()) precise->mean = pair_mean(precise->pair_M->rows, precise->start_pair, dur);
            mean = &precise->mean;
        }
        const DD linear = row_dot(constant_a ? b : a, *mean);
        double ph, pl;
        pair_mul(value.hi, value.lo, linear.hi, linear.lo, ph, pl);
        return times(DD{ph, pl}, dur);
    }
    const PairMatrix* W;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (precise->gramian.rows() == 0)
            precise->gramian = pair_gramian(precise->pair_M->rows, precise->start_pair, dur);
        W = &precise->gramian;
    }
    const int32_t N = W->rows();
    PairState projected(N);
    for (int32_t i = 0; i < N; ++i)
        pair_dot(W->hi.row(i), W->lo.row(i), b.hi.data(), b.lo.data(), N, projected.hi[i], projected.lo[i]);
    return times(row_dot(a, projected), dur);
}

double FactoredPiece::precise_output_product(int32_t a, int32_t b) const {
    return precise_product(output_row(*precise->Y, a), output_row(*precise->Y, b));
}

double FactoredPiece::precise_expr_product(const double* a, double a0, const double* b, double b0) const {
    const auto row = precise_row(a, a0);
    return precise_product(row, b ? precise_row(b, b0) : row);
}
double FactoredPiece::lin_one(const double* row_N) const {
    std::vector<double> out;
    lin_many_ptr(row_N, 1, out);
    return out[0];
}

void FactoredPiece::lin_many(const Matrix& rows, std::vector<double>& out) const {
    if (precise && (&rows == &alg->Y || &rows == &alg->Ydi)) {
        out.resize(rows.rows);
        for (int32_t i = 0; i < rows.rows; ++i)
            out[i] = precise_output(&rows == &alg->Y ? i : net->swl_irow[net->nsw + i]);
        return;
    }
    lin_many_ptr(rows.ptr(), rows.rows, out);
}

void FactoredPiece::lin_many_ptr(const double* rows_ptr, int32_t nrows, std::vector<double>& out) const {
    if (sliding) {
        const int32_t W = sliding_width();
        out.assign(nrows, 0.0);
        for (int32_t k = 0; k < nrows; ++k) out[k] = sliding_lin(rows_ptr + static_cast<size_t>(k) * W);
        return;
    }
    timers::Scoped tm_(timers::P_LIN);
    out.assign(nrows, 0.0);
    const double dur = duration();
    if (nrows <= 0 || dur <= 0.0) return;

    const int32_t N = alg->M.rows;
    if (precise) {
        for (int32_t i = 0; i < nrows; ++i) out[i] = precise_integral(PairState(rows_ptr + static_cast<size_t>(i) * N, N), dur);
        return;
    }
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size());
    const int32_t k = na + 2;

    std::lock_guard<std::mutex> lk(mtx_);
    const std::vector<double>& mean = ensure_mean_locked();
    const double amp = std::max(1.0, inc_norm1_ * dur);

    const auto& bl = BlasLapack::instance();
    std::vector<double> obs(k);
    std::vector<int32_t> sens_rows;
    for (int32_t r = 0; r < nrows; ++r) {
        const double* rp = rows_ptr + static_cast<size_t>(r) * N;
        observe_row(rp, obs.data());
        double avg = bl.dot(k, obs.data(), mean.data());
        double sc = 0.0;
        for (int32_t c = 0; c < k; ++c) {
            sc += std::abs(obs[c]) * std::abs(mean[c]);
        }
        out[r] = avg;
        if (sc > 32.0 * std::abs(avg) && amp * MACHINE_EPSILON * sc > 1e-10 * std::abs(avg)) {
            sens_rows.push_back(r);
        }
    }

    if (!sens_rows.empty() && g_refine_moments) {
        const std::vector<qreal>& qmean = ensure_refined_mean_locked();
        for (int32_t r : sens_rows) {
            const double* rp = rows_ptr + static_cast<size_t>(r) * N;
            qreal qavg = qdot_n(N, rp, za.data());
            for (int32_t i = 0; i < na; ++i) {
                qreal c_i = static_cast<qreal>(rp[bf.active[i]]) * static_cast<qreal>(bf.scale[i]);
                qavg += c_i * qmean[i];
            }
            out[r] = static_cast<double>(qavg);
        }
    }

    for (int32_t r = 0; r < nrows; ++r) out[r] *= dur;
}

// python _FactoredPiece.quad_rows: a row without dynamic coordinates (a DC source's voltage, a constant input) is
// constant over the interval: int c y dt = c int y dt from the first moments (lin), not through the second-moment
// factor (whose rounding in stiff intervals is not that of the first moments).  Returns true with the value.
bool FactoredPiece::constant_product(const double* ra, const double* rb, double& out) const {
    const BalancedFlow& bf = alg->get_balanced_flow();
    auto is_const = [&](const double* r) {
        for (int32_t k : bf.active) if (r[k] != 0.0) return false;
        return true;
    };
    const int32_t N = static_cast<int32_t>(za.size());
    auto value = [&](const double* r) {
        double v = 0.0;
        for (int32_t j = 0; j < N; ++j) v += r[j] * za[j];
        return v;
    };
    if (is_const(ra)) {
        out = value(ra) * lin_one(rb);
        return true;
    }
    if (is_const(rb)) {
        out = value(rb) * lin_one(ra);
        return true;
    }
    return false;
}

double FactoredPiece::quad_one(const double* row_a_N, const double* row_b_N_or_null) const {
    if (sliding) return sliding_quad(row_a_N, row_b_N_or_null);
    {
        double v = 0.0;
        if (duration() > 0.0 && constant_product(row_a_N, row_b_N_or_null ? row_b_N_or_null : row_a_N, v)) return v;
    }
    const int32_t N = alg->M.rows;
    Matrix Ya(1, N);
    std::memcpy(Ya.ptr(), row_a_N, static_cast<size_t>(N) * sizeof(double));
    std::vector<double> out;
    if (row_b_N_or_null) {
        Matrix Yb(1, N);
        std::memcpy(Yb.ptr(), row_b_N_or_null, static_cast<size_t>(N) * sizeof(double));
        quad_many(Ya, &Yb, out);
    } else {
        quad_many(Ya, nullptr, out);
    }
    return out[0];
}

void FactoredPiece::quad_many(const Matrix& Ya, const Matrix* Yb_or_null, std::vector<double>& out) const {
    if (sliding) {
        out.assign(Ya.rows, 0.0);
        for (int32_t k = 0; k < Ya.rows; ++k) out[k] = sliding_quad(Ya.row(k), Yb_or_null ? Yb_or_null->row(k) : nullptr);
        return;
    }
    if (precise) {
        out.resize(Ya.rows);
        for (int32_t i = 0; i < Ya.rows; ++i) {
            if (&Ya == &alg->Y && (!Yb_or_null || Yb_or_null == &Ya)) {
                out[i] = precise_output_product(i, i);
            } else {
                const PairState a(Ya.row(i), Ya.cols);
                out[i] = precise_product(a, Yb_or_null ? PairState(Yb_or_null->row(i), Ya.cols) : a);
            }
        }
        return;
    }
    quad_many_core(Ya, Yb_or_null, out);
    if (duration() <= 0.0) return;
    for (int32_t k = 0; k < Ya.rows; ++k) {
        double v = 0.0;
        if (constant_product(Ya.row(k), Yb_or_null ? Yb_or_null->row(k) : Ya.row(k), v)) out[k] = v;
    }
}

void FactoredPiece::quad_many_core(const Matrix& Ya, const Matrix* Yb_or_null, std::vector<double>& out) const {
    timers::Scoped tm_(timers::P_QUAD);
    const int32_t nrows = Ya.rows;
    out.assign(nrows, 0.0);
    const double dur = duration();
    if (nrows <= 0 || dur <= 0.0) return;

    std::vector<int32_t> idx(nrows);
    for (int32_t i = 0; i < nrows; ++i) idx[i] = i;

    if (!Yb_or_null) {
        quad_many_indexed(Ya, idx.data(), nullptr, nrows, out);
        return;
    }

    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size());
    const int32_t k = na + 2;
    const auto& bl = BlasLapack::instance();

    std::lock_guard<std::mutex> lk(mtx_);
    const Matrix& factor = ensure_basis_locked().factor;
    const int32_t fcols = factor.cols;
    if (fcols <= 0) return;

    Matrix a(nrows, k), b(nrows, k);
    for (int32_t r = 0; r < nrows; ++r) {
        observe_row(Ya.row(r), a.row(r));
        observe_row(Yb_or_null->row(r), b.row(r));
    }

    Matrix left(nrows, fcols), right(nrows, fcols);
    bl.gemm(false, false, nrows, fcols, k, 1.0, a.ptr(), k, factor.ptr(), fcols, 0.0, left.ptr(), fcols);
    bl.gemm(false, false, nrows, fcols, k, 1.0, b.ptr(), k, factor.ptr(), fcols, 0.0, right.ptr(), fcols);

    Matrix abs_f(k, fcols);
    for (size_t i = 0; i < factor.size(); ++i) abs_f.data[i] = std::abs(factor.data[i]);
    Matrix abs_a(nrows, k), abs_b(nrows, k), sc_l(nrows, fcols), sc_r(nrows, fcols);
    for (size_t i = 0; i < a.size(); ++i) {
        abs_a.data[i] = std::abs(a.data[i]);
        abs_b.data[i] = std::abs(b.data[i]);
    }
    bl.gemm(false, false, nrows, fcols, k, 1.0, abs_a.ptr(), k, abs_f.ptr(), fcols, 0.0, sc_l.ptr(), fcols);
    bl.gemm(false, false, nrows, fcols, k, 1.0, abs_b.ptr(), k, abs_f.ptr(), fcols, 0.0, sc_r.ptr(), fcols);

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
    std::vector<double> rot_a(k), rot_b(k), p_a, p_b;
    for (int32_t r = 0; r < nrows; ++r) {
        const double* lp = left.row(r);
        const double* rp = right.row(r);
        out[r] = dot_n(fcols, lp, rp);

        double ls = 0.0, lsig = 0.0, rs = 0.0, rsig = 0.0;
        const double* slp = sc_l.row(r);
        const double* srp = sc_r.row(r);
        for (int32_t c = 0; c < fcols; ++c) {
            ls = std::max(ls, slp[c]);
            lsig = std::max(lsig, std::abs(lp[c]));
            rs = std::max(rs, srp[c]);
            rsig = std::max(rsig, std::abs(rp[c]));
        }
        if (g_refine_moments && (ls > 32.0 * lsig || rs > 32.0 * rsig)) {
            const double* first = a.row(r);
            const double* second = b.row(r);
            if (ls * rsig < rs * lsig) std::swap(first, second);
            bool refined = (ls * sqrt_eps > lsig) || (rs * sqrt_eps > rsig);
            auto entry = get_rotated_entry_locked(first, k, refined);
            if (!entry->has_transforms || entry->projection.cols <= 0) continue;
            const int32_t pcols = entry->projection.cols;
            p_a.resize(pcols);
            p_b.resize(pcols);

            int32_t first_idx = 0;
            double maxabs = -1.0;
            for (int32_t i = 0; i < k - 2; ++i) {
                double av = std::abs(first[i]);
                if (av > maxabs) { maxabs = av; first_idx = i; }
            }
            rot_a.assign(k, 0.0);
            rot_a[first_idx] = first[first_idx];
            rot_a[k - 2] = first[k - 2];
            rot_a[k - 1] = first[k - 1];

            rot_b.assign(second, second + k);
            for (const auto& tr : entry->transforms) {
                double pv = rot_b[tr.pivot];
                for (int32_t j = 0; j < k; ++j) rot_b[j] -= pv * tr.change[j];
            }
            bl.gemv(true, k, pcols, 1.0, entry->projection.ptr(), rot_a.data(), 0.0, p_a.data());
            bl.gemv(true, k, pcols, 1.0, entry->projection.ptr(), rot_b.data(), 0.0, p_b.data());
            out[r] = dot_n(pcols, p_a.data(), p_b.data());
        }
    }

    for (int32_t r = 0; r < nrows; ++r) out[r] *= dur;
}

void FactoredPiece::quad_many_indexed(
    const Matrix& Y, const int32_t* rows_a, const int32_t* rows_b_or_null,
    int32_t nrows, std::vector<double>& out) const {
    if (sliding) {
        out.assign(nrows, 0.0);
        for (int32_t k = 0; k < nrows; ++k)
            out[k] = sliding_quad(Y.row(rows_a[k]), rows_b_or_null ? Y.row(rows_b_or_null[k]) : nullptr);
        return;
    }
    if (precise && &Y == &alg->Y) {
        out.resize(nrows);
        for (int32_t i = 0; i < nrows; ++i)
            out[i] = precise_output_product(rows_a[i], rows_b_or_null ? rows_b_or_null[i] : rows_a[i]);
        return;
    }
    quad_many_indexed_core(Y, rows_a, rows_b_or_null, nrows, out);
    if (duration() <= 0.0) return;
    // products with a constant row from the first moments (constant_product)
    for (int32_t k = 0; k < nrows; ++k) {
        double v = 0.0;
        const double* ra = Y.row(rows_a[k]);
        const double* rb = rows_b_or_null ? Y.row(rows_b_or_null[k]) : ra;
        if (constant_product(ra, rb, v)) out[k] = v;
    }
}

void FactoredPiece::quad_many_indexed_core(
    const Matrix& Y, const int32_t* rows_a, const int32_t* rows_b_or_null,
    int32_t nrows, std::vector<double>& out) const {
    timers::Scoped tm_(timers::P_QUADX);
    out.assign(nrows, 0.0);
    const double dur = duration();
    if (nrows <= 0 || dur <= 0.0) return;

    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t na = static_cast<int32_t>(bf.active.size());
    const int32_t k = na + 2;
    const auto& bl = BlasLapack::instance();

    std::lock_guard<std::mutex> lk(mtx_);
    const Matrix& factor = ensure_basis_locked().factor;
    const int32_t fcols = factor.cols;
    if (fcols <= 0) return;

    Matrix a(nrows, k);
    for (int32_t r = 0; r < nrows; ++r) {
        observe_row(Y.row(rows_a[r]), a.row(r));
    }
    Matrix b;
    if (rows_b_or_null) {
        b.resize(nrows, k);
        for (int32_t r = 0; r < nrows; ++r) {
            observe_row(Y.row(rows_b_or_null[r]), b.row(r));
        }
    }

    Matrix left(nrows, fcols), right;
    bl.gemm(false, false, nrows, fcols, k, 1.0, a.ptr(), k, factor.ptr(), fcols, 0.0, left.ptr(), fcols);
    if (rows_b_or_null) {
        right.resize(nrows, fcols);
        bl.gemm(false, false, nrows, fcols, k, 1.0, b.ptr(), k, factor.ptr(), fcols, 0.0, right.ptr(), fcols);
    }

    Matrix abs_f(k, fcols);
    for (size_t i = 0; i < factor.size(); ++i) abs_f.data[i] = std::abs(factor.data[i]);
    Matrix abs_a(nrows, k), sc_l(nrows, fcols);
    for (size_t i = 0; i < a.size(); ++i) abs_a.data[i] = std::abs(a.data[i]);
    bl.gemm(false, false, nrows, fcols, k, 1.0, abs_a.ptr(), k, abs_f.ptr(), fcols, 0.0, sc_l.ptr(), fcols);

    Matrix abs_b, sc_r;
    if (rows_b_or_null) {
        abs_b.resize(nrows, k);
        sc_r.resize(nrows, fcols);
        for (size_t i = 0; i < b.size(); ++i) abs_b.data[i] = std::abs(b.data[i]);
        bl.gemm(false, false, nrows, fcols, k, 1.0, abs_b.ptr(), k, abs_f.ptr(), fcols, 0.0, sc_r.ptr(), fcols);
    }

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
    std::vector<double> rot_a(k), rot_b(k), p_a, p_b;
    for (int32_t r = 0; r < nrows; ++r) {
        const double* lp = left.row(r);
        const double* rp = rows_b_or_null ? right.row(r) : lp;
        out[r] = dot_n(fcols, lp, rp);

        double ls = 0.0, lsig = 0.0;
        const double* slp = sc_l.row(r);
        for (int32_t c = 0; c < fcols; ++c) {
            ls = std::max(ls, slp[c]);
            lsig = std::max(lsig, std::abs(lp[c]));
        }
        double rs = ls, rsig = lsig;
        if (rows_b_or_null) {
            rs = 0.0; rsig = 0.0;
            const double* srp = sc_r.row(r);
            for (int32_t c = 0; c < fcols; ++c) {
                rs = std::max(rs, srp[c]);
                rsig = std::max(rsig, std::abs(rp[c]));
            }
        }
        if (g_refine_moments && (ls > 32.0 * lsig || rs > 32.0 * rsig)) {
            {
                const double ratio = std::max(ls / std::max(lsig, 1e-300), rs / std::max(rsig, 1e-300));
                timers::count(ratio < 1e2 ? timers::QROW_R2 : ratio < 1e3 ? timers::QROW_R3 : ratio < 1e4 ? timers::QROW_R4
                              : ratio < 1e6 ? timers::QROW_R6 : timers::QROW_RBIG);
            }
            const double* first = a.row(r);
            const double* second = rows_b_or_null ? b.row(r) : first;
            if (rows_b_or_null && ls * rsig < rs * lsig) std::swap(first, second);
            bool refined = (ls * sqrt_eps > lsig) || (rs * sqrt_eps > rsig);
            auto entry = get_rotated_entry_locked(first, k, refined);
            if (!entry->has_transforms || entry->projection.cols <= 0) continue;
            const int32_t pcols = entry->projection.cols;
            p_a.resize(pcols);
            p_b.resize(pcols);

            int32_t first_idx = 0;
            double maxabs = -1.0;
            for (int32_t i = 0; i < k - 2; ++i) {
                double av = std::abs(first[i]);
                if (av > maxabs) { maxabs = av; first_idx = i; }
            }
            rot_a.assign(k, 0.0);
            rot_a[first_idx] = first[first_idx];
            rot_a[k - 2] = first[k - 2];
            rot_a[k - 1] = first[k - 1];

            bl.gemv(true, k, pcols, 1.0, entry->projection.ptr(), rot_a.data(), 0.0, p_a.data());
            if (!rows_b_or_null) {
                out[r] = dot_n(pcols, p_a.data(), p_a.data());
            } else {
                rot_b.assign(second, second + k);
                for (const auto& tr : entry->transforms) {
                    double pv = rot_b[tr.pivot];
                    for (int32_t j = 0; j < k; ++j) rot_b[j] -= pv * tr.change[j];
                }
                bl.gemv(true, k, pcols, 1.0, entry->projection.ptr(), rot_b.data(), 0.0, p_b.data());
                out[r] = dot_n(pcols, p_a.data(), p_b.data());
            }
        }
    }

    for (int32_t r = 0; r < nrows; ++r) out[r] *= dur;
}

double FactoredPiece::partial_integral(const double* row_N, double dt) const {
    if (sliding) return sliding_partial(row_N, dt);
    if (dt <= 0.0) return 0.0;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t k = static_cast<int32_t>(bf.active.size()) + 2;
    std::vector<double> obs(k);
    observe_row(row_N, obs.data());
    std::lock_guard<std::mutex> lk(mtx_);
    const Matrix& flow = ensure_inc_flow_locked();
    IncrementMoments mom = increment_moments(flow, dt, false);
    return dt * dot_n(k, obs.data(), mom.mean.data());
}

void FactoredPiece::partial_integrals(const double* row_N, const double* dts, int32_t count, double* out) const {
    if (sliding) {
        for (int32_t k = 0; k < count; ++k) out[k] = sliding_partial(row_N, dts[k]);
        return;
    }
    // int_0^dt zeta, zeta(s) = e^{F s} zeta0, zeta0 = [0; 1; 1] (increment_flow layout).  The first offset of an
    // ascending run takes the moments of partial_integral (Gauss / doubling) and zeta(dt) from its exponential; each
    // later offset continues by the augmented propagator of the step s:
    //     d/dt [I; zeta] = [zeta; F zeta]  ->  [I; zeta](dt + s) = [I; zeta](dt) + P(s) [I; zeta](dt),
    // P(s) = e^{A s} - I, cached for up to 4 step sizes per call (a step within 2 ulps of a cached one reuses it).
    if (count <= 0) return;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t k = static_cast<int32_t>(bf.active.size()) + 2;
    const int32_t m = 2 * k;
    std::vector<double> obs(k);
    observe_row(row_N, obs.data());
    Matrix flow;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        flow = ensure_inc_flow_locked();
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
    for (int32_t i = 0; i < count; ++i) {
        const double dt = dts[i];
        if (dt <= 0.0) {
            out[i] = 0.0;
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
                auto Es = expm_e_top(gen, m - 2, 1.0, 0, TAYLOR_NORM_LIMIT, false);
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
            auto Ez = expm_e_top(genf, k - 2, 1.0, 0, TAYLOR_NORM_LIMIT, false);
            for (int32_t r = 0; r < k - 2; ++r) v[k + r] = Ez[0](r, k - 2) + Ez[0](r, k - 1);
            v[2 * k - 2] = 1.0;
            v[2 * k - 1] = 1.0;
        }
        dt_prev = dt;
        out[i] = dot_n(k, obs.data(), v.data());
    }
}

void FactoredPiece::output_values(
    const double* row_N, const double* durations, const double* states_kxN,
    int32_t count, double* out) const {
    if (sliding) {
        // the averaged output sum_b w_b r_b z of the mixed row
        const int32_t N = static_cast<int32_t>(za.size());
        for (int32_t k = 0; k < count; ++k) out[k] = sliding_value(row_N, states_kxN + static_cast<size_t>(k) * N);
        return;
    }
    if (count <= 0) return;
    const int32_t N = alg->M.rows;
    const BalancedFlow& bf = alg->get_balanced_flow();
    const int32_t k = static_cast<int32_t>(bf.active.size()) + 2;

    std::vector<double> mags(count);
    std::vector<int32_t> sens;
    for (int32_t i = 0; i < count; ++i) {
        const double* sp = states_kxN + static_cast<size_t>(i) * N;
        double v = 0.0, m = 0.0;
        for (int32_t j = 0; j < N; ++j) {
            v += sp[j] * row_N[j];
            m += std::abs(sp[j]) * std::abs(row_N[j]);
        }
        out[i] = v;
        mags[i] = m;
        if (m > 32.0 * std::abs(v)) sens.push_back(i);
    }

    if (sens.empty() || !g_refine_samples) return;

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);
    bool refined = false;
    for (int32_t idx : sens) {
        if (mags[idx] * sqrt_eps > std::abs(out[idx])) { refined = true; break; }
    }

    timers::Scoped tm_refine(timers::OUTVAL_REFINE);
    std::vector<double> obs(k), aligned;
    observe_row(row_N, obs.data());
    Matrix flow_rot;
    std::vector<CoordTransform> trs;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        output_basis_direct(obs.data(), k, refined, flow_rot, aligned, trs);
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
        auto Es = expm_e_top(gen, n_top, 1.0, 0, TAYLOR_NORM_LIMIT, false);
        return std::move(Es[0]);
    };
    const auto& bl = BlasLapack::instance();
    double dt_prev = -1.0;
    for (int32_t idx : sens) {
        const double dt = durations[idx];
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
        if (!stepped) {
            if (dt > 0.0) {
                Matrix E_top = exp_top(dt);
                for (int32_t r = 0; r < n_top; ++r) w[r] = E_top(r, k - 2) + E_top(r, k - 1);
            } else {
                std::fill(w.begin(), w.end(), 0.0);
            }
        }
        dt_prev = dt;
        double acc = aligned[k - 2];
        for (int32_t r = 0; r < n_top; ++r) {
            if (aligned[r] != 0.0) acc += w[r] * aligned[r];
        }
        out[idx] = acc;
    }
}

// ============================================================================
// Recorder
// ============================================================================
Recorder::Recorder(std::shared_ptr<const CompiledNet> net_,
                   std::shared_ptr<ConfigurationCache> cache_,
                   std::vector<TriggerDef> triggers_,
                   std::vector<double> sample_times,
                   bool store_integrals_,
                   int32_t piece_steps_full_,
                   bool canonical_peaks_)
    : net(std::move(net_)),
      cache(std::move(cache_)),
      triggers(std::move(triggers_)),
      ts(std::move(sample_times)),
      store_integrals(store_integrals_),
      piece_steps_full(piece_steps_full_),
      canonical_peaks(canonical_peaks_) {}

void Recorder::PartStart::reset(const std::shared_ptr<const Dyn>& d_, std::vector<double>&& offset_, const double* z,
                                int32_t N, int64_t K_, const std::vector<int32_t>& path_) {
    d = d_;
    offset = std::move(offset_);
    z_a.assign(z, z + N);
    grid_sum.clear();
    grid_end.clear();
    K = K_;
    path = path_;
}

std::vector<double> Recorder::PartStart::integral(const Matrix& M, int32_t n, int32_t N) const {
    const auto& bl = BlasLapack::instance();
    std::vector<double> I = offset;
    I.resize(static_cast<size_t>(N), 0.0);
    const auto ps = d->get_first_integrals(M);
    const double h = d->h;
    std::vector<double> z, inc(static_cast<size_t>(std::max(n, 0)));
    if (!grid_end.empty()) {
        // the whole steps: the first integral of the step applied to the sum of their start states
        if (n > 0) {
            bl.gemv(false, n, N, 1.0, (*ps)[0].ptr(), grid_sum.data(), 0.0, inc.data());
            for (int32_t i = 0; i < n; ++i) I[static_cast<size_t>(i)] += inc[static_cast<size_t>(i)];
        }
        for (int32_t i = n; i < N; ++i) I[static_cast<size_t>(i)] += h * grid_sum[static_cast<size_t>(i)];
        z = grid_end;
    } else {
        z = z_a;
        StepPowers powers(n, N, h, d->E_top[0], &(*ps)[0]);
        powers.advance(K, z.data(), I.data());
    }
    for (int32_t l : path) {
        const double tl = h * std::ldexp(1.0, -l);
        if (n > 0) {
            bl.gemv(false, n, N, 1.0, (*ps)[static_cast<size_t>(l)].ptr(), z.data(), 0.0, inc.data());
            for (int32_t i = 0; i < n; ++i) I[static_cast<size_t>(i)] += inc[static_cast<size_t>(i)];
        }
        for (int32_t i = n; i < N; ++i) I[static_cast<size_t>(i)] += tl * z[static_cast<size_t>(i)];
        if (n > 0) {
            bl.gemv(false, n, N, 1.0, d->E(l).ptr(), z.data(), 0.0, inc.data());
            for (int32_t i = 0; i < n; ++i) z[static_cast<size_t>(i)] += inc[static_cast<size_t>(i)];
        }
    }
    return I;
}

void Recorder::set_audit_info(const std::vector<double>& viq, bool has_viq, bool near_ideal_) {
    viq_audit = viq;
    has_viq_audit = has_viq;
    near_ideal = near_ideal_;
}

void Recorder::on_begin(double t0_, double t1_, const double* z0_, const ConfigKey& key0_,
                        const int32_t* gv0_, const ConfigKey* key_prev) {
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
    gv_end = gv0;
    ip = 0;
    pieces.clear();
    samples.clear();
    events.clear();
    irr_.clear();
    part_ = PartStart{};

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
    if (key_prev && *key_prev != key0_ && cache) {
        auto a_old = cache->lookup(*key_prev);
        on_event(t0_, true, a_old, *key_prev, key0_, z0_, nullptr, gv0.empty() ? nullptr : gv0.data(), {});
    }
}

bool Recorder::needs_step_grid(int32_t K, double /*t_a*/, double t_b) const {
    if (ip >= ts.size() || ts[ip] >= t_b) return false;
    return K <= piece_steps_full && K <= 2048;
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
    const bool extend = continued && !d->precise_M && !pieces.empty() && !pieces.back()->sliding &&
                        !pieces.back()->precise && pieces.back()->alg == a && pieces.back()->tb == t_a;
    std::shared_ptr<FactoredPiece> p;
    if (extend) {
        p = pieces.back();
        p->extend(t_b, z_b);
    } else {
        int32_t cl = canonical_peaks ? (base->precise_M ? base->L : cache->options().levels) : 0;
        int32_t cc = canonical_peaks ? cache->options().chunk : 0;
        // the piece does not pin the cache's propagator (power tables are the largest objects of a record);
        // queries fetch it from the cache again (SimResult::get_piece_dyn)
        p = std::make_shared<FactoredPiece>(net, a, canonical_peaks ? base : std::shared_ptr<const Dyn>(),
                                            t_a, t_b, z_a, z_b, base->h, canonical_peaks, cl, cc);
        p->dyn_weak = base;
        if (d->precise_M) {
            p->precise = std::make_unique<FactoredPiece::PreciseRecord>();
            p->precise->top = d->precise_top;
            p->precise->extended = d->extended;
            // binary64 stepping on tables from the exact stamps hands no pair ends: the piece reads its later states,
            // the end included, on the pair trajectory from its binary64 start (python: record.piece)
            auto& rec = *p->precise;
            rec.start_pair = precise_start.empty() ? PairState(z_a, net->N) : std::move(precise_start);
            rec.end_pair = precise_end;
            rec.pair_M = d->precise_M;
            rec.Y = d->precise_Y;
            // the local duration h ksteps + sum h 2^-l correctly rounded (the product's exact error included; python:
            // record piece, math.fsum of the same terms)
            ExactSum steps;
            const DD whole = exact_product(d->h, static_cast<double>(ksteps));
            steps.add(whole.hi);
            steps.add(whole.lo);
            for (int32_t level : path) steps.add(std::ldexp(d->h, -level));
            p->precise->duration = steps.sum();
        }
        pieces.push_back(p);
    }

    // reverse-recovery charge: the piece's integral replaces the one of its earlier parts
    for (auto& kv : irr_) {
        const double share = p->precise ? p->precise_output(net->swl_irow[net->nsw + kv.first])
                                        : p->lin_one(a->Ydi.row(kv.first));
        kv.second.charge += share - (extend ? kv.second.piece : 0.0);
        kv.second.piece = share;
    }

    // the integral of the state from the piece's start to this part's start (the samples' integrals are the piece's)
    std::vector<double> offset;
    if (store_integrals) {
        if (extend) offset = part_.integral(a->M, n, N);
        else offset.assign(static_cast<size_t>(N), 0.0);
    }
    const double h = d->h;
    const int32_t L = d->L;
    // Even a positive interval shorter than an ulp of the clock owns its opening sample.
    auto first = ts.begin() + static_cast<ptrdiff_t>(ip);
    const bool same_tick = t_a == t_b && p->precise && p->precise->duration > 0;
    auto it_end = same_tick ? std::upper_bound(first, ts.end(), t_b) : std::lower_bound(first, ts.end(), t_b);
    const size_t i1 = static_cast<size_t>(it_end - ts.begin());
    const int32_t nsamp = i1 > ip ? static_cast<int32_t>(i1 - ip) : 0;
    std::shared_ptr<const std::vector<Matrix>> ps_ptr;
    if (store_integrals && nsamp > 0) ps_ptr = d->get_first_integrals(a->M);

    // this part as the start of a continuation: the integral to its start, its whole steps and its dyadic path
    if (store_integrals) part_.reset(d, std::move(offset), z_a, N, ksteps, path);
    std::vector<double>* cs_sum = nullptr;
    if (store_integrals && Zg_or_null != nullptr) {
        const double* last = Zg_or_null + static_cast<size_t>(ksteps) * N;
        part_.grid_end.assign(last, last + N);
        cs_sum = &part_.grid_sum;
    }

    timers::Scoped tm_samples_(timers::REC_SAMPLES);
    SampleBlock blk;
    if (nsamp > 0) {
        blk.aid = a->id;
        blk.alg = a;
        blk.piece_idx = static_cast<int32_t>(pieces.size()) - 1;
        blk.t.assign(ts.begin() + static_cast<ptrdiff_t>(ip), ts.begin() + static_cast<ptrdiff_t>(i1));
        blk.Z.resize(nsamp, N);
        blk.has_Ic = store_integrals;
        if (store_integrals) blk.Ic.assign_zeros(nsamp, N);
    }
    // the fractions of a step beyond each sample's grid state, then their dyadic levels: per level one product for
    // all samples whose bit is set, the integrals carried along (python: record._Rec.piece)
    std::vector<double> frac(static_cast<size_t>(nsamp), 0.0);
    auto descend = [&]() {
        std::vector<int32_t> rows;
        Matrix sub, prod;
        for (int32_t l = 1; l <= L; ++l) {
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
                for (int32_t r = 0; r < m; ++r)
                    std::memcpy(sub.row(r), blk.Z.row(rows[static_cast<size_t>(r)]),
                                static_cast<size_t>(N) * sizeof(double));
                if (store_integrals) {
                    const double tl = h * std::ldexp(1.0, -l);
                    if (n > 0) {
                        prod.resize(m, n);
                        const Matrix& psi = (*ps_ptr)[static_cast<size_t>(l)];
                        bl.gemm(false, true, m, n, N, 1.0, sub.ptr(), N, psi.ptr(), N, 0.0, prod.ptr(), n);
                    }
                    for (int32_t r = 0; r < m; ++r) {
                        double* ir = blk.Ic.row(rows[static_cast<size_t>(r)]);
                        for (int32_t j = 0; j < n; ++j) ir[j] += prod(r, j);
                        for (int32_t j = n; j < N; ++j) ir[j] += tl * sub(r, j);
                    }
                }
                if (n > 0) {
                    prod.resize(m, n);
                    bl.gemm(false, true, m, n, N, 1.0, sub.ptr(), N, d->E(l).ptr(), N, 0.0, prod.ptr(), n);
                    for (int32_t r = 0; r < m; ++r) {
                        double* zr = blk.Z.row(rows[static_cast<size_t>(r)]);
                        for (int32_t j = 0; j < n; ++j) zr[j] += prod(r, j);
                    }
                }
            }
            if (!any) break;
        }
    };
    if (Zg_or_null != nullptr) {
        // the grid states of the part, their running sums for the integrals
        std::vector<double> cs;
        if (store_integrals) {
            cs.resize(static_cast<size_t>(ksteps + 1) * N);
            for (int32_t j = 0; j < N; ++j) cs[j] = Zg_or_null[j];
            for (int32_t r = 1; r <= ksteps; ++r) {
                const double* pr = Zg_or_null + static_cast<size_t>(r) * N;
                const double* prev = cs.data() + static_cast<size_t>(r - 1) * N;
                double* cur = cs.data() + static_cast<size_t>(r) * N;
                for (int32_t j = 0; j < N; ++j) cur[j] = prev[j] + pr[j];
            }
            if (cs_sum) {
                if (ksteps > 0) cs_sum->assign(cs.data() + static_cast<size_t>(ksteps - 1) * N,
                                               cs.data() + static_cast<size_t>(ksteps) * N);
                else cs_sum->assign(static_cast<size_t>(N), 0.0);
            }
        }
        for (int32_t s = 0; s < nsamp; ++s) {
            double dl = blk.t[s] - t_a;
            int32_t k = std::clamp(static_cast<int32_t>(std::floor(dl / h)), 0, ksteps);
            double fr = std::clamp((dl - static_cast<double>(k) * h) / h, 0.0, 1.0 - 1e-16);
            std::memcpy(blk.Z.row(s), Zg_or_null + static_cast<size_t>(k) * N, static_cast<size_t>(N) * sizeof(double));
            if (store_integrals) {
                double* ir = blk.Ic.row(s);
                if (k > 0) {
                    const double* cprev = cs.data() + static_cast<size_t>(k - 1) * N;
                    if (n > 0) bl.gemv(false, n, N, 1.0, (*ps_ptr)[0].ptr(), cprev, 0.0, ir);
                    for (int32_t j = n; j < N; ++j) ir[j] = h * cprev[j];
                }
                for (int32_t j = 0; j < N; ++j) ir[j] += part_.offset[static_cast<size_t>(j)];
            }
            frac[static_cast<size_t>(s)] = fr;
        }
        descend();
    } else if (nsamp > 0) {
        // without the grid states: whole steps by binary powers of the step table (one per distinct step count of
        // the call, StepPowers), then the dyadic levels
        int64_t k_max = std::max<int64_t>(0, static_cast<int64_t>(std::floor((t_b - t_a) / h)));
        int64_t k_cur = 0;
        std::vector<double> z_k(z_a, z_a + N);
        std::vector<double> I_k(part_.offset);
        I_k.resize(static_cast<size_t>(N), 0.0);
        StepPowers powers(n, N, h, d->E_top[0], store_integrals ? &(*ps_ptr)[0] : nullptr);
        for (int32_t s = 0; s < nsamp; ++s) {
            double dl = blk.t[s] - t_a;
            int64_t ks = std::clamp<int64_t>(static_cast<int64_t>(std::floor(dl / h)), 0, k_max);
            double fr = std::clamp((dl - static_cast<double>(ks) * h) / h, 0.0, 1.0 - 1e-16);
            if (ks > k_cur) {
                powers.advance(ks - k_cur, z_k.data(), store_integrals ? I_k.data() : nullptr);
                k_cur = ks;
            }
            std::memcpy(blk.Z.row(s), z_k.data(), static_cast<size_t>(N) * sizeof(double));
            if (store_integrals) std::memcpy(blk.Ic.row(s), I_k.data(), static_cast<size_t>(N) * sizeof(double));
            frac[static_cast<size_t>(s)] = fr;
        }
        descend();
    }

    if (nsamp > 0) {
        samples.push_back(std::move(blk));
        ip = i1;
    }
}

void Recorder::on_event(
    double t, bool is_gate, const std::shared_ptr<const Alg>& a_old,
    const ConfigKey& key_old, const ConfigKey& key_new, const double* z,
    const int32_t* gv_old_or_null, const int32_t* gv_new,
    const std::vector<std::pair<int32_t, int32_t>>& triggered_ke) {
    timers::Scoped tm_ev_(timers::REC_EVENT);
    auto a_new = cache->lookup(key_new);
    const int32_t n = net->n;
    const int32_t N = net->N;
    const int32_t nsw = net->nsw;
    const int32_t nd = net->nd;
    const int32_t ns = nsw + nd;
    const auto& bl = BlasLapack::instance();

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

        std::vector<double> fo(N, 0.0);
        if (n > 0) bl.gemv(false, n, N, 1.0, a_old->M_top.ptr(), z, 0.0, fo.data());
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
                          const std::function<void(double, double*)>& flow,
                          const std::vector<std::pair<std::string, std::string>>& surfaces) {
    const int32_t N = net->N;
    // the segment starts at the first crossing of the alternation: the pieces and samples recorded after it and the
    // firings of its surfaces (the chattering reversals within the event resolution) are replaced by the segment; what
    // else happened meanwhile (another comparator's crossing, a scheduled instant) stays (python: _Rec.sliding)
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
    auto p = std::make_shared<FactoredPiece>();
    p->net = net;
    p->alg = configs[0];
    p->ta = t_a;
    p->tb = t_b;
    p->za.assign(z_a, z_a + N);
    p->zb.assign(z_b, z_b + N);
    p->init_sliding(mode, configs, flow);
    pieces.push_back(p);
    const int32_t pidx = static_cast<int32_t>(pieces.size()) - 1;
    RecordedEvent ev;
    ev.t = t_a;
    ev.kind = "sliding";
    ev.piece_idx = pidx;
    ev.t_end = t_b;
    ev.surfaces = surfaces;
    p->sliding_lam_range(ev.lam_min, ev.lam_max);
    ev.numeric = p->numeric;
    events.push_back(std::move(ev));
    for (auto& e : after) events.push_back(std::move(e));
    // samples inside the segment
    size_t i1 = ip;
    while (i1 < ts.size() && ts[i1] < t_b) ++i1;
    if (i1 > ip) {
        SampleBlock blk;
        blk.aid = configs[0]->id;
        blk.alg = configs[0];
        blk.piece_idx = pidx;
        blk.t.assign(ts.begin() + static_cast<std::ptrdiff_t>(ip), ts.begin() + static_cast<std::ptrdiff_t>(i1));
        blk.Z = Matrix(static_cast<int32_t>(blk.t.size()), N, 0.0);
        for (size_t k = 0; k < blk.t.size(); ++k) flow(blk.t[k] - t_a, blk.Z.row(static_cast<int32_t>(k)));
        blk.has_Ic = false;
        samples.push_back(std::move(blk));
        ip = i1;
    }
}

void Recorder::on_end(double t, const double* z, const ConfigKey& key, const int32_t* gv) {
    t1 = t;
    const int32_t N = net->N;
    z1.assign(z, z + N);
    final_key = key;
    if (gv && !net->gate_names.empty()) {
        gv_end.assign(gv, gv + net->gate_names.size());
    }
}

} // namespace pwlsim
