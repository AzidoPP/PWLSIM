#include "pwlsim/tiers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/config.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/propagator.hpp"
#include "pwlsim/small_linalg.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>

namespace pwlsim {
namespace {

using cd = std::complex<double>;

// the margin of the decayed modes: their parts in every guard sum to below MODE_CONTENT_MARGIN times the guard's event
// tolerance
constexpr double MODE_CONTENT_MARGIN = 1e-3;
// rounding unit of the Schur form, its reordering and the mode coefficients, in units of n eps
constexpr double MODE_ROUNDING_UNIT = 64.0;
// real flops per n^3 of building a configuration's decay tiers: the Schur form with Schur vectors (the real Schur form,
// its complex pairs triangularized), its reordering and the coarse step's arithmetic criterion (measured: 0.5 ms at
// n = 32, about 50 n^3 multiply-adds)
constexpr double MODE_TIER_COST = 100.0;

// A cluster of decay_clusters: its fastest member's step, its members (indices into the diagonal of T), the Schur form
// with the members leading (column-major ts, qs) and the estimate of sep(T11, T22) (0: not separated)
struct DecayCluster {
    double hc = 0.0;
    std::vector<int32_t> members;
    std::vector<cd> ts, qs;
    double sep = 0.0;
};

// The Schur form A_b = Q T Q^H of a balanced state matrix A_b = D^-1 A D and the clusters of the oscillatory modes on it
struct DecayClusters {
    Matrix Ab;
    std::vector<double> scale;       // D
    std::vector<cd> T;               // column-major
    double tnorm = 0.0, unit = 0.0;  // ||T||_F, MODE_ROUNDING_UNIT n eps
    std::vector<DecayCluster> found;
};

// The clusters of the oscillatory modes that set the base step of state matrix A, on
// the complex Schur form of the balanced matrix (its real Schur form with the blocks of the
// complex pairs triangularized, BlasLapack::schur_complex_of_real): every eigenvalue with Im > 0 whose
// step (mode_step) is below h_base starts, fastest first, a cluster
// unless an earlier one holds it.  A cluster is the set of eigenvalues (Im > 0) whose invariant subspace is separated
// from the rest of the spectrum at the arithmetic's resolution: ztrsen's estimate sep of sep(T11, T22) above unit
// ||T||_F; while it is not, the eigenvalue (Im > 0, in no cluster) nearest to the
// cluster joins it; while the separated subspace's angle error eps ||T||_F / sep (LAPACK Users' Guide 4.8) exceeds unit,
// the nearest eigenvalue joins it if the joined subspace has a larger sep.
DecayClusters decay_clusters(const Matrix& A, double h_base, double n_osc) {
    const auto& bl = BlasLapack::instance();
    const int32_t n = A.rows;
    const size_t nn = static_cast<size_t>(n) * n;
    DecayClusters out;
    if (!bl.balance_scale(A, out.Ab, out.scale)) {
        out.Ab = A;
        out.scale.assign(n, 1.0);
    }
    std::vector<cd>& T = out.T;
    T.assign(nn, cd(0.0, 0.0));
    std::vector<cd> Q(nn);
    std::vector<double> colAb(nn);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j) colAb[static_cast<size_t>(j) * n + i] = out.Ab(i, j);
    if (!bl.schur_complex_of_real(n, colAb.data(), T.data(), Q.data())) return out;
    double ss = 0.0;
    for (const cd& c : T) ss += std::norm(c);
    out.tnorm = std::sqrt(ss);
    out.unit = MODE_ROUNDING_UNIT * n * MACHINE_EPSILON;
    auto w = [&](int32_t i) { return T[static_cast<size_t>(i) * n + i]; };
    std::vector<int32_t> upper;
    std::vector<std::pair<double, int32_t>> resolved;
    for (int32_t i = 0; i < n; ++i) {
        if (!(w(i).imag() > 0.0)) continue;
        upper.push_back(i);
        const double hc = mode_step(w(i), n_osc);
        if (hc < h_base) resolved.push_back({hc, i});
    }
    std::sort(resolved.begin(), resolved.end());
    std::vector<bool> assigned(n, false);
    for (const auto& [hc, i] : resolved) {
        if (assigned[i]) continue;
        DecayCluster c;
        c.hc = hc;
        std::vector<bool> in(n, false);
        // the eigenvalue (Im > 0) in no cluster nearest to this one, -1 without any
        auto nearest = [&] {
            int32_t best = -1;
            double best_d = 0.0;
            for (int32_t j : upper) {
                if (assigned[j] || in[j]) continue;
                double d = INF;
                for (int32_t q : c.members) d = std::min(d, std::abs(w(j) - w(q)));
                if (best < 0 || d < best_d) {
                    best = j;
                    best_d = d;
                }
            }
            return best;
        };
        for (int32_t next = i;; next = nearest()) {
            if (next < 0) {
                c.sep = 0.0;
                break;
            }
            c.members.push_back(next);
            in[next] = true;
            c.ts = T;
            c.qs = Q;
            c.sep = 0.0;
            if (bl.reorder_schur_complex(n, in, c.ts.data(), c.qs.data(), c.sep) && c.sep > out.unit * out.tnorm) break;
        }
        // a separated cluster whose subspace's angle error eps ||T||_F / sep exceeds the rounding unit takes the
        // nearest eigenvalue while that separates the joined subspace better (a larger sep)
        while (c.sep > 0.0 && MACHINE_EPSILON * out.tnorm / c.sep > out.unit) {
            const int32_t next = nearest();
            if (next < 0) break;
            in[next] = true;
            std::vector<cd> ts = T, qs = Q;
            double sep = 0.0;
            if (!bl.reorder_schur_complex(n, in, ts.data(), qs.data(), sep) || !(sep > c.sep)) break;
            c.members.push_back(next);
            c.ts = std::move(ts);
            c.qs = std::move(qs);
            c.sep = sep;
        }
        for (int32_t q : c.members) assigned[q] = true;
        out.found.push_back(std::move(c));
    }
    return out;
}

// (Wb A_b - T11 Wb, A_b Q1 - Q1 T11) of a cluster's computed left map Wb (row-major m x n) and Schur basis Q1 (the
// first m columns of the column-major qs), T11 column-major m x m: each entry a compensated dot product (pair_dot, low
// words zero) on the real and imaginary parts, rounded once.  left row-major
// m x n, right row-major n x m.
void subspace_residuals(const Matrix& Ab, const std::vector<cd>& Wb, const std::vector<cd>& qs,
                        const std::vector<cd>& T11, int32_t m, std::vector<cd>& left, std::vector<cd>& right) {
    const int32_t n = Ab.rows, K = n + 2 * m;
    std::vector<double> a(static_cast<size_t>(K)), x(static_cast<size_t>(K)), zero(static_cast<size_t>(K), 0.0);
    auto dot = [&]() {
        double hi = 0.0, lo = 0.0;
        pair_dot(a.data(), zero.data(), x.data(), zero.data(), K, hi, lo);
        return hi + lo;
    };
    auto W = [&](int32_t i, int32_t c) { return Wb[i * n + c]; };
    auto T = [&](int32_t i, int32_t j) { return T11[static_cast<size_t>(j) * m + i]; };
    auto Q = [&](int32_t r, int32_t j) { return qs[static_cast<size_t>(j) * n + r]; };
    left.assign(static_cast<size_t>(m) * n, cd(0.0, 0.0));
    for (int32_t i = 0; i < m; ++i)
        for (int32_t col = 0; col < n; ++col) {
            double re = 0.0, im = 0.0;
            for (int32_t part = 0; part < 2; ++part) {
                for (int32_t r = 0; r < n; ++r) {
                    a[r] = part == 0 ? W(i, r).real() : W(i, r).imag();
                    x[r] = Ab(r, col);
                }
                for (int32_t p = 0; p < m; ++p) {
                    a[n + p] = -T(i, p).real();
                    x[n + p] = part == 0 ? W(p, col).real() : W(p, col).imag();
                    a[n + m + p] = part == 0 ? T(i, p).imag() : -T(i, p).imag();
                    x[n + m + p] = part == 0 ? W(p, col).imag() : W(p, col).real();
                }
                (part == 0 ? re : im) = dot();
            }
            left[i * n + col] = cd(re, im);
        }
    right.assign(static_cast<size_t>(n) * m, cd(0.0, 0.0));
    for (int32_t r = 0; r < n; ++r)
        for (int32_t j = 0; j < m; ++j) {
            double re = 0.0, im = 0.0;
            for (int32_t part = 0; part < 2; ++part) {
                for (int32_t k = 0; k < n; ++k) {
                    a[k] = Ab(r, k);
                    x[k] = part == 0 ? Q(k, j).real() : Q(k, j).imag();
                }
                for (int32_t p = 0; p < m; ++p) {
                    a[n + p] = -Q(r, p).real();
                    x[n + p] = part == 0 ? T(p, j).real() : T(p, j).imag();
                    a[n + m + p] = part == 0 ? Q(r, p).imag() : -Q(r, p).imag();
                    x[n + m + p] = part == 0 ? T(p, j).imag() : T(p, j).real();
                }
                (part == 0 ? re : im) = dot();
            }
            right[r * m + j] = cd(re, im);
        }
}

// the tier of a separated, decaying cluster of the state matrix of alg; bnorm: ||D^-1 B||_F
DecayTier decay_tier(const CompiledNet& net, const Alg& alg, const DecayClusters& form, const DecayCluster& c, double bnorm) {
    const auto& bl = BlasLapack::instance();
    const int32_t n = net.n, N = net.N, nev = alg.Cev.rows;
    const double unit = form.unit;
    DecayTier t;
    // T = [[T11, T12], [0, T22]] with the cluster leading; R from T11 R - R T22 = T12; Wb = [I R] Q^H
    const int32_t m = static_cast<int32_t>(c.members.size());
    const int32_t r2 = n - m, nin = N - n;
    t.re.resize(m, N);
    t.im.resize(m, N);
    t.labs.resize(N);
    t.uerr.resize(nin);
    t.gain.resize(nev);
    auto ts = [&](int32_t i, int32_t q) { return c.ts[q * n + i]; };
    auto qs = [&](int32_t i, int32_t q) { return c.qs[q * n + i]; };
    std::vector<cd> T11(m * m), T22(r2 * r2), R(m * r2);   // column-major
    for (int32_t q = 0; q < m; ++q)
        for (int32_t i = 0; i < m; ++i) T11[q * m + i] = ts(i, q);
    for (int32_t q = 0; q < r2; ++q)
        for (int32_t i = 0; i < r2; ++i) T22[q * r2 + i] = ts(m + i, m + q);
    for (int32_t q = 0; q < r2; ++q)
        for (int32_t i = 0; i < m; ++i) R[q * m + i] = ts(i, m + q);
    double rscale = 1.0;
    bl.sylvester_complex(m, r2, T11.data(), T22.data(), R.data(), rscale);
    for (cd& x : R) x /= rscale;
    std::vector<cd> Wb(m * n);   // row-major m x n
    for (int32_t i = 0; i < m; ++i)
        for (int32_t col = 0; col < n; ++col) {
            cd acc = std::conj(qs(col, i));
            for (int32_t p = 0; p < r2; ++p) acc += R[p * m + i] * std::conj(qs(col, m + p));
            Wb[i * n + col] = acc;
        }
    const double acc = unit + MACHINE_EPSILON * form.tnorm / c.sep;
    // one refinement of the left map from its residual res_l = Wb A_b - T11 Wb and the right residual
    // A_b Q1 - Q1 T11, compensated (subspace_residuals); with Tr = T11 + res_l Q1 (the first-order matrix of
    // the exact left subspace in this normalization, Wr Q1 = I), Y from T11 Y - Y T22 = (res_l Q1) R - res_l Q2
    // and Wr = Wb - Y Q2^H
    std::vector<cd> res_l, res_r;
    subspace_residuals(form.Ab, Wb, c.qs, T11, m, res_l, res_r);
    std::vector<cd> shift(m * m, cd(0.0, 0.0));   // res_l Q1, column-major
    for (int32_t q = 0; q < m; ++q)
        for (int32_t i = 0; i < m; ++i) {
            cd s1(0.0, 0.0);
            for (int32_t r = 0; r < n; ++r) s1 += res_l[i * n + r] * qs(r, q);
            shift[q * m + i] = s1;
        }
    std::vector<cd> Y(m * r2);   // column-major m x r2
    for (int32_t p = 0; p < r2; ++p)
        for (int32_t i = 0; i < m; ++i) {
            cd s1(0.0, 0.0);
            for (int32_t q = 0; q < m; ++q) s1 += shift[q * m + i] * R[p * m + q];
            for (int32_t r = 0; r < n; ++r) s1 -= res_l[i * n + r] * qs(r, m + p);
            Y[p * m + i] = s1;
        }
    double yscale = 1.0;
    bl.sylvester_complex(m, r2, T11.data(), T22.data(), Y.data(), yscale);
    double y2 = 0.0;
    for (cd& x : Y) {
        x /= yscale;
        y2 += std::norm(x);
    }
    std::vector<cd> Tr(m * m);   // column-major
    for (size_t q = 0; q < Tr.size(); ++q) Tr[q] = T11[q] + shift[q];
    std::vector<cd> l(m * N, cd(0.0, 0.0));   // row-major m x N
    std::vector<cd> X(m * n);                    // Y Q2^H, row-major m x n
    for (int32_t i = 0; i < m; ++i)
        for (int32_t col = 0; col < n; ++col) {
            cd x(0.0, 0.0);
            for (int32_t p = 0; p < r2; ++p) x += Y[p * m + i] * std::conj(qs(col, m + p));
            X[i * n + col] = x;
            l[i * N + col] = (Wb[i * n + col] - x) / form.scale[col];
        }
    // the input part Tr^-1 (Wb - X) D^-1 B with the product compensated on the pair (Wb, -X) (the rounding of
    // the stored Wr would be amplified by the cancellation in W B), and ||Tr^-1||_F (complex LU of Tr)
    std::vector<cd> lu = Tr;
    std::vector<int64_t> piv;
    std::vector<cd> rhs(m * (nin + m), cd(0.0, 0.0));   // column-major [W B, I]
    std::vector<double> WBabs(m * nin), terms(m * nin);
    {
        std::vector<double> a(2 * n), x(2 * n), zero(2 * n, 0.0);
        for (int32_t col = 0; col < nin; ++col) {
            for (int32_t r = 0; r < n; ++r) x[r] = x[n + r] = alg.M_top(r, n + col) / form.scale[r];
            for (int32_t i = 0; i < m; ++i) {
                double parts[2] = {0.0, 0.0}, t1 = 0.0;
                for (int32_t part = 0; part < 2; ++part) {
                    for (int32_t r = 0; r < n; ++r) {
                        const cd w = Wb[i * n + r], xx = X[i * n + r];
                        a[r] = part == 0 ? w.real() : w.imag();
                        a[n + r] = part == 0 ? -xx.real() : -xx.imag();
                    }
                    double hi = 0.0, lo = 0.0;
                    pair_dot(a.data(), zero.data(), x.data(), zero.data(), 2 * n, hi, lo);
                    parts[part] = hi + lo;
                }
                for (int32_t r = 0; r < n; ++r) t1 += (std::abs(Wb[i * n + r]) + std::abs(X[i * n + r])) * std::abs(x[r]);
                const cd p(parts[0], parts[1]);
                rhs[col * m + i] = p;
                WBabs[col * m + i] = std::abs(p);
                terms[col * m + i] = t1;
            }
        }
    }
    for (int32_t i = 0; i < m; ++i) rhs[(nin + i) * m + i] = cd(1.0, 0.0);
    double tinv = INF;
    if (bl.zgetrf_col(m, m, lu.data(), m, piv) == 0 &&
        bl.zgetrs_col('N', m, nin + m, lu.data(), m, piv, rhs.data(), m) == 0) {
        for (int32_t col = 0; col < nin; ++col)
            for (int32_t i = 0; i < m; ++i) l[i * N + n + col] = rhs[col * m + i];
        double t2 = 0.0;
        for (int32_t q = 0; q < m; ++q)
            for (int32_t i = 0; i < m; ++i) t2 += std::norm(rhs[(nin + q) * m + i]);
        tinv = std::sqrt(t2);
    }
    for (int32_t i = 0; i < m; ++i)
        for (int32_t col = 0; col < N; ++col) {
            t.re(i, col) = l[i * N + col].real();
            t.im(i, col) = l[i * N + col].imag();
        }
    for (int32_t col = 0; col < N; ++col) {
        double s2 = 0.0;
        for (int32_t i = 0; i < m; ++i) s2 += std::norm(l[i * N + col]);
        t.labs[col] = std::sqrt(s2);
    }
    double sigma = INF, nu2 = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        sigma = std::min(sigma, -ts(i, i).real());
        for (int32_t q = i + 1; q < m; ++q) nu2 += std::norm(ts(i, q));
    }
    t.rate = sigma;
    t.nu = std::sqrt(nu2);
    // the error of the refined map: the correction's own accuracy, the quadratic term of the invariant-subspace
    // equation (its coupling the right residual) and the term the correction leaves because it is solved with
    // T11, not Tr (Wr A_b - Tr Wr = S Y Q2^H - Y E21 Q1^H, S = res_l Q1), over D^-1 x; through Tr^-1 over
    // D^-1 B u
    double rl2 = 0.0, rr2 = 0.0, s2 = 0.0;
    for (const cd& v : res_l) rl2 += std::norm(v);
    for (const cd& v : res_r) rr2 += std::norm(v);
    for (const cd& v : shift) s2 += std::norm(v);
    const double y = std::sqrt(y2), rho_l = std::sqrt(rl2), rho_r = std::sqrt(rr2);
    const double dW = acc * y + 2.0 * y * y * rho_r / c.sep + y * std::sqrt(s2) / c.sep;
    const double dT = acc * rho_l + 2.0 * y * rho_r;
    t.wx = dW;
    t.wu = tinv * bnorm * dW;
    // the input columns Tr^-1 (W B), componentwise: the compensated product's error (unit^2 times the absolute
    // sums, its rounding unit |W B|) and the error of Tr (its rounding and dT) through |Tr^-1|
    for (int32_t col = 0; col < nin; ++col) {
        std::vector<double> v(m, 0.0);
        for (int32_t i = 0; i < m; ++i) {
            const double p = unit * terms[col * m + i] + WBabs[col * m + i];
            double q2 = 0.0;
            for (int32_t q = 0; q < m; ++q)
                q2 += (unit * std::abs(Tr[q * m + i]) + dT) * std::abs(l[q * N + n + col]);
            v[i] = unit * p + q2;
        }
        double e2 = 0.0;
        for (int32_t i = 0; i < m; ++i) {
            double s1 = 0.0;
            for (int32_t q = 0; q < m; ++q) s1 += std::abs(rhs[(nin + q) * m + i]) * v[q];
            e2 += s1 * s1;
        }
        t.uerr[col] = std::isfinite(tinv) ? std::sqrt(e2) : INF;
    }
    for (int32_t i = 0; i < nev; ++i) {
        const double* cr = alg.Cev.row(i);
        double g2 = 0.0;
        for (int32_t q = 0; q < m; ++q) {
            cd g(0.0, 0.0);
            for (int32_t r = 0; r < n; ++r) g += cr[r] * form.scale[r] * qs(r, q);
            g2 += std::norm(g);
        }
        double c2 = 0.0;
        for (int32_t r = 0; r < n; ++r) {
            const double v = cr[r] * form.scale[r];
            c2 += v * v;
        }
        // the guard rows on the cluster's subspace, its angle error included (the same accuracy)
        t.gain[i] = 2.0 * (std::sqrt(g2) + acc * std::sqrt(c2));
    }
    return t;
}

// log sum_{q<m} x^q / q! (x >= 0)
double log_partial_exp(int32_t m, double x) {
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

// The first time s >= 0 from which q e^{-sigma t} sum_{k<m} (nu t)^k / k! <= 1 for all t >= s.  Every term
// e^{-sigma t} t^k decreases for t >= k / sigma, so the bound decreases from
// t_m = (m - 1) / sigma: above 1 there, s is its crossing (bisection, the upper end); else s = 0 if the sum of the
// terms' maxima over [0, t_m] (term k at k / sigma) keeps it within 1, t_m otherwise.
double decay_time(double q, double sigma, double nu, int32_t m) {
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

} // namespace

StepTiers build_step_tiers(const CompiledNet& net, const Alg& a, const Dyn& base, const CacheOptions& settings) {
    timers::Scoped timer(timers::DYN_TIERS);
    const int32_t n = net.n, N = net.N;
    StepTiers out;
    if (base.exact.generator || n == 0 || a.Cev.rows == 0) return out;
    const DecayClusters form = decay_clusters(a.A, settings.h_base, settings.n_osc);
    out.rounding = form.unit;
    double bnorm = 0.0;   // ||D^-1 B||_F
    for (int32_t r = 0; r < n; ++r) {
        out.dinv.push_back(1.0 / form.scale[r]);
        for (int32_t col = n; col < N; ++col) {
            const double v = a.M_top(r, col) / form.scale[r];
            bnorm += v * v;
        }
    }
    bnorm = std::sqrt(bnorm);
    // the arithmetic of the grids of 2^j base steps: a coarser one only where it still gives binary64 tables
    std::vector<std::optional<StepArithmetic>> grids(64);
    auto grid = [&](int32_t j) {
        auto& found = grids[j];
        if (!found) found = choose_arithmetic(net, a, std::ldexp(base.h, j), base.L + j, settings.precision,
                                              [&]() -> const Matrix& { return base.doubled(j); });
        return *found;
    };
    auto binary64_at = [&](int32_t j) { return grid(j).kind == StepArithmetic::Binary64; };
    for (size_t k = 0; k < form.found.size(); ++k) {
        const DecayCluster& c = form.found[k];
        double sigma = INF;
        for (int32_t q : c.members) sigma = std::min(sigma, -form.T[static_cast<size_t>(q) * n + q].real());
        if (!(c.sep > 0.0) || !(sigma > 0.0)) break;
        const double step = k + 1 < form.found.size() ? std::min(settings.h_base, form.found[k + 1].hc) : settings.h_base;
        int32_t j = 0;
        while (j < 62 && std::ldexp(base.h, j + 1) <= step) ++j;
        // the largest admissible j: searched from the step at which the base table error, scaled by the step
        // ratio, reaches the event tolerance (upwards while admissible, else downwards)
        const double err0 = base.error - MACHINE_EPSILON;
        int32_t je = j;
        if (err0 > 0.0)
            while (je > 1 && std::ldexp(err0, je) > EVENT_RELATIVE_TOLERANCE) --je;
        if (je > 0 && binary64_at(je)) {
            while (je < j && binary64_at(je + 1)) ++je;
            j = je;
        } else {
            j = je;
            while (j > 0 && !binary64_at(j)) --j;
        }
        out.tiers.push_back(decay_tier(net, a, form, c, bnorm));
        out.tiers.back().stride = j;
        if (j > 0) out.tiers.back().stride_error = grid(j).error;
    }
    return out;
}

// the Schur form with Schur vectors, its reordering and the coarse step's criterion, MODE_TIER_COST n^3 / 2 multiply-adds, against
// a base step's (n + 3 n_ev) N (the state rows, the guard rows, their scales and derivative rows)
double tier_cost_steps(int32_t n, int32_t N, int32_t nev) {
    return 0.5 * MODE_TIER_COST * std::pow(static_cast<double>(n), 3) /
           (static_cast<double>(n + 3 * nev) * static_cast<double>(N));
}

// |part_i(t)| <= gain_i (|l z|_2 + rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 + uerr |u|) e^{-sigma t} sum_{k<m} (nu t)^k / k!
// (decay_time), each tier's share of the margin the same
GridChoice choose_stride(const StepTiers& t, const Alg& a, const Dyn& base, const double* z, const double* tolerance, double D) {
    GridChoice out;
    if (t.tiers.empty() || !(D > 2.0 * base.h)) return out;
    const int32_t N = a.Cev.cols, n = static_cast<int32_t>(t.dinv.size());
    std::vector<double> za(N);
    for (int32_t c = 0; c < N; ++c) za[c] = std::abs(z[c]);
    const double share = MODE_CONTENT_MARGIN / static_cast<double>(t.tiers.size());
    double xnorm = 0.0, unorm = 0.0;   // |D^-1 x|_2, |u|_2
    for (int32_t c = 0; c < n; ++c) {
        const double v = z[c] * t.dinv[c];
        xnorm += v * v;
    }
    for (int32_t c = n; c < N; ++c) unorm += z[c] * z[c];
    xnorm = std::sqrt(xnorm);
    unorm = std::sqrt(unorm);
    double best = D / base.h, decayed = 0.0;
    for (const DecayTier& tier : t.tiers) {
        double w2 = 0.0;
        for (int32_t r = 0; r < tier.re.rows; ++r) {
            const double re = dot_n(N, tier.re.row(r), z), im = dot_n(N, tier.im.row(r), z);
            w2 += re * re + im * im;
        }
        const double coefficient = std::sqrt(w2) + t.rounding * dot_n(N, tier.labs.data(), za.data()) + tier.wx * xnorm +
                                   tier.wu * unorm + dot_n(N - n, tier.uerr.data(), za.data() + n);
        double q = 0.0;
        for (size_t i = 0; i < tier.gain.size(); ++i) {
            const double part = tier.gain[i] * coefficient;
            if (part <= 0.0) continue;
            const double tau = share * tolerance[i];
            q = (tau > 0.0) ? std::max(q, part / tau) : INF;
        }
        decayed = std::max(decayed, decay_time(q, tier.rate, tier.nu, tier.re.rows));
        if (!(decayed < D)) break;
        if (tier.stride == 0) continue;
        // the coarse grid starts on a point of its own lattice from the interval start (a whole number of its steps):
        // its points and the dyadic points below them are points of the base grid
        const double H = std::ldexp(base.h, tier.stride);
        const double start = std::ceil(decayed / H) * H;
        if (!(start < D)) continue;
        const double cost = start / base.h + (D - start) / H + (start > 0.0 ? static_cast<double>(base.L) : 0.0);
        if (cost < best) {
            best = cost;
            out = {start, tier.stride, tier.stride_error};
        }
    }
    return out;
}

} // namespace pwlsim
