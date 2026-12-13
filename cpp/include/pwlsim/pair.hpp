#pragma once
// Pair (double-word) arithmetic of the precise arithmetic of stiff configurations: a pair (hi, lo) of binary64 words
// holds hi + lo with |lo| <= ulp(hi) / 2.  Products are exact by fused multiply-add, sums by two-sums (error-free
// transformations; python: pwlsim.precise, the same operations with Dekker's split for the products).

#include "pwlsim/dd.hpp"
#include "pwlsim/types.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace pwlsim {

// Unit of the pair arithmetic, 8 u^2 (u = 2^-53): it bounds the relative error of each elementary pair operation on
// normalized pairs (Joldes, Muller, Popescu 2017: the accurate sum 3 u^2 + O(u^3), pair times binary64 1.5 u^2 + 4 u^3,
// pair times pair without the low x low product 7 u^2, pair over an integer 3.5 u^2; the pair quotient 4.5 u^2 +
// O(u^3), derived at python: pwlsim.precise).  A row times a vector (pair_dot) has a componentwise bound instead.
// python: pwlsim.constants.PAIR_UNIT
inline constexpr double PAIR_UNIT = 0x1p-103;

// Componentwise rounding of `products` successive rows-times-pair-vector products of size N (Dot2, pair_dot):
// (N + 1)^2 u^2 / (1 - N u)^2 each, in units of |row| |vector| (python: precise.product_rounding, the same expression)
inline double pair_product_rounding(int32_t size, int32_t products = 1) noexcept {
    const double u = 0x1p-53;
    return products * (size + 1.0) * (size + 1.0) * u * u / ((1.0 - size * u) * (1.0 - size * u));
}

// A pair state: N binary64 values and their low words.
struct PairState {
    std::vector<double> hi, lo;

    PairState() = default;
    explicit PairState(int32_t n) : hi(n, 0.0), lo(n, 0.0) {}
    PairState(const double* v, int32_t n) : hi(v, v + n), lo(n, 0.0) {}
    int32_t size() const noexcept { return static_cast<int32_t>(hi.size()); }
    bool empty() const noexcept { return hi.empty(); }
    void clear() { hi.clear(); lo.clear(); }
};

// A pair matrix (hi, lo), row-major.
struct PairMatrix {
    Matrix hi, lo;

    PairMatrix() = default;
    PairMatrix(int32_t r, int32_t c) : hi(r, c, 0.0), lo(r, c, 0.0) {}
    explicit PairMatrix(const Matrix& h) : hi(h), lo(h.rows, h.cols, 0.0) {}
    int32_t rows() const noexcept { return hi.rows; }
    int32_t cols() const noexcept { return hi.cols; }
};

inline void pair_normalize(double& h, double& l) noexcept {
    const DD s = two_sum(h, l);
    h = s.hi;
    l = s.lo;
}

// (h, l) += (bh, bl): the accurate pair sum (Joldes, Muller, Popescu 2017, Algorithm 6: relative error 3 u^2 + O(u^3),
// also under cancellation), the only pair sum of both backends (python: pwlsim.precise.pair_add)
inline void pair_accumulate(double& h, double& l, double bh, double bl) noexcept {
    const DD s = two_sum(h, bh);
    const DD t = two_sum(l, bl);
    const DD v = quick_two_sum(s.hi, s.lo + t.hi);
    const DD z = quick_two_sum(v.hi, v.lo + t.lo);
    h = z.hi;
    l = z.lo;
}

// (h, l) * f for a binary64 factor f
inline void pair_scale(double& h, double& l, double f) noexcept {
    const DD p = two_prod(h, f);
    h = p.hi;
    l = p.lo + l * f;
    pair_normalize(h, l);
}

// (h, l) / k for a positive integer k (exact in binary64)
inline void pair_over(double& h, double& l, double k) noexcept {
    const double q1 = h / k;
    const DD p = two_prod(q1, k);
    const double r = ((h - p.hi) - p.lo) + l;
    h = q1;
    l = r / k;
    pair_normalize(h, l);
}

// row . x for a pair row (rh, rl) and a pair vector (xh, xl) of length n: exact products, the running sum s of their
// high words, the running binary64 sum c of ((each step's two-sum error + the product's error) + rh xl + rl xh), the
// result two_sum(s, c); a zero row entry is skipped (python: precise._running_sums, the same operations in the same
// order).  Componentwise error (Ogita, Rump, Oishi 2005, Dot2): gamma_n^2 sum |rh xh| + gamma_n sum (|rh xl| + |rl xh|)
// + sum |rl xl|, gamma_n = n u / (1 - n u)
inline void pair_dot(const double* rh, const double* rl, const double* xh, const double* xl, int32_t n,
                     double& oh, double& ol) noexcept {
    double s = 0.0, c = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        if (rh[k] == 0.0 && rl[k] == 0.0) continue;
        const DD p = two_prod(rh[k], xh[k]);
        const DD t = two_sum(s, p.hi);
        s = t.hi;
        c += t.lo + p.lo + (rh[k] * xl[k] + rl[k] * xh[k]);
    }
    const DD r = two_sum(s, c);
    oh = r.hi;
    ol = r.lo;
}

// y = A x for a pair matrix A (rows x cols) and a pair vector x (cols)
inline void pair_apply(const PairMatrix& a, const double* xh, const double* xl, double* yh, double* yl) noexcept {
    for (int32_t i = 0; i < a.hi.rows; ++i) pair_dot(a.hi.row(i), a.lo.row(i), xh, xl, a.hi.cols, yh[i], yl[i]);
}

// the exact value of a pair as an extended scalar (record moments)
inline qreal pair_wide(double h, double l) noexcept { return qreal(h) + qreal(l); }

} // namespace pwlsim
