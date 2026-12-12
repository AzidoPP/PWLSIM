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

// Unit of the pair arithmetic: every pair operation is accurate to 8 u^2, u = 2^-53 (Joldes, Muller, Popescu 2017:
// pair sum 3 u^2, pair product 5 u^2).  python: pwlsim.constants.PAIR_UNIT
inline constexpr double PAIR_UNIT = 0x1p-103;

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

// (h, l) += (bh, bl)
inline void pair_accumulate(double& h, double& l, double bh, double bl) noexcept {
    const DD s = two_sum(h, bh);
    h = s.hi;
    l = s.lo + (l + bl);
    pair_normalize(h, l);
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

// row . x for a pair row (rh, rl) and a pair vector (xh, xl) of length n: exact products, the running sum of their
// high words with the two-sum error of every step (Ogita, Rump, Oishi 2005: accurate to (n - 1)^2 u^2 sum |r| |x|;
// measured at most 1.1 PAIR_UNIT for n <= 23), the products with a low word in binary64 (python: precise._running_sums)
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
