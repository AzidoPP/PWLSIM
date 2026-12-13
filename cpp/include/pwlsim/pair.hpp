#pragma once
// Pair (double-word) arithmetic of the precise arithmetic of stiff configurations: a pair (hi, lo) of binary64 words
// holds hi + lo with |lo| <= ulp(hi) / 2.  Products are exact by Dekker's algorithm on Veltkamp's split, sums by
// two-sums (error-free transformations; python: pwlsim.precise, the same operations in the same order).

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

// Veltkamp's split of a binary64 value into a high part of 26 significant bits and the rest (python: precise._split)
inline void pair_split(double a, double& high, double& low) noexcept {
    const double c = 134217729.0 * a;
    high = c - (c - a);
    low = a - high;
}

// The rounding error of a product p = RN(a b) from the split factors (a1, a2), (b1, b2): Dekker's algorithm (python:
// precise._product_error, the same operations in the same order), exact unless a partial product falls into the
// subnormal range (|a b| below about 2^-969) or a split overflows (|a| or |b| above about 2^996).  The products of the
// pair arithmetic of both backends are these (no fused multiply-add), so every build and both backends compute the same
// values.
inline double pair_product_error(double p, double a1, double a2, double b1, double b2) noexcept {
    return (((a1 * b1 - p) + a1 * b2) + a2 * b1) + a2 * b2;
}

// (p, e) with p = RN(a b) and e its rounding error (pair_product_error)
inline DD exact_product(double a, double b) noexcept {
    double a1, a2, b1, b2;
    pair_split(a, a1, a2);
    pair_split(b, b1, b2);
    const double p = a * b;
    return {p, pair_product_error(p, a1, a2, b1, b2)};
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

// (sh, sl) = (ah, al) + (bh, bl): the accurate pair sum (pair_accumulate; python: precise.pair_add)
inline void pair_add(double ah, double al, double bh, double bl, double& sh, double& sl) noexcept {
    sh = ah;
    sl = al;
    pair_accumulate(sh, sl, bh, bl);
}

// (ah, al) * (bh, bl), the low x low product left out (Joldes, Muller, Popescu 2017, Algorithm 10; python:
// precise.pair_mul)
inline void pair_mul(double ah, double al, double bh, double bl, double& ph, double& pl) noexcept {
    const DD p = exact_product(ah, bh);
    const DD r = quick_two_sum(p.hi, p.lo + (ah * bl + al * bh));
    ph = r.hi;
    pl = r.lo;
}

// (ah, al) * f for a binary64 factor f (Joldes, Muller, Popescu 2017, Algorithm 7; python: precise.pair_times)
inline void pair_times(double ah, double al, double f, double& ph, double& pl) noexcept {
    const DD p = exact_product(ah, f);
    const DD r = quick_two_sum(p.hi, p.lo + al * f);
    ph = r.hi;
    pl = r.lo;
}

// (ah, al) / (bh, bl) (python: precise.pair_divide, the derivation of its 4.5 u^2 there)
inline void pair_divide(double ah, double al, double bh, double bl, double& qh, double& ql) noexcept {
    const double q1 = ah / bh;
    double ph, pl, rh, rl;
    pair_times(bh, bl, q1, ph, pl);
    pair_add(ah, al, -ph, -pl, rh, rl);
    const double q2 = rh / bh;
    pair_times(bh, bl, q2, ph, pl);
    pair_add(rh, rl, -ph, -pl, rh, rl);
    const double q3 = rh / bh;
    const DD s = quick_two_sum(q1, q2);
    pair_add(s.hi, s.lo, q3, 0.0, qh, ql);
}

// (h, l) * f for a binary64 factor f, normalized by a two-sum (python: precise.pair_scaled)
inline void pair_scale(double& h, double& l, double f) noexcept {
    const DD p = exact_product(h, f);
    h = p.hi;
    l = p.lo + l * f;
    pair_normalize(h, l);
}

// (h, l) / k for a positive integer k (exact in binary64)
inline void pair_over(double& h, double& l, double k) noexcept {
    const double q1 = h / k;
    const DD p = exact_product(q1, k);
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
        const DD p = exact_product(rh[k], xh[k]);
        const DD t = two_sum(s, p.hi);
        s = t.hi;
        c += t.lo + p.lo + (rh[k] * xl[k] + rl[k] * xh[k]);
    }
    const DD r = two_sum(s, c);
    oh = r.hi;
    ol = r.lo;
}

// One term k of pair_dot for several rows at once: the row entries (ah, al, and the split ah1, ah2 of ah; the column k
// of the rows) times the vector entry (xh, xl); s, c the running sums of the rows.  The term is taken for every row,
// also where both row words are zero (pair_dot skips those): with finite values throughout such a term leaves the sums
// unchanged (its product and errors are zeros, and neither running sum, starting at +0, can become -0), so where the
// sums of a row end finite and the vector is finite the row's result is pair_dot's bit for bit (pair_apply checks this
// and takes pair_dot for any other row).  The loop over the rows vectorizes.
inline void pair_rows_term(const double* __restrict ah, const double* __restrict al, const double* __restrict ah1,
                           const double* __restrict ah2, int32_t rows, double xh, double xl, double* __restrict s,
                           double* __restrict c) noexcept {
    double x1, x2;
    pair_split(xh, x1, x2);
    for (int32_t i = 0; i < rows; ++i) {
        const double a = ah[i];
        const double p = a * xh;
        const double e = pair_product_error(p, ah1[i], ah2[i], x1, x2);
        const double sn = s[i] + p;
        const double v = sn - s[i];
        const double t = (s[i] - (sn - v)) + (p - v);
        c[i] = c[i] + ((t + e) + (a * xl + al[i] * xh));
        s[i] = sn;
    }
}

// One term k of pair_dot for one row entry (ah, al) with several vectors at once (the row k of the right factor of a
// matrix product, entries xh, xl): the operations of pair_dot for each vector, in its order.  The caller skips a zero
// row entry, as pair_dot does.
inline void pair_vectors_term(double ah, double al, const double* __restrict xh, const double* __restrict xl,
                              int32_t count, double* __restrict s, double* __restrict c) noexcept {
    double a1, a2;
    pair_split(ah, a1, a2);
    for (int32_t j = 0; j < count; ++j) {
        const double x = xh[j];
        double x1, x2;
        pair_split(x, x1, x2);
        const double p = ah * x;
        const double e = pair_product_error(p, a1, a2, x1, x2);
        const double sn = s[j] + p;
        const double v = sn - s[j];
        const double t = (s[j] - (sn - v)) + (p - v);
        c[j] = c[j] + ((t + e) + (ah * xl[j] + al * x));
        s[j] = sn;
    }
}

// The running sums of pair_rows_term / pair_vectors_term rounded to pairs: two_sum(s, c)
inline void pair_rows_result(const double* s, const double* c, int32_t count, double* yh, double* yl) noexcept {
    for (int32_t i = 0; i < count; ++i) {
        const DD r = two_sum(s[i], c[i]);
        yh[i] = r.hi;
        yl[i] = r.lo;
    }
}

// A pair matrix A kept with its transpose and the split of the transpose's high words (row k of the transpose holds
// column k of A): the products of A with pair vectors run over all rows of A at once (pair_rows_term), with pair_dot's
// results bit for bit.
struct PairOperator {
    PairMatrix rows;       // A (r x k)
    PairMatrix columns;    // A^T (k x r)
    Matrix high, low;      // pair_split of A^T's high words

    PairOperator() = default;
    explicit PairOperator(PairMatrix a) : rows(std::move(a)) {
        columns = PairMatrix(rows.cols(), rows.rows());
        high.resize(rows.cols(), rows.rows());
        low.resize(rows.cols(), rows.rows());
        for (int32_t i = 0; i < rows.rows(); ++i)
            for (int32_t k = 0; k < rows.cols(); ++k) {
                columns.hi(k, i) = rows.hi(i, k);
                columns.lo(k, i) = rows.lo(i, k);
                pair_split(rows.hi(i, k), high(k, i), low(k, i));
            }
    }
    int32_t outputs() const noexcept { return rows.rows(); }
    int32_t inputs() const noexcept { return rows.cols(); }
    size_t nbytes() const noexcept { return 6 * rows.hi.nbytes(); }
};

// The kernels of the pair arithmetic over many entries (precise_flow.cpp).  On x86-64 Linux each is built for the
// baseline and for x86-64-v3 (AVX2), chosen at load time: the same operations on every lane, so the same values.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__) && !defined(__AVX2__)
#define PWLSIM_PAIR_KERNEL __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define PWLSIM_PAIR_KERNEL
#endif

// the running sums s, c of pair_rows_term over the entries k < inner of the first `outputs` rows of an operator
void pair_rows_sums(const PairOperator& a, int32_t outputs, int32_t inner, const double* xh, const double* xl,
                    double* s, double* c);

// y = A[:outputs, :inner] x for a pair operator A and a pair vector x (inner entries): pair_dot of each of the first
// `outputs` rows of A over its first `inner` entries, all rows at once (pair_rows_term; a row whose sums end non-finite,
// or every row of a non-finite vector, by pair_dot itself)
inline void pair_apply(const PairOperator& a, int32_t outputs, int32_t inner, const double* xh, const double* xl,
                       double* yh, double* yl) {
    thread_local std::vector<double> scratch;
    scratch.assign(2 * static_cast<size_t>(outputs), 0.0);
    double* s = scratch.data();
    double* c = s + outputs;
    bool finite = true;
    for (int32_t k = 0; k < inner; ++k) finite = finite && std::isfinite(xh[k]) && std::isfinite(xl[k]);
    if (finite) pair_rows_sums(a, outputs, inner, xh, xl, s, c);
    for (int32_t i = 0; i < outputs; ++i) {
        if (finite && std::isfinite(s[i]) && std::isfinite(c[i])) {
            const DD r = two_sum(s[i], c[i]);
            yh[i] = r.hi;
            yl[i] = r.lo;
        } else {
            pair_dot(a.rows.hi.row(i), a.rows.lo.row(i), xh, xl, inner, yh[i], yl[i]);
        }
    }
}

// y = A x for a pair operator A (all rows, all entries)
inline void pair_apply(const PairOperator& a, const double* xh, const double* xl, double* yh, double* yl) {
    pair_apply(a, a.outputs(), a.inputs(), xh, xl, yh, yl);
}
} // namespace pwlsim
