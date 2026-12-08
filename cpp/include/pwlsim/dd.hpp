#pragma once

#include "types.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

namespace pwlsim {

// ============================================================================
// Error-free transformations (Knuth two_sum, FMA two_prod) & Double-Double
// ============================================================================
struct DD {
    double hi = 0.0;
    double lo = 0.0;

    DD() = default;
    constexpr DD(double h, double l = 0.0) : hi(h), lo(l) {}
};

inline DD two_sum(double a, double b) noexcept {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return {s, e};
}

inline DD quick_two_sum(double a, double b) noexcept {
    double s = a + b;
    double e = b - (s - a);
    return {s, e};
}

inline DD two_prod(double a, double b) noexcept {
    double p = a * b;
    double e = std::fma(a, b, -p);
    return {p, e};
}

inline DD dd_add(DD a, DD b) noexcept {
    DD s = two_sum(a.hi, b.hi);
    DD t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

inline DD dd_sub(DD a, DD b) noexcept {
    return dd_add(a, DD{-b.hi, -b.lo});
}

inline DD dd_mul(DD a, DD b) noexcept {
    DD p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}

inline DD dd_scale(DD a, double b) noexcept {
    DD p = two_prod(a.hi, b);
    p.lo += a.lo * b;
    return quick_two_sum(p.hi, p.lo);
}

// ============================================================================
// Shewchuk's adaptive exact floating-point summation (matches Python math.fsum)
// ============================================================================
class ExactSum {
public:
    void clear() { partials_.clear(); }

    void add(double x) {
        if (x == 0.0) return;
        size_t i = 0;
        for (double y : partials_) {
            if (std::abs(x) < std::abs(y)) {
                std::swap(x, y);
            }
            double hi = x + y;
            double lo = y - (hi - x);
            if (lo != 0.0) {
                partials_[i++] = lo;
            }
            x = hi;
        }
        partials_.resize(i);
        if (!std::isfinite(x)) {
            partials_.clear();
            partials_.push_back(x);
            return;
        }
        if (x != 0.0) {
            partials_.push_back(x);
        }
    }

    double sum() const {
        if (partials_.empty()) return 0.0;
        size_t n = partials_.size();
        // Check non-finite
        for (double v : partials_) {
            if (!std::isfinite(v)) return v;
        }
        // Perform clean pass like CPython math.fsum
        double hi = partials_.back();
        double lo = 0.0;
        size_t i = n - 1;
        while (i > 0) {
            --i;
            double x = hi;
            double y = partials_[i];
            hi = x + y;
            double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        if (i > 0 && ((lo < 0.0 && partials_[i - 1] < 0.0) ||
                      (lo > 0.0 && partials_[i - 1] > 0.0))) {
            double y = lo * 2.0;
            double x = hi + y;
            double yr = x - hi;
            if (y == yr) hi = x;
        }
        return hi;
    }

    // Compute (high, low) such that high = fsum(terms), low = fsum(terms + [-high])
    std::pair<double, double> sum_pair() {
        double hi = sum();
        if (!std::isfinite(hi)) return {hi, 0.0};
        ExactSum rem = *this;
        rem.add(-hi);
        double lo = rem.sum();
        return {hi, lo};
    }

private:
    std::vector<double> partials_;
};

// ============================================================================
// Quad-precision scalar (GCC __float128: 113-bit significand ~ 34 decimal digits)
// ============================================================================
#if defined(__SIZEOF_FLOAT128__) && !defined(_MSC_VER)
using qreal = __float128;
inline qreal qabs(qreal x) noexcept { return x < qreal(0) ? -x : x; }
#else
using qreal = long double;
inline qreal qabs(qreal x) noexcept { return std::abs(x); }
#endif

struct QMatrix {
    int32_t rows = 0;
    int32_t cols = 0;
    std::vector<qreal> data;

    QMatrix() = default;
    QMatrix(int32_t r, int32_t c, qreal val = qreal(0))
        : rows(r), cols(c), data(static_cast<size_t>(r) * static_cast<size_t>(c), val) {}

    void resize(int32_t r, int32_t c, qreal val = qreal(0)) {
        rows = r;
        cols = c;
        data.assign(static_cast<size_t>(r) * static_cast<size_t>(c), val);
    }

    qreal* row(int32_t r) { return data.data() + static_cast<size_t>(r) * cols; }
    const qreal* row(int32_t r) const { return data.data() + static_cast<size_t>(r) * cols; }
    qreal& operator()(int32_t r, int32_t c) { return data[static_cast<size_t>(r) * cols + c]; }
    const qreal& operator()(int32_t r, int32_t c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

} // namespace pwlsim
