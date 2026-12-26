#pragma once

#include "pwlsim/types.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

// Sums over short rows, accumulated from the first element to the last.  The kernels that carry the run time have their
// own accumulation order (blas_lapack.hpp).
namespace pwlsim {

// sum a_i b_i
inline double dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

// sum |a_i| |b_i|
inline double abs_dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += std::abs(a[i]) * std::abs(b[i]);
    return s;
}

// c J, a row of length J.cols
inline std::vector<double> row_times(const double* c, const Matrix& J) {
    std::vector<double> r(static_cast<size_t>(J.cols), 0.0);
    for (int32_t i = 0; i < J.rows; ++i) {
        if (c[i] == 0.0) continue;
        const double* row = J.row(i);
        for (int32_t q = 0; q < J.cols; ++q) r[static_cast<size_t>(q)] += c[i] * row[q];
    }
    return r;
}

// J += (before - after) gradient^T: the sensitivity across a change of the state's rate at a time with this gradient
// (python: integrate.apply_saltation)
inline void apply_saltation(Matrix& J, const std::vector<double>& before, const std::vector<double>& after,
                            const std::vector<double>& gradient) {
    for (int32_t i = 0; i < J.rows; ++i) {
        const double jump = before[static_cast<size_t>(i)] - after[static_cast<size_t>(i)];
        if (jump == 0.0) continue;
        double* row = J.row(i);
        for (int32_t c = 0; c < J.cols; ++c) row[c] += jump * gradient[static_cast<size_t>(c)];
    }
}

} // namespace pwlsim