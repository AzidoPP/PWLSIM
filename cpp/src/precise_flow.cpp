#include "pwlsim/precise_flow.hpp"
#include "pwlsim/segments.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>
#include <numeric>
#include <utility>

namespace pwlsim {
namespace {

QMatrix widen(const Matrix& a) {
    QMatrix b(a.rows, a.cols);
    std::copy(a.data.begin(), a.data.end(), b.data.begin());
    return b;
}

// The active rows of B suffice when the remaining rows of the augmented generator are zero.
QMatrix product(const QMatrix& a, const QMatrix& b, int32_t rows) {
    QMatrix p(rows, b.cols);
    for (int32_t i = 0; i < rows; ++i) {
        for (int32_t k = 0; k < std::min(a.cols, b.rows); ++k) {
            const qreal v = a(i, k);
            if (v == 0) continue;
            for (int32_t j = 0; j < b.cols; ++j) p(i, j) += v * b(k, j);
        }
    }
    return p;
}

void solve(QMatrix a, QMatrix& b, const CompiledNet& net, const ConfigKey& key) {
    for (int32_t k = 0; k < a.rows; ++k) {
        int32_t pivot = k;
        for (int32_t i = k + 1; i < a.rows; ++i)
            if (qabs(a(i, k)) > qabs(a(pivot, k))) pivot = i;
        if (a(pivot, k) == 0)
            throw PwlException(PWL_ERR_SINGULAR, "singular configuration [" + net.describe_key(key) +
                               "] in extended-precision solve");
        if (pivot != k) {
            std::swap_ranges(a.row(k) + k, a.row(k) + a.cols, a.row(pivot) + k);
            std::swap_ranges(b.row(k), b.row(k) + b.cols, b.row(pivot));
        }
        for (int32_t i = k + 1; i < a.rows; ++i) {
            const qreal f = a(i, k) / a(k, k);
            if (f == 0) continue;
            for (int32_t j = k + 1; j < a.cols; ++j) a(i, j) -= f * a(k, j);
            for (int32_t j = 0; j < b.cols; ++j) b(i, j) -= f * b(k, j);
        }
    }
    for (int32_t i = a.rows - 1; i >= 0; --i) {
        for (int32_t k = i + 1; k < a.rows; ++k) {
            for (int32_t j = 0; j < b.cols; ++j) b(i, j) -= a(i, k) * b(k, j);
        }
        for (int32_t j = 0; j < b.cols; ++j) b(i, j) /= a(i, i);
    }
}

QMatrix physical_matrix(const CompiledNet& net, const Matrix& G, const std::vector<int32_t>& replaced) {
    QMatrix g = widen(G);
    if (!net.G0_tail.data.empty()) {
        std::vector<bool> keep(G.rows, true);
        for (int32_t i : net.sw_rows) keep[i] = false;
        for (int32_t i : replaced) keep[i] = false;
        for (int32_t i = 0; i < G.rows; ++i)
            if (keep[i]) for (int32_t c = 0; c < G.cols; ++c) g(i, c) += net.G0_tail(i, c);
    }
    return g;
}

// A cycle of ideal voltage equations sums to an exact zero row in the physical matrix.
bool has_voltage_loop(const CompiledNet& net, const Matrix& G) {
    std::vector<int32_t> parent(net.nn + 1);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int32_t node) {
        while (parent[node] != node) node = parent[node];
        return node;
    };
    for (int32_t row = net.nn; row < G.rows; ++row) {
        const double* r = G.row(row);
        int32_t pos = net.nn, neg = net.nn;
        bool voltage = true;
        for (int32_t j = 0; j < G.cols; ++j) {
            if (!net.G0_tail.data.empty() && net.G0_tail(row, j) != 0) { voltage = false; break; }
            if (r[j] == 0) continue;
            if (j < net.nn && r[j] == 1 && pos == net.nn) pos = j;
            else if (j < net.nn && r[j] == -1 && neg == net.nn) neg = j;
            else { voltage = false; break; }
        }
        if (!voltage) continue;
        pos = root(pos);
        neg = root(neg);
        if (pos == neg) return true;
        parent[pos] = neg;
    }
    return false;
}

constexpr double PAIR_FLOOR = 0x1p-75;      // relative accuracy of the split products
constexpr double PAIR_ACCURACY = 0x1p-70;   // a reference accepted within a margin of it

// ---- pairs (hi, lo) of binary64 matrices: error-free sums and products split so that binary64 sums are exact
// (the same operations as pwlsim/precise.py, in the same order)
struct Pair {
    Matrix hi, lo;
    Pair() = default;
    Pair(int32_t r, int32_t c) : hi(r, c, 0.0), lo(r, c, 0.0) {}
};

inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
}

// rounding error of a * b by Dekker's split (no fused multiply-add needed)
inline double product_error(double a, double b) {
    const double p = a * b;
    const double c = 134217729.0 * a, a1 = c - (c - a), a2 = a - a1;
    const double d = 134217729.0 * b, b1 = d - (d - b), b2 = b - b1;
    return ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2;
}

inline double leading_tau(double largest, int32_t bits) {
    int exponent = 0;
    std::frexp(largest, &exponent);
    return std::ldexp(1.0, exponent + 53 - bits);
}

inline int32_t leading_bits(int32_t terms) {
    const int32_t grow = std::max(0, static_cast<int32_t>(std::ceil(std::log2(std::max(terms, 1)))));
    return (53 - grow) / 2;
}

Pair pair_add(const Pair& a, const Pair& b) {
    Pair r(a.hi.rows, a.hi.cols);
    for (size_t i = 0; i < a.hi.data.size(); ++i) {
        double s, e;
        two_sum(a.hi.data[i], b.hi.data[i], s, e);
        two_sum(s, e + (a.lo.data[i] + b.lo.data[i]), r.hi.data[i], r.lo.data[i]);
    }
    return r;
}

Matrix plain_product(const Matrix& a, const Matrix& b, int32_t rows, int32_t inner) {
    Matrix p(rows, b.cols, 0.0);
    for (int32_t i = 0; i < rows; ++i)
        for (int32_t k = 0; k < inner; ++k) {
            const double v = a(i, k);
            if (v == 0.0) continue;
            const double* br = b.row(k);
            double* pr = p.row(i);
            for (int32_t j = 0; j < b.cols; ++j) pr[j] += v * br[j];
        }
    return p;
}

// (a_hi + a_lo)[:rows, :inner] @ (b_hi + b_lo)[:inner]: an exact leading product and a binary64 remainder,
// accurate to about 2^-75 relative to |a| @ |b|
Pair pair_matmul(const Pair& a, const Pair& b, int32_t rows, int32_t inner) {
    const int32_t bits = leading_bits(inner), cols = b.hi.cols;
    Matrix a1(rows, inner), a2(rows, inner), b1(inner, cols), b2(inner, cols);
    for (int32_t i = 0; i < rows; ++i) {
        double largest = 0.0;
        for (int32_t k = 0; k < inner; ++k) largest = std::max(largest, std::abs(a.hi(i, k)));
        const double tau = leading_tau(largest, bits);
        for (int32_t k = 0; k < inner; ++k) {
            const double x = a.hi(i, k), lead = (x + tau) - tau;
            a1(i, k) = lead;
            a2(i, k) = (x - lead) + a.lo(i, k);
        }
    }
    for (int32_t j = 0; j < cols; ++j) {
        double largest = 0.0;
        for (int32_t k = 0; k < inner; ++k) largest = std::max(largest, std::abs(b.hi(k, j)));
        const double tau = leading_tau(largest, bits);
        for (int32_t k = 0; k < inner; ++k) {
            const double x = b.hi(k, j), lead = (x + tau) - tau;
            b1(k, j) = lead;
            b2(k, j) = (x - lead) + b.lo(k, j);
        }
    }
    // remainder [a1 a2] @ [b2; b_hi] as one product of inner dimension 2 inner
    Matrix left(rows, 2 * inner), right(2 * inner, cols);
    for (int32_t i = 0; i < rows; ++i) {
        std::copy_n(a1.row(i), inner, left.row(i));
        std::copy_n(a2.row(i), inner, left.row(i) + inner);
    }
    for (int32_t k = 0; k < inner; ++k) {
        std::copy_n(b2.row(k), cols, right.row(k));
        std::copy_n(b.hi.row(k), cols, right.row(inner + k));
    }
    Matrix p = plain_product(a1, b1, rows, inner);
    Matrix q = plain_product(left, right, rows, 2 * inner);
    Pair r(rows, cols);
    for (size_t i = 0; i < p.data.size(); ++i) two_sum(p.data[i], q.data[i], r.hi.data[i], r.lo.data[i]);
    return r;
}

Pair pair_rows(const Matrix& hi) {
    Pair r;
    r.hi = hi;
    r.lo.resize(hi.rows, hi.cols);
    std::fill(r.lo.data.begin(), r.lo.data.end(), 0.0);
    return r;
}

// Solve (g_hi + g_lo) w = rhs by iterative refinement: binary64 LU with power-of-two equilibration, residuals
// from split products.  size: the last correction relative to w.
Pair refined_solve(const Pair& g, const Matrix& rhs, double& size) {
    const int32_t n = g.hi.rows, m = rhs.cols;
    std::vector<double> sr(n), sc(n);
    for (int32_t i = 0; i < n; ++i) {
        double largest = 0.0;
        for (int32_t j = 0; j < n; ++j) largest = std::max(largest, std::abs(g.hi(i, j)));
        int e = 0;
        std::frexp(largest, &e);
        sr[i] = std::ldexp(1.0, -e);
    }
    for (int32_t j = 0; j < n; ++j) {
        double largest = 0.0;
        for (int32_t i = 0; i < n; ++i) largest = std::max(largest, std::abs(g.hi(i, j) * sr[i]));
        int e = 0;
        std::frexp(largest, &e);
        sc[j] = std::ldexp(1.0, -e);
    }
    Matrix lu(n, n);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j) lu(i, j) = g.hi(i, j) * sr[i] * sc[j];
    std::vector<int32_t> piv(n);
    for (int32_t k = 0; k < n; ++k) {
        int32_t p = k;
        for (int32_t i = k + 1; i < n; ++i)
            if (std::abs(lu(i, k)) > std::abs(lu(p, k))) p = i;
        piv[k] = p;
        if (p != k) std::swap_ranges(lu.row(k), lu.row(k) + n, lu.row(p));
        if (lu(k, k) == 0.0) { size = std::numeric_limits<double>::infinity(); return Pair(n, m); }
        for (int32_t i = k + 1; i < n; ++i) {
            const double f = lu(i, k) /= lu(k, k);
            if (f == 0.0) continue;
            for (int32_t j = k + 1; j < n; ++j) lu(i, j) -= f * lu(k, j);
        }
    }
    auto correction = [&](const Matrix& residual) {
        Matrix x(n, m);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t c = 0; c < m; ++c) x(i, c) = residual(i, c) * sr[i];
        for (int32_t k = 0; k < n; ++k)
            if (piv[k] != k) std::swap_ranges(x.row(k), x.row(k) + m, x.row(piv[k]));
        for (int32_t i = 0; i < n; ++i)
            for (int32_t k = 0; k < i; ++k) {
                const double f = lu(i, k);
                if (f != 0.0) for (int32_t c = 0; c < m; ++c) x(i, c) -= f * x(k, c);
            }
        for (int32_t i = n - 1; i >= 0; --i) {
            for (int32_t k = i + 1; k < n; ++k) {
                const double f = lu(i, k);
                if (f != 0.0) for (int32_t c = 0; c < m; ++c) x(i, c) -= f * x(k, c);
            }
            for (int32_t c = 0; c < m; ++c) x(i, c) /= lu(i, i);
        }
        for (int32_t i = 0; i < n; ++i)
            for (int32_t c = 0; c < m; ++c) x(i, c) *= sc[i];
        return x;
    };
    Pair w = pair_rows(correction(rhs));
    const Pair b = pair_rows(rhs);
    double previous = std::numeric_limits<double>::infinity();
    size = std::numeric_limits<double>::infinity();
    for (int32_t pass = 0; pass < 2 * 53; ++pass) {
        Pair product = pair_matmul(g, w, n, n);
        for (auto& v : product.hi.data) v = -v;
        for (auto& v : product.lo.data) v = -v;
        const Pair residual = pair_add(b, product);
        Matrix total(n, m);
        for (size_t i = 0; i < total.data.size(); ++i) total.data[i] = residual.hi.data[i] + residual.lo.data[i];
        const Matrix step = correction(total);
        w = pair_add(w, pair_rows(step));
        double step_max = 0.0, w_max = 0.0;
        for (double v : step.data) step_max = std::max(step_max, std::abs(v));
        for (double v : w.hi.data) w_max = std::max(w_max, std::abs(v));
        size = step_max / std::max(w_max, std::numeric_limits<double>::min());
        if (!std::isfinite(size) || size >= previous / 2 || size <= PAIR_FLOOR) break;
        previous = size;
    }
    return w;
}

Pair pair_times(const Pair& a, double factor) {
    Pair r(a.hi.rows, a.hi.cols);
    for (size_t i = 0; i < a.hi.data.size(); ++i)
        two_sum(a.hi.data[i] * factor, product_error(a.hi.data[i], factor) + a.lo.data[i] * factor,
                r.hi.data[i], r.lo.data[i]);
    return r;
}

Pair pair_divide(const Pair& a, double k) {
    Pair r(a.hi.rows, a.hi.cols);
    for (size_t i = 0; i < a.hi.data.size(); ++i) {
        const double q = a.hi.data[i] / k, p = q * k;
        two_sum(q, (((a.hi.data[i] - p) - product_error(q, k)) + a.lo.data[i]) / k, r.hi.data[i], r.lo.data[i]);
    }
    return r;
}

double max_abs(const Matrix& m) {
    double v = 0.0;
    for (double x : m.data) v = std::max(v, std::abs(x));
    return v;
}

} // namespace

double current_guard_rate(const CompiledNet& net, const Matrix& Cev, const std::vector<int32_t>& ev_kind) {
    const int32_t n = net.n;
    std::vector<double> per_state(n, 0.0);
    bool capacitive = false;
    for (int32_t k = 0; k < n && k < static_cast<int32_t>(net.x_kind_code.size()); ++k) {
        if (net.x_kind_code[k] == 0) per_state[k] = 1.0 / net.w_diag[k];
        else if (net.x_kind_code[k] == 1) per_state[k] = 1.0;
        capacitive |= net.x_kind_code[k] <= 1;
    }
    if (!capacitive) return 0.0;
    double rate = 0.0;
    for (int32_t i = 0; i < Cev.rows; ++i) {
        if (ev_kind[i] != EV_DOFF && ev_kind[i] != EV_IRR) continue;
        double sum = 0.0;
        for (int32_t k = 0; k < n; ++k) sum += std::abs(Cev(i, k)) * per_state[k];
        rate = std::max(rate, sum);
    }
    return rate;
}

double state_measure(const CompiledNet& net, const Matrix& error, const Matrix& table) {
    const int32_t n = net.n, N = table.cols;
    std::vector<int32_t> rows;
    for (int32_t i = 0; i < n; ++i)
        if (net.w_diag[i] > 0) rows.push_back(i);
    if (rows.empty()) return 0.0;
    std::vector<double> numerator(N, 0.0), denominator(N, 0.0);
    for (int32_t i : rows) {
        const double root = std::sqrt(net.w_diag[i]);
        for (int32_t j = 0; j < N; ++j) {
            numerator[j] += root * error(i, j);
            denominator[j] += root * (j == i ? std::abs(1.0 + table(i, j)) : std::abs(table(i, j)));
        }
    }
    double worst = 0.0;
    for (int32_t i : rows) denominator[i] = std::max(denominator[i], std::sqrt(net.w_diag[i]));
    for (int32_t j = 0; j < N; ++j)
        if (denominator[j] > 0) worst = std::max(worst, numerator[j] / denominator[j]);
    return worst;
}

double reference_table_error(const CompiledNet& net, const ConfigKey& key, const NormCons& cons, const Matrix& G,
                             const Matrix& rhs, const std::vector<int32_t>& replaced, double h, const Matrix& table,
                             const ManifoldMap& map) {
    const double unavailable = std::numeric_limits<double>::infinity();
    if (!tracking_states(net, key).empty()) return unavailable;
    const int32_t n = net.n, N = net.N;
    Pair g;
    g.hi = G;
    g.lo.resize(G.rows, G.cols);
    std::fill(g.lo.data.begin(), g.lo.data.end(), 0.0);
    if (!net.G0_tail.data.empty()) {
        std::vector<bool> keep(G.rows, true);
        for (int32_t i : net.sw_rows) keep[i] = false;
        for (int32_t i : replaced) keep[i] = false;
        for (int32_t i = 0; i < G.rows; ++i)
            if (keep[i]) std::copy_n(net.G0_tail.row(i), G.cols, g.lo.row(i));
    }
    double size = 0.0;
    const Pair w = refined_solve(g, rhs, size);
    if (!(size <= PAIR_ACCURACY)) return unavailable;
    Matrix ds, dd;
    const bool local_rows = mode_flow_rows(net, key, ds, dd);
    const Matrix& selector = local_rows ? ds : net.Dsel;
    const Matrix& direct = local_rows ? dd : net.Ddir;
    Pair ab = pair_add(pair_matmul(pair_rows(selector), w, n, selector.cols), pair_rows(direct));
    for (int32_t j = 0; j < net.nd; ++j) {
        if (net.d_xq[j] < 0 || !key[net.nsw + j]) continue;
        Pair row(1, N), add(1, N);
        std::copy_n(ab.hi.row(net.d_xq[j]), N, row.hi.row(0));
        std::copy_n(ab.lo.row(net.d_xq[j]), N, row.lo.row(0));
        std::copy_n(w.hi.row(net.nn + net.d_br[j]), N, add.hi.row(0));
        std::copy_n(w.lo.row(net.nn + net.d_br[j]), N, add.lo.row(0));
        row = pair_add(row, add);
        std::copy_n(row.hi.row(0), N, ab.hi.row(net.d_xq[j]));
        std::copy_n(row.lo.row(0), N, ab.lo.row(net.d_xq[j]));
    }
    if (cons.valid && cons.x.rows) {
        Pair normal = pair_matmul(pair_rows(cons.x), ab, cons.x.rows, std::min(cons.x.cols, n));
        Pair correction = pair_matmul(pair_rows(cons.P), normal, n, cons.P.cols);
        for (auto& v : correction.hi.data) v = -v;
        for (auto& v : correction.lo.data) v = -v;
        ab = pair_add(ab, correction);
    }
    double norm = 0.0;
    for (int32_t c = 0; c < N; ++c) {
        double col = 0.0;
        for (int32_t r = 0; r < n; ++r) col += std::abs(ab.hi(r, c));
        norm = std::max(norm, col);
    }
    norm *= h;
    // a step of norm <= 2^-8 (ten Taylor terms reach the accuracy of the split products), then doublings to h
    const int32_t depth = norm > 0 ? std::max(0, static_cast<int32_t>(std::ceil(std::log2(norm) + 8))) : 0;
    const Pair x = pair_times(ab, std::ldexp(h, -depth));
    Pair e = x, term = x;
    for (int32_t k = 2; k < 40; ++k) {
        term = pair_divide(pair_matmul(term, x, n, n), k);
        e = pair_add(e, term);
        if (max_abs(term.hi) <= std::ldexp(1.0, -80) * std::max(max_abs(e.hi), std::numeric_limits<double>::min()))
            break;
    }
    for (int32_t level = 0; level < depth; ++level) {
        Pair square = pair_matmul(e, e, n, n);
        for (auto& v : e.hi.data) v *= 2.0;
        for (auto& v : e.lo.data) v *= 2.0;
        e = pair_add(e, square);
    }
    Matrix full(n, N), error(n, N);
    for (size_t i = 0; i < full.data.size(); ++i) full.data[i] = e.hi.data[i] + e.lo.data[i];
    project_top(full, map, n, 0.0, 1.0);
    for (size_t i = 0; i < full.data.size(); ++i) error.data[i] = std::abs(table.data[i] - full.data[i]);
    return state_measure(net, error, full);
}

bool certified_solve(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                     Matrix& output, double& rcond) {
    bool finite_resistance = false;
    for (int32_t i = 0; i < net.nn && !finite_resistance; ++i)
        for (int32_t j = 0; j < net.nn; ++j) finite_resistance |= G(i, j) != 0;
    for (size_t j = 0; j < net.sw_rows.size() && !finite_resistance; ++j) {
        const int32_t r = net.sw_rows[j];
        finite_resistance = net.sw_def[j * 2 + key[j]] != 0 && G(r, r) != 0;
    }
    if (!finite_resistance || has_voltage_loop(net, G)) return false;
    Matrix scaled;
    std::vector<double> dr, dc;
    if (!equilibrate(G, scaled, dr, dc)) return false;
    const int32_t n = G.rows;
    QMatrix a = physical_matrix(net, G, {}), w(n, rhs.cols + n);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) a(i, j) *= qreal(dr[i]) * dc[j];
        for (int32_t j = 0; j < rhs.cols; ++j) w(i, j) = qreal(rhs(i, j)) * dr[i];
        w(i, rhs.cols + i) = 1;
    }
    try {
        solve(a, w, net, key);
    } catch (const PwlException&) {
        return false;
    }
#if defined(__SIZEOF_FLOAT128__) && !defined(_MSC_VER)
    constexpr int digits = 113;
#else
    constexpr int digits = LDBL_MANT_DIG;
#endif
    const qreal gamma = qreal(4 * n + 8) * std::ldexp(1.0, 1 - digits);
    // Uncertainty of the physical reciprocal conductance and its combined
    // binary64 low word. Nodal conductance stamps have one sign per entry.
    QMatrix stamp_error(net.nn, net.nn);
    const qreal eps = DBL_EPSILON;
    const qreal subnormal = qreal(std::numeric_limits<double>::denorm_min()) * (net.n_out + 1);
    for (int32_t i = 0; i < net.nn; ++i) {
        for (int32_t j = 0; j < net.nn; ++j) {
            const qreal low = net.G0_tail.data.empty() ? 0 : net.G0_tail(i, j);
            if (G(i, j) == 0 && low == 0) continue;
            const qreal delta = eps * eps * qabs(qreal(G(i, j)) + low) + eps * qabs(low) + subnormal;
            stamp_error(i, j) = delta * dr[i] * dc[j];
        }
    }
    qreal anorm = 0, invnorm = 0;
    for (int32_t i = 0; i < n; ++i) {
        qreal residual_row = 0, column = 0, inv_column = 0;
        for (int32_t j = 0; j < n; ++j) {
            qreal residual = qreal(i == j), magnitude = residual;
            for (int32_t k = 0; k < n; ++k) {
                const qreal term = a(i, k) * w(k, rhs.cols + j);
                residual -= term;
                magnitude += qabs(term);
            }
            qreal physical_error = 0;
            if (i < net.nn) for (int32_t k = 0; k < net.nn; ++k)
                physical_error += stamp_error(i, k) * qabs(w(k, rhs.cols + j));
            residual_row += qabs(residual) + gamma * magnitude + (1 + gamma) * physical_error;
            column += qabs(a(j, i));
            inv_column += qabs(w(j, rhs.cols + i));
        }
        // ||I - A X|| < 1 certifies an inverse, including dot-product roundoff.
        if (!(residual_row < 1)) return false;
        anorm = std::max(anorm, column);
        invnorm = std::max(invnorm, inv_column);
    }
    output.resize(n, rhs.cols);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < rhs.cols; ++j) {
            output(i, j) = static_cast<double>(w(i, j) * dc[i]);
            if (!std::isfinite(output(i, j))) return false;
        }
    }
    rcond = static_cast<double>(1 / (anorm * invnorm));
    return true;
}

void precise_step(const QMatrix& increment, QMatrix& states) {
    const auto change = product(increment, states, increment.rows);
    for (size_t i = 0; i < change.data.size(); ++i) states.data[i] += change.data[i];
}

QMatrix precise_doubled(const QMatrix& increment) {
    auto result = product(increment, increment, increment.rows);
    for (size_t i = 0; i < result.data.size(); ++i) result.data[i] += 2 * increment.data[i];
    return result;
}

QMatrix precise_gramian(const QMatrix& generator, const std::vector<qreal>& start, double duration) {
    const int32_t n = generator.rows;
    QMatrix mean(n, n);
    qreal norm = 0;
    for (int32_t i = 0; i < n; ++i) {
        qreal row = 0, col = 0;
        for (int32_t j = 0; j < n; ++j) {
            mean(i, j) = start[i] * start[j];
            row += qabs(generator(i, j));
            col += qabs(generator(j, i));
        }
        norm = std::max(norm, std::max(row, col));
    }
    if (duration <= 0) return mean;
    qreal dt = duration;
    int32_t depth = 0;
    while (norm * dt > qreal(0.25)) { dt *= qreal(0.5); ++depth; }
    QMatrix x = generator;
    for (auto& entry : x.data) entry *= dt;
    QMatrix term = mean, exponential_term = x, step(n, n);
    // The Taylor coefficients of the outer product solve W' = M W + W M^T.
    for (int32_t k = 1; ; ++k) {
        const auto left = product(x, term, n);
        bool changed = false;
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < n; ++j) {
                term(i, j) = (left(i, j) + left(j, i)) / k;
                const qreal next = mean(i, j) + term(i, j) / (k + 1);
                const qreal e = step(i, j) + exponential_term(i, j);
                changed |= next != mean(i, j) || e != step(i, j);
                mean(i, j) = next;
                step(i, j) = e;
            }
        }
        if (!changed) break;
        exponential_term = product(exponential_term, x, n);
        for (auto& entry : exponential_term.data) entry /= k + 1;
    }
    // Join the two equal windows by averaging W and (I+E) W (I+E)^T.
    for (int32_t level = 0; level < depth; ++level) {
        const auto left = product(step, mean, n);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = i; j < n; ++j) {
                qreal cross = 0;
                for (int32_t k = 0; k < n; ++k) cross += left(i, k) * step(j, k);
                mean(i, j) += (left(i, j) + left(j, i) + cross) * qreal(0.5);
                mean(j, i) = mean(i, j);
            }
        }
        step = precise_doubled(step);
    }
    return mean;
}

QMatrix precise_generator(const CompiledNet& net, const ConfigKey& key, const NormCons& cons,
                          const Matrix& G, const Matrix& rhs, const std::vector<int32_t>& replaced,
                          QMatrix& output) {
    QMatrix g = physical_matrix(net, G, replaced), w = widen(rhs);
    solve(std::move(g), w, net, key);
    Matrix ds, dd;
    const bool local_rows = mode_flow_rows(net, key, ds, dd);
    QMatrix ab = product(widen(local_rows ? ds : net.Dsel), w, net.n);
    const Matrix& direct = local_rows ? dd : net.Ddir;
    for (size_t i = 0; i < ab.data.size(); ++i) ab.data[i] += direct.data[i];
    for (int32_t j = 0; j < net.nd; ++j) {
        if (net.d_xq[j] < 0 || !key[net.nsw + j]) continue;
        for (int32_t c = 0; c < net.N; ++c) ab(net.d_xq[j], c) += w(net.nn + net.d_br[j], c);
    }
    if (cons.valid && cons.x.rows) {
        auto normal = product(widen(cons.x), ab, cons.x.rows);
        auto correction = product(widen(cons.P), normal, net.n);
        for (size_t i = 0; i < ab.data.size(); ++i) ab.data[i] -= correction.data[i];
    }
    output = product(widen(net.Ysel), w, net.n_out);
    for (size_t i = 0; i < output.data.size(); ++i) output.data[i] += net.Ydir.data[i];
    const auto xs = tracking_states(net, key);
    if (!xs.empty()) {
        const int32_t count = static_cast<int32_t>(xs.size());
        QMatrix r(count, net.n), a(count, count);
        int32_t t = 0;
        for (int32_t j = 0; j < net.nmode(); ++j) {
            if (net.seg[j].kind != MODE_RATE || key[net.moff() + j] != 0) continue;
            for (int32_t k = 0; k < net.n_out; ++k)
                for (int32_t c = 0; c < net.n; ++c) r(t, c) += qreal(net.seg[j].coef[k]) * output(k, c);
            for (int32_t k = 0; k < count; ++k) {
                a(t, k) = qreal(t == k) - r(t, xs[k]);
                r(t, xs[k]) = 0;
            }
            ++t;
        }
        auto derivative = product(r, ab, count);
        solve(std::move(a), derivative, net, key);
        for (int32_t k = 0; k < count; ++k) std::copy_n(derivative.row(k), net.N, ab.row(xs[k]));
    }
    ab.data.resize(static_cast<size_t>(net.N) * net.N, 0);
    ab.rows = net.N;
    return ab;
}

std::vector<Matrix> precise_levels(const QMatrix& generator, int32_t n, double h, int32_t L,
                                   const ManifoldMap& map, std::vector<QMatrix>* retained) {
    QMatrix x(n, generator.cols);
    qreal scale = h;
    for (int32_t l = 0; l < L; ++l) scale *= qreal(0.5);
    for (size_t i = 0; i < x.data.size(); ++i) x.data[i] = generator.data[i] * scale;
    QMatrix step = x, term = x;
    for (int32_t k = 2; ; ++k) {
        term = product(term, x, n);
        bool changed = false;
        for (size_t i = 0; i < step.data.size(); ++i) {
            term.data[i] /= k;
            const qreal old = step.data[i];
            step.data[i] += term.data[i];
            changed |= old != step.data[i];
        }
        if (!changed) break;
    }
    std::vector<Matrix> levels(L + 1);
    if (retained) retained->resize(L + 1);
    const QMatrix P = widen(map.P), K = widen(map.K);
    for (int32_t l = L; l >= 0; --l) {
        levels[l].resize(n, generator.cols);
        std::transform(step.data.begin(), step.data.end(), levels[l].data.begin(),
                       [](qreal x) { return static_cast<double>(x); });
        if (retained) {
            auto& e = (*retained)[l];
            e = step;
            if (map.valid) {
                const auto left = product(P, product(K, e, K.rows), n);
                for (size_t i = 0; i < e.data.size(); ++i) e.data[i] -= left.data[i];
                auto w = product(e, P, n);
                for (size_t i = 0; i < w.data.size(); ++i) w.data[i] += P.data[i];
                const auto right = product(w, K, n);
                for (size_t i = 0; i < e.data.size(); ++i) e.data[i] -= right.data[i];
            }
        }
        if (l == 0) break;
        auto square = product(step, step, n);
        for (size_t i = 0; i < step.data.size(); ++i) step.data[i] = 2 * step.data[i] + square.data[i];
    }
    return levels;
}

} // namespace pwlsim
