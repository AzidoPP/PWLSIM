#include "pwlsim/precise_flow.hpp"
#include "pwlsim/config.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/small_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>
#include <numeric>
#include <utility>

namespace pwlsim {
namespace {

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

// ---- pairs (hi, lo) of binary64 matrices: hi + lo with |lo| <= ulp(hi) / 2, built from the error-free
// transformations (two-sum, Dekker's exact product); every operation is accurate to PAIR_UNIT
using Pair = PairMatrix;

// (budget) refinements of a certified solution with exact residuals
constexpr int32_t CERTIFIED_REFINEMENTS = 8;

inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline void quick_two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    e = b - (s - a);
}

inline void two_prod(double a, double b, double& p, double& e) {
    const DD r = exact_product(a, b);
    p = r.hi;
    e = r.lo;
}

} // namespace

PWLSIM_PAIR_KERNEL void pair_matmul_into(const PairMatrix& a, const PairMatrix& b, int32_t rows, int32_t inner,
                                         PairMatrix& r) {
    const int32_t cols = b.hi.cols;
    r.hi.resize(rows, cols);
    r.lo.resize(rows, cols);
    thread_local std::vector<double> scratch;
    scratch.resize(2 * static_cast<size_t>(cols));
    double* s = scratch.data();
    double* c = s + cols;
    for (int32_t i = 0; i < rows; ++i) {
        const double* ah = a.hi.row(i);
        const double* al = a.lo.row(i);
        std::fill_n(s, 2 * static_cast<size_t>(cols), 0.0);
        for (int32_t k = 0; k < inner; ++k) {
            if (ah[k] == 0.0 && al[k] == 0.0) continue;
            pair_vectors_term(ah[k], al[k], b.hi.row(k), b.lo.row(k), cols, s, c);
        }
        pair_rows_result(s, c, cols, r.hi.row(i), r.lo.row(i));
    }
}

PairMatrix pair_matmul(const PairMatrix& a, const PairMatrix& b, int32_t rows, int32_t inner) {
    PairMatrix r;
    pair_matmul_into(a, b, rows, inner, r);
    return r;
}

namespace {

Pair pair_rows(const Matrix& hi) { return PairMatrix(hi); }

void pair_subtract(Pair& a, const Pair& b) {
    for (size_t i = 0; i < a.hi.data.size(); ++i)
        pair_add(a.hi.data[i], a.lo.data[i], -b.hi.data[i], -b.lo.data[i], a.hi.data[i], a.lo.data[i]);
}

// Solve a w = b (b replaced by w) by Gaussian elimination with partial pivoting in pair arithmetic, the rows and then
// the columns of a scaled by powers of two to a largest entry in [1/2, 1) (exact).  false: a is exactly singular.
bool pair_solve(Pair a, Pair& b) {
    const int32_t n = a.hi.rows, m = b.hi.cols;
    std::vector<double> sr(n), sc(n);
    for (int32_t i = 0; i < n; ++i) {
        double largest = 0.0;
        for (int32_t j = 0; j < n; ++j) largest = std::max(largest, std::abs(a.hi(i, j)));
        if (!(largest > 0.0)) return false;
        int e = 0;
        std::frexp(largest, &e);
        sr[i] = std::ldexp(1.0, -e);
    }
    for (int32_t j = 0; j < n; ++j) {
        double largest = 0.0;
        for (int32_t i = 0; i < n; ++i) largest = std::max(largest, std::abs(a.hi(i, j) * sr[i]));
        int e = 0;
        std::frexp(largest, &e);
        sc[j] = std::ldexp(1.0, -e);
    }
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            a.hi(i, j) *= sr[i] * sc[j];
            a.lo(i, j) *= sr[i] * sc[j];
        }
        for (int32_t c = 0; c < m; ++c) {
            b.hi(i, c) *= sr[i];
            b.lo(i, c) *= sr[i];
        }
    }
    for (int32_t k = 0; k < n; ++k) {
        int32_t pivot = k;
        for (int32_t i = k + 1; i < n; ++i)
            if (std::abs(a.hi(i, k)) > std::abs(a.hi(pivot, k))) pivot = i;
        if (a.hi(pivot, k) == 0.0) return false;
        if (pivot != k) {
            std::swap_ranges(a.hi.row(k), a.hi.row(k) + n, a.hi.row(pivot));
            std::swap_ranges(a.lo.row(k), a.lo.row(k) + n, a.lo.row(pivot));
            std::swap_ranges(b.hi.row(k), b.hi.row(k) + m, b.hi.row(pivot));
            std::swap_ranges(b.lo.row(k), b.lo.row(k) + m, b.lo.row(pivot));
        }
        for (int32_t i = k + 1; i < n; ++i) {
            double fh, fl;
            pair_divide(a.hi(i, k), a.lo(i, k), a.hi(k, k), a.lo(k, k), fh, fl);
            if (fh == 0.0 && fl == 0.0) continue;
            for (int32_t j = k + 1; j < n; ++j) {
                double ph, pl;
                pair_mul(fh, fl, a.hi(k, j), a.lo(k, j), ph, pl);
                pair_add(a.hi(i, j), a.lo(i, j), -ph, -pl, a.hi(i, j), a.lo(i, j));
            }
            for (int32_t c = 0; c < m; ++c) {
                double ph, pl;
                pair_mul(fh, fl, b.hi(k, c), b.lo(k, c), ph, pl);
                pair_add(b.hi(i, c), b.lo(i, c), -ph, -pl, b.hi(i, c), b.lo(i, c));
            }
        }
    }
    for (int32_t i = n - 1; i >= 0; --i) {
        for (int32_t c = 0; c < m; ++c) {
            double s = 0.0, e = 0.0;
            for (int32_t j = i + 1; j < n; ++j) {
                if (a.hi(i, j) == 0.0 && a.lo(i, j) == 0.0) continue;
                double p, q, t;
                two_prod(a.hi(i, j), b.hi(j, c), p, q);
                two_sum(s, p, s, t);
                e += t + q + (a.hi(i, j) * b.lo(j, c) + a.lo(i, j) * b.hi(j, c));
            }
            two_sum(s, e, s, e);
            double rh, rl;
            pair_add(b.hi(i, c), b.lo(i, c), -s, -e, rh, rl);
            pair_divide(rh, rl, a.hi(i, i), a.lo(i, i), b.hi(i, c), b.lo(i, c));
        }
    }
    for (int32_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < m; ++c) {
            b.hi(i, c) *= sc[i];
            b.lo(i, c) *= sc[i];
        }
    return true;
}

double max_abs(const Matrix& m) {
    double v = 0.0;
    for (double x : m.data) v = std::max(v, std::abs(x));
    return v;
}

} // namespace

PairMatrix exact_stamps(const CompiledNet& net, const Matrix& G) {
    Pair g(G);
    if (net.G0_tail.data.empty()) return g;
    std::vector<bool> keep(G.rows, true);
    for (int32_t i : net.sw_rows) keep[i] = false;
    for (int32_t i = 0; i < G.rows; ++i)
        if (keep[i]) std::copy_n(net.G0_tail.row(i), G.cols, g.lo.row(i));
    return g;
}

void null_spaces(const PairMatrix& matrix, const Matrix& uncertainty, PairMatrix& Y, PairMatrix& V, Matrix& X) {
    const int32_t n = matrix.rows(), width = 2 * n;
    Matrix scaled;
    std::vector<double> dr, dc;
    equilibrate_safe(matrix.hi, scaled, dr, dc);
    Pair a(n, width);                                   // [A | I]
    Matrix error(n, width, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            a.hi(i, j) = matrix.hi(i, j) * dr[i] * dc[j];
            a.lo(i, j) = matrix.lo(i, j) * dr[i] * dc[j];
            error(i, j) = uncertainty(i, j) * dr[i] * dc[j];
        }
        a.hi(i, n + i) = 1.0;
    }
    std::vector<int32_t> open(n);
    std::iota(open.begin(), open.end(), 0);
    std::vector<bool> taken(n, false);
    std::vector<std::pair<int32_t, int32_t>> pivots;
    std::vector<int32_t> others;
    for (int32_t step = 0; step + 1 < n; ++step) {
        double best = 0.0;
        int32_t p = -1, c = -1;
        for (int32_t i : open)
            for (int32_t j = 0; j < n; ++j) {
                const double size = std::abs(a.hi(i, j));
                if (size > error(i, j) && size > best) { best = size; p = i; c = j; }
            }
        if (best == 0.0) break;
        pivots.emplace_back(p, c);
        taken[c] = true;
        open.erase(std::find(open.begin(), open.end(), p));
        others.clear();
        for (int32_t j = 0; j < width; ++j)
            if (j != c && a.hi(p, j) != 0.0) others.push_back(j);
        const double ph = a.hi(p, c), pl = a.lo(p, c);
        for (int32_t i = 0; i < n; ++i) {
            if (i == p || a.hi(i, c) == 0.0) continue;
            double fh, fl;
            pair_divide(a.hi(i, c), a.lo(i, c), ph, pl, fh, fl);
            const double size = std::abs(fh);
            const double relative = (error(i, c) + size * error(p, c)) / std::abs(ph);
            a.hi(i, c) = a.lo(i, c) = error(i, c) = 0.0;
            for (int32_t j : others) {
                const double xh = a.hi(p, j), old = a.hi(i, j);
                double mh, ml, nh, nl;
                pair_mul(fh, fl, xh, a.lo(p, j), mh, ml);
                pair_add(old, a.lo(i, j), -mh, -ml, nh, nl);
                const double bound = error(i, j) + size * error(p, j) + relative * std::abs(xh) +
                                     2.0 * PAIR_UNIT * (std::abs(old) + std::abs(fh * xh));
                const bool held = std::abs(nh) > bound;                 // else zero: nothing of it is known
                a.hi(i, j) = held ? nh : 0.0;
                a.lo(i, j) = held ? nl : 0.0;
                error(i, j) = held ? bound : 0.0;
            }
        }
    }
    const int32_t k = static_cast<int32_t>(open.size());
    Y = Pair(n, k);
    for (int32_t j = 0; j < k; ++j)
        for (int32_t i = 0; i < n; ++i) {
            Y.hi(i, j) = a.hi(open[j], n + i) * dr[i];
            Y.lo(i, j) = a.lo(open[j], n + i) * dr[i];
        }
    X = Matrix(n, n, 0.0);
    for (const auto& [p, c] : pivots)
        for (int32_t i = 0; i < n; ++i) X(c, i) = a.hi(p, n + i) / a.hi(p, c) * dc[c] * dr[i];
    V = Pair(n, k);
    int32_t j = 0;
    for (int32_t f = 0; f < n; ++f) {
        if (taken[f]) continue;
        V.hi(f, j) = dc[f];
        for (const auto& [p, c] : pivots) {
            if (a.hi(p, f) == 0.0) continue;
            double h, l;
            pair_divide(a.hi(p, f), a.lo(p, f), a.hi(p, c), a.lo(p, c), h, l);
            V.hi(c, j) = -h * dc[c];
            V.lo(c, j) = -l * dc[c];
        }
        ++j;
    }
}

PairMatrix echelon(const PairMatrix& basis, const std::vector<int32_t>& rows) {
    const int32_t k = basis.cols(), n = basis.rows();
    Pair square(k, k), solved(k, n);
    for (int32_t j = 0; j < k; ++j) {
        for (int32_t i = 0; i < k; ++i) {
            square.hi(j, i) = basis.hi(rows[i], j);
            square.lo(j, i) = basis.lo(rows[i], j);
        }
        for (int32_t i = 0; i < n; ++i) {
            solved.hi(j, i) = basis.hi(i, j);
            solved.lo(j, i) = basis.lo(i, j);
        }
    }
    if (!pair_solve(square, solved)) throw PwlException(PWL_ERR_INTERNAL, "the redundant equations do not determine the null basis");
    Pair out(n, k);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < k; ++j) {
            out.hi(i, j) = solved.hi(j, i);
            out.lo(i, j) = solved.lo(j, i);
        }
    return out;
}

double guard_rate(const CompiledNet& net, const Matrix& Cev, const std::vector<int32_t>& ev_kind,
                  const std::vector<int32_t>& ev_el) {
    const int32_t n = net.n;
    std::vector<double> capacitive(n, 0.0), inductive(n, 0.0);
    for (int32_t k = 0; k < n && k < static_cast<int32_t>(net.x_kind_code.size()); ++k) {
        if (net.x_kind_code[k] == 0) capacitive[k] = 1.0 / net.w_diag[k];
        else if (net.x_kind_code[k] == 1) capacitive[k] = 1.0;
        else if (net.x_kind_code[k] == 2) inductive[k] = 1.0 / net.w_diag[k];
    }
    double rate = 0.0;
    for (int32_t i = 0; i < Cev.rows; ++i) {
        const bool conducting = ev_kind[i] == EV_DOFF || ev_kind[i] == EV_IRR;
        if (!conducting && ev_kind[i] != EV_DON) continue;
        const double from_c = abs_dot_n(n, Cev.row(i), capacitive.data());
        if (conducting) {
            rate = std::max(rate, from_c);
            continue;
        }
        const double ron = net.d_ron[ev_el[i]];
        rate = std::max(rate, abs_dot_n(n, Cev.row(i), inductive.data()));
        if (ron > 0.0 && std::isfinite(ron)) rate = std::max(rate, from_c / ron);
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

bool physical_rows(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                   const ReduceStruct* reduction, PairMatrix& generator, PairMatrix& output) {
    const int32_t n = net.n, N = net.N;
    Matrix ds, dd;
    const bool local_rows = mode_flow_rows(net, key, ds, dd);
    const Matrix& selector = local_rows ? ds : net.Dsel;
    const Matrix& direct = local_rows ? dd : net.Ddir;
    Pair a = exact_stamps(net, G), w = pair_rows(rhs);
    if (reduction) {
        // the redundant equations replaced by the rates (y^T Sx) x' = 0
        for (const auto& blk : reduction->blocks) {
            const int32_t rows = static_cast<int32_t>(blk.ri.size()), k = blk.Yb.cols;
            Pair left(k, rows), states(rows, n);
            for (int32_t i = 0; i < rows; ++i) {
                for (int32_t j = 0; j < k; ++j) {
                    left.hi(j, i) = blk.Yb(i, j);
                    left.lo(j, i) = blk.low(i, j);
                }
                std::copy_n(rhs.row(blk.ri[i]), n, states.hi.row(i));
            }
            const Pair held = pair_matmul(left, states, k, rows);
            const Pair rate = pair_matmul(held, pair_rows(selector), k, n), forced = pair_matmul(held, pair_rows(direct), k, n);
            for (int32_t j = 0; j < k; ++j) {
                const int32_t r = blk.ri[blk.dropped[j]];
                std::copy_n(rate.hi.row(j), G.cols, a.hi.row(r));
                std::copy_n(rate.lo.row(j), G.cols, a.lo.row(r));
                for (int32_t c = 0; c < N; ++c) {
                    w.hi(r, c) = -forced.hi(j, c);
                    w.lo(r, c) = -forced.lo(j, c);
                }
            }
        }
    }
    if (!pair_solve(std::move(a), w)) return false;
    Pair ab = pair_matmul(pair_rows(selector), w, n, selector.cols);
    for (size_t i = 0; i < ab.hi.data.size(); ++i)
        pair_add(ab.hi.data[i], ab.lo.data[i], direct.data[i], 0.0, ab.hi.data[i], ab.lo.data[i]);
    for (int32_t j = 0; j < net.nd; ++j) {
        if (net.d_xq[j] < 0 || !key[net.nsw + j]) continue;
        const int32_t r = net.d_xq[j], b = net.nn + net.d_br[j];
        for (int32_t c = 0; c < N; ++c)
            pair_add(ab.hi(r, c), ab.lo(r, c), w.hi(b, c), w.lo(b, c), ab.hi(r, c), ab.lo(r, c));
    }
    Pair y = pair_matmul(pair_rows(net.Ysel), w, net.n_out, net.Ysel.cols);
    for (size_t i = 0; i < y.hi.data.size(); ++i)
        pair_add(y.hi.data[i], y.lo.data[i], net.Ydir.data[i], 0.0, y.hi.data[i], y.lo.data[i]);
    const auto xs = tracking_states(net, key);
    if (!xs.empty()) {
        const int32_t count = static_cast<int32_t>(xs.size());
        Matrix coefs(count, net.n_out, 0.0);
        int32_t t = 0;
        for (int32_t j = 0; j < net.nmode(); ++j) {
            if (net.seg[j].kind != MODE_RATE || key[net.moff() + j] != 0) continue;
            for (int32_t k = 0; k < net.n_out; ++k) coefs(t, k) = net.seg[j].coef[k];
            ++t;
        }
        Pair rows = pair_matmul(pair_rows(coefs), y, count, net.n_out);
        Pair system(count, count), r(count, n);
        for (int32_t a = 0; a < count; ++a) {
            for (int32_t c = 0; c < n; ++c) {
                r.hi(a, c) = rows.hi(a, c);
                r.lo(a, c) = rows.lo(a, c);
            }
            for (int32_t k = 0; k < count; ++k) {
                pair_add(a == k ? 1.0 : 0.0, 0.0, -rows.hi(a, xs[k]), -rows.lo(a, xs[k]), system.hi(a, k),
                         system.lo(a, k));
                r.hi(a, xs[k]) = r.lo(a, xs[k]) = 0.0;
            }
        }
        Pair derivative = pair_matmul(r, ab, count, n);
        if (!pair_solve(system, derivative)) return false;
        for (int32_t k = 0; k < count; ++k) {
            std::copy_n(derivative.hi.row(k), N, ab.hi.row(xs[k]));
            std::copy_n(derivative.lo.row(k), N, ab.lo.row(xs[k]));
        }
    }
    generator = PairMatrix(N, N);
    for (int32_t i = 0; i < n; ++i) {
        std::copy_n(ab.hi.row(i), N, generator.hi.row(i));
        std::copy_n(ab.lo.row(i), N, generator.lo.row(i));
    }
    output = std::move(y);
    return true;
}

std::vector<PairMatrix> physical_levels(const PairMatrix& m, int32_t n, double h, int32_t top) {
    const int32_t N = m.cols();
    Pair x(n, N);
    const double step = std::ldexp(h, -top);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < N; ++c) pair_times(m.hi(i, c), m.lo(i, c), step, x.hi(i, c), x.lo(i, c));
    Pair e = x, term = x, product;
    const double scale = max_abs(x.hi);
    for (int32_t k = 2; scale > 0.0; ++k) {
        pair_matmul_into(term, x, n, n, product);
        std::swap(term, product);
        for (size_t i = 0; i < term.hi.data.size(); ++i) {
            pair_divide(term.hi.data[i], term.lo.data[i], double(k), 0.0, term.hi.data[i], term.lo.data[i]);
            pair_add(e.hi.data[i], e.lo.data[i], term.hi.data[i], term.lo.data[i], e.hi.data[i], e.lo.data[i]);
        }
        if (max_abs(term.hi) <= PAIR_UNIT * max_abs(e.hi)) break;
    }
    std::vector<PairMatrix> levels(top + 1);
    Pair square;
    for (int32_t l = top; l >= 0; --l) {
        levels[l] = e;
        if (l == 0) break;
        pair_matmul_into(e, e, n, n, square);
        for (size_t i = 0; i < e.hi.data.size(); ++i) {
            pair_times(e.hi.data[i], e.lo.data[i], 2.0, e.hi.data[i], e.lo.data[i]);
            pair_add(e.hi.data[i], e.lo.data[i], square.hi.data[i], square.lo.data[i], e.hi.data[i], e.lo.data[i]);
        }
    }
    return levels;
}

PairMatrix pair_doubled(const PairMatrix& e) {
    const int32_t n = e.rows();
    Pair result = pair_matmul(e, e, n, n);
    for (size_t i = 0; i < result.hi.data.size(); ++i) {
        double th = e.hi.data[i], tl = e.lo.data[i];
        pair_times(th, tl, 2.0, th, tl);
        pair_add(result.hi.data[i], result.lo.data[i], th, tl, result.hi.data[i], result.lo.data[i]);
    }
    return result;
}

PWLSIM_PAIR_KERNEL void pair_rows_sums(const PairOperator& a, int32_t outputs, int32_t inner, const double* xh,
                                       const double* xl, double* s, double* c) {
    for (int32_t k = 0; k < inner; ++k)
        pair_rows_term(a.columns.hi.row(k), a.columns.lo.row(k), a.high.row(k), a.low.row(k), outputs, xh[k], xl[k], s,
                       c);
}

std::vector<double> energy_roots(const CompiledNet& net) {
    std::vector<double> roots(net.n, 0.0);
    for (int32_t k = 0; k < net.n; ++k)
        if (net.w_diag[k] > 0) roots[k] = std::sqrt(net.w_diag[k]);
    return roots;
}

void pair_envelope(const std::vector<double>& roots, int32_t n, int32_t N, const double* z, double* out) {
    double largest = 0.0;
    for (int32_t k = 0; k < n; ++k)
        if (roots[k] > 0) largest = std::max(largest, roots[k] * std::abs(z[k]));
    for (int32_t i = 0; i < N; ++i) {
        out[i] = std::abs(z[i]);
        if (i < n && roots[i] > 0) out[i] = std::max(out[i], largest / roots[i]);
    }
}

void pair_envelope(const CompiledNet& net, const double* z, double* out) {
    pair_envelope(energy_roots(net), net.n, net.N, z, out);
}

PairMatrix constraint_rows(const ReduceStruct& reduction, const Matrix& rhs) {
    int32_t count = 0;
    for (const auto& blk : reduction.blocks) count += blk.Yb.cols;
    Pair out(count, rhs.cols);
    int32_t at = 0;
    for (const auto& blk : reduction.blocks) {
        const int32_t rows = static_cast<int32_t>(blk.ri.size()), k = blk.Yb.cols;
        Pair left(k, rows), sides(rows, rhs.cols);
        for (int32_t i = 0; i < rows; ++i) {
            for (int32_t j = 0; j < k; ++j) {
                left.hi(j, i) = blk.Yb(i, j);
                left.lo(j, i) = blk.low(i, j);
            }
            std::copy_n(rhs.row(blk.ri[i]), rhs.cols, sides.hi.row(i));
        }
        const Pair part = pair_matmul(left, sides, k, rows);
        for (int32_t j = 0; j < k; ++j, ++at) {
            std::copy_n(part.hi.row(j), rhs.cols, out.hi.row(at));
            std::copy_n(part.lo.row(j), rhs.cols, out.lo.row(at));
        }
    }
    return out;
}

PairManifold exact_manifold(const PairMatrix& rows, const Matrix& directions) {
    const int32_t n = directions.rows, k = rows.rows();
    if (!k) return {};
    const Pair inner = pair_matmul(rows, pair_rows(directions), k, n);
    Pair transposed(k, k), solved(k, n);
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t j = 0; j < k; ++j) {
            transposed.hi(i, j) = inner.hi(j, i);
            transposed.lo(i, j) = inner.lo(j, i);
        }
        for (int32_t j = 0; j < n; ++j) solved.hi(i, j) = directions(j, i);
    }
    if (!pair_solve(std::move(transposed), solved)) throw PwlException(PWL_ERR_INTERNAL, "the directions do not cross the constraints");
    PairManifold map{Pair(n, k), rows};
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < k; ++j) {
            map.P.hi(i, j) = solved.hi(j, i);
            map.P.lo(i, j) = solved.lo(j, i);
        }
    return map;
}

void pair_project(const PairManifold& map, PairState& z) {
    if (!map.valid()) return;
    const int32_t k = map.K.rows(), N = map.K.cols();
    std::vector<double> rh(k), rl(k);
    for (int32_t r = 0; r < k; ++r)
        pair_dot(map.K.hi.row(r), map.K.lo.row(r), z.hi.data(), z.lo.data(), N, rh[r], rl[r]);
    for (int32_t i = 0; i < map.P.rows(); ++i) {
        double sh, sl;
        pair_dot(map.P.hi.row(i), map.P.lo.row(i), rh.data(), rl.data(), k, sh, sl);
        pair_accumulate(z.hi[i], z.lo[i], -sh, -sl);
    }
}

PairMatrix pair_projected_table(const PairMatrix& e, const PairManifold& map) {
    if (!map.valid()) return e;
    const int32_t n = e.rows(), k = map.K.rows();
    // E' = E - P (K[:, :n] E), then E'' = E' - (E'[:, :n] P + P) K
    Pair step = e;
    pair_subtract(step, pair_matmul(map.P, pair_matmul(map.K, e, k, n), n, k));
    Pair right = pair_matmul(step, map.P, n, n);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < k; ++c)
            pair_add(right.hi(i, c), right.lo(i, c), map.P.hi(i, c), map.P.lo(i, c), right.hi(i, c), right.lo(i, c));
    pair_subtract(step, pair_matmul(right, map.K, n, k));
    return step;
}

std::vector<PairState> pair_series(const PairOperator& M, int32_t n, double width, const PairState& z, int32_t count) {
    const int32_t N = M.inputs();
    std::vector<PairState> terms;
    terms.reserve(count + 1);
    terms.push_back(z);
    for (int32_t k = 1; k <= count; ++k) {
        PairState t(N);
        const auto& prev = terms.back();
        pair_apply(M, n, N, prev.hi.data(), prev.lo.data(), t.hi.data(), t.lo.data());
        for (int32_t i = 0; i < n; ++i) {
            pair_scale(t.hi[i], t.lo[i], width);
            pair_over(t.hi[i], t.lo[i], double(k));
        }
        terms.push_back(std::move(t));
    }
    return terms;
}

PWLSIM_PAIR_KERNEL PairState pair_combine(const std::vector<PairState>& terms, double u) {
    const int32_t K = static_cast<int32_t>(terms.size()) - 1, N = terms.front().size();
    std::vector<double> ph(K + 1, 0.0), pl(K + 1, 0.0);
    ph[0] = 1.0;
    for (int32_t k = 1; k <= K; ++k) {
        ph[k] = ph[k - 1];
        pl[k] = pl[k - 1];
        pair_scale(ph[k], pl[k], u);
    }
    // every component c: pair_dot of the terms' entries c (a zero entry skipped) with the powers, all components at
    // once (pair_rows_term; a component whose sums end non-finite by pair_dot itself)
    std::vector<double> s(N, 0.0), e(N, 0.0), h1(N), h2(N);
    bool finite = true;
    for (int32_t k = 0; k <= K; ++k) finite = finite && std::isfinite(ph[k]) && std::isfinite(pl[k]);
    if (finite)
        for (int32_t k = 0; k <= K; ++k) {
            for (int32_t c = 0; c < N; ++c) pair_split(terms[k].hi[c], h1[c], h2[c]);
            pair_rows_term(terms[k].hi.data(), terms[k].lo.data(), h1.data(), h2.data(), N, ph[k], pl[k], s.data(),
                           e.data());
        }
    PairState z(N);
    for (int32_t c = 0; c < N; ++c) {
        if (!finite || !std::isfinite(s[c]) || !std::isfinite(e[c])) {
            s[c] = e[c] = 0.0;
            for (int32_t k = 0; k <= K; ++k) {
                const double th = terms[k].hi[c], tl = terms[k].lo[c];
                if (th == 0.0 && tl == 0.0) continue;
                const DD p = exact_product(th, ph[k]);
                const DD t = two_sum(s[c], p.hi);
                s[c] = t.hi;
                e[c] += t.lo + p.lo + (th * pl[k] + tl * ph[k]);
            }
        }
        const DD r = two_sum(s[c], e[c]);
        z.hi[c] = r.hi;
        z.lo[c] = r.lo;
    }
    return z;
}

PairState pair_replay(const Dyn& d, const double* z, int64_t steps, const std::vector<int32_t>& path) {
    const int32_t n = d.n, N = d.N, top = d.precise_top;
    PairState state(z, N);
    pair_project(*d.precise_proj, state);
    // the step tables of d map any state onto the constraint manifold; the series from a state on it stays there
    for (int32_t b = 0; steps; steps >>= 1, ++b)
        if (steps & 1) pair_step(*d.pair_power(b), state);
    double fine = 0.0;
    for (int32_t level : path) {
        if (level > top) fine += std::ldexp(1.0, top - level);
        else pair_step(d.precise_table(level), state);
    }
    if (fine > 0.0) state = pair_combine(pair_series(*d.precise_M, n, std::ldexp(d.h, -top), state, 16), fine);
    return state;
}

void pair_step(const PairOperator& e, PairState& z) {
    const int32_t n = e.outputs();
    thread_local std::vector<double> d;
    d.resize(2 * static_cast<size_t>(n));
    pair_apply(e, z.hi.data(), z.lo.data(), d.data(), d.data() + n);
    for (int32_t i = 0; i < n; ++i) pair_accumulate(z.hi[i], z.lo[i], d[i], d[n + i]);
}

namespace {
thread_local double slow_limit = 0.0;
int64_t slow_eigenvalue(const double* re, const double* im) { return std::hypot(*re, *im) <= slow_limit ? 1 : 0; }
} // namespace

size_t SlowBounds::nbytes() const {
    size_t nb = moduli.size() * sizeof(double);
    for (const auto& kv : bound) nb += kv.second.nbytes();
    return nb;
}

namespace {

// |P| |M| |P| (state rows) of the slow projector P of M at the limit; k: the number of eigenvalues selected; false on a
// LAPACK failure.  moduli: the eigenvalue moduli of the Schur form
bool slow_bound(const CompiledNet& net, const Matrix& M, double limit, Matrix& out, int32_t& k,
                std::vector<double>& moduli) {
    const int32_t n = net.n, N = M.rows;
    // the slow projector: ordered real Schur form in energy coordinates (sqrt of the stored-energy weights)
    std::vector<double> w(N, 1.0);
    for (int32_t i = 0; i < n; ++i) w[i] = net.w_diag[i] > 0 ? std::sqrt(net.w_diag[i]) : 1.0;
    std::vector<double> a(static_cast<size_t>(N) * N), q(static_cast<size_t>(N) * N);   // column-major
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j < N; ++j) a[static_cast<size_t>(j) * N + i] = M(i, j) * w[i] / w[j];
    slow_limit = limit;
    k = 0;
    std::vector<double> wr, wi;
    if (!BlasLapack::instance().schur_sorted(N, a.data(), q.data(), k, &slow_eigenvalue, &wr, &wi)) return false;
    moduli.resize(static_cast<size_t>(N));
    for (int32_t i = 0; i < N; ++i)
        moduli[static_cast<size_t>(i)] = std::hypot(wr[static_cast<size_t>(i)], wi[static_cast<size_t>(i)]);
    out.assign_zeros(n, N);
    if (k == 0) return true;
    Matrix projector(N, N, 0.0);
    if (k == N) {
        for (int32_t i = 0; i < N; ++i) projector(i, i) = 1.0;
    } else {
        // X with T11 X - X T22 = -T12 (separated spectra), then P = Q [I X; 0 0] Q^T
        const int32_t r = N - k;
        std::vector<double> t11(static_cast<size_t>(k) * k), t22(static_cast<size_t>(r) * r), x(static_cast<size_t>(k) * r);
        for (int32_t j = 0; j < k; ++j)
            for (int32_t i = 0; i < k; ++i) t11[static_cast<size_t>(j) * k + i] = a[static_cast<size_t>(j) * N + i];
        for (int32_t j = 0; j < r; ++j)
            for (int32_t i = 0; i < r; ++i)
                t22[static_cast<size_t>(j) * r + i] = a[static_cast<size_t>(k + j) * N + k + i];
        for (int32_t j = 0; j < r; ++j)
            for (int32_t i = 0; i < k; ++i) x[static_cast<size_t>(j) * k + i] = -a[static_cast<size_t>(k + j) * N + i];
        double scale = 1.0;
        if (!BlasLapack::instance().sylvester(k, r, t11.data(), t22.data(), x.data(), scale) || !std::isfinite(scale) ||
            scale == 0.0)
            return false;
        // B = [I X] Q^T (k x N), P = Q[:, :k] B
        Matrix B(k, N, 0.0);
        for (int32_t i = 0; i < k; ++i)
            for (int32_t c = 0; c < N; ++c) {
                double s = q[static_cast<size_t>(i) * N + c];
                for (int32_t j = 0; j < r; ++j) s += x[static_cast<size_t>(j) * k + i] / scale * q[static_cast<size_t>(k + j) * N + c];
                B(i, c) = s;
            }
        for (int32_t i = 0; i < N; ++i)
            for (int32_t c = 0; c < N; ++c) {
                double s = 0.0;
                for (int32_t j = 0; j < k; ++j) s += q[static_cast<size_t>(j) * N + i] * B(j, c);
                projector(i, c) = s / w[i] * w[c];
            }
    }
    Matrix magnitude(N, N), left(N, N, 0.0);
    for (size_t i = 0; i < magnitude.data.size(); ++i) magnitude.data[i] = std::abs(projector.data[i]);
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j < N; ++j) {
            const double m = std::abs(M(i, j));
            if (m == 0.0) continue;
            for (int32_t c = 0; c < N; ++c) left(i, c) += m * magnitude(j, c);
        }
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < N; ++j) {
            const double p = magnitude(i, j);
            if (p == 0.0) continue;
            for (int32_t c = 0; c < N; ++c) out(i, c) += p * left(j, c);
        }
    return true;
}

}  // namespace

double structural_error(const CompiledNet& net, const Matrix& M, double h, const Matrix& table, int32_t doublings,
                        SlowBounds* cache) {
    const int32_t n = net.n, N = M.rows;
    const double limit = EVENT_RELATIVE_TOLERANCE / (MACHINE_EPSILON * h);
    const Matrix* bound = nullptr;
    Matrix own;
    std::unique_lock<std::mutex> lk;
    if (cache) {
        lk = std::unique_lock<std::mutex>(cache->mtx);
        if (!cache->moduli.empty()) {
            int32_t count = 0;
            for (double v : cache->moduli) count += v <= limit ? 1 : 0;
            const auto it = cache->bound.find(count);
            if (it != cache->bound.end()) bound = &it->second;
            else if (cache->failed.count(count)) return std::numeric_limits<double>::infinity();
        }
    }
    if (!bound) {
        int32_t k = 0;
        std::vector<double> moduli;
        // a LAPACK failure (the reordering or the Sylvester solve: an eigenvalue at the limit to rounding) gives no
        // estimate: the tables from the exact stamps
        const bool ok = slow_bound(net, M, limit, own, k, moduli);
        if (cache && !moduli.empty()) {
            // stored under the count the lookup takes (the moduli of the first Schur form)
            if (cache->moduli.empty()) cache->moduli = moduli;
            int32_t count = 0;
            for (double v : cache->moduli) count += v <= limit ? 1 : 0;
            if (ok) bound = &(cache->bound[count] = std::move(own));
            else cache->failed[count] = true;
        } else if (ok) {
            bound = &own;
        }
        if (!ok) return std::numeric_limits<double>::infinity();
    }
    bool any = false;
    for (double v : bound->data) any = any || v != 0.0;
    if (!any) return 0.0;
    Matrix error(n, N);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < N; ++c) error(i, c) = MACHINE_EPSILON * h * (*bound)(i, c);
    return std::sqrt(double(doublings + 2)) * state_measure(net, error, table);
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
    // The certificate is a Neumann series: X the pair inverse (pair_solve of the identity), R = I - A X in pair
    // arithmetic; every entry of I - A X is bounded by |R_hi| + |R_lo| + (N + 1)^2 u^2 / (1 - N u)^2 (|A| |X|)_ij (the
    // componentwise bound of the pair product, pair_product_rounding; the accurate sum's 3 u^2 |R| is below the rounding of
    // the bound itself), plus the uncertainty of the physical matrix times |X|: per nodal coefficient u^2 |G + low|
    // (rounding of the reciprocal remainders, one sign per entry) + u |low| (rounding of their sum) + (n_out + 1) 2^-1074
    // (at most n_out + 1 terms, each rounded in the subnormal range by half of 2^-1074 at most; every resistor stamp has
    // outputs, so n_out bounds the stamps of a coefficient).  The matrix is certified when every row sum of the bound is
    // below 1/2: that sum is one of at most 2 N + 4 rounded binary64 terms (relative error below (2 N + 4) u), so the true
    // row sums are below 1 and the series converges.  The solution is refined with residuals computed exactly until every
    // correction is within PAIR_UNIT of its column's largest entry; one that does not settle within CERTIFIED_REFINEMENTS
    // steps leaves the matrix uncertified.
    const int32_t n = G.rows, m = rhs.cols, nn = net.nn;
    const double u = 0x1p-53;
    Pair a = exact_stamps(net, G);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
            two_sum(G(i, j) * dr[i] * dc[j], a.lo(i, j) * dr[i] * dc[j], a.hi(i, j), a.lo(i, j));
    Pair inverse(n, n);
    for (int32_t i = 0; i < n; ++i) inverse.hi(i, i) = 1.0;
    if (!pair_solve(a, inverse)) return false;
    for (size_t i = 0; i < inverse.hi.data.size(); ++i)
        if (!std::isfinite(inverse.hi.data[i]) || !std::isfinite(inverse.lo.data[i])) return false;
    const Pair product = pair_matmul(a, inverse, n, n);
    const double unit = pair_product_rounding(n);
    auto sequential = [&](const auto& left, int32_t i, const Matrix& right, int32_t j, int32_t inner) {
        double s = 0.0;
        for (int32_t k = 0; k < inner; ++k) s += std::abs(left(i, k)) * std::abs(right(k, j));
        return s;
    };
    Matrix stamp;
    if (nn) {
        stamp.resize(nn, nn);
        const double subnormal = (net.n_out + 1) * 0x1p-1074;
        for (int32_t i = 0; i < nn; ++i)
            for (int32_t j = 0; j < nn; ++j) {
                const double high = G(i, j), low = net.G0_tail.data.empty() ? 0.0 : net.G0_tail(i, j);
                double e = u * u * std::abs(high + low) + u * std::abs(low);
                e = e + ((high != 0 || low != 0) ? subnormal : 0.0);
                stamp(i, j) = e * dr[i] * dc[j];
            }
    }
    double worst = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double row = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            double rh, rl;
            pair_add(i == j ? 1.0 : 0.0, 0.0, -product.hi(i, j), -product.lo(i, j), rh, rl);
            double bound = std::abs(rh) + std::abs(rl) + unit * sequential(a.hi, i, inverse.hi, j, n);
            if (i < nn) bound += sequential(stamp, i, inverse.hi, j, nn);
            row += bound;
        }
        if (!std::isfinite(row)) return false;
        worst = std::max(worst, row);
    }
    if (!(worst < 0.5)) return false;
    Pair w(n, m);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < m; ++j) w.hi(i, j) = rhs(i, j) * dr[i];
    const Matrix target = w.hi;
    if (!pair_solve(a, w)) return false;
    bool settled = false;
    for (int32_t step = 0; step < CERTIFIED_REFINEMENTS && !settled; ++step) {
        // the residual rhs - A w computed exactly (every product split into two words, ExactSum) and rounded to a pair
        Pair residual(n, m);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < m; ++j) {
                ExactSum sum;
                sum.add(target(i, j));
                const double* left[2] = {a.hi.row(i), a.lo.row(i)};
                for (const double* x : left)
                    for (const Matrix* y : {&w.hi, &w.lo})
                        for (int32_t k = 0; k < n; ++k) {
                            const DD p = exact_product(x[k], (*y)(k, j));
                            sum.add(-p.hi);
                            sum.add(-p.lo);
                        }
                const auto out = sum.sum_pair();
                residual.hi(i, j) = out.first;
                residual.lo(i, j) = out.second;
            }
        if (!pair_solve(a, residual)) return false;
        for (size_t i = 0; i < w.hi.data.size(); ++i)
            pair_add(w.hi.data[i], w.lo.data[i], residual.hi.data[i], residual.lo.data[i], w.hi.data[i], w.lo.data[i]);
        // settled: every correction within PAIR_UNIT of its column's largest entry
        settled = true;
        for (int32_t j = 0; j < m; ++j) {
            double largest = 0.0;
            for (int32_t i = 0; i < n; ++i) largest = std::max(largest, std::abs(w.hi(i, j)));
            for (int32_t i = 0; i < n; ++i) settled = settled && std::abs(residual.hi(i, j)) <= PAIR_UNIT * largest;
        }
    }
    if (!settled) return false;
    output.resize(n, m);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < m; ++j) {
            output(i, j) = w.hi(i, j) * dc[i];
            if (!std::isfinite(output(i, j))) return false;
        }
    double anorm = 0.0, invnorm = 0.0;
    for (int32_t j = 0; j < n; ++j) {
        double ca = 0.0, ci = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            ca += std::abs(a.hi(i, j));
            ci += std::abs(inverse.hi(i, j));
        }
        anorm = std::max(anorm, ca);
        invnorm = std::max(invnorm, ci);
    }
    rcond = 1.0 / (anorm * invnorm);
    return true;
}

size_t Passage::nbytes() const {
    return held.nbytes() + generator->nbytes() + 2 * output->hi.nbytes() + slow->M_top.nbytes() + slow->A.nbytes() +
           2 * (slow->Ydi.nbytes() + slow->Ydv.nbytes());
}

PairState Passage::behind(const PairState& z, double share) const {
    const int32_t n = held.outputs();
    PairState out = z, content(n);
    pair_apply(held, z.hi.data(), z.lo.data(), content.hi.data(), content.lo.data());
    for (int32_t i = 0; i < n; ++i) {
        pair_scale(content.hi[i], content.lo[i], share);
        pair_add(z.hi[i], z.lo[i], -content.hi[i], -content.lo[i], out.hi[i], out.lo[i]);
    }
    return out;
}

std::shared_ptr<const Passage> make_passage(const CompiledNet& net, const Alg& a, const PairMatrix& generator,
                                            const PairMatrix& output, double tolerance) {
    const int32_t n = net.n, N = net.N;
    auto p = std::make_shared<Passage>();
    const double width = PASSAGE * tolerance;
    double norm = 0.0;
    for (int32_t c = 0; c < N; ++c) {
        double sum = 0.0;
        for (int32_t i = 0; i < N; ++i) sum += std::abs(generator.hi(i, c));
        norm = std::max(norm, sum);
    }
    norm *= width;
    const int32_t level = std::max(0, static_cast<int32_t>(std::ceil(std::log2(norm / (TAYLOR_NORM_LIMIT / 4)))));
    const PairMatrix step = std::move(physical_levels(generator, n, width, level).front());
    PairMatrix held = step;
    for (int32_t k = 1; k < PASSAGE_ORDER; ++k) held = pair_matmul(held, step, n, n);
    // X (I - E^4) of rows X
    auto slow = [&](const PairMatrix& rows) {
        const PairMatrix passed = pair_matmul(rows, held, rows.rows(), n);
        PairMatrix out(rows.rows(), N);
        for (size_t i = 0; i < out.hi.data.size(); ++i)
            pair_add(rows.hi.data[i], rows.lo.data[i], -passed.hi.data[i], -passed.lo.data[i], out.hi.data[i], out.lo.data[i]);
        return out;
    };
    p->generator = std::make_shared<PairOperator>(slow(generator));
    p->output = std::make_shared<PairMatrix>(slow(output));
    p->held = PairOperator(std::move(held));
    auto b = std::make_shared<Alg>();
    b->key = a.key;
    b->M_top.resize(n, N);
    b->A.resize(n, n);
    for (int32_t i = 0; i < n; ++i) {
        std::copy_n(p->generator->rows.hi.row(i), N, b->M_top.row(i));
        std::copy_n(p->generator->rows.hi.row(i), n, b->A.row(i));
    }
    for (Matrix* m : {&b->Ydi, &b->Ydv, &b->Ydi_abs, &b->Ydv_abs}) m->resize(net.nd, N);
    for (int32_t j = 0; j < net.nd; ++j) {
        const double* current = p->output->hi.row(net.swl_irow[net.nsw + j]);
        const double* voltage = p->output->hi.row(net.swl_vrow[net.nsw + j]);
        for (int32_t c = 0; c < N; ++c) {
            b->Ydi(j, c) = current[c];
            b->Ydv(j, c) = voltage[c] - (c == n + net.ic ? net.d_vf[j] : 0.0);
            b->Ydi_abs(j, c) = std::abs(b->Ydi(j, c));
            b->Ydv_abs(j, c) = std::abs(b->Ydv(j, c));
        }
    }
    b->d_sens = a.d_sens;
    p->slow = std::move(b);
    return p;
}

void pair_kernel_test(int32_t op, const int32_t* dims, const double* in, double* out) {
    auto read = [&](int32_t rows, int32_t cols) {
        PairMatrix m(rows, cols);
        std::copy_n(in, static_cast<size_t>(rows) * cols, m.hi.data.begin());
        in += static_cast<size_t>(rows) * cols;
        std::copy_n(in, static_cast<size_t>(rows) * cols, m.lo.data.begin());
        in += static_cast<size_t>(rows) * cols;
        return m;
    };
    auto write = [&](const PairMatrix& m) {
        out = std::copy(m.hi.data.begin(), m.hi.data.end(), out);
        out = std::copy(m.lo.data.begin(), m.lo.data.end(), out);
    };
    auto state = [&](int32_t size) {
        PairState z(size);
        std::copy_n(in, size, z.hi.begin());
        std::copy_n(in + size, size, z.lo.begin());
        in += 2 * size;
        return z;
    };
    auto put = [&](const PairState& z) {
        out = std::copy(z.hi.begin(), z.hi.end(), out);
        out = std::copy(z.lo.begin(), z.lo.end(), out);
    };
    if (op == 0) {                                  // matmul: (m, K, cols)
        const PairMatrix a = read(dims[0], dims[1]);
        const PairMatrix b = read(dims[1], dims[2]);
        write(pair_matmul(a, b, dims[0], dims[1]));
    } else if (op == 1) {                           // solve: (n, m), then a flag 1 / 0
        const PairMatrix a = read(dims[0], dims[0]);
        PairMatrix b = read(dims[0], dims[1]);
        const bool ok = pair_solve(a, b);
        write(b);
        *out = ok ? 1.0 : 0.0;
    } else if (op == 2) {                           // levels: (n, N, top), then h
        const PairMatrix m = read(dims[0], dims[1]);
        for (const auto& level : physical_levels(m, dims[0], *in, dims[2])) write(level);
    } else if (op == 3) {                           // rows times a vector: (rows, K)
        const PairOperator r(read(dims[0], dims[1]));
        const PairState x = state(dims[1]);
        PairState y(dims[0]);
        pair_apply(r, x.hi.data(), x.lo.data(), y.hi.data(), y.lo.data());
        put(y);
    } else if (op == 4) {                           // series and combine: (n, N, count), then width, z, u
        const PairOperator m(read(dims[0], dims[1]));
        const double width = *in++;
        const PairState z = state(dims[1]);
        put(pair_combine(pair_series(m, dims[0], width, z, dims[2]), *in));
    } else if (op == 5) {                           // step z[:n] += E z: (n, N)
        const PairOperator e(read(dims[0], dims[1]));
        PairState z = state(dims[1]);
        pair_step(e, z);
        put(z);
    } else if (op == 6 || op == 7) {                // the record's moments, mean / mean of z z^T: (N), then duration, z
        const PairMatrix m = read(dims[0], dims[0]);
        const double duration = *in++;
        const PairState z = state(dims[0]);
        if (op == 6) put(pair_mean(m, z, duration));
        else write(pair_gramian(m, z, duration));
    } else if (op == 8) {                           // null spaces and generalized inverse: (n), then the error bounds; k first
        const PairMatrix a = read(dims[0], dims[0]);
        Matrix uncertainty(dims[0], dims[0]);
        std::copy_n(in, uncertainty.data.size(), uncertainty.data.begin());
        PairMatrix left, right;
        Matrix inverse;
        null_spaces(a, uncertainty, left, right, inverse);
        *out++ = left.cols();
        write(left);
        write(right);
        std::copy(inverse.data.begin(), inverse.data.end(), out);
    } else {
        throw PwlException(PWL_ERR_INPUT, "pair_kernel_test: unknown operation");
    }
}

namespace {

// halvings of a duration to a step of norm <= 1/4: the largest row or column sum of |M| (each sum in index order) plus a
// rate, times the duration
int32_t moment_depth(const PairMatrix& M, double duration, double rate = 0.0) {
    const int32_t N = M.rows();
    double norm = 0.0;
    for (int32_t j = 0; j < N; ++j) {
        double column = 0.0;
        for (int32_t i = 0; i < N; ++i) column += std::abs(M.hi(i, j));
        norm = std::max(norm, column);
    }
    for (int32_t i = 0; i < N; ++i) {
        double row = 0.0;
        for (int32_t j = 0; j < N; ++j) row += std::abs(M.hi(i, j));
        norm = std::max(norm, row);
    }
    return std::max(0, static_cast<int32_t>(std::ceil(std::log2(std::max(1.0, (norm + rate) * duration * 4)))));
}

double max_abs_hi(const PairMatrix& m) { return max_abs(m.hi); }

// a = a + b, a = a * f, a = a / k entrywise (pair_add, pair_times, pair_divide by (k, 0))
void entries_add(PairMatrix& a, const PairMatrix& b) {
    for (size_t i = 0; i < a.hi.data.size(); ++i)
        pair_add(a.hi.data[i], a.lo.data[i], b.hi.data[i], b.lo.data[i], a.hi.data[i], a.lo.data[i]);
}
void entries_times(PairMatrix& a, double f) {
    for (size_t i = 0; i < a.hi.data.size(); ++i) pair_times(a.hi.data[i], a.lo.data[i], f, a.hi.data[i], a.lo.data[i]);
}
void entries_over(PairMatrix& a, double k) {
    for (size_t i = 0; i < a.hi.data.size(); ++i)
        pair_divide(a.hi.data[i], a.lo.data[i], k, 0.0, a.hi.data[i], a.lo.data[i]);
}
// values (m x 2 K: the real parts of K columns, then their imaginary parts) times the complex factors (1 x 2 K) of the
// columns
PairMatrix turned(const PairMatrix& factors, const PairMatrix& values) {
    const int32_t K = values.cols() / 2;
    PairMatrix out(values.rows(), values.cols());
    const double *fh = factors.hi.row(0), *fl = factors.lo.row(0);
    for (int32_t i = 0; i < values.rows(); ++i) {
        const double *h = values.hi.row(i), *l = values.lo.row(i);
        for (int32_t k = 0; k < K; ++k) {
            double ph, pl, qh, ql;
            pair_mul(fh[k], fl[k], h[k], l[k], ph, pl);
            pair_mul(fh[K + k], fl[K + k], h[K + k], l[K + k], qh, ql);
            pair_add(ph, pl, -qh, -ql, out.hi(i, k), out.lo(i, k));
            pair_mul(fh[k], fl[k], h[K + k], l[K + k], ph, pl);
            pair_mul(fh[K + k], fl[K + k], h[k], l[k], qh, ql);
            pair_add(ph, pl, qh, ql, out.hi(i, K + k), out.lo(i, K + k));
        }
    }
    return out;
}
PairMatrix transposed(const PairMatrix& a) {
    PairMatrix t(a.cols(), a.rows());
    for (int32_t i = 0; i < a.rows(); ++i)
        for (int32_t j = 0; j < a.cols(); ++j) {
            t.hi(j, i) = a.hi(i, j);
            t.lo(j, i) = a.lo(i, j);
        }
    return t;
}

} // namespace

PairState pair_mean(const PairMatrix& M, const PairState& start, double duration) {
    const int32_t N = M.rows();
    PairMatrix mean(N, 1);
    for (int32_t i = 0; i < N; ++i) {
        mean.hi(i, 0) = start.hi[i];
        mean.lo(i, 0) = start.lo[i];
    }
    if (duration != 0.0) {
        const int32_t depth = moment_depth(M, duration);
        PairMatrix x = M;
        entries_times(x, std::ldexp(duration, -depth));
        PairMatrix step(N, N), exponential = x, term = mean, product;
        for (int32_t k = 1;; ++k) {
            pair_matmul_into(x, term, N, N, product);
            std::swap(term, product);
            entries_over(term, double(k));
            PairMatrix share = term;
            entries_over(share, double(k + 1));
            entries_add(mean, share);
            entries_add(step, exponential);
            if (max_abs_hi(share) <= PAIR_UNIT * max_abs_hi(mean) &&
                max_abs_hi(exponential) <= PAIR_UNIT * std::max(max_abs_hi(step), 1.0))
                break;
            pair_matmul_into(exponential, x, N, N, product);
            std::swap(exponential, product);
            entries_over(exponential, double(k + 1));
        }
        for (int32_t level = 0; level < depth; ++level) {
            pair_matmul_into(step, mean, N, N, product);
            entries_times(product, 0.5);
            entries_add(mean, product);
            pair_matmul_into(step, step, N, N, product);
            entries_times(step, 2.0);
            entries_add(step, product);
        }
    }
    PairState out(N);
    for (int32_t i = 0; i < N; ++i) {
        out.hi[i] = mean.hi(i, 0);
        out.lo[i] = mean.lo(i, 0);
    }
    return out;
}

PairMatrix pair_transform(const PairMatrix& M, const PairState& start, double duration, const std::vector<double>& frequencies) {
    const int32_t N = M.rows(), K = static_cast<int32_t>(frequencies.size());
    PairMatrix mean(N, 2 * K), turn(1, 2 * K);
    double fastest = 0.0;
    for (int32_t k = 0; k < K; ++k) {
        for (int32_t i = 0; i < N; ++i) {
            mean.hi(i, k) = start.hi[i];
            mean.lo(i, k) = start.lo[i];
        }
        turn.hi(0, K + k) = -frequencies[k];
        fastest = std::max(fastest, std::abs(frequencies[k]));
    }
    const int32_t depth = moment_depth(M, duration, fastest);
    const double h = std::ldexp(duration, -depth);
    PairMatrix x = M;
    entries_times(x, h);
    entries_times(turn, h);                        // -j w h
    PairMatrix step(N, N), phase(1, 2 * K), exponential = x, power = turn, term = mean, product;
    for (int32_t k = 1;; ++k) {
        pair_matmul_into(x, term, N, N, product);
        entries_add(product, turned(turn, term));
        std::swap(term, product);
        entries_over(term, double(k));
        PairMatrix share = term;
        entries_over(share, double(k + 1));
        entries_add(mean, share);
        entries_add(step, exponential);
        entries_add(phase, power);
        if (max_abs_hi(share) <= PAIR_UNIT * max_abs_hi(mean) &&
            std::max(max_abs_hi(exponential), max_abs_hi(power)) <= PAIR_UNIT * std::max(max_abs_hi(step), 1.0))
            break;
        pair_matmul_into(exponential, x, N, N, product);
        std::swap(exponential, product);
        entries_over(exponential, double(k + 1));
        power = turned(turn, power);
        entries_over(power, double(k + 1));
    }
    for (int32_t level = 0; level < depth; ++level) {
        PairMatrix moved, after = mean;
        pair_matmul_into(step, mean, N, N, moved);
        entries_add(after, moved);
        entries_add(moved, turned(phase, after));
        entries_times(moved, 0.5);
        entries_add(mean, moved);
        pair_matmul_into(step, step, N, N, product);
        entries_times(step, 2.0);
        entries_add(step, product);
        const PairMatrix squared = turned(phase, phase);
        entries_times(phase, 2.0);
        entries_add(phase, squared);
    }
    return mean;
}

PairMatrix pair_gramian(const PairMatrix& M, const PairState& start, double duration) {
    const int32_t N = M.rows();
    PairMatrix mean(N, N);
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j < N; ++j)
            pair_mul(start.hi[i], start.lo[i], start.hi[j], start.lo[j], mean.hi(i, j), mean.lo(i, j));
    if (duration == 0.0) return mean;
    const int32_t depth = moment_depth(M, duration);
    PairMatrix x = M;
    entries_times(x, std::ldexp(duration, -depth));
    PairMatrix step(N, N), exponential = x, term = mean, left, product;
    for (int32_t k = 1;; ++k) {
        pair_matmul_into(x, term, N, N, left);
        term = left;
        entries_add(term, transposed(left));
        entries_over(term, double(k));
        PairMatrix share = term;
        entries_over(share, double(k + 1));
        entries_add(mean, share);
        entries_add(step, exponential);
        if (max_abs_hi(share) <= PAIR_UNIT * max_abs_hi(mean) &&
            max_abs_hi(exponential) <= PAIR_UNIT * std::max(max_abs_hi(step), 1.0))
            break;
        pair_matmul_into(exponential, x, N, N, product);
        std::swap(exponential, product);
        entries_over(exponential, double(k + 1));
    }
    // equal halves joined: W <- W + (E W + W E^T + (E W E^T + (E W E^T)^T) / 2) / 2, E <- 2 E + E E
    PairMatrix cross;
    for (int32_t level = 0; level < depth; ++level) {
        pair_matmul_into(step, mean, N, N, left);
        pair_matmul_into(left, transposed(step), N, N, cross);
        PairMatrix joined = left;
        entries_add(joined, transposed(left));
        entries_add(cross, transposed(cross));
        entries_times(cross, 0.5);
        entries_add(joined, cross);
        entries_times(joined, 0.5);
        entries_add(mean, joined);
        pair_matmul_into(step, step, N, N, product);
        entries_times(step, 2.0);
        entries_add(step, product);
    }
    return mean;
}
} // namespace pwlsim
