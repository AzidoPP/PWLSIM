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

} // namespace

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
    for (int32_t k = 1; k <= 40; ++k) {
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
