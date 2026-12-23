// Filippov sliding flow (python: pwlsim.sliding); see sliding.hpp
#include "pwlsim/sliding.hpp"
#include "pwlsim/types.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/pyfmt.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace pwlsim {

namespace {

void matvec(const Matrix& M, const double* x, double* y) {
    for (int32_t i = 0; i < M.rows; ++i) {
        const double* r = M.row(i);
        double acc = 0.0;
        for (int32_t j = 0; j < M.cols; ++j) acc += r[j] * x[j];
        y[i] = acc;
    }
}

Matrix matmul(const Matrix& A, const Matrix& B) {
    Matrix C(A.rows, B.cols, 0.0);
    for (int32_t i = 0; i < A.rows; ++i) {
        const double* ar = A.row(i);
        double* cr = C.row(i);
        for (int32_t k = 0; k < A.cols; ++k) {
            const double a = ar[k];
            if (a == 0.0) continue;
            const double* br = B.row(k);
            for (int32_t j = 0; j < B.cols; ++j) cr[j] += a * br[j];
        }
    }
    return C;
}

Matrix matadd(const Matrix& A, const Matrix& B) {
    Matrix C = A;
    for (int32_t i = 0; i < A.rows; ++i)
        for (int32_t j = 0; j < A.cols; ++j) C(i, j) += B(i, j);
    return C;
}

Matrix expm_full(const Matrix& M, double tau) {
    std::vector<Matrix> E = expm_e_top(M, M.rows, tau);
    Matrix R = E[0];
    for (int32_t i = 0; i < R.rows; ++i) R(i, i) += 1.0;
    return R;
}

// inverse of a small regular matrix (Gauss-Jordan, partial pivoting); false when singular
bool small_inverse(const Matrix& G, Matrix& Gi) {
    const int32_t k = G.rows;
    Matrix A = G;
    Gi = Matrix::eye(k);
    for (int32_t c = 0; c < k; ++c) {
        int32_t p = c;
        for (int32_t r = c + 1; r < k; ++r)
            if (std::abs(A(r, c)) > std::abs(A(p, c))) p = r;
        if (A(p, c) == 0.0) return false;
        if (p != c) {
            for (int32_t j = 0; j < k; ++j) {
                std::swap(A(p, j), A(c, j));
                std::swap(Gi(p, j), Gi(c, j));
            }
        }
        const double piv = A(c, c);
        for (int32_t j = 0; j < k; ++j) {
            A(c, j) /= piv;
            Gi(c, j) /= piv;
        }
        for (int32_t r = 0; r < k; ++r) {
            if (r == c) continue;
            const double f = A(r, c);
            if (f == 0.0) continue;
            for (int32_t j = 0; j < k; ++j) {
                A(r, j) -= f * A(c, j);
                Gi(r, j) -= f * Gi(c, j);
            }
        }
    }
    return true;
}

// determinant of a small matrix (Gaussian elimination, partial pivoting)
double small_det(Matrix A) {
    double det = 1.0;
    for (int32_t c = 0; c < A.rows; ++c) {
        int32_t p = c;
        for (int32_t r = c + 1; r < A.rows; ++r)
            if (std::abs(A(r, c)) > std::abs(A(p, c))) p = r;
        if (A(p, c) == 0.0) return 0.0;
        if (p != c) {
            for (int32_t j = c; j < A.cols; ++j) std::swap(A(p, j), A(c, j));
            det = -det;
        }
        det *= A(c, c);
        for (int32_t r = c + 1; r < A.rows; ++r) {
            const double f = A(r, c) / A(c, c);
            for (int32_t j = c; j < A.cols; ++j) A(r, j) -= f * A(c, j);
        }
    }
    return det;
}

double norm1(const Matrix& A) {
    double m = 0.0;
    for (int32_t j = 0; j < A.cols; ++j) {
        double s = 0.0;
        for (int32_t i = 0; i < A.rows; ++i) s += std::abs(A(i, j));
        m = std::max(m, s);
    }
    return m;
}

// exit functions: k positive while lam_i > 0, k positive while lam_i < 1, then the guards' E z + off
struct ExitValues {
    const SlidingMode* m;
    const Matrix* E;
    const std::vector<double>* off;
    double d0;                       // the determinant of the shares at the entry (1 in the affine case)
    ExitValues(const SlidingMode* m_, const Matrix* E_, const std::vector<double>* off_, const double* z0)
        : m(m_), E(E_), off(off_), d0(1.0) {
        std::vector<double> N_(m->k);
        if (!m->affine) m->cramer(z0, N_.data(), d0);
    }
    void eval(const double* z, std::vector<double>& out) const {
        const int32_t k = m->k;
        const int32_t ne = E ? E->rows : 0;
        out.assign(2 * k + ne, 0.0);
        double d = 1.0;
        if (m->affine) m->lam(z, out.data());
        else m->cramer(z, out.data(), d);
        for (int32_t i = 0; i < k; ++i) {
            out[k + i] = (d - out[i]) / d0;
            out[i] /= d0;
        }
        for (int32_t r = 0; r < ne; ++r) {
            const double* g = E->row(r);
            double v = 0.0;
            for (int32_t j = 0; j < E->cols; ++j) v += g[j] * z[j];
            out[2 * k + r] = v + (*off)[r];
        }
    }
};

// the eigenvalues of the exact flow of a mode whose modes the motion from z0 contains (python: SlidingMode._modes)
std::vector<std::complex<double>> excited_modes(const SlidingMode& mode, const std::vector<double>& z0) {
    using C = std::complex<double>;
    const int32_t N = mode.N;
    Matrix Mt(N, N, 0.0), VR, VL;
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j < N; ++j) Mt(i, j) = mode.MS(j, i);
    std::vector<C> values, left_values;
    if (!BlasLapack::instance().eig(mode.MS, values, VR) || !BlasLapack::instance().eig(Mt, left_values, VL)) {
        BlasLapack::instance().eigvals(mode.MS, values);
        return values;
    }
    // column j of the eigenvectors in LAPACK's real form
    auto column = [N](const std::vector<C>& w, const Matrix& V, int32_t j) {
        std::vector<C> v(static_cast<size_t>(N));
        const bool second = w[static_cast<size_t>(j)].imag() < 0.0;
        const bool pair = w[static_cast<size_t>(j)].imag() != 0.0;
        const int32_t re = second ? j - 1 : j;
        for (int32_t i = 0; i < N; ++i)
            v[static_cast<size_t>(i)] = pair ? C(V(i, re), second ? -V(i, re + 1) : V(i, re + 1)) : C(V(i, j), 0.0);
        return v;
    };
    std::vector<C> out;
    for (int32_t j = 0; j < N; ++j) {
        // the left eigenvector of the eigenvalue: of the transposed matrix, conjugated
        int32_t l = 0;
        for (int32_t q = 1; q < N; ++q)
            if (std::abs(left_values[static_cast<size_t>(q)] - values[static_cast<size_t>(j)]) <
                std::abs(left_values[static_cast<size_t>(l)] - values[static_cast<size_t>(j)]))
                l = q;
        const std::vector<C> v = column(values, VR, j), w = column(left_values, VL, l);
        C onto = 0.0, norm = 0.0;
        double size = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            onto += w[i] * z0[i];
            norm += w[i] * v[i];
            size = std::max(size, std::abs(v[i]) / std::max(mode.scale[i], std::abs(z0[i])));
        }
        if (!(size * std::abs(onto) / std::abs(norm) <= SLIDING_EXCITED)) out.push_back(values[static_cast<size_t>(j)]);
    }
    return out;
}

// `most`, or 1 / parts of the period of the fastest oscillation of the modes that has not decayed at t
double longest_interval(const std::vector<std::complex<double>>& modes, double t, double most, int32_t parts) {
    double fast = 0.0;
    for (const auto& m : modes)
        if (-m.real() * t < SLIDING_DECAYED) fast = std::max(fast, std::abs(m.imag()));
    return fast > 0.0 ? std::min(most, 2.0 * 3.14159265358979323846 / (parts * fast)) : most;
}

// the lengths of the intervals up to h that end at its dyadic points, from below the fastest time constant on
std::vector<double> opening_intervals(const std::vector<std::complex<double>>& modes, double h) {
    double radius = 0.0;
    for (const auto& m : modes) radius = std::max(radius, std::abs(m));
    const int32_t depth = std::min(50, static_cast<int32_t>(std::ceil(std::log2(std::max(8.0 * h * radius, 1.0)))));
    std::vector<double> out{std::ldexp(h, -depth)};
    for (int32_t j = depth; j > 0; --j) out.push_back(std::ldexp(h, -j));
    return out;
}

// the first exit of the functions rows z + offsets along z' = MS z: read SLIDING_PERIOD_SAMPLES times per period of the
// fastest oscillation that has not decayed and at least SLIDING_SAMPLES times, at dyadic points of the first step, the
// minimum between two points where the slopes admit one, each zero bisected on the exact flow (python:
// SlidingMode._first_linear_exit).  live: the functions watched; arms: per function the one it arms, or -1 (a function
// that ends the segment); armed(j): called when function j has handed over
struct LinearExit {
    const Matrix& MS;
    const Matrix& rows;
    const std::vector<double>& offsets;
    std::vector<bool>& live;
    const std::vector<int32_t>& arms;
    const std::function<void(int32_t)>& armed;
    double tau_max;
    std::vector<std::complex<double>> modes;       // of the motion searched
    double width = SLIDING_ROOT_RTOL * tau_max;
    Matrix slopes = matmul(rows, MS);
    std::map<double, Matrix> tables{};

    struct Point {
        std::vector<double> z, F, G;       // the state, the functions and their rates there
    };
    struct Found {
        double t = 0.0;
        std::vector<double> z;
        int32_t index = -1;
    };

    const Matrix& table(double length) {
        const auto it = tables.find(length);
        return it != tables.end() ? it->second : tables.emplace(length, expm_full(MS, length)).first->second;
    }
    std::vector<double> after(const std::vector<double>& z, double length) {
        std::vector<double> out(z.size());
        matvec(table(length), z.data(), out.data());
        return out;
    }
    Point read(std::vector<double> z) const {
        Point p;
        p.F.resize(offsets.size());
        p.G.resize(offsets.size());
        matvec(rows, z.data(), p.F.data());
        matvec(slopes, z.data(), p.G.data());
        for (size_t j = 0; j < offsets.size(); ++j) p.F[j] += offsets[j];
        p.z = std::move(z);
        return p;
    }
    double row_at(const Matrix& R, int32_t j, const std::vector<double>& z) const {
        const double* r = R.row(j);
        double acc = 0.0;
        for (int32_t q = 0; q < R.cols; ++q) acc += r[q] * z[static_cast<size_t>(q)];
        return acc;
    }
    // the distance of the points from t on
    double longest(double t) const {
        return longest_interval(modes, t, tau_max / SLIDING_SAMPLES, SLIDING_PERIOD_SAMPLES);
    }
    // (time, state) from which on inside holds in the interval of this length from z; false: only at its end
    template <class Inside>
    bool locate(std::vector<double> z, double length, Inside inside, Found& at) {
        double low = 0.0;
        bool found = false;
        while (length > width) {
            length *= 0.5;
            std::vector<double> middle = after(z, length);
            if (inside(middle)) {
                at.t = low + length;
                at.z = std::move(middle);
                found = true;
            } else {
                low += length;
                z = std::move(middle);
            }
        }
        return found;
    }
    // whether live function j is negative at the end of the interval, or may have been inside it
    bool candidate(size_t j, const Point& a, const Point& b, double length) const {
        if (!live[j]) return false;
        if (b.F[j] < 0.0) return true;
        if (!(a.G[j] < 0.0 && b.G[j] > 0.0)) return false;
        const double s = std::min(std::max((b.F[j] - a.F[j] - b.G[j] * length) / (a.G[j] - b.G[j]), 0.0), length);
        return 2.0 * (a.F[j] + a.G[j] * s) < std::min(a.F[j], b.F[j]);
    }
    bool any_candidate(const Point& a, const Point& b, double length) const {
        for (size_t j = 0; j < offsets.size(); ++j)
            if (candidate(j, a, b, length)) return true;
        return false;
    }
    // the first end inside the interval from (t, a), or false; functions armed on the way
    bool search(double t, Point a, double length, Found& end) {
        while (length > 0.0) {
            const Point b = read(after(a.z, length));
            Found best;
            for (size_t q = 0; q < offsets.size(); ++q) {
                if (!candidate(q, a, b, length)) continue;
                const int32_t j = static_cast<int32_t>(q);
                auto value = [&](const std::vector<double>& z) { return row_at(rows, j, z) + offsets[q]; };
                auto slope = [&](const std::vector<double>& z) { return row_at(slopes, j, z); };
                Found at;
                bool inner;
                if (b.F[q] < 0.0) {
                    inner = locate(a.z, length, [&](const std::vector<double>& z) { return value(z) < 0.0; }, at);
                } else {
                    Found lowest;
                    if (!locate(a.z, length, [&](const std::vector<double>& z) { return slope(z) >= 0.0; }, lowest) ||
                        !(value(lowest.z) < 0.0))
                        continue;
                    inner = locate(a.z, length,
                                   [&](const std::vector<double>& z) { return value(z) < 0.0 || slope(z) >= 0.0; }, at);
                }
                if (!inner) {
                    at.t = length;
                    at.z = b.z;
                }
                if (best.index < 0 || at.t < best.t) {
                    best = std::move(at);
                    best.index = j;
                }
            }
            if (best.index < 0) return false;
            if (arms[static_cast<size_t>(best.index)] < 0) {
                end = std::move(best);
                end.t += t;
                return true;
            }
            live[static_cast<size_t>(best.index)] = false;
            live[static_cast<size_t>(arms[static_cast<size_t>(best.index)])] = true;
            armed(best.index);
            t += best.t;
            length -= best.t;
            a = read(std::move(best.z));
        }
        return false;
    }
    bool run(const std::vector<double>& z0, Found& end) {
        if (tau_max <= 0.0) return false;
        double h = longest(0.0), t = 0.0;
        Point a = read(z0);
        for (const double length : opening_intervals(modes, h)) {
            if (search(t, a, length, end)) return true;
            t += length;
            a = read(after(a.z, length));
        }
        while (t < tau_max - width) {
            while (2.0 * h <= longest(t)) h *= 2.0;
            const double length = std::min(h, tau_max - t);
            Point b = read(after(a.z, length));
            if (any_candidate(a, b, length) && search(t, a, length, end)) return true;
            t += length;
            a = std::move(b);
        }
        return false;
    }
};

}  // namespace

std::vector<double> sliding_panels(const SlidingMode& mode, double tau, const std::vector<double>& z0,
                                   const std::vector<double>& times) {
    std::vector<double> edges{0.0};
    if (!(tau > 0.0)) return edges;
    if (!mode.affine) {
        for (int32_t i = 1; i <= SLIDING_PANELS; ++i) edges.push_back(tau * i / SLIDING_PANELS);
        for (size_t i = 0; i < times.size(); i += SLIDING_PANEL_STEPS)
            if (times[i] > 0.0 && times[i] < tau) edges.push_back(times[i]);
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        return edges;
    }
    const std::vector<std::complex<double>> modes = excited_modes(mode, z0);
    const double least = tau / SLIDING_PANEL_LIMIT, most = tau / SLIDING_PANELS;
    double h = std::max(longest_interval(modes, 0.0, most, 2), least);
    for (const double length : opening_intervals(modes, h)) edges.push_back(edges.back() + length);
    while (edges.back() < tau * (1.0 - 1e-12)) {
        while (2.0 * h <= std::max(longest_interval(modes, edges.back(), most, 2), least)) h *= 2.0;
        edges.push_back(std::min(edges.back() + h, tau));
    }
    edges.back() = tau;
    return edges;
}

Matrix sliding_states(const SlidingMode& mode, const std::vector<double>& edges, const std::vector<double>& points,
                      const std::vector<double>& z0, const std::function<void(double, double*)>& flow) {
    const int32_t panels = static_cast<int32_t>(edges.size()) - 1, m = static_cast<int32_t>(points.size());
    Matrix out(panels * m, mode.N, 0.0);
    struct Table {
        std::vector<Matrix> inside;
        Matrix whole;
    };
    std::map<double, Table> tables;
    std::vector<double> z = z0, next(z0.size());
    for (int32_t j = 0; j < panels; ++j) {
        const double a = edges[static_cast<size_t>(j)], width = edges[static_cast<size_t>(j) + 1] - a;
        if (!mode.affine) {
            for (int32_t i = 0; i < m; ++i) flow(a + width * points[static_cast<size_t>(i)], out.row(j * m + i));
            continue;
        }
        auto it = tables.find(width);
        if (it == tables.end()) {
            Table t;
            for (double x : points) t.inside.push_back(expm_full(mode.MS, width * x));
            t.whole = expm_full(mode.MS, width);
            it = tables.emplace(width, std::move(t)).first;
        }
        for (int32_t i = 0; i < m; ++i) matvec(it->second.inside[static_cast<size_t>(i)], z.data(), out.row(j * m + i));
        matvec(it->second.whole, z.data(), next.data());
        z.swap(next);
    }
    return out;
}

void sliding_mix_weights(const double* lam, int32_t k, double* out) {
    out[0] = 1.0;
    int32_t m = 1;
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t b = 0; b < m; ++b) {
            out[m + b] = out[b] * lam[i];
            out[b] *= 1.0 - lam[i];
        }
        m *= 2;
    }
}

static Matrix sliding_inverse(const Matrix& G) {
    Matrix Gi;
    if (!small_inverse(G, Gi))
        throw PwlException(PWL_ERR_CHATTERING, "sliding: C D singular, no unique equivalent control");
    return Gi;
}

bool SlidingMode::init(const std::vector<Matrix>& Ms_, const Matrix& C_, const std::vector<double>& z,
                       const std::vector<double>& scale_, double period, std::string& reason) {
    Ms = Ms_;
    C = C_;
    k = C.rows;
    N = Ms[0].rows;
    coupled = false;
    if (static_cast<int32_t>(Ms.size()) != (1 << k)) {
        reason = "sliding: the configurations do not match the surfaces";
        return false;
    }
    scale.assign(N, 1.0);
    for (int32_t i = 0; i < N && i < static_cast<int32_t>(scale_.size()); ++i) scale[i] = std::max(scale_[i], 1e-300);
    const Matrix& M0 = Ms[0];
    // entries equal in two configurations: within SLIDING_ADDITIVE_RTOL of the terms they are formed from, or different by
    // what moves their state by less than SLIDING_NEGLIGIBLE of its scale in a period (the rows of a state that a constraint
    // holds, a capacitor across a source, are rounding only)
    auto equal = [&](double difference, double terms, int32_t r, int32_t c) {
        const double relative = std::max(scale[c], std::abs(z[c])) / scale[r];
        return std::abs(difference) <= SLIDING_ADDITIVE_RTOL * terms ||
               (period > 0.0 && std::abs(difference) * relative * period <= SLIDING_NEGLIGIBLE);
    };
    dM.assign(k, Matrix());
    for (int32_t i = 0; i < k; ++i) {
        const Matrix& M = Ms[1 << i];
        dM[i] = Matrix(N, N, 0.0);
        for (int32_t r = 0; r < N; ++r)
            for (int32_t c = 0; c < N; ++c)
                if (!equal(M(r, c) - M0(r, c), std::abs(M(r, c)) + std::abs(M0(r, c)), r, c)) dM[i](r, c) = M(r, c) - M0(r, c);
    }
    for (int32_t b = 1; b < (1 << k); ++b) {
        int32_t bits = 0;
        for (int32_t i = 0; i < k; ++i) bits += (b >> i) & 1;
        if (bits < 2) continue;
        for (int32_t r = 0; r < N; ++r) {
            for (int32_t c = 0; c < N; ++c) {
                double res = Ms[b](r, c) - M0(r, c), size = std::abs(Ms[b](r, c)) + std::abs(M0(r, c));
                for (int32_t i = 0; i < k; ++i) {
                    if (!((b >> i) & 1)) continue;
                    const double change = Ms[1 << i](r, c) - M0(r, c);
                    res -= change;
                    size += std::abs(change);
                }
                if (!equal(res, size, r, c)) {
                    coupled = true;
                    std::ostringstream os;
                    os << "the switchings of the " << k << " surfaces interact (the configuration with surfaces [";
                    bool first = true;
                    for (int32_t i = 0; i < k; ++i) {
                        if (!((b >> i) & 1)) continue;
                        os << (first ? "" : ", ") << i;
                        first = false;
                    }
                    os << "] on their second side is not the sum of the single switchings' changes): the convex "
                          "combinations tangent to all surfaces form a set, not one field (Filippov inclusion on an "
                          "intersection of surfaces), and the circuit does not determine the motion";
                    reason = os.str();
                    return false;
                }
            }
        }
    }
    std::vector<bool> cnst(N, true);
    for (const auto& M : Ms) {
        for (int32_t r = 0; r < N; ++r) {
            if (!cnst[r]) continue;
            for (int32_t c = 0; c < N; ++c) {
                if (M(r, c) != 0.0) {
                    cnst[r] = false;
                    break;
                }
            }
        }
    }
    affine = true;
    for (int32_t i = 0; i < k && affine; ++i)
        for (int32_t r = 0; r < N && affine; ++r)
            for (int32_t c = 0; c < N; ++c)
                if (dM[i](r, c) != 0.0 && !cnst[c]) {
                    affine = false;
                    break;
                }
    CM0 = matmul(C, M0);
    CdM.assign(k, Matrix());
    for (int32_t i = 0; i < k; ++i) CdM[i] = matmul(C, dM[i]);
    Matrix Dz(N, k, 0.0);
    for (int32_t i = 0; i < k; ++i)
        for (int32_t r = 0; r < N; ++r)
            for (int32_t c = 0; c < N; ++c) Dz(r, i) += dM[i](r, c) * z[c];
    const Matrix G = matmul(C, Dz);
    // C D regular, judged after scaling every surface and every switching direction to a unit diagonal: the ratio of the
    // surfaces' speeds (two converters of different time scale) is no coupling (python: SlidingMode._check_gain)
    std::vector<double> own(k);
    for (int32_t i = 0; i < k; ++i) {
        own[i] = std::sqrt(std::abs(G(i, i)));
        if (own[i] == 0.0) {
            reason = "sliding: the two sides of a surface move it alike (c_i D_i = 0)";
            return false;
        }
    }
    Matrix Gu = G, Gi;
    for (int32_t i = 0; i < k; ++i)
        for (int32_t j = 0; j < k; ++j) Gu(i, j) = G(i, j) / own[i] / own[j];
    const bool ok = small_inverse(Gu, Gi);
    const double rc = ok ? 1.0 / (norm1(Gu) * norm1(Gi)) : 0.0;
    if (k > 1 && rc <= SLIDING_GAIN_RCOND) {
        coupled = true;
        std::ostringstream os;
        os << "the switchings do not move the " << k << " surfaces independently (C D singular, reciprocal "
           << "condition " << pyfmt::e(rc, 1)
           << "): no unique equivalent control";
        reason = os.str();
        return false;
    }
    for (int32_t i = 0; i < k; ++i)
        for (int32_t j = 0; j < k; ++j) Gi(i, j) = Gi(i, j) / own[i] / own[j];
    if (affine) {
        D = Dz;
        onto = matmul(D, Gi);
        L = matmul(Gi, CM0);
        for (int32_t i = 0; i < k; ++i)
            for (int32_t c = 0; c < N; ++c) L(i, c) = -L(i, c);
        MS = matadd(M0, matmul(D, L));
    } else {
        // the shortest way onto the surfaces in the metric of the switching directions D_i z of all states of the
        // scale: it moves what the switchings move, and stays regular where C D(z) vanishes along the segment
        // (python: SlidingMode.onto)
        Matrix Vt(k * N, N, 0.0);
        for (int32_t i = 0; i < k; ++i)
            for (int32_t c = 0; c < N; ++c)
                for (int32_t r = 0; r < N; ++r)
                    Vt(i * N + c, r) = dM[i](r, c) * std::max(scale[c], std::abs(z[c]));
        Matrix CV(k, k * N, 0.0), G2(k, k, 0.0);
        for (int32_t j = 0; j < k; ++j)
            for (int32_t q = 0; q < k * N; ++q)
                for (int32_t r = 0; r < N; ++r) CV(j, q) += C(j, r) * Vt(q, r);
        for (int32_t i = 0; i < k; ++i)
            for (int32_t j = 0; j < k; ++j)
                for (int32_t q = 0; q < k * N; ++q) G2(i, j) += CV(i, q) * CV(j, q);
        const Matrix W = matmul(sliding_inverse(G2), matmul(CV, Vt));
        onto = Matrix(N, k, 0.0);
        for (int32_t i = 0; i < k; ++i)
            for (int32_t r = 0; r < N; ++r) onto(r, i) = W(i, r);
    }
    return true;
}

void SlidingMode::lam(const double* z, double* out) const {
    if (affine) {
        for (int32_t i = 0; i < k; ++i) {
            const double* l = L.row(i);
            double acc = 0.0;
            for (int32_t c = 0; c < N; ++c) acc += l[c] * z[c];
            out[i] = acc;
        }
        return;
    }
    Matrix G(k, k, 0.0);
    std::vector<double> h(k, 0.0), dz(N);
    for (int32_t i = 0; i < k; ++i) {
        matvec(dM[i], z, dz.data());
        for (int32_t j = 0; j < k; ++j) {
            const double* c = C.row(j);
            double acc = 0.0;
            for (int32_t q = 0; q < N; ++q) acc += c[q] * dz[q];
            G(j, i) = acc;
        }
    }
    for (int32_t j = 0; j < k; ++j) {
        const double* r = CM0.row(j);
        double acc = 0.0;
        for (int32_t q = 0; q < N; ++q) acc += r[q] * z[q];
        h[j] = acc;
    }
    const Matrix Gi = sliding_inverse(G);
    for (int32_t i = 0; i < k; ++i) {
        double acc = 0.0;
        for (int32_t j = 0; j < k; ++j) acc += Gi(i, j) * h[j];
        out[i] = -acc;
    }
}

void SlidingMode::weights(const double* z, double* out) const {
    std::vector<double> l(k);
    lam(z, l.data());
    sliding_mix_weights(l.data(), k, out);
}

void SlidingMode::cramer(const double* z, double* N_, double& d) const {
    const Matrix G = matmul(C, directions(z));
    for (int32_t i = 0; i < k; ++i) {
        const double* r = CM0.row(i);
        double acc = 0.0;
        for (int32_t q = 0; q < N; ++q) acc += r[q] * z[q];
        N_[i] = -acc;
    }
    if (k == 1) {
        d = G(0, 0);
        return;
    }
    const std::vector<double> h(N_, N_ + k);
    for (int32_t i = 0; i < k; ++i) {
        Matrix column = G;
        for (int32_t r = 0; r < k; ++r) column(r, i) = h[r];
        N_[i] = small_det(column);
    }
    d = small_det(G);
}

void SlidingMode::gains(const double* z, double* out) const {
    for (int32_t i = 0; i < k; ++i) {
        if (affine) {
            const double* c = C.row(i);
            double acc = 0.0;
            for (int32_t q = 0; q < N; ++q) acc += c[q] * D(q, i);
            out[i] = acc;
        } else {
            const double* r = CdM[i].row(i);
            double acc = 0.0;
            for (int32_t q = 0; q < N; ++q) acc += r[q] * z[q];
            out[i] = acc;
        }
    }
}

bool SlidingMode::attractive(const double* z) const {
    std::vector<double> l(k), g(k);
    lam(z, l.data());
    gains(z, g.data());
    for (int32_t i = 0; i < k; ++i)
        if (!(l[i] > 0.0 && l[i] < 1.0 && g[i] < 0.0)) return false;
    return true;
}

void SlidingMode::continued(const double* z, double d0, double* f, Matrix* J) const {
    constexpr double m = SLIDING_SHARE_MARGIN;
    std::vector<double> l(k);
    std::vector<bool> inside(k, false);
    double d = 0.0;
    cramer(z, l.data(), d);
    d /= d0;
    bool any = false;
    for (int32_t i = 0; i < k; ++i) {
        const double n = l[i] / d0;
        if (n >= (1.0 + m) * d) {
            l[i] = 1.0 + m;
        } else if (n <= -m * d) {
            l[i] = -m;
        } else {                      // d > 0 here
            l[i] = n / d;
            inside[i] = any = true;
        }
    }
    const Matrix Dz = directions(z);
    matvec(Ms[0], z, f);
    for (int32_t q = 0; q < N; ++q)
        for (int32_t i = 0; i < k; ++i) f[q] += Dz(q, i) * l[i];
    if (!J) return;
    *J = Ms[0];
    for (int32_t i = 0; i < k; ++i)
        for (int32_t r = 0; r < N; ++r)
            for (int32_t c = 0; c < N; ++c) (*J)(r, c) += l[i] * dM[i](r, c);
    if (!any) return;
    Matrix R = CM0;
    for (int32_t i = 0; i < k; ++i)
        for (int32_t r = 0; r < k; ++r)
            for (int32_t c = 0; c < N; ++c) R(r, c) += l[i] * CdM[i](r, c);
    const Matrix dl = matmul(sliding_inverse(matmul(C, Dz)), R);
    for (int32_t r = 0; r < N; ++r)
        for (int32_t c = 0; c < N; ++c)
            for (int32_t i = 0; i < k; ++i)
                if (inside[i]) (*J)(r, c) -= Dz(r, i) * dl(i, c);
}

Matrix SlidingMode::directions(const double* z) const {
    if (affine) return D;
    Matrix Dz(N, k, 0.0);
    std::vector<double> dz(N);
    for (int32_t i = 0; i < k; ++i) {
        matvec(dM[i], z, dz.data());
        for (int32_t q = 0; q < N; ++q) Dz(q, i) = dz[q];
    }
    return Dz;
}

std::vector<double> SlidingMode::motion(const double* z, const double* z0) const {
    std::vector<double> f(N), n0(k);
    if (affine) {
        matvec(MS, z, f.data());
        return f;
    }
    double d0 = 0.0;
    cramer(z0, n0.data(), d0);
    continued(z, d0, f.data(), nullptr);
    return f;
}

void SlidingMode::project(std::vector<double>& z) const {
    std::vector<double> cz(k, 0.0);
    for (int32_t j = 0; j < k; ++j) {
        const double* c = C.row(j);
        double acc = 0.0;
        for (int32_t q = 0; q < N; ++q) acc += c[q] * z[q];
        cz[j] = acc;
    }
    for (int32_t q = 0; q < N; ++q) {
        double acc = 0.0;
        for (int32_t i = 0; i < k; ++i) acc += onto(q, i) * cz[i];
        z[q] -= acc;
    }
}

bool SlidingMode::grip_lost(const double* z, const double* z0) const {
    if (affine) return false;
    std::vector<double> n_(static_cast<size_t>(k));
    double d = 0.0, d0 = 0.0;
    cramer(z, n_.data(), d);
    cramer(z0, n_.data(), d0);
    return std::abs(d) <= SLIDING_GRIP * std::abs(d0);
}

Matrix SlidingMode::saltation(const std::vector<double>& z) const {
    // C J_out = 0 and each entry-time displacement is a combination of switching directions.
    const Matrix Dz = directions(z.data());
    const Matrix shift = matmul(Dz, matmul(sliding_inverse(matmul(C, Dz)), C));
    Matrix S = Matrix::eye(N);
    for (int32_t r = 0; r < N; ++r)
        for (int32_t q = 0; q < N; ++q) S(r, q) -= shift(r, q);
    return S;
}

SlidingMode::Segment SlidingMode::propagate(const std::vector<double>& z0, double tau_max, const Matrix& E,
                                            const std::vector<double>& off, const std::vector<int32_t>& arms,
                                            Matrix* Jz) const {
    Segment seg;
    const ExitValues ex(this, &E, &off, z0.data());
    std::vector<double> v0;
    ex.eval(z0.data(), v0);
    // the functions watched from the start: a guard that stands on its exit there is read as zero whatever the sign of its
    // rounding (a segment that follows one ended by this guard; python: SlidingMode._exit_functions)
    std::vector<bool> live(v0.size());
    for (size_t q = 0; q < v0.size(); ++q) {
        double rounding = 0.0;
        if (q >= static_cast<size_t>(2 * k)) {
            const int32_t r = static_cast<int32_t>(q) - 2 * k;
            double size = std::abs(off[static_cast<size_t>(r)]);
            for (int32_t j = 0; j < N; ++j) size += std::abs(E(r, j) * z0[static_cast<size_t>(j)]);
            rounding = 4.0 * N * std::numeric_limits<double>::epsilon() * size;
        }
        live[q] = v0[q] >= -rounding;
    }
    const size_t first = static_cast<size_t>(2 * k);
    seg.armed.assign(arms.size(), 0);
    for (int32_t g : arms)
        if (g >= 0) live[first + static_cast<size_t>(g)] = false;
    // a function that arms another one hands over to it at the first point where it is negative
    auto arm = [&](const std::vector<double>& v) {
        for (size_t r = 0; r < arms.size(); ++r) {
            if (arms[r] < 0 || !live[first + r] || !(v[first + r] < 0.0)) continue;
            live[first + static_cast<size_t>(arms[r])] = true;
            live[first + r] = false;
            seg.armed[r] = 1;
        }
    };
    auto first_negative = [&](const std::vector<double>& v) -> int32_t {
        int32_t best = -1;
        double worst = 0.0;
        for (size_t q = 0; q < v.size(); ++q) {
            if (q >= first && arms[q - first] >= 0) continue;
            if (live[q] && v[q] < 0.0 && (best < 0 || -v[q] > worst)) {
                best = static_cast<int32_t>(q);
                worst = -v[q];
            }
        }
        return best;
    };
    auto set_reason = [&](int32_t hit) {
        if (hit < 0) {
            seg.reason = 0;
            seg.which = -1;
        } else if (hit < k) {
            seg.reason = 1;
            seg.which = hit;
        } else if (hit < 2 * k) {
            seg.reason = 2;
            seg.which = hit - k;
        } else {
            seg.reason = 3;
            seg.which = hit - 2 * k;
        }
    };
    // first exit of the flow in (t0, t1]: bracketed between m equal sub-intervals, bisected to SLIDING_ROOT_RTOL of the
    // segment; false when there is none (python: SlidingMode._first_exit)
    auto first_exit = [&](const std::function<void(double, double*)>& flow, double t0, double t1, int32_t m,
                          double& tau, int32_t& which) {
        std::vector<double> zz(N), v;
        auto negative_at = [&](double s) {
            flow(s, zz.data());
            ex.eval(zz.data(), v);
            return first_negative(v);
        };
        double lo = t0;
        for (int32_t s = 1; s <= m; ++s) {
            double hi = s == m ? t1 : t0 + (t1 - t0) * static_cast<double>(s) / m;
            if (negative_at(hi) >= 0) {
                while (hi - lo > SLIDING_ROOT_RTOL * tau_max) {
                    const double mid = 0.5 * (lo + hi);
                    if (mid <= lo || mid >= hi) break;
                    if (negative_at(mid) >= 0) hi = mid;
                    else lo = mid;
                }
                tau = hi;
                which = negative_at(hi);
                arm(v);
                return true;
            }
            arm(v);
            lo = hi;
        }
        return false;
    };
    int32_t hit_k = -1;
    if (affine) {
        auto msp = std::make_shared<Matrix>(MS);
        auto z0p = std::make_shared<std::vector<double>>(z0);
        seg.flow = [msp, z0p](double tau, double* out) {
            Matrix E = expm_full(*msp, tau);
            matvec(E, z0p->data(), out);
        };
        seg.tau = tau_max;
        const int32_t nf = static_cast<int32_t>(v0.size());
        Matrix rows(nf, N, 0.0);
        std::vector<double> offsets(static_cast<size_t>(nf), 0.0);
        std::vector<int32_t> arm_of(static_cast<size_t>(nf), -1);
        for (int32_t j = 0; j < nf; ++j) {
            const int32_t r = j - 2 * k;
            for (int32_t q = 0; q < N; ++q) rows(j, q) = j < k ? L(j, q) : r < 0 ? -L(j - k, q) : E(r, q);
            offsets[static_cast<size_t>(j)] = j < k ? 0.0 : r < 0 ? 1.0 : off[static_cast<size_t>(r)];
            if (r >= 0 && arms[static_cast<size_t>(r)] >= 0)
                arm_of[static_cast<size_t>(j)] = 2 * k + arms[static_cast<size_t>(r)];
        }
        const std::function<void(int32_t)> handed_over = [&](int32_t j) { seg.armed[static_cast<size_t>(j - 2 * k)] = 1; };
        LinearExit search{MS, rows, offsets, live, arm_of, handed_over, tau_max, excited_modes(*this, z0)};
        LinearExit::Found end;
        if (search.run(z0, end)) {
            seg.tau = end.t;
            hit_k = end.index;
        }
        set_reason(hit_k);
        Matrix E = expm_full(MS, seg.tau);
        seg.z.assign(N, 0.0);
        matvec(E, z0.data(), seg.z.data());
        if (Jz && Jz->rows == N) *Jz = matmul(E, *Jz);
        return seg;
    }
    // numerical: Dormand-Prince 5(4) with the variational equations when Jz is given; dense output per step
    const bool withJ = Jz && Jz->rows == N;
    const int32_t M = withJ ? N + N * N : N;
    struct Step { double t0, h; std::vector<double> r1, r2, r3, r4, r5; };
    auto steps = std::make_shared<std::vector<Step>>();
    auto rhs = [&](const std::vector<double>& y, std::vector<double>& f) {
        f.assign(M, 0.0);
        Matrix J;
        continued(y.data(), ex.d0, f.data(), withJ ? &J : nullptr);
        if (withJ) {
            for (int32_t i = 0; i < N; ++i) {
                for (int32_t j = 0; j < N; ++j) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < N; ++k) acc += J(i, k) * y[N + k * N + j];
                    f[N + i * N + j] = acc;
                }
            }
        }
    };
    static const double c2 = 1.0 / 5, c3 = 3.0 / 10, c4 = 4.0 / 5, c5 = 8.0 / 9;
    static const double a21 = 1.0 / 5, a31 = 3.0 / 40, a32 = 9.0 / 40, a41 = 44.0 / 45, a42 = -56.0 / 15,
                        a43 = 32.0 / 9, a51 = 19372.0 / 6561, a52 = -25360.0 / 2187, a53 = 64448.0 / 6561,
                        a54 = -212.0 / 729, a61 = 9017.0 / 3168, a62 = -355.0 / 33, a63 = 46732.0 / 5247,
                        a64 = 49.0 / 176, a65 = -5103.0 / 18656, a71 = 35.0 / 384, a73 = 500.0 / 1113,
                        a74 = 125.0 / 192, a75 = -2187.0 / 6784, a76 = 11.0 / 84;
    static const double e1 = 71.0 / 57600, e3 = -71.0 / 16695, e4 = 71.0 / 1920, e5 = -17253.0 / 339200,
                        e6 = 22.0 / 525, e7 = -1.0 / 40;
    static const double d1 = -12715105075.0 / 11282082432.0, d3 = 87487479700.0 / 32700410799.0,
                        d4 = -10690763975.0 / 1880347072.0, d5 = 701980252875.0 / 199316789632.0,
                        d6 = -1453857185.0 / 822651844.0, d7 = 69997945.0 / 29380423.0;
    (void)c2; (void)c3; (void)c4; (void)c5;
    std::vector<double> y(M, 0.0);
    for (int32_t i = 0; i < N; ++i) y[i] = z0[i];
    if (withJ) for (int32_t i = 0; i < N; ++i) y[N + i * N + i] = 1.0;
    std::vector<double> k1, k2, k3, k4, k5, k6, k7, yt(M), y5(M), yprev, k1prev;
    rhs(y, k1);
    // one step of the 5th-order solution from yin (k1in = f(yin)) over hh
    auto one_step = [&](const std::vector<double>& yin, const std::vector<double>& k1in, double hh,
                        std::vector<double>& yout) {
        std::vector<double> q2, q3, q4, q5, q6, ytmp(M);
        for (int32_t i = 0; i < M; ++i) ytmp[i] = yin[i] + hh * a21 * k1in[i];
        rhs(ytmp, q2);
        for (int32_t i = 0; i < M; ++i) ytmp[i] = yin[i] + hh * (a31 * k1in[i] + a32 * q2[i]);
        rhs(ytmp, q3);
        for (int32_t i = 0; i < M; ++i) ytmp[i] = yin[i] + hh * (a41 * k1in[i] + a42 * q2[i] + a43 * q3[i]);
        rhs(ytmp, q4);
        for (int32_t i = 0; i < M; ++i)
            ytmp[i] = yin[i] + hh * (a51 * k1in[i] + a52 * q2[i] + a53 * q3[i] + a54 * q4[i]);
        rhs(ytmp, q5);
        for (int32_t i = 0; i < M; ++i)
            ytmp[i] = yin[i] + hh * (a61 * k1in[i] + a62 * q2[i] + a63 * q3[i] + a64 * q4[i] + a65 * q5[i]);
        rhs(ytmp, q6);
        yout.assign(M, 0.0);
        for (int32_t i = 0; i < M; ++i)
            yout[i] = yin[i] + hh * (a71 * k1in[i] + a73 * q3[i] + a74 * q4[i] + a75 * q5[i] + a76 * q6[i]);
    };
    double t = 0.0;
    double h = tau_max / 64.0;
    auto dense_step = [](const Step& st, double tau, double* out) {
        const double th = std::min(std::max((tau - st.t0) / st.h, 0.0), 1.0), th1 = 1.0 - th;
        for (size_t i = 0; i < st.r1.size(); ++i)
            out[i] = st.r1[i] + th * (st.r2[i] + th1 * (st.r3[i] + th * (st.r4[i] + th1 * st.r5[i])));
    };
    double exit_at = 0.0;
    auto tol_of = [&](int32_t i, double a, double b) {
        const double sc = i < N ? scale[i] : 1.0;
        return SLIDING_RTOL * (sc + std::max(std::abs(a), std::abs(b)));
    };
    int32_t guard_iter = 0;
    while (t < tau_max && guard_iter < 10000000) {
        ++guard_iter;
        h = std::min(h, tau_max - t);
        for (int32_t i = 0; i < M; ++i) yt[i] = y[i] + h * a21 * k1[i];
        rhs(yt, k2);
        for (int32_t i = 0; i < M; ++i) yt[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
        rhs(yt, k3);
        for (int32_t i = 0; i < M; ++i) yt[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        rhs(yt, k4);
        for (int32_t i = 0; i < M; ++i) yt[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        rhs(yt, k5);
        for (int32_t i = 0; i < M; ++i)
            yt[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        rhs(yt, k6);
        for (int32_t i = 0; i < M; ++i)
            y5[i] = y[i] + h * (a71 * k1[i] + a73 * k3[i] + a74 * k4[i] + a75 * k5[i] + a76 * k6[i]);
        rhs(y5, k7);
        double err = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            const double e = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
            err = std::max(err, std::abs(e) / tol_of(i, y[i], y5[i]));
        }
        if (err > 1.0) {
            h *= std::max(0.2, 0.9 * std::pow(err, -0.2));
            continue;
        }
        Step st;
        st.t0 = t;
        st.h = h;
        st.r1.assign(y.begin(), y.begin() + N);
        st.r2.resize(N);
        st.r3.resize(N);
        st.r4.resize(N);
        st.r5.resize(N);
        for (int32_t i = 0; i < N; ++i) {
            st.r2[i] = y5[i] - y[i];
            st.r3[i] = h * k1[i] - st.r2[i];
            st.r4[i] = st.r2[i] - h * k7[i] - st.r3[i];
            st.r5[i] = h * (d1 * k1[i] + d3 * k3[i] + d4 * k4[i] + d5 * k5[i] + d6 * k6[i] + d7 * k7[i]);
        }
        steps->push_back(st);
        yprev = y;
        k1prev = k1;
        t += h;
        y = y5;
        k1 = k7;
        const Step& last = steps->back();
        if (first_exit([&](double tau, double* out) { dense_step(last, tau, out); }, last.t0, last.t0 + last.h,
                       SLIDING_STEP_SAMPLES, exit_at, hit_k))
            break;
        h *= std::min(5.0, 0.9 * std::pow(std::max(err, 1e-10), -0.2));
    }
    for (const Step& st : *steps) seg.times.push_back(st.t0);
    seg.flow = [steps, dense_step, z0](double tau, double* out) {
        const auto& S = *steps;
        if (S.empty()) {                // a segment of no length
            std::copy(z0.begin(), z0.end(), out);
            return;
        }
        size_t k = 0;
        while (k + 1 < S.size() && S[k + 1].t0 <= tau) ++k;
        dense_step(S[k], tau, out);
    };
    set_reason(hit_k);
    if (hit_k >= 0) {
        seg.tau = exit_at;
        // the state (and the variational matrix) at the exit: one step from the last step's start to the exit
        std::vector<double> yx;
        one_step(yprev, k1prev, exit_at - steps->back().t0, yx);
        y = yx;
    } else {
        seg.tau = t;
    }
    seg.z.assign(y.begin(), y.begin() + N);
    project(seg.z);
    if (withJ) {
        Matrix Phi(N, N, 0.0);
        for (int32_t i = 0; i < N; ++i)
            for (int32_t j = 0; j < N; ++j) Phi(i, j) = y[N + i * N + j];
        *Jz = matmul(Phi, *Jz);
    }
    return seg;
}

} // namespace pwlsim
