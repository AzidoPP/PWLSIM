#include "pwlsim/segments.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/pyfmt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

namespace pwlsim {

namespace {

inline double dot_row(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline double abs_dot_row(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += std::abs(a[i]) * std::abs(b[i]);
    return s;
}

[[noreturn]] void tracking_loop(const CompiledNet& net, const ConfigKey& key, const std::vector<int32_t>& T) {
    std::vector<std::string> names;
    for (int32_t j : T) names.push_back(net.seg[j].name);
    throw PwlException(PWL_ERR_SINGULAR, "singular configuration [" + net.describe_key(key) + "]: the rate limiters " +
                                             pyfmt::str_list(names) +
                                             " track their inputs through a loop of gain 1 (y = u has no unique "
                                             "solution)");
}

// X with A X = B (A = I - R_TT of the tracking set T); a loop of gain 1 is a SingularConfigError
void tracking_solve(const CompiledNet& net, const ConfigKey& key, const std::vector<int32_t>& T, const Matrix& A,
                    const Matrix& B, Matrix& X) {
    if (A.rows == 1) {
        if (std::abs(A(0, 0)) > TRACKING_LOOP_RCOND) {
            X = B;
            for (int32_t c = 0; c < B.cols; ++c) X(0, c) = B(0, c) / A(0, 0);
            return;
        }
    } else {
        std::vector<double> s;
        BlasLapack::instance().svd(A, false, false, nullptr, &s, nullptr);
        double rc = 0.0;
        if (!s.empty() && s.back() > TRACKING_LOOP_RCOND * s.front() && try_solve(A, B, X, rc)) return;
    }
    tracking_loop(net, key, T);
}

// T (block indices), their states and the input rows R (|T| x cols, the tracking states' columns zeroed) with
// A = I - R_TT
void tracking_system(const CompiledNet& net, const ConfigKey& key, const Matrix& U, int32_t cols,
                     std::vector<int32_t>& T, std::vector<int32_t>& xs, Matrix& R, Matrix& A) {
    T.clear();
    xs.clear();
    const int32_t moff = net.moff();
    for (int32_t j = 0; j < net.nmode(); ++j) {
        if (net.seg[j].kind == MODE_RATE && key[moff + j] == 0) {
            T.push_back(j);
            xs.push_back(net.seg[j].x);
        }
    }
    const int32_t t = static_cast<int32_t>(T.size());
    R.assign_zeros(t, cols);
    A.assign_zeros(t, t);
    for (int32_t a = 0; a < t; ++a) {
        std::memcpy(R.row(a), U.row(T[a]), static_cast<size_t>(cols) * sizeof(double));
        for (int32_t b = 0; b < t; ++b) A(a, b) = (a == b ? 1.0 : 0.0) - R(a, xs[b]);
        for (int32_t b = 0; b < t; ++b) R(a, xs[b]) = 0.0;
    }
}

// the sign of the first resolved Lie derivative of a guard row is positive (arithmetic bound at every order)
bool resolved_rise(const Alg& a, const double* row, const double* z) {
    const int32_t N = a.Cev.cols;
    const int32_t n = a.M_top.rows;
    const double norm = a.M_top.norm1();
    if (norm == 0.0 || n == 0) return false;
    const double inv_norm = 1.0 / norm;
    std::vector<double> deriv(row, row + N), next(static_cast<size_t>(N));
    for (int32_t step = 0; step < N; ++step) {
        BlasLapack::instance().gemv(true, n, N, inv_norm, a.M_top.ptr(), deriv.data(), 0.0, next.data());
        deriv.swap(next);
        const double slope = dot_row(N, deriv.data(), z);
        const double err = (4.0 * static_cast<double>(N) * MACHINE_EPSILON) * abs_dot_row(N, deriv.data(), z);
        if (std::abs(slope) > err) return slope > 0.0;
    }
    return false;
}

} // namespace

int32_t clamp_mode(const ModeBlock& sb, double x) {
    const double lower = sb.p[1], upper = sb.p[2];
    double m = std::abs(x);
    if (std::isfinite(lower)) m = std::max(m, std::abs(lower));
    if (std::isfinite(upper)) m = std::max(m, std::abs(upper));
    const double band = CLAMP_POSITION_RTOL * m;
    if (std::isfinite(upper) && x >= upper - band) return 1;
    if (std::isfinite(lower) && x <= lower + band) return 2;
    return 0;
}

bool mode_flow_rows(const CompiledNet& net, const ConfigKey& key, Matrix& Dsel, Matrix& Ddir) {
    bool copied = false;
    const int32_t moff = net.moff();
    const int32_t ic = net.n + net.ic;
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const int32_t m = key[moff + j];
        if (m == 0) continue;
        const ModeBlock& sb = net.seg[j];
        if (!copied) {
            Dsel = net.Dsel;
            Ddir = net.Ddir;
            copied = true;
        }
        std::fill_n(Dsel.row(sb.x), Dsel.cols, 0.0);
        std::fill_n(Ddir.row(sb.x), Ddir.cols, 0.0);
        if (sb.kind == MODE_RATE) Ddir(sb.x, ic) = (m == 1) ? sb.p[0] : -sb.p[1];
    }
    return copied;
}

std::vector<int32_t> tracking_states(const CompiledNet& net, const ConfigKey& key) {
    std::vector<int32_t> out;
    for (int32_t j = 0; j < net.nmode(); ++j) {
        if (net.seg[j].kind == MODE_RATE && key[net.moff() + j] == 0) out.push_back(net.seg[j].x);
    }
    return out;
}

void mode_input_rows(const CompiledNet& net, const Matrix& Y, Matrix& U) {
    const int32_t N = net.N;
    U.assign_zeros(net.nmode(), N);
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const ModeBlock& sb = net.seg[j];
        if (net.n_out > 0) {
            BlasLapack::instance().gemv(true, net.n_out, N, 1.0, Y.ptr(), sb.coef.data(), 0.0, U.row(j));
        }
        U(j, net.n + net.ic) += sb.cnst;
    }
}

void tracking_rows(const CompiledNet& net, const ConfigKey& key, Matrix& AB, const Matrix& U) {
    std::vector<int32_t> T, xs;
    Matrix R, A;
    const int32_t n = net.n, N = net.N;
    tracking_system(net, key, U, n, T, xs, R, A);
    if (T.empty()) return;
    const int32_t t = static_cast<int32_t>(T.size());
    Matrix B(t, N, 0.0);
    BlasLapack::instance().gemm(false, false, t, N, n, 1.0, R.ptr(), n, AB.ptr(), N, 0.0, B.ptr(), N);
    Matrix X;
    tracking_solve(net, key, T, A, B, X);
    for (int32_t a = 0; a < t; ++a) std::memcpy(AB.row(xs[a]), X.row(a), static_cast<size_t>(N) * sizeof(double));
}

void mode_guard_rows(const CompiledNet& net, const ConfigKey& key, const Matrix& M_top, const Matrix& U,
                     std::vector<ModeGuard>& out) {
    out.clear();
    const int32_t N = net.N;
    const int32_t ic = net.n + net.ic;
    const int32_t moff = net.moff();
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const ModeBlock& sb = net.seg[j];
        const int32_t m = key[moff + j];
        ModeGuard g;
        g.el = j;
        g.row.assign(static_cast<size_t>(N), 0.0);
        if (sb.kind == MODE_CLAMP) {
            const double gain = sb.p[0], lower = sb.p[1], upper = sb.p[2];
            if (m == 0) {
                if (std::isfinite(upper)) {
                    g.row[sb.x] = 1.0;
                    g.row[ic] = -upper;
                    g.kind = EV_HOLD;
                    g.sign = 1;
                    out.push_back(g);
                    std::fill(g.row.begin(), g.row.end(), 0.0);
                }
                if (std::isfinite(lower)) {
                    g.row[sb.x] = -1.0;
                    g.row[ic] = lower;
                    g.kind = EV_HOLD;
                    g.sign = -1;
                    out.push_back(g);
                }
            } else {
                const double s = (m == 1) ? -gain : gain;
                for (int32_t c = 0; c < N; ++c) g.row[c] = s * U(j, c);
                g.kind = EV_RELEASE;
                g.sign = (m == 1) ? 1 : -1;
                out.push_back(g);
            }
        } else {
            const double rise = sb.p[0], fall = sb.p[1];
            if (m == 0) {
                const double* mr = M_top.row(sb.x);
                for (int32_t c = 0; c < N; ++c) g.row[c] = mr[c];
                g.row[ic] -= rise;
                g.kind = EV_SLEW;
                g.sign = 1;
                out.push_back(g);
                for (int32_t c = 0; c < N; ++c) g.row[c] = -mr[c];
                g.row[ic] -= fall;
                g.sign = -1;
                out.push_back(g);
            } else {
                for (int32_t c = 0; c < N; ++c) g.row[c] = -U(j, c);
                g.row[sb.x] += 1.0;
                if (m == 2) {
                    for (int32_t c = 0; c < N; ++c) g.row[c] = -g.row[c];
                }
                g.kind = EV_TRACK;
                g.sign = (m == 1) ? 1 : -1;
                out.push_back(g);
            }
        }
    }
}

int32_t mode_target(const EventId& e) noexcept {
    if (e.kind == EV_HOLD || e.kind == EV_SLEW) return e.sign > 0 ? 1 : 2;
    return 0;
}

void mode_departures(const CompiledNet& net, const Alg& a, const double* z, double time_tol,
                     std::vector<std::pair<int32_t, int32_t>>& out) {
    out.clear();
    if (net.seg.empty()) return;
    const int32_t N = a.Cev.cols;
    const double arith = 4.0 * static_cast<double>(N) * MACHINE_EPSILON;
    const int32_t moff = net.moff();
    std::set<int32_t> done;
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const ModeBlock& sb = net.seg[j];
        if (sb.kind != MODE_RATE || a.key[moff + j] != 0) continue;
        const double* u = a.seg_u.row(j);
        const double d = z[sb.x] - dot_row(N, u, z);
        const double rate = dot_row(N, a.M_top.row(sb.x), z);
        const double band = RESOLUTION_RELATIVE_TOLERANCE * (std::abs(z[sb.x]) + abs_dot_row(N, u, z)) +
                            (std::max(sb.p[0], sb.p[1]) + std::abs(rate)) * time_tol;
        if (std::abs(d) > band) {
            out.emplace_back(j, d > 0.0 ? 2 : 1);
            done.insert(j);
        }
    }
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        const EventId& e = a.ev_id[i];
        if (!is_mode_event(e.kind) || done.count(e.el)) continue;
        const double* row = a.Cev.row(i);
        const double g = dot_row(N, row, z);
        const double unc = arith * abs_dot_row(N, row, z);
        if (g > unc || (std::abs(g) <= unc && resolved_rise(a, row, z))) {
            out.emplace_back(e.el, mode_target(e));
            done.insert(e.el);
        }
    }
}

bool anchor_modes(const CompiledNet& net, const Alg& a, std::vector<double>& z, Matrix* Jz) {
    if (net.seg.empty()) return false;
    const int32_t moff = net.moff();
    bool moved = false;
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const ModeBlock& sb = net.seg[j];
        const int32_t m = a.key[moff + j];
        if (sb.kind != MODE_CLAMP || m == 0) continue;
        const double v = (m == 1) ? sb.p[2] : sb.p[1];
        if (z[sb.x] != v) {
            z[sb.x] = v;
            moved = true;
        }
        if (Jz && Jz->cols > 0) {
            double* jr = Jz->row(sb.x);
            for (int32_t c = 0; c < Jz->cols; ++c) {
                if (jr[c] != 0.0) moved = true;
                jr[c] = 0.0;
            }
        }
    }
    std::vector<int32_t> T, xs;
    Matrix R, A;
    const int32_t N = net.N;
    tracking_system(net, a.key, a.seg_u, N, T, xs, R, A);
    if (T.empty()) return moved;
    const int32_t t = static_cast<int32_t>(T.size());
    Matrix B(t, 1, 0.0), X;
    for (int32_t r = 0; r < t; ++r) B(r, 0) = dot_row(N, R.row(r), z.data());
    tracking_solve(net, a.key, T, A, B, X);
    for (int32_t r = 0; r < t; ++r) {
        if (z[xs[r]] != X(r, 0)) {
            z[xs[r]] = X(r, 0);
            moved = true;
        }
    }
    if (Jz && Jz->cols > 0) {
        const int32_t cols = Jz->cols;
        Matrix BJ(t, cols, 0.0), XJ;
        BlasLapack::instance().gemm(false, false, t, cols, N, 1.0, R.ptr(), N, Jz->ptr(), cols, 0.0, BJ.ptr(), cols);
        tracking_solve(net, a.key, T, A, BJ, XJ);
        for (int32_t r = 0; r < t; ++r) {
            double* jr = Jz->row(xs[r]);
            for (int32_t c = 0; c < cols; ++c) {
                if (jr[c] != XJ(r, c)) moved = true;
                jr[c] = XJ(r, c);
            }
        }
    }
    return moved;
}

std::string mode_names(const CompiledNet& net, const ConfigKey& key) {
    static const char* clamp_words[] = {"free", "upper", "lower"};
    static const char* rate_words[] = {"tracking", "rising", "falling"};
    std::string out;
    for (int32_t j = 0; j < net.nmode(); ++j) {
        const int32_t m = key[net.moff() + j];
        if (j > 0) out += ", ";
        out += net.seg[j].name + ":" + (net.seg[j].kind == MODE_CLAMP ? clamp_words[m] : rate_words[m]);
    }
    return out;
}

} // namespace pwlsim
