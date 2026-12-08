// Filippov sliding flow (python: pwlsim.sliding); see sliding.hpp
#include "pwlsim/sliding.hpp"
#include "pwlsim/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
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

double dot(const std::vector<double>& a, const double* b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) acc += a[i] * b[i];
    return acc;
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

Matrix expm_full(const Matrix& M, double tau) {
    std::vector<Matrix> E = expm_e_real(M, tau, 0);
    Matrix R = E[0];
    for (int32_t i = 0; i < R.rows; ++i) R(i, i) += 1.0;
    return R;
}

// exit values: lam, 1 - lam, then the guards times their sign at the start
struct ExitValues {
    const SlidingMode* m;
    const Matrix* G;
    std::vector<double> s0;
    void init(const double* z0) {
        s0.assign(G->rows, 1.0);
        for (int32_t k = 0; k < G->rows; ++k) {
            const double* g = G->row(k);
            double v = 0.0;
            for (int32_t j = 0; j < G->cols; ++j) v += g[j] * z0[j];
            s0[k] = v < 0.0 ? -1.0 : 1.0;
        }
    }
    void eval(const double* z, std::vector<double>& out) const {
        const double l = m->lam(z);
        out.assign(2 + G->rows, 0.0);
        out[0] = l;
        out[1] = 1.0 - l;
        for (int32_t k = 0; k < G->rows; ++k) {
            const double* g = G->row(k);
            double v = 0.0;
            for (int32_t j = 0; j < G->cols; ++j) v += g[j] * z[j];
            out[2 + k] = s0[k] * v;
        }
    }
};

}  // namespace

bool SlidingMode::init(const Matrix& MA_, const Matrix& MB_, const std::vector<double>& c_,
                       const std::vector<double>& z, const std::vector<double>& scale_, std::string& reason) {
    MA = MA_;
    MB = MB_;
    c = c_;
    N = MA.rows;
    scale.assign(N, 1.0);
    for (int32_t i = 0; i < N && i < static_cast<int32_t>(scale_.size()); ++i) scale[i] = std::max(scale_[i], 1e-300);
    std::vector<bool> cnst(N, true);
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t j = 0; j < N; ++j) {
            if (MA(i, j) != 0.0 || MB(i, j) != 0.0) {
                cnst[i] = false;
                break;
            }
        }
    }
    affine = true;
    d0.assign(N, 0.0);
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t j = 0; j < N; ++j) {
            const double dij = MB(i, j) - MA(i, j);
            if (dij == 0.0) continue;
            if (!cnst[j]) affine = false;
            else d0[i] += dij * z[j];
        }
    }
    cMA.assign(N, 0.0);
    cMB.assign(N, 0.0);
    for (int32_t j = 0; j < N; ++j) {
        for (int32_t i = 0; i < N; ++i) {
            cMA[j] += c[i] * MA(i, j);
            cMB[j] += c[i] * MB(i, j);
        }
    }
    if (affine) {
        const double cd = dot(c, d0.data());
        if (cd == 0.0) {
            reason = "sliding: the two configurations do not move the guard differently";
            return false;
        }
        ell.assign(N, 0.0);
        for (int32_t j = 0; j < N; ++j) ell[j] = -cMA[j] / cd;
        MS = MA;
        for (int32_t i = 0; i < N; ++i) {
            if (d0[i] == 0.0) continue;
            for (int32_t j = 0; j < N; ++j) MS(i, j) += d0[i] * ell[j];
        }
    }
    return true;
}

double SlidingMode::lam(const double* z) const {
    if (affine) return dot(ell, z);
    const double a = dot(cMA, z), b = dot(cMB, z);
    return a / (a - b);
}

void SlidingMode::field(const double* z, double* out) const {
    if (affine) {
        matvec(MS, z, out);
        return;
    }
    const double l = lam(z);
    std::vector<double> fa(N), fb(N);
    matvec(MA, z, fa.data());
    matvec(MB, z, fb.data());
    for (int32_t i = 0; i < N; ++i) out[i] = (1.0 - l) * fa[i] + l * fb[i];
}

void SlidingMode::jacobian(const double* z, Matrix& J) const {
    if (affine) {
        J = MS;
        return;
    }
    const double a = dot(cMA, z), b = dot(cMB, z), den = a - b, l = a / den;
    std::vector<double> fa(N), fb(N), dl(N);
    matvec(MA, z, fa.data());
    matvec(MB, z, fb.data());
    for (int32_t j = 0; j < N; ++j) dl[j] = (cMA[j] * den - a * (cMA[j] - cMB[j])) / (den * den);
    J.resize(N, N, 0.0);
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t j = 0; j < N; ++j) J(i, j) = (1.0 - l) * MA(i, j) + l * MB(i, j) + (fb[i] - fa[i]) * dl[j];
    }
}

void SlidingMode::project(std::vector<double>& z) const {
    std::vector<double> fa(N), fb(N);
    matvec(MA, z.data(), fa.data());
    matvec(MB, z.data(), fb.data());
    double cd = 0.0, cz = dot(c, z.data());
    for (int32_t i = 0; i < N; ++i) cd += c[i] * (fb[i] - fa[i]);
    if (cd == 0.0) return;
    for (int32_t i = 0; i < N; ++i) z[i] -= (fb[i] - fa[i]) * (cz / cd);
}

Matrix SlidingMode::saltation(const std::vector<double>& z, const Matrix& M_in) const {
    std::vector<double> fin(N), fs(N);
    matvec(M_in, z.data(), fin.data());
    field(z.data(), fs.data());
    const double cf = dot(c, fin.data());
    Matrix S = Matrix::eye(N);
    if (cf != 0.0) {
        for (int32_t i = 0; i < N; ++i) {
            const double d = (fs[i] - fin[i]) / cf;
            if (d == 0.0) continue;
            for (int32_t j = 0; j < N; ++j) S(i, j) += d * c[j];
        }
    }
    return S;
}

SlidingMode::Segment SlidingMode::propagate(const std::vector<double>& z0, double tau_max, const Matrix& G,
                                            Matrix* Jz) const {
    Segment seg;
    ExitValues ex{this, &G, {}};
    ex.init(z0.data());
    std::vector<double> v0;
    ex.eval(z0.data(), v0);
    std::vector<bool> live(v0.size());
    for (size_t k = 0; k < v0.size(); ++k) live[k] = v0[k] >= 0.0;
    auto first_negative = [&](const std::vector<double>& v) -> int32_t {
        int32_t best = -1;
        double worst = 0.0;
        for (size_t k = 0; k < v.size(); ++k) {
            if (live[k] && v[k] < 0.0 && (best < 0 || -v[k] > worst)) {
                best = static_cast<int32_t>(k);
                worst = -v[k];
            }
        }
        return best;
    };
    if (affine) {
        auto msp = std::make_shared<Matrix>(MS);
        auto z0p = std::make_shared<std::vector<double>>(z0);
        seg.flow = [msp, z0p](double tau, double* out) {
            Matrix E = expm_full(*msp, tau);
            matvec(E, z0p->data(), out);
        };
        std::vector<double> zz(N), v;
        double prev = 0.0, hit_t = -1.0;
        int32_t hit_k = -1;
        for (int32_t s = 1; s <= SLIDING_SAMPLES; ++s) {
            const double t_ = tau_max * static_cast<double>(s) / SLIDING_SAMPLES;
            seg.flow(t_, zz.data());
            ex.eval(zz.data(), v);
            if (first_negative(v) >= 0) {
                double lo = prev, hi = t_;
                while (hi - lo > SLIDING_ROOT_RTOL * std::max(tau_max, 1e-300)) {
                    const double mid = 0.5 * (lo + hi);
                    if (mid <= lo || mid >= hi) break;
                    seg.flow(mid, zz.data());
                    ex.eval(zz.data(), v);
                    if (first_negative(v) >= 0) hi = mid;
                    else lo = mid;
                }
                seg.flow(hi, zz.data());
                ex.eval(zz.data(), v);
                hit_t = hi;
                hit_k = first_negative(v);
                break;
            }
            prev = t_;
        }
        seg.tau = hit_t >= 0.0 ? hit_t : tau_max;
        seg.reason = hit_k < 0 ? 0 : (hit_k == 0 ? 1 : (hit_k == 1 ? 2 : 3 + (hit_k - 2)));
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
        field(y.data(), f.data());
        if (withJ) {
            Matrix J;
            jacobian(y.data(), J);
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
    int32_t hit_k = -1;
    std::vector<double> vprev, vnow;
    ex.eval(y.data(), vprev);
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
        ex.eval(y5.data(), vnow);
        yprev = y;
        k1prev = k1;
        t += h;
        y = y5;
        k1 = k7;
        if (first_negative(vnow) >= 0) {
            hit_k = first_negative(vnow);
            break;
        }
        h *= std::min(5.0, 0.9 * std::pow(std::max(err, 1e-10), -0.2));
    }
    auto dense = [steps](double tau, double* out) {
        const auto& S = *steps;
        size_t k = 0;
        while (k + 1 < S.size() && S[k + 1].t0 <= tau) ++k;
        const Step& st = S[k];
        const double th = std::min(std::max((tau - st.t0) / st.h, 0.0), 1.0), th1 = 1.0 - th;
        for (size_t i = 0; i < st.r1.size(); ++i)
            out[i] = st.r1[i] + th * (st.r2[i] + th1 * (st.r3[i] + th * (st.r4[i] + th1 * st.r5[i])));
    };
    seg.flow = dense;
    if (hit_k >= 0 && !steps->empty()) {
        // bisection on the dense output of the last step
        const Step& st = steps->back();
        double lo = st.t0, hi = st.t0 + st.h;
        std::vector<double> zz(N), v;
        while (hi - lo > SLIDING_ROOT_RTOL * std::max(tau_max, 1e-300)) {
            const double mid = 0.5 * (lo + hi);
            if (mid <= lo || mid >= hi) break;
            dense(mid, zz.data());
            ex.eval(zz.data(), v);
            if (first_negative(v) >= 0) hi = mid;
            else lo = mid;
        }
        seg.tau = hi;
        seg.reason = hit_k == 0 ? 1 : (hit_k == 1 ? 2 : 3 + (hit_k - 2));
        // the state (and the variational matrix) at the exit: one step from the last step's start to the exit
        std::vector<double> yx;
        one_step(yprev, k1prev, hi - st.t0, yx);
        y = yx;
        seg.z.assign(y.begin(), y.begin() + N);
    } else {
        seg.tau = t;
        seg.reason = 0;
        seg.z.assign(y.begin(), y.begin() + N);
    }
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
