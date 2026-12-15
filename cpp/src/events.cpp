#include "pwlsim/events.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace pwlsim {

namespace {

inline double dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline double abs_dot_n(int32_t len, const double* aabs, const double* x) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += aabs[i] * std::abs(x[i]);
    return s;
}

void compute_f_top(const Alg& alg, const double* z, std::vector<double>& f_top) {
    const int32_t n = alg.A.rows;
    const int32_t N = alg.M_top.cols;
    f_top.resize(static_cast<size_t>(n));
    if (n > 0) {
        BlasLapack::instance().gemv(false, n, N, 1.0, alg.M_top.ptr(), z, 0.0, f_top.data());
    }
}

bool interpolate_bracket(
    const Alg& alg, const Dyn& dyn, int32_t N,
    int32_t level, int32_t stop,
    const std::vector<double>& z_lo_in, const std::vector<double>& z_hi_in,
    const std::vector<int32_t>& path_lo_in, const std::vector<int32_t>& path_hi_in,
    const double* z0_or_null, const std::vector<double>& dz_lo_in, const std::vector<double>& dz_hi_in,
    std::vector<uint8_t>& armed, const uint8_t* supp_or_null,
    const std::vector<double>& tm, const std::vector<double>& thr,
    std::vector<double>& th, std::vector<double>& ta,
    bool verify, EventSearchStats* stats,
    std::vector<double>& z_lo_out, std::vector<double>& dz_lo_out, double& off_out, std::vector<int32_t>& path_lo_out,
    std::vector<double>& z_hi_out, std::vector<double>& dz_hi_out, double& cap_out, std::vector<int32_t>& path_hi_out,
    int32_t& new_lev_out) {
    const int32_t depth = std::min(stop - level, 25);
    if (depth < 5) return false;
    const uint32_t nbin = 1u << depth;
    const int32_t nev = alg.Cev.rows;
    const int32_t n = dyn.n;

    std::vector<int32_t> active;
    active.reserve(nev);
    for (int32_t i = 0; i < nev; ++i) {
        if (std::isfinite(th[i])) active.push_back(i);
    }
    if (active.empty()) return false;

    std::vector<double> scale(active.size());
    std::vector<double> glo(nev), ghi(nev);
    if (nev > 0) {
        BlasLapack::instance().gemv(false, nev, N, 1.0, alg.Cev.ptr(), z_lo_in.data(), 0.0, glo.data());
        BlasLapack::instance().gemv(false, nev, N, 1.0, alg.Cev.ptr(), z_hi_in.data(), 0.0, ghi.data());
    }
    for (size_t k = 0; k < active.size(); ++k) {
        int32_t r = active[k];
        double init = th[r];
        scale[k] = std::max({std::abs(glo[r] - init), std::abs(ghi[r] - init), 1e-300});
    }

    auto eval_sign = [&](const std::vector<double>& z) -> double {
        double m = -INF;
        for (size_t k = 0; k < active.size(); ++k) {
            int32_t r = active[k];
            double gv = dot_n(N, alg.Cev.row(r), z.data());
            double val = (gv - th[r]) / scale[k];
            if (val > m) m = val;
        }
        return m;
    };

    double fl = eval_sign(z_lo_in);
    double fr = eval_sign(z_hi_in);
    if (!(fl < 0.0 && fr >= 0.0)) return false;

    if (stats) ++stats->trials;
    const bool track = (z0_or_null != nullptr);

    struct Node {
        std::vector<double> z;
        std::vector<double> dz;
        double offset = 0.0;
        std::vector<int32_t> path;
    };
    std::unordered_map<uint32_t, Node> cache;
    cache.emplace(0u, Node{z_lo_in, dz_lo_in, 0.0, path_lo_in});
    cache.emplace(nbin, Node{z_hi_in, dz_hi_in, dyn.h * std::ldexp(1.0, -level), path_hi_in});

    std::vector<double> inc_buf(static_cast<size_t>(n));
    const auto& bl = BlasLapack::instance();

    auto at = [&](auto& self, uint32_t index) -> const Node& {
        auto it = cache.find(index);
        if (it != cache.end()) return it->second;
        uint32_t bit = index & (~index + 1u); // lowest set bit
        int tz = __builtin_ctz(bit);
        int32_t lev = level + depth - tz;
        const Node& parent = self(self, index - bit);
        Node nd_new;
        if (n > 0) {
            bl.gemv(false, n, N, 1.0, dyn.E(lev).ptr(), parent.z.data(), 0.0, inc_buf.data());
        }
        if (track) {
            nd_new.dz = parent.dz;
            nd_new.z.resize(N);
            for (int32_t i = 0; i < n; ++i) {
                nd_new.dz[i] += inc_buf[i];
                nd_new.z[i] = z0_or_null[i] + nd_new.dz[i];
            }
            for (int32_t i = n; i < N; ++i) nd_new.z[i] = z0_or_null[i] + nd_new.dz[i];
        } else {
            nd_new.z = parent.z;
            for (int32_t i = 0; i < n; ++i) nd_new.z[i] += inc_buf[i];
        }
        nd_new.offset = parent.offset + dyn.h * std::ldexp(1.0, -lev);
        nd_new.path = parent.path;
        nd_new.path.push_back(lev);
        if (stats) ++stats->matvecs;
        return cache.emplace(index, std::move(nd_new)).first->second;
    };

    uint32_t left = 0, right = nbin;
    bool has_third = false;
    uint32_t third_c = 0;
    double third_fc = 0.0;

    for (int iter = 0; iter < 5; ++iter) {
        if (right - left <= 1) break;
        double dl = static_cast<double>(left);
        double dr = static_cast<double>(right);
        double x = dl - fl * (dr - dl) / (fr - fl);
        if (has_third) {
            double dc = static_cast<double>(third_c);
            double d0 = (fl - fr) * (fl - third_fc);
            double d1 = (fr - fl) * (fr - third_fc);
            double d2 = (third_fc - fl) * (third_fc - fr);
            if (d0 != 0.0 && d1 != 0.0 && d2 != 0.0) {
                double q = dl * fr * third_fc / d0 + dr * fl * third_fc / d1 + dc * fl * fr / d2;
                if (dl < q && q < dr) x = q;
            }
        }
        if (!std::isfinite(x)) return false;
        long long idx_ll = std::llround(x);
        uint32_t index = static_cast<uint32_t>(std::clamp<long long>(
            idx_ll, static_cast<long long>(left + 1), static_cast<long long>(right - 1)));
        double f = eval_sign(at(at, index).z);
        if (!std::isfinite(f)) return false;
        if (f >= 0.0) {
            third_c = right; third_fc = fr; has_third = true;
            right = index; fr = f;
        } else {
            third_c = left; third_fc = fl; has_third = true;
            left = index; fl = f;
        }
    }
    if (right - left != 1) return false;

    auto update_th = [&]() {
        for (int32_t i = 0; i < nev; ++i) {
            if (armed[i]) {
                th[i] = 0.0;
                ta[i] = -INF;
            } else {
                bool una = !supp_or_null || !supp_or_null[i];
                th[i] = una ? std::nextafter(thr[i], INF) : INF;
                ta[i] = -tm[i];
            }
        }
    };

    uint32_t low = 0, high = nbin;
    std::vector<double> gm(nev);
    while (high - low > 1) {
        uint32_t mid = low + (high - low) / 2;
        bool crossed = (mid >= right);
        if (verify || !crossed) {
            const auto& mz = at(at, mid).z;
            bl.gemv(false, nev, N, 1.0, alg.Cev.ptr(), mz.data(), 0.0, gm.data());
            bool any_cross = false;
            bool any_arm = false;
            for (int32_t i = 0; i < nev; ++i) {
                if (gm[i] >= th[i]) any_cross = true;
                if (gm[i] < ta[i]) any_arm = true;
            }
            if (any_cross != crossed) return false;
            if (!crossed && any_arm) {
                for (int32_t i = 0; i < nev; ++i) {
                    if (gm[i] < -tm[i]) armed[i] = 1;
                }
                update_th();
            }
        }
        if (crossed) high = mid;
        else low = mid;
    }

    const Node& lo_node = at(at, left);
    const Node& hi_node = at(at, right);
    bl.gemv(false, nev, N, 1.0, alg.Cev.ptr(), hi_node.z.data(), 0.0, gm.data());
    bool any_hi = false;
    for (int32_t i = 0; i < nev; ++i) {
        if (gm[i] >= th[i]) { any_hi = true; break; }
    }
    if (!any_hi) return false;

    if (stats) {
        ++stats->hits;
        stats->levels += depth;
    }
    z_lo_out = lo_node.z;
    dz_lo_out = lo_node.dz;
    off_out = lo_node.offset;
    path_lo_out = lo_node.path;
    z_hi_out = hi_node.z;
    dz_hi_out = hi_node.dz;
    cap_out = hi_node.offset;
    path_hi_out = hi_node.path;
    new_lev_out = level + depth;
    return true;
}

} // namespace

// ============================================================================
// Public Layer 2 Functions
// ============================================================================
void track_diode_currents(std::vector<double>& diode_maxima, const Alg& alg,
                          const double* G_rows, int32_t num_rows) {
    if (diode_maxima.empty() || alg.ev_irows.empty() || num_rows <= 0) return;
    const int32_t nev = alg.Cev.rows;
    const size_t cnt = alg.ev_irows.size();
    for (int32_t r = 0; r < num_rows; ++r) {
        const double* rowp = G_rows + static_cast<size_t>(r) * nev;
        for (size_t k = 0; k < cnt; ++k) {
            int32_t el = alg.ev_iel[k];
            double v = -rowp[alg.ev_irows[k]];
            if (v > diode_maxima[el]) diode_maxima[el] = v;
        }
    }
}

bool build_event_knees(const std::vector<double>* diode_maxima, const Alg& alg,
                       std::vector<double>& cap_out) {
    if (!diode_maxima || diode_maxima->empty() || alg.ev_irows.empty()) return false;
    bool any_ok = false;
    for (size_t k = 0; k < alg.ev_irows.size(); ++k) {
        if ((*diode_maxima)[alg.ev_iel[k]] > 0.0) { any_ok = true; break; }
    }
    if (!any_ok) return false;
    const int32_t nev = alg.Cev.rows;
    cap_out.assign(static_cast<size_t>(nev), INF);
    for (size_t k = 0; k < alg.ev_irows.size(); ++k) {
        double ij = (*diode_maxima)[alg.ev_iel[k]];
        if (ij > 0.0) cap_out[alg.ev_irows[k]] = NEAR_IDEAL_CURRENT_FRACTION * ij;
    }
    return true;
}

void constraint_bands(const CompiledNet& net, const Alg& alg, const double* viq,
                      double time_tol, const double* z,
                      std::vector<double>& bi_out, std::vector<double>& bv_out) {
    const int32_t nd = net.nd;
    bi_out.resize(nd);
    bv_out.resize(nd);
    if (nd == 0) return;
    const int32_t n = net.n;
    const int32_t N = net.N;
    std::vector<double> f_top;
    compute_f_top(alg, z, f_top);
    const double sv0 = viq ? viq[0] : 0.0;
    const double sv1 = viq ? viq[1] : 0.0;
    const double capi = viq ? 1e-6 * sv1 : 0.0;
    const double capv = viq ? 1e-6 * sv0 : 0.0;
    const double fl_i = CIRCUIT_SCALE_FLOOR * sv1;
    const double fl_v = CIRCUIT_SCALE_FLOOR * sv0;
    for (int32_t j = 0; j < nd; ++j) {
        double ti = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, alg.Ydi_abs.row(j), z) + fl_i;
        double tv = RESOLUTION_RELATIVE_TOLERANCE * abs_dot_n(N, alg.Ydv_abs.row(j), z) + fl_v;
        double did = dot_n(n, alg.Ydi.row(j), f_top.data());
        double dvd = dot_n(n, alg.Ydv.row(j), f_top.data());
        double bi = ti + std::min(std::abs(did) * time_tol, capi);
        double bv = tv + std::min(std::abs(dvd) * time_tol, capv);
        bi_out[j] = std::max(bi, bv * alg.d_sens[j]);
        bv_out[j] = bv;
    }
}

bool constraint_inconsistent(const Alg& alg, const double* z) {
    if (!alg.cons.valid || alg.cons.x.rows == 0) return false;
    const int32_t r = alg.cons.x.rows;
    const int32_t n = alg.cons.x.cols;
    const int32_t m = alg.cons.u.cols;
    for (int32_t i = 0; i < r; ++i) {
        const double* cx = alg.cons.x.row(i);
        const double* cu = alg.cons.u.row(i);
        double res = 0.0, sc = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            res += cx[j] * z[j];
            sc += std::abs(cx[j]) * std::abs(z[j]);
        }
        for (int32_t j = 0; j < m; ++j) {
            res += cu[j] * z[n + j];
            sc += std::abs(cu[j]) * std::abs(z[n + j]);
        }
        if (std::abs(res) > LCP_CONSTRAINT_RTOL * std::max(sc, 1e-300)) return true;
    }
    return false;
}

ConfigKey resolve_configuration(
    const CompiledNet& net, ConfigurationCache& cache,
    const ResolutionPolicy& policy, double time_tol, const double* viq,
    const double* z, const ConfigKey& start_key) {
    // one complementarity solver for the configuration at an instant (lcp.cpp; python: lcp.solve_instant)
    InstantProblem p;
    p.precise_z = policy.precise_z;
    p.root_diodes = policy.root_diodes;
    p.contact_key = policy.contact_key;
    p.banded_pairs = policy.banded_pairs;
    p.field_z = policy.field_z;
    p.precise_crossing = policy.precise_crossing;
    p.net = &net;
    p.cache = &cache;
    p.viq = viq;
    p.time_tol = time_tol;
    p.allow_jump = policy.allow_jump;
    p.exact = policy.exact;
    p.active = policy.active;
    if (policy.jump_ok) p.jump_ok = &policy.jump_ok;
    InstantStats local;
    p.stats = policy.lcp_stats ? policy.lcp_stats : &local;
    return solve_instant(p, z, start_key);
}

int32_t first_crossing(const double* G, const double* TOL, int32_t nrows, int32_t nev,
                       const uint8_t* armed_in, const uint8_t* supp_or_null,
                       uint8_t* armed_out) {
    if (armed_out != armed_in && nev > 0) {
        std::memcpy(armed_out, armed_in, static_cast<size_t>(nev));
    }
    if (nrows <= 0 || nev <= 0) return -1;

    bool all_armed = true;
    for (int32_t j = 0; j < nev; ++j) {
        if (!armed_out[j]) { all_armed = false; break; }
    }
    if (all_armed) {
        for (int32_t r = 0; r < nrows; ++r) {
            const double* gp = G + static_cast<size_t>(r) * nev;
            for (int32_t j = 0; j < nev; ++j) {
                if (gp[j] >= 0.0) return r;
            }
        }
        return -1;
    }

    for (int32_t r = 0; r < nrows; ++r) {
        const double* gp = G + static_cast<size_t>(r) * nev;
        const double* tp = TOL + static_cast<size_t>(r) * nev;
        for (int32_t j = 0; j < nev; ++j) {
            if (armed_out[j]) {
                if (gp[j] >= 0.0) return r;
            } else {
                bool suppressed = (supp_or_null != nullptr && supp_or_null[j] != 0);
                if (!suppressed && gp[j] > UNARMED_THRESHOLD_FACTOR * tp[j]) return r;
            }
        }
        // Update arming after row r did not cross
        for (int32_t j = 0; j < nev; ++j) {
            if (!armed_out[j] && gp[j] < -tp[j]) armed_out[j] = 1;
        }
    }
    return -1;
}

void TaylorJet::build(const Alg& alg, const double* zA, const double* scale, double tau_max_in) {
    ok = false;
    n = alg.A.rows;
    K = 0;
    tau_max = tau_max_in;
    if (n <= 0 || !(tau_max > 0.0)) return;
    const int32_t N = alg.M_top.cols;
    const auto& bl = BlasLapack::instance();
    std::vector<double> sig(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        sig[i] = std::max(std::abs(zA[i]), scale ? scale[i] : 0.0);
        if (!(sig[i] > 0.0) || !std::isfinite(sig[i])) return;
    }
    double alpha = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double* ar = alg.A.row(i);
        double r = 0.0;
        for (int32_t c = 0; c < n; ++c) r += std::abs(ar[c]) * sig[c];
        alpha = std::max(alpha, r / sig[i]);
    }
    const double at = alpha * tau_max;
    if (!(at <= 0.5)) return;
    constexpr int32_t KMAX = 24;
    u.resize(static_cast<size_t>(KMAX) * n);
    bl.gemv(false, n, N, 1.0, alg.M_top.ptr(), zA, 0.0, u.data());
    double beta = 0.0;
    for (int32_t i = 0; i < n; ++i) beta = std::max(beta, std::abs(u[i]) / sig[i]);
    if (!std::isfinite(beta)) return;
    const double bt = beta * tau_max;
    // smallest K with  bt * at^K / (K+1)! / (1 - at/(K+2)) <= 2^-56
    double term = bt;  // bt * at^K / (K+1)!  for K = 0 -> bt / 1
    int32_t k_ord = 0;
    for (int32_t k = 1; k <= KMAX; ++k) {
        term *= at / static_cast<double>(k + 1);
        if (term / (1.0 - at / static_cast<double>(k + 2)) <= 0x1p-56) {
            k_ord = k;
            break;
        }
    }
    if (k_ord == 0) return;
    K = k_ord;
    for (int32_t k = 2; k <= K; ++k) {
        double* uk = u.data() + static_cast<size_t>(k - 1) * n;
        bl.gemv(false, n, n, 1.0 / static_cast<double>(k), alg.A.ptr(), uk - n, 0.0, uk);
    }
    u.resize(static_cast<size_t>(K) * n);
    ok = true;
}

void TaylorJet::eval(double tau, double* dz) const {
    // Horner: dz = tau (u_1 + tau (u_2 + ... + tau u_K))
    const double* uK = u.data() + static_cast<size_t>(K - 1) * n;
    for (int32_t i = 0; i < n; ++i) dz[i] = uK[i];
    for (int32_t k = K - 1; k >= 1; --k) {
        const double* uk = u.data() + static_cast<size_t>(k - 1) * n;
        for (int32_t i = 0; i < n; ++i) dz[i] = uk[i] + tau * dz[i];
    }
    for (int32_t i = 0; i < n; ++i) dz[i] *= tau;
}

void TaylorJet::diff(double tau0, double tau1, double* dz) const {
    // sum_k (tau1^k - tau0^k) u_k, with tau1^k - tau0^k = (tau1 - tau0) sum_{j<k} tau1^j tau0^(k-1-j)
    const double dt = tau1 - tau0;
    for (int32_t i = 0; i < n; ++i) dz[i] = 0.0;
    double p1 = 1.0;          // tau1^(k-1)
    double q = 1.0;           // sum_{j<k} tau1^j tau0^(k-1-j)
    for (int32_t k = 1; k <= K; ++k) {
        if (k > 1) {
            p1 *= tau1;
            q = q * tau0 + p1;
        }
        const double c = dt * q;
        const double* uk = u.data() + static_cast<size_t>(k - 1) * n;
        for (int32_t i = 0; i < n; ++i) dz[i] += c * uk[i];
    }
}

void bisect_event(
    const CompiledNet& net, const Alg& alg, const Dyn& dyn,
    const double* z_lo_in, const std::vector<int32_t>& path_lo_in, int32_t lev_in,
    const double* z_hi_in, const std::vector<int32_t>& path_hi_in,
    const uint8_t* armed_in, int32_t Lb, const uint8_t* supp_or_null,
    const double* tolc, const double* event_cap_or_null,
    const double* z0_or_null, const double* dz_lo_in, const double* dz_hi_in,
    double cap_in, double bisect_rtol, const std::vector<double>& state_scale_vec,
    EventSearchStats* search_stats,
    EventCrossing& out_ev) {
    const int32_t n = net.n;
    const int32_t N = net.N;
    const int32_t nev = alg.Cev.rows;
    const double h = dyn.h;
    const int32_t levels = dyn.L;
    const auto& bl = BlasLapack::instance();

    std::vector<double> z_lo(z_lo_in, z_lo_in + N);
    std::vector<double> z_hi(z_hi_in, z_hi_in + N);
    std::vector<int32_t> path_lo = path_lo_in;
    std::vector<int32_t> path_hi = path_hi_in;
    std::vector<uint8_t> armed(armed_in, armed_in + nev);
    const bool track = (z0_or_null != nullptr);
    std::vector<double> dz_lo, dz_hi;
    if (track) {
        dz_lo.assign(dz_lo_in, dz_lo_in + N);
        dz_hi.assign(dz_hi_in, dz_hi_in + N);
    }

    // Tolerance fixed over the bracket from z_lo
    std::vector<double> S(nev), tm(nev), thr(nev), th(nev), ta(nev);
    std::vector<double> zm(N);
    if (nev > 0) {
        for (int32_t i = 0; i < N; ++i) zm[i] = std::abs(z_lo[i]);
        bl.gemv(false, nev, N, 1.0, alg.Cabs.ptr(), zm.data(), 0.0, S.data());
        compute_event_tolerance(nev, S.data(), tolc, event_cap_or_null, tm.data());
        for (int32_t i = 0; i < nev; ++i) thr[i] = UNARMED_THRESHOLD_FACTOR * tm[i];
    }

    auto refresh_th_ta = [&]() {
        for (int32_t i = 0; i < nev; ++i) {
            if (armed[i]) {
                th[i] = 0.0;
                ta[i] = -INF;
            } else {
                bool una = !supp_or_null || !supp_or_null[i];
                th[i] = una ? std::nextafter(thr[i], INF) : INF;
                ta[i] = -tm[i];
            }
        }
    };
    refresh_th_ta();

    double cap = (cap_in > 0.0) ? cap_in : (h * std::ldexp(1.0, -lev_in));
    double off = 0.0;
    int32_t lev = lev_in;

    if (search_stats &&
        (search_stats->mode == SearchMode::Interpolation || search_stats->mode == SearchMode::Verified) &&
        cap == h * std::ldexp(1.0, -lev)) {
        std::vector<double> nz_lo, ndz_lo, nz_hi, ndz_hi;
        std::vector<int32_t> npath_lo, npath_hi;
        double noff = 0.0, ncap = 0.0;
        int32_t nlev = lev;
        if (interpolate_bracket(
                alg, dyn, N, lev, std::min(Lb, levels),
                z_lo, z_hi, path_lo, path_hi,
                z0_or_null, dz_lo, dz_hi, armed, supp_or_null,
                tm, thr, th, ta,
                search_stats->mode == SearchMode::Verified, search_stats,
                nz_lo, ndz_lo, noff, npath_lo,
                nz_hi, ndz_hi, ncap, npath_hi, nlev)) {
            z_lo.swap(nz_lo);
            if (track) dz_lo.swap(ndz_lo);
            off = noff;
            path_lo.swap(npath_lo);
            z_hi.swap(nz_hi);
            if (track) dz_hi.swap(ndz_hi);
            cap = ncap;
            path_hi.swap(npath_hi);
            lev = nlev;
            refresh_th_ta();
        }
    }

    bool have_xsc = false;
    std::vector<double> xsc(n), inc(n), dm(track ? N : 0), gm(nev);
    // The lower path only grows. Each upper endpoint is its prefix plus one dyadic step.
    size_t upper_prefix = 0;
    int32_t upper_level = 0;
    TaylorJet jet;
    bool jet_tried = false;
    double jet_off = 0.0;

    for (int32_t l = lev + 1; l <= levels; ++l) {
        if (l > Lb) {
            if (n == 0) break;
            if (!have_xsc) {
                for (int32_t i = 0; i < n; ++i) {
                    double sv = (i < static_cast<int32_t>(state_scale_vec.size())) ? state_scale_vec[i] : 0.0;
                    double sc = std::max({std::abs(z_hi[i]), std::abs(z_lo[i]), sv});
                    xsc[i] = sc * bisect_rtol + 1e-300;
                }
                have_xsc = true;
            }
            bool converged = true;
            for (int32_t i = 0; i < n; ++i) {
                if (std::abs(z_hi[i] - z_lo[i]) > xsc[i]) {
                    converged = false;
                    break;
                }
            }
            if (converged) break;
        }
        double tl = h * std::ldexp(1.0, -l);
        if (off + tl >= cap * (1.0 - 1e-15)) continue;

        if (n > 0) {
            // levels finer than Lm: Taylor jet about the bracket's lower end when entering them (TaylorJet)
            if (l > dyn.Lm && !jet_tried) {
                jet_tried = true;
                const double* scl = (static_cast<int32_t>(state_scale_vec.size()) >= n) ? state_scale_vec.data() : nullptr;
                jet.build(alg, z_lo.data(), scl, cap - off);
                jet_off = off;
                timers::count(jet.ok ? timers::BI_JET : timers::BI_JET_FAIL);
            }
            if (jet_tried && jet.ok) {
                jet.diff(off - jet_off, off + tl - jet_off, inc.data());
            } else {
                bl.gemv(false, n, N, 1.0, dyn.E(l).ptr(), z_lo.data(), 0.0, inc.data());
            }
        }
        if (search_stats) ++search_stats->matvecs;
        if (track) {
            for (int32_t i = 0; i < n; ++i) {
                dm[i] = dz_lo[i] + inc[i];
                zm[i] = z0_or_null[i] + dm[i];
            }
            for (int32_t i = n; i < N; ++i) {
                dm[i] = dz_lo[i];
                zm[i] = z0_or_null[i] + dm[i];
            }
        } else {
            for (int32_t i = 0; i < n; ++i) zm[i] = z_lo[i] + inc[i];
            for (int32_t i = n; i < N; ++i) zm[i] = z_lo[i];
        }

        bool any_cross = false;
        bool any_arm = false;
        if (nev > 0) {
            bl.gemv(false, nev, N, 1.0, alg.Cev.ptr(), zm.data(), 0.0, gm.data());
            for (int32_t i = 0; i < nev; ++i) {
                if (gm[i] >= th[i]) any_cross = true;
                if (gm[i] < ta[i]) any_arm = true;
            }
        }
        if (any_cross) {
            z_hi.swap(zm);
            upper_prefix = path_lo.size();
            upper_level = l;
            cap = off + tl;
            if (track) dz_hi.swap(dm);
        } else {
            z_lo.swap(zm);
            path_lo.push_back(l);
            off += tl;
            if (track) dz_lo.swap(dm);
            if (any_arm) {
                for (int32_t i = 0; i < nev; ++i) {
                    if (gm[i] < -tm[i]) armed[i] = 1;
                }
                refresh_th_ta();
            }
        }
    }

    // Final crossing evaluation on z_hi
    out_ev.z = std::move(z_hi);
    out_ev.zlo = std::move(z_lo);
    out_ev.dz = std::move(dz_hi);
    if (upper_level) {
        path_lo.resize(upper_prefix);
        path_lo.push_back(upper_level);
        out_ev.path_hi = std::move(path_lo);
    } else {
        out_ev.path_hi = std::move(path_hi);
    }
    out_ev.crossed.assign(nev, 0);

    if (nev > 0) {
        auto& g = gm;
        auto& tg = tm;
        for (int32_t i = 0; i < N; ++i) zm[i] = std::abs(out_ev.z[i]);
        bl.gemv(false, nev, N, 1.0, alg.Cev.ptr(), out_ev.z.data(), 0.0, g.data());
        bl.gemv(false, nev, N, 1.0, alg.Cabs.ptr(), zm.data(), 0.0, S.data());
        compute_event_tolerance(nev, S.data(), tolc, event_cap_or_null, tg.data());

        bool any_near = false;
        const double near_fac = -(RESOLUTION_RELATIVE_TOLERANCE / EVENT_RELATIVE_TOLERANCE);
        for (int32_t i = 0; i < nev; ++i) {
            bool c = armed[i] ? (g[i] >= 0.0)
                              : ((!supp_or_null || !supp_or_null[i]) && g[i] > UNARMED_THRESHOLD_FACTOR * tg[i]);
            out_ev.crossed[i] = c ? 1 : 0;
            if (!c && armed[i] && g[i] >= near_fac * tg[i]) any_near = true;
        }
        if (any_near) {
            std::vector<double> f_top;
            compute_f_top(alg, out_ev.z.data(), f_top);
            for (int32_t i = 0; i < nev; ++i) {
                if (!out_ev.crossed[i] && armed[i] && g[i] >= near_fac * tg[i]) {
                    double gd = dot_n(n, alg.Cev.row(i), f_top.data());
                    double sc = abs_dot_n(n, alg.Cabs.row(i), f_top.data());
                    if (gd > RESOLUTION_RELATIVE_TOLERANCE * sc) out_ev.crossed[i] = 1;
                }
            }
        }
    }
    out_ev.armed = std::move(armed);
}

HumpResult interior_maximum(
    const Alg& alg, const Dyn& dyn,
    const double* Rz, const double* Rd, const double* G, const double* D,
    const double* TOL, int32_t m_intervals, const int32_t* lev,
    const uint8_t* armed0, const uint8_t* supp_or_null, int32_t Lb) {
    HumpResult out;
    const int32_t nev = alg.Cev.rows;
    const int32_t n = dyn.n;
    const int32_t N = dyn.N;
    if (m_intervals < 1 || nev == 0) return out;

    // cum[r * nev + j]: arming status AT OR BEFORE row r
    std::vector<uint8_t> cum(static_cast<size_t>(m_intervals + 1) * nev);
    for (int32_t j = 0; j < nev; ++j) {
        bool arm = (armed0[j] != 0) || (G[j] < -TOL[j]);
        cum[j] = arm ? 1 : 0;
        for (int32_t r = 1; r <= m_intervals; ++r) {
            size_t idx = static_cast<size_t>(r) * nev + j;
            arm = arm || (G[idx] < -TOL[idx]);
            cum[idx] = arm ? 1 : 0;
        }
    }

    const auto& bl = BlasLapack::instance();
    std::vector<double> inc(n), z, dz, zm(N);

    for (int32_t i = 0; i < m_intervals; ++i) {
        int32_t l0 = lev[i];
        if (l0 >= Lb) continue;
        double dt = dyn.h * std::ldexp(1.0, -l0);
        const double* g0p = G + static_cast<size_t>(i) * nev;
        const double* g1p = G + static_cast<size_t>(i + 1) * nev;
        const double* d0p = D + static_cast<size_t>(i) * nev;
        const double* d1p = D + static_cast<size_t>(i + 1) * nev;
        const double* t0p = TOL + static_cast<size_t>(i) * nev;
        const uint8_t* arm_i = cum.data() + static_cast<size_t>(i) * nev;

        for (int32_t j = 0; j < nev; ++j) {
            if (!(d0p[j] > 0.0 && d1p[j] < 0.0)) continue;
            if (!arm_i[j] && supp_or_null && supp_or_null[j]) continue;
            double thr_j = arm_i[j] ? 0.0 : (UNARMED_THRESHOLD_FACTOR * t0p[j]);
            if (!(g0p[j] < thr_j && g1p[j] < thr_j)) continue;

            double g0 = g0p[j], g1 = g1p[j], d0 = d0p[j], d1 = d1p[j];
            double s = (g1 - g0 - d1 * dt) / (d0 - d1);
            if (!std::isfinite(s)) s = 0.0;
            s = std::clamp(s, 0.0, dt);
            double gt = g0 + d0 * s;
            if (2.0 * gt - std::max(g0, g1) < thr_j) continue;

            // Bisect exact derivative CevM[j]
            z.assign(Rz + static_cast<size_t>(i) * N, Rz + static_cast<size_t>(i + 1) * N);
            dz.assign(Rd + static_cast<size_t>(i) * N, Rd + static_cast<size_t>(i + 1) * N);
            std::vector<int32_t> path;
            double off = 0.0;
            const double* cevm_j = alg.CevM.row(j);
            for (int32_t l = l0 + 1; l <= Lb; ++l) {
                if (n > 0) bl.gemv(false, n, N, 1.0, dyn.E(l).ptr(), z.data(), 0.0, inc.data());
                for (int32_t c = 0; c < n; ++c) zm[c] = z[c] + inc[c];
                for (int32_t c = n; c < N; ++c) zm[c] = z[c];
                if (dot_n(N, cevm_j, zm.data()) > 0.0) {
                    z.swap(zm);
                    for (int32_t c = 0; c < n; ++c) dz[c] += inc[c];
                    path.push_back(l);
                    off += dyn.h * std::ldexp(1.0, -l);
                }
            }
            double gmax = dot_n(N, alg.Cev.row(j), z.data());
            if (gmax >= thr_j && (gmax > 0.0 || thr_j > 0.0)) {
                out.found = true;
                out.interval_idx = i + 1;
                out.path = std::move(path);
                out.z_star = std::move(z);
                out.dz_star = std::move(dz);
                out.cap = off;
                return out;
            }
        }
    }
    return out;
}

void unresolved_contacts(
    const Alg& alg, const EventCrossing& crossing,
    const double* start_z, double limit,
    std::vector<int32_t>& out_indices, const std::vector<double>* state_scale, const PairOperator* generator) {
    out_indices.clear();
    const int32_t nev = alg.Cev.rows;
    const int32_t n = alg.A.rows;
    const int32_t N = alg.M_top.cols;
    if (nev == 0) return;

    bool any = false;
    for (uint8_t c : crossing.crossed) {
        if (c) { any = true; break; }
    }
    if (!any) return;

    std::vector<double> f_top, f2_top(n, 0.0);
    if (generator && !crossing.field_z.empty()) {
        // a stiff configuration on tables from the exact stamps: its Lie fields on the pair state of the crossing (on the
        // binary64 state, its rounding along the fast modes, carried through the stiff generator, decides the curvature's
        // sign; python: events.unresolved_contacts)
        PairState f(N), f2(N);
        pair_apply(*generator, n, N, crossing.field_z.hi.data(), crossing.field_z.lo.data(), f.hi.data(), f.lo.data());
        pair_apply(*generator, n, N, f.hi.data(), f.lo.data(), f2.hi.data(), f2.lo.data());
        f_top.assign(f.hi.begin(), f.hi.begin() + n);
        f2_top.assign(f2.hi.begin(), f2.hi.begin() + n);
    } else {
        compute_f_top(alg, crossing.z.data(), f_top);
        if (n > 0) {
            BlasLapack::instance().gemv(false, n, n, 1.0, alg.A.ptr(), f_top.data(), 0.0, f2_top.data());
        }
    }

    const auto& bl = BlasLapack::instance();
    for (int32_t i = 0; i < nev; ++i) {
        if (!crossing.crossed[i]) continue;
        const double* row = alg.Cev.row(i);
        const double* arow = alg.Cabs.row(i);
        double g = dot_n(N, row, crossing.z.data());
        // roundoff of g: per state component the larger of |start| + |z - start| and the run's state scale (the
        // magnitude its propagation error comes from; an interval starting at the contact has |start| ~ 0 there)
        double scale = 0.0;
        const int32_t ns = state_scale ? static_cast<int32_t>(state_scale->size()) : 0;
        for (int32_t j = 0; j < N; ++j) {
            double mg = std::abs(start_z[j]) + std::abs(crossing.z[j] - start_z[j]);
            if (j < ns) mg = std::max(mg, (*state_scale)[j]);
            scale += arow[j] * mg;
        }
        double uncertainty = 8.0 * MACHINE_EPSILON * scale;
        if (g > uncertainty) continue;

        double slope = dot_n(n, row, f_top.data());
        double curvature = dot_n(n, row, f2_top.data());
        if (curvature >= 0.0) continue;
        if (slope <= 0.0) {
            if (g - 0.5 * slope * (slope / curvature) <= uncertainty) out_indices.push_back(i);
            continue;
        }
        double turn = -slope / curvature;
        if (turn * 2.0 > limit || g + 0.5 * slope * turn > 4.0 * uncertainty) continue;

        double lo = 0.0, hi = 2.0 * turn;
        auto eval_inc = [&](double dt, std::vector<double>& ztmp) {
            auto E_top = expm_e_top(alg.M, n, dt, 0, TAYLOR_NORM_LIMIT, true);
            ztmp.resize(N);
            std::memcpy(ztmp.data(), crossing.z.data(), static_cast<size_t>(N) * sizeof(double));
            if (n > 0) {
                std::vector<double> inc(n);
                bl.gemv(false, n, N, 1.0, E_top[0].ptr(), crossing.z.data(), 0.0, inc.data());
                for (int32_t j = 0; j < n; ++j) ztmp[j] += inc[j];
            }
        };

        std::vector<double> ztmp;
        eval_inc(hi, ztmp);
        if (dot_n(N, alg.CevM.row(i), ztmp.data()) > 0.0) continue;

        for (int iter = 0; iter < 12; ++iter) {
            double mid = 0.5 * (lo + hi);
            eval_inc(mid, ztmp);
            if (dot_n(N, alg.CevM.row(i), ztmp.data()) > 0.0) lo = mid;
            else hi = mid;
        }
        eval_inc(0.5 * (lo + hi), ztmp);
        double max_inc = 0.0;
        for (int32_t j = 0; j < n; ++j) max_inc += row[j] * (ztmp[j] - crossing.z[j]);
        if (g + max_inc <= uncertainty) out_indices.push_back(i);
    }
}

} // namespace pwlsim
