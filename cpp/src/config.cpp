#include "pwlsim/config.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace pwlsim {

namespace {

inline uint64_t double_bits(double v) noexcept {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(v));
    return b;
}

void build_guard_rows(const CompiledNet& net, Alg& a, const std::vector<TriggerDef>& triggers) {
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    const int32_t ncq = net.ncq;
    const int32_t n = net.n;
    const int32_t N = net.N;
    const int32_t ic_col = n + net.ic;

    std::vector<double> rows_flat;
    a.ev_kind.clear();
    a.ev_el.clear();
    std::vector<int32_t> sgn;

    auto push_row = [&](const double* r, int32_t kind, int32_t el, int32_t sg) {
        size_t old_sz = rows_flat.size();
        rows_flat.resize(old_sz + static_cast<size_t>(N), 0.0);
        if (r) std::memcpy(rows_flat.data() + old_sz, r, static_cast<size_t>(N) * sizeof(double));
        a.ev_kind.push_back(kind);
        a.ev_el.push_back(el);
        sgn.push_back(sg);
    };

    std::vector<double> tmp(static_cast<size_t>(N), 0.0);
    for (int32_t j = 0; j < nd; ++j) {
        if (a.key[nsw + j]) {
            if (net.d_xq[j] >= 0) {
                std::fill(tmp.begin(), tmp.end(), 0.0);
                tmp[net.d_xq[j]] = -1.0;
                push_row(tmp.data(), EV_QOFF, j, 0);
                const double* ydi = a.Ydi.row(j);
                for (int32_t c = 0; c < N; ++c) tmp[c] = -ydi[c];
                push_row(tmp.data(), EV_IRR, j, 0);
            } else {
                const double* ydi = a.Ydi.row(j);
                for (int32_t c = 0; c < N; ++c) tmp[c] = -ydi[c];
                push_row(tmp.data(), EV_DOFF, j, 0);
            }
        } else {
            push_row(a.Ydv.row(j), EV_DON, j, 0);
        }
    }

    for (int32_t c = 0; c < ncq; ++c) {
        int32_t s = a.key[nsw + nd + c];
        int32_t K = static_cast<int32_t>(net.cq_els[c].q.size());
        int32_t x_idx = net.cq_els[c].x_idx;
        if (s < K - 2) {
            std::fill(tmp.begin(), tmp.end(), 0.0);
            tmp[x_idx] = 1.0;
            tmp[ic_col] = -net.cq_els[c].q[s + 1];
            push_row(tmp.data(), EV_CQUP, c, 0);
        }
        if (s > 0) {
            std::fill(tmp.begin(), tmp.end(), 0.0);
            tmp[x_idx] = -1.0;
            tmp[ic_col] = net.cq_els[c].q[s];
            push_row(tmp.data(), EV_CQDN, c, 0);
        }
    }

    if (!net.seg.empty()) {
        std::vector<ModeGuard> guards;
        mode_guard_rows(net, a.key, a.M_top, a.seg_u, guards);
        for (const auto& g : guards) push_row(g.row.data(), g.kind, g.el, g.sign);
    }

    const auto& bl = BlasLapack::instance();
    for (int32_t t = 0; t < static_cast<int32_t>(triggers.size()); ++t) {
        const auto& trg = triggers[t];
        std::fill(tmp.begin(), tmp.end(), 0.0);
        if (net.n_out > 0 && !trg.coef.empty()) {
            bl.gemv(true, net.n_out, N, 1.0, a.Y.ptr(), trg.coef.data(), 0.0, tmp.data());
        }
        tmp[ic_col] += trg.cnst;
        if (trg.direction >= 0) {
            push_row(tmp.data(), EV_TRIG, t, 1);
        }
        if (trg.direction <= 0) {
            std::vector<double> neg(static_cast<size_t>(N));
            for (int32_t c = 0; c < N; ++c) neg[c] = -tmp[c];
            push_row(neg.data(), EV_TRIG, t, -1);
        }
    }

    const int32_t n_ev = static_cast<int32_t>(a.ev_kind.size());
    a.ev_id.resize(n_ev);
    a.ev_sk.resize(n_ev);
    a.ev_row.clear();
    for (int32_t i = 0; i < n_ev; ++i) {
        EventId eid{a.ev_kind[i], a.ev_el[i], sgn[i]};
        a.ev_id[i] = eid;
        a.ev_sk[i] = event_scale_kind(a.ev_kind[i]);
        a.ev_row[eid] = i;
    }

    a.Cev.resize(n_ev, N);
    if (!rows_flat.empty()) {
        std::memcpy(a.Cev.ptr(), rows_flat.data(), rows_flat.size() * sizeof(double));
    }
    a.Cabs.resize(n_ev, N);
    for (size_t i = 0; i < a.Cev.size(); ++i) a.Cabs.data[i] = std::abs(a.Cev.data[i]);

    // CevM = Cev @ M = Cev[:, :n] @ M_top  (since bottom N-n rows of M are zero!)
    a.CevM.assign_zeros(n_ev, N);
    if (n_ev > 0 && n > 0 && N > 0) {
        // Note Cev has row stride N; pass lda = N for Cev's left (n_ev x n) subblock!
        bl.gemm(false, false, n_ev, N, n, 1.0, a.Cev.ptr(), N, a.M_top.ptr(), N, 0.0, a.CevM.ptr(), N);
    }

    a.ev_irows.clear();
    a.ev_iel.clear();
    a.ev_vrows.clear();
    a.ev_vel.clear();
    for (int32_t i = 0; i < n_ev; ++i) {
        int32_t k = a.ev_kind[i];
        int32_t el = a.ev_el[i];
        if ((k == EV_DOFF || k == EV_IRR) && net.d_ni[el]) {
            a.ev_irows.push_back(i);
            a.ev_iel.push_back(el);
        } else if (k == EV_DON && net.d_ni[el]) {
            a.ev_vrows.push_back(i);
            a.ev_vel.push_back(el);
        }
    }
}

void fill_chunk_powers_top(const BlasLapack& bl, int32_t n_top, int32_t N,
                           const Matrix& E0_xx, const double* E0_top,
                           std::vector<double>& data, int32_t start, int32_t end) {
    const size_t blk_sz = static_cast<size_t>(n_top) * static_cast<size_t>(N);
    for (int32_t k = start; k < end; ++k) {
        const double* prev = data.data() + static_cast<size_t>(k - 1) * blk_sz;
        double* cur = data.data() + static_cast<size_t>(k) * blk_sz;
        for (size_t i = 0; i < blk_sz; ++i) {
            cur[i] = prev[i] + E0_top[i];
        }
        if (n_top > 0 && N > 0) {
            bl.gemm(false, false, n_top, N, n_top, 1.0, E0_xx.ptr(), n_top, prev, N, 1.0, cur, N);
        }
    }
}

} // namespace

// ============================================================================
// Alg Lazy Properties
// ============================================================================
void Alg::ensure_eigvals() const {
    std::lock_guard<std::mutex> lk(eig_mtx);
    if (has_eig) return;
    const int32_t n = A.rows;
    eig_rho = 0.0;
    eig_omega_max = 0.0;
    eig_decay_max = 0.0;
    if (n > 0) {
        if (BlasLapack::instance().eigvals(A, eig_A)) {
            for (const auto& lm : eig_A) {
                double a = std::abs(lm);
                double w = std::abs(lm.imag());
                double dec = -lm.real();
                if (a > eig_rho) eig_rho = a;
                if (w > eig_omega_max) eig_omega_max = w;
                if (dec > eig_decay_max) eig_decay_max = dec;
            }
        }
    }
    has_eig = true;
}

const BalancedFlow& Alg::get_balanced_flow() const {
    std::lock_guard<std::mutex> lk(bf_mtx);
    if (!has_bf) {
        bf = balanced_flow(M);
        has_bf = true;
    }
    return bf;
}

// ============================================================================
// Dyn Methods
// ============================================================================
int32_t dyn_matrix_levels(double norm1_h, int32_t L, int32_t n, int32_t N) noexcept {
    if (static_cast<int64_t>(n) * N < JET_MIN_NN) return L;
    int32_t s = (norm1_h <= TAYLOR_NORM_LIMIT)
                    ? 0
                    : static_cast<int32_t>(std::ceil(std::log2(norm1_h / TAYLOR_NORM_LIMIT)));
    return std::min(L, s + 2);
}

ManifoldMap manifold_map(const NormCons& cons, int32_t n, int32_t m) {
    ManifoldMap mp;
    if (!cons.valid || cons.x.rows == 0) return mp;
    const int32_t k = cons.x.rows;
    const int32_t N = n + m;
    mp.K.resize(k, N);
    for (int32_t i = 0; i < k; ++i) {
        double* kr = mp.K.row(i);
        if (n > 0) std::memcpy(kr, cons.x.row(i), static_cast<size_t>(n) * sizeof(double));
        if (m > 0) std::memcpy(kr + n, cons.u.row(i), static_cast<size_t>(m) * sizeof(double));
    }
    mp.P = cons.P;
    mp.valid = true;
    return mp;
}

void Dyn::ensure_fine() const {
    if (fine_ready.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(fine_mtx);
    if (fine_ready.load(std::memory_order_relaxed)) return;
    timers::Scoped tm_f(timers::DYN_FINE);
    if (L > Lm) {
        // the dyadic chain of the full grid from its Taylor level L, doubled down to level Lm + 1 (the levels finer
        // than the eager ones)
        auto full = expm_e_top(M_src, n, h, L, TAYLOR_NORM_LIMIT, use_blocks, Lm + 1);
        size_t nb = 0;
        for (int32_t l = Lm + 1; l <= L; ++l) {
            E_top[static_cast<size_t>(l)] = std::move(full[static_cast<size_t>(l)]);
            project_top(E_top[static_cast<size_t>(l)], proj, n, 0.0, 1.0);
            nb += E_top[static_cast<size_t>(l)].nbytes();
        }
        fine_bytes = nb;
        charge(static_cast<int64_t>(nb));
    }
    fine_ready.store(true, std::memory_order_release);
}

std::shared_ptr<const PowerBlock> Dyn::get_powers(int32_t kc) const {
    std::lock_guard<std::mutex> lk(p_mtx);
    if (kc > power_width) {
        power_width = std::max(kc, 2 * power_width);
    }
    int32_t target = std::min(kc, power_width);
    if (p_blk && p_blk->used >= target) {
        return p_blk;
    }
    timers::Scoped tm_p(timers::DYN_POWERS);
    int32_t old_used = p_blk ? p_blk->used : 0;
    int32_t cap =std::min(power_width, std::max(target, (p_blk ? 2 * p_blk->used : 1)));
    auto next = std::make_shared<PowerBlock>();
    next->width = power_width;
    next->used = target;
    next->n_top = n;
    next->N = N;
    const size_t blk_sz = static_cast<size_t>(n) * static_cast<size_t>(N);
    next->data.resize(static_cast<size_t>(cap) * blk_sz);
    if (old_used > 0 && blk_sz > 0) {
        std::memcpy(next->data.data(), p_blk->data.data(), static_cast<size_t>(old_used) * blk_sz * sizeof(double));
    } else if (blk_sz > 0) {
        std::memcpy(next->data.data(), E_top[0].ptr(), blk_sz * sizeof(double));
        old_used = 1;
    }
    if (target > old_used) {
        fill_chunk_powers_top(BlasLapack::instance(), n, N, E0_xx, E_top[0].ptr(),
                              next->data, old_used, target);
    }
    const int64_t grew = static_cast<int64_t>(next->data.size()) - (p_blk ? static_cast<int64_t>(p_blk->data.size()) : 0);
    p_blk = next;
    if (grew != 0) charge(grew * static_cast<int64_t>(sizeof(double)));
    return p_blk;
}

const double* Dyn::scan_eabs_get() const {
    if (scan_eabs.empty() && n > 0 && N > 0) {
        ensure_fine();
        const size_t sz = static_cast<size_t>(n) * static_cast<size_t>(N);
        std::vector<double> e(sz, 0.0);
        for (int32_t l = 1; l <= L; ++l) {
            const double* src = E(l).ptr();
            for (size_t i = 0; i < sz; ++i) e[i] = std::max(e[i], std::abs(src[i]));
        }
        // rho[l][k] >= max_m |E_l[k,m]| / Emax[k,m]: |E_l| <= diag(rho_l) Emax elementwise (per-level bound)
        std::vector<double> rho(static_cast<size_t>(L + 1) * n, 0.0);
        for (int32_t l = 1; l <= L; ++l) {
            const double* src = E(l).ptr();
            for (int32_t k = 0; k < n; ++k) {
                double r = 0.0;
                for (int32_t m = 0; m < N; ++m) {
                    const size_t i = static_cast<size_t>(k) * N + m;
                    if (e[i] > 0.0) r = std::max(r, std::abs(src[i]) / e[i]);
                }
                rho[static_cast<size_t>(l) * n + k] = std::min(1.0, r * (1.0 + 0x1p-50));
            }
        }
        // sigma[l][k] = max_{l <= l' <= L} rho[l'][k]: one bound for all levels at or finer than l
        std::vector<double> sigma(rho.size(), 0.0);
        for (int32_t k = 0; k < n; ++k) {
            double mx = 0.0;
            for (int32_t l = L; l >= 1; --l) {
                mx = std::max(mx, rho[static_cast<size_t>(l) * n + k]);
                sigma[static_cast<size_t>(l) * n + k] = mx;
            }
        }
        scan_eabs = std::move(e);
        scan_rho = std::move(rho);
        scan_sigma = std::move(sigma);
        const size_t add = sz * sizeof(double) + 2 * scan_rho.size() * sizeof(double);
        scan_bytes += add;
        charge(static_cast<int64_t>(add));
    }
    return scan_eabs.data();
}

const Matrix& Dyn::doubled(int32_t i) const {
    std::lock_guard<std::mutex> lk(doubled_mtx);
    if (doubled_levels.empty()) doubled_levels.push_back(E_top[0]);
    const auto& bl = BlasLapack::instance();
    while (static_cast<int32_t>(doubled_levels.size()) <= i) {
        // e^{2X} - I = 2 (e^X - I) + (e^X - I)^2 on the top rows: E_2 = 2 E + E_xx E
        const Matrix& f = doubled_levels.back();
        Matrix e(n, N);
        for (size_t q = 0; q < e.size(); ++q) e.data[q] = 2.0 * f.data[q];
        if (n > 0 && N > 0) bl.gemm(false, false, n, N, n, 1.0, f.ptr(), N, f.ptr(), N, 1.0, e.ptr(), N);
        project_top(e, proj, n, 0.0, 1.0);
        charge(static_cast<int64_t>(e.nbytes()));
        doubled_levels.push_back(std::move(e));
    }
    return doubled_levels[static_cast<size_t>(i)];
}

std::shared_ptr<const Dyn> Dyn::stride(int32_t j, double table_error) const {
    std::lock_guard<std::mutex> lk(stride_mtx);
    if (static_cast<int32_t>(strides.size()) > j && strides[static_cast<size_t>(j)])
        return strides[static_cast<size_t>(j)];
    timers::Scoped tm_s(timers::DYN_STRIDE);
    auto s = std::make_shared<Dyn>();
    s->n = n;
    s->N = N;
    s->h = std::ldexp(h, j);
    s->L = L + j;
    s->Lm = Lm + j;
    s->normM = normM;
    s->rho = rho;
    s->use_blocks = use_blocks;
    const double nrmh = normM * s->h;
    s->jc = (nrmh <= 0.5) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrmh / 0.5)));
    s->error = MACHINE_EPSILON + table_error;
    s->M_src = M_src;
    s->proj = proj;
    // levels j .. L + j are this propagator's levels 0 .. L (the same steps, read through parent); the coarser ones
    // its doubled tables
    s->parent = this;
    s->shift = j;
    s->E_top.resize(static_cast<size_t>(j));
    for (int32_t l = j - 1; l >= 0; --l) s->E_top[static_cast<size_t>(l)] = doubled(j - l);
    s->fine_ready.store(true, std::memory_order_relaxed);
    s->E0_xx.resize(n, n);
    for (int32_t i = 0; i < n; ++i)
        std::memcpy(s->E0_xx.row(i), s->E_top[0].row(i), static_cast<size_t>(n) * sizeof(double));
    {
        std::lock_guard<std::mutex> lp(p_mtx);
        s->power_width = power_width;
    }
    size_t nb = s->E0_xx.nbytes() + s->M_src.nbytes() + s->proj.K.nbytes() + s->proj.P.nbytes();
    for (const auto& em : s->E_top) nb += em.nbytes();
    s->static_nbytes = nb;
    {
        std::lock_guard<std::mutex> ls(sink_mtx);
        s->sink = sink;
    }
    charge(static_cast<int64_t>(nb));
    if (static_cast<int32_t>(strides.size()) <= j) strides.resize(static_cast<size_t>(j) + 1);
    strides[static_cast<size_t>(j)] = s;
    return s;
}

int32_t Dyn::get_power_width() const {
    std::lock_guard<std::mutex> lk(p_mtx);
    return power_width;
}

std::shared_ptr<const std::vector<Matrix>> Dyn::get_first_integrals(const Matrix& M) const {
    std::lock_guard<std::mutex> lk(psi_mtx);
    if (!psi1_top && parent) {
        // a coarse grid: its levels shift .. L are the parent's levels 0 .. L - shift, the coarser ones doubled from
        // them with this grid's own levels (the recurrence of build_first_integrals_top)
        auto own = std::make_shared<std::vector<Matrix>>(static_cast<size_t>(L + 1));
        const auto inherited = parent->get_first_integrals(M);
        for (int32_t l = shift; l <= L; ++l)
            (*own)[static_cast<size_t>(l)] = (*inherited)[static_cast<size_t>(l - shift)];
        for (int32_t l = shift - 1; l >= 0; --l)
            (*own)[static_cast<size_t>(l)] = first_integral_doubled(E(l + 1), (*own)[static_cast<size_t>(l + 1)], n,
                                                                    std::ldexp(h, -(l + 1)));
        psi1_top = own;
        size_t add = 0;
        for (const auto& m : *psi1_top) add += m.nbytes();
        charge(static_cast<int64_t>(add));
    }
    if (!psi1_top) {
        ensure_fine();
        psi1_top = std::make_shared<std::vector<Matrix>>(
            build_first_integrals_top(M, n, h, E_top, proj.valid ? &proj : nullptr));
        size_t add = 0;
        for (const auto& m : *psi1_top) add += m.nbytes();
        charge(static_cast<int64_t>(add));
    }
    return psi1_top;
}

std::shared_ptr<const std::vector<Matrix>> Dyn::get_integral_offsets(const Matrix& M) const {
    std::lock_guard<std::mutex> lk(psi_mtx);
    if (!pst_top) {
        ensure_fine();
        auto vec = std::make_shared<std::vector<Matrix>>(static_cast<size_t>(L + 1));
        (*vec)[L] = pt_taylor_top(M, n, h * std::ldexp(1.0, -L));
        project_top((*vec)[L], proj, n, 0.0, h * std::ldexp(1.0, -L));
        const auto& bl = BlasLapack::instance();
        for (int32_t j = L - 1; j >= 0; --j) {
            double tj1 = h * std::ldexp(1.0, -(j + 1));
            const Matrix& next_pt = (*vec)[j + 1];
            const Matrix& next_E = E_top[j + 1];
            Matrix cur(n, N);
            if (n > 0 && N > 0) {
                for (size_t i = 0; i < cur.size(); ++i) {
                    cur.data[i] = 2.0 * next_pt.data[i] + tj1 * next_E.data[i];
                }
                bl.gemm(false, false, n, N, n, 1.0, next_E.ptr(), N, next_pt.ptr(), N, 1.0, cur.ptr(), N);
            }
            (*vec)[j] = std::move(cur);
        }
        pst_top = vec;
        size_t add = 0;
        for (const auto& m : *pst_top) add += m.nbytes();
        charge(static_cast<int64_t>(add));
    }
    return pst_top;
}

int32_t Dyn::chunk_limit(double h_base, int32_t chunk, int32_t chunk_max) const noexcept {
    if (h >= 0.25 * h_base) return chunk;
    if (N <= 0) return chunk;
    int32_t lim = static_cast<int32_t>(4.0e6 / (8.0 * static_cast<double>(N) * static_cast<double>(N)));
    return std::max(chunk, std::min(chunk_max, lim));
}

int32_t Dyn::bisection_levels(double tol_t) const noexcept {
    double ratio = (tol_t > 0.0) ? std::max(h / tol_t, 1.0) : 1.0;
    int32_t req = static_cast<int32_t>(std::ceil(std::log2(ratio)));
    return std::min(L, std::max(1, req));
}

size_t Dyn::resident_bytes() const {
    size_t nb = static_nbytes;
    {
        std::lock_guard<std::mutex> lk(p_mtx);
        if (p_blk) nb += p_blk->data.size() * sizeof(double);
    }
    {
        std::lock_guard<std::mutex> lk(psi_mtx);
        if (psi1_top) for (const auto& m : *psi1_top) nb += m.nbytes();
        if (pst_top) for (const auto& m : *pst_top) nb += m.nbytes();
    }
    {
        std::lock_guard<std::mutex> lk(scan_mtx);
        nb += scan_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(fine_mtx);
        nb += fine_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(stride_mtx);
        for (const auto& s : strides)
            if (s) nb += s->resident_bytes();
    }
    {
        std::lock_guard<std::mutex> lk(doubled_mtx);
        for (const auto& m : doubled_levels) nb += m.nbytes();
    }
    return nb;
}

size_t Dyn::logical_bytes() const {
    size_t nb = static_nbytes;
    {
        std::lock_guard<std::mutex> lk(p_mtx);
        nb += static_cast<size_t>(power_width) * static_cast<size_t>(n) * static_cast<size_t>(N) * sizeof(double);
    }
    {
        std::lock_guard<std::mutex> lk(psi_mtx);
        if (psi1_top) for (const auto& m : *psi1_top) nb += m.nbytes();
        if (pst_top) for (const auto& m : *pst_top) nb += m.nbytes();
    }
    {
        std::lock_guard<std::mutex> lk(fine_mtx);
        nb += fine_bytes;
    }
    return nb;
}

// ============================================================================
// ConfigurationCache
// ============================================================================
ConfigurationCache::ConfigurationCache(std::shared_ptr<const CompiledNet> net,
                                       std::vector<TriggerDef> triggers,
                                       CacheOptions opts)
    : net_(std::move(net)), triggers_(std::move(triggers)), opts_(opts) {}

std::shared_ptr<ConfigurationCache> ConfigurationCache::new_generation(
    std::shared_ptr<const CompiledNet> new_net,
    std::vector<TriggerDef> triggers,
    CacheOptions opts) const {
    auto next = std::make_shared<ConfigurationCache>(std::move(new_net), std::move(triggers), opts);
    if (net_ && next->net_ && net_->g_fingerprint == next->net_->g_fingerprint && net_->dim == next->net_->dim) {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        next->factors_ = factors_;
        next->lu_bytes_ = lu_bytes_;
        next->structure_bytes_ = structure_bytes_;
    }
    return next;
}

void ConfigurationCache::update_triggers(std::vector<TriggerDef> triggers) {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    triggers_ = std::move(triggers);
    // Guard rows Cev depend on triggers: invalidate Alg & Dyn & singular cache, keep factors!
    sing_lru_.clear();
    sing_map_.clear();
    singular_bytes_ = 0;
    by_key_.clear();
    configurations_.clear();
    alg_bytes_ = 0;
    detach_dyns_locked();
    dyn_lru_.clear();
    dyn_map_.clear();
    active_bytes_ = 0;
    alg_dyn_builds_.clear();
    fields_.clear();
    rows_.clear();
    counters_.trigger_clears.fetch_add(1, std::memory_order_relaxed);   // cache_stats()['trigger_clears']
}

void ConfigurationCache::update_options(const CacheOptions& opts) {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    bool clear_dyn = (opts.h_base != opts_.h_base || opts.n_osc != opts_.n_osc ||
                      opts.levels != opts_.levels || opts.use_blocks != opts_.use_blocks);
    bool clear_red = (opts.reduce != opts_.reduce);
    opts_ = opts;
    if (clear_red) {
        sing_lru_.clear();
        sing_map_.clear();
        singular_bytes_ = 0;
    }
    if (clear_dyn) {
        detach_dyns_locked();
        dyn_lru_.clear();
        dyn_map_.clear();
        active_bytes_ = 0;
    }
}

void ConfigurationCache::clear_locked() {
    factors_.clear();
    lu_bytes_ = 0;
    structure_bytes_ = 0;
    elem_lru_.clear();
    elem_map_.clear();
    elementary_bytes_ = 0;
    by_key_.clear();
    sing_lru_.clear();
    sing_map_.clear();
    singular_bytes_ = 0;
    configurations_.clear();
    alg_bytes_ = 0;
    detach_dyns_locked();
    dyn_lru_.clear();
    dyn_map_.clear();
    active_bytes_ = 0;
    alg_dyn_builds_.clear();
    fields_.clear();
    rows_.clear();
}

void ConfigurationCache::clear() {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    clear_locked();
    counters_.clears.fetch_add(1, std::memory_order_relaxed);           // cache_stats()['clears']
}

void ConfigurationCache::trim() {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    size_t budget = static_cast<size_t>(std::max(0.0, opts_.alg_mb * 1048576.0));
    limit_algebraic_locked(budget);
    if (alg_bytes_ > budget) {
        clear_locked();
        counters_.trims.fetch_add(1, std::memory_order_relaxed);
    }
}

ConfigurationCache::StatsSnapshot ConfigurationCache::stats_snapshot() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    StatsSnapshot s;
    s.configs = configurations_.size();
    s.dyn_count = dyn_map_.size();
    s.factor_count = factors_.size();
    for (const auto& [fk, ent] : factors_) {
        (void)fk;
        if (ent.has_lu && ent.lu.valid) ++s.lu_count;
        if (ent.has_red) ++s.struct_count;
    }
    s.elem_count = elem_map_.size();
    s.alg_bytes = alg_bytes_;
    s.active_bytes = active_bytes_;
    s.lu_bytes = lu_bytes_;
    s.structure_bytes = structure_bytes_;
    s.elementary_bytes = elementary_bytes_;
    s.singular_bytes = singular_bytes_;
    s.cache_mb = opts_.cache_mb;
    s.alg_mb = opts_.alg_mb;
    s.dyn_evicted = counters_.dyn_evicted.load(std::memory_order_relaxed);
    s.dyn_rebuilt = counters_.dyn_rebuilt.load(std::memory_order_relaxed);
    s.trims = counters_.trims.load(std::memory_order_relaxed);
    s.clears = counters_.clears.load(std::memory_order_relaxed);
    s.trigger_clears = counters_.trigger_clears.load(std::memory_order_relaxed);
    s.configs_built = counters_.configs_built.load(std::memory_order_relaxed);
    s.elementary_hits = counters_.elementary_hits.load(std::memory_order_relaxed);
    s.elementary_misses = counters_.elementary_misses.load(std::memory_order_relaxed);
    s.elementary_evicted = counters_.elementary_evicted.load(std::memory_order_relaxed);
    return s;
}

void ConfigurationCache::clear_dyns() {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    detach_dyns_locked();
    dyn_lru_.clear();
    dyn_map_.clear();
    active_bytes_ = 0;
}

std::vector<std::shared_ptr<const Alg>> ConfigurationCache::retain_configurations() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return configurations_;
}

size_t ConfigurationCache::config_count() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return configurations_.size();
}

size_t ConfigurationCache::alg_count() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return by_key_.size();
}

size_t ConfigurationCache::dyn_count() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return dyn_map_.size();
}

size_t ConfigurationCache::factor_count() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return factors_.size();
}

FactorEntry& ConfigurationCache::get_or_build_lu_locked(const ConfigKey& fkey, const Matrix& G) {
    auto& ent = factors_[fkey];
    if (!ent.has_lu) {
        ent.lu = factorize_lu(G);
        ent.has_lu = true;
        ent.lu_singular = !ent.lu.valid;
        if (ent.lu.valid) {
            ent.lu_bytes = ent.lu.colLU.size() * sizeof(double) +
                           ent.lu.ipiv.size() * sizeof(int64_t) +
                           (ent.lu.dr.size() + ent.lu.dc.size()) * sizeof(double) +
                           ent.lu.G2.nbytes();
            lu_bytes_ += ent.lu_bytes;
        }
    }
    return ent;
}

const ReduceStruct& ConfigurationCache::get_or_build_struct_locked(
    const ConfigKey& fkey, const Matrix& G, const ConfigKey& key) {
    auto& ent = factors_[fkey];
    if (!ent.has_red) {
        ent.red = compute_reduce_struct(*net_, G, key);
        ent.has_red = true;
        ent.struct_bytes = ent.red.nbytes();
        structure_bytes_ += ent.struct_bytes;
    }
    return ent.red;
}

void ConfigurationCache::trim_elementary_locked(size_t budget) {
    while (!elem_lru_.empty() && elementary_bytes_ + alg_bytes_ > budget) {
        auto it = elem_lru_.begin();
        size_t sz = it->second.second;
        elem_map_.erase(it->first);
        elem_lru_.erase(it);
        elementary_bytes_ -= sz;
        counters_.elementary_evicted.fetch_add(1, std::memory_order_relaxed);
    }
}

void ConfigurationCache::limit_algebraic_locked(size_t budget) {
    size_t used_meta = lu_bytes_ + structure_bytes_;
    size_t allowance = (budget > used_meta) ? (budget - used_meta) : 0;
    while (!sing_lru_.empty() && alg_bytes_ + singular_bytes_ > allowance) {
        auto it = sing_lru_.begin();
        size_t sz = it->second.second;
        sing_map_.erase(it->first);
        sing_lru_.erase(it);
        singular_bytes_ -= sz;
    }
    size_t elem_budget = (allowance > singular_bytes_) ? (allowance - singular_bytes_) : 0;
    trim_elementary_locked(elem_budget);
}

void ConfigurationCache::evict_dyn_locked(const DynKey* keep_key) {
    size_t budget = static_cast<size_t>(std::max(0.0, opts_.cache_mb * 1048576.0));
    // resident accounting: bytes charged at insertion plus the tables the cached Dyns built since
    auto collect = [&]() {
        const int64_t g = dyn_grown_->exchange(0, std::memory_order_relaxed);
        const int64_t a = static_cast<int64_t>(active_bytes_) + g;
        active_bytes_ = static_cast<size_t>(std::max<int64_t>(a, 0));
    };
    collect();
    while (active_bytes_ > budget && dyn_lru_.size() > 1) {
        auto it = dyn_lru_.begin();
        if (keep_key && it->first == *keep_key) {
            dyn_lru_.splice(dyn_lru_.end(), dyn_lru_, it);
            continue;
        }
        const std::shared_ptr<Dyn>& dv = it->second.first;
        {
            std::lock_guard<std::mutex> lk(dv->sink_mtx);
            dv->sink.reset();
        }
        const size_t nb = dv->resident_bytes();
        dyn_map_.erase(it->first);
        dyn_lru_.erase(it);
        active_bytes_ = (active_bytes_ > nb) ? (active_bytes_ - nb) : 0;
        collect();
        counters_.dyn_evicted.fetch_add(1, std::memory_order_relaxed);
    }
}

void ConfigurationCache::detach_dyns_locked() {
    for (auto& ent : dyn_lru_) {
        std::lock_guard<std::mutex> lk(ent.second.first->sink_mtx);
        ent.second.first->sink.reset();
    }
    dyn_grown_->store(0, std::memory_order_relaxed);
}

std::vector<Matrix> ConfigurationCache::levels_locked(const Matrix& M, const Matrix& M_top, double h, int32_t levels) {
    size_t budget = static_cast<size_t>(std::max(0.0, opts_.alg_mb * 1048576.0));
    limit_algebraic_locked(budget);
    size_t est_sz = static_cast<size_t>(levels + 1) * static_cast<size_t>(net_->n) *
                    static_cast<size_t>(net_->N) * sizeof(double) + M_top.nbytes();
    size_t fixed_used = alg_bytes_ + lu_bytes_ + structure_bytes_ + singular_bytes_;
    if (fixed_used + est_sz > budget) {
        counters_.elementary_misses.fetch_add(1, std::memory_order_relaxed);
        return expm_e_top(M, net_->n, h, levels, TAYLOR_NORM_LIMIT, opts_.use_blocks);
    }
    ElemKey ek{net_->n, net_->N, double_bits(h), levels, M_top.data};
    auto it = elem_map_.find(ek);
    if (it != elem_map_.end()) {
        elem_lru_.splice(elem_lru_.end(), elem_lru_, it->second);
        counters_.elementary_hits.fetch_add(1, std::memory_order_relaxed);
        return it->second->second.first; // value copy of vector<Matrix>
    }
    counters_.elementary_misses.fetch_add(1, std::memory_order_relaxed);
    auto E = expm_e_top(M, net_->n, h, levels, TAYLOR_NORM_LIMIT, opts_.use_blocks);
    size_t actual_sz = M_top.nbytes();
    for (const auto& mat : E) actual_sz += mat.nbytes();
    if (fixed_used + actual_sz > budget) {
        return E;
    }
    size_t remain = (budget > actual_sz + lu_bytes_ + structure_bytes_ + singular_bytes_)
                        ? (budget - actual_sz - lu_bytes_ - structure_bytes_ - singular_bytes_)
                        : 0;
    trim_elementary_locked(remain);
    elem_lru_.push_back({ek, {E, actual_sz}});
    auto lit = std::prev(elem_lru_.end());
    elem_map_[lit->first] = lit;
    elementary_bytes_ += actual_sz;
    return E;
}

void ConfigurationCache::assemble_locked(const ConfigKey& key, Matrix& G, Matrix& rhs_all) const {
    const CompiledNet& net = *net_;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    const int32_t ncq = net.ncq;
    const int32_t n = net.n;
    const int32_t m = net.m;
    const int32_t N = net.N;
    const int32_t dim = net.dim;

    G = net.G0;
    Matrix Sx = net.Sx0;
    Matrix Su = net.Su0;
    for (int32_t j = 0; j < nsw + nd; ++j) {
        int32_t st = key[j];
        int32_t r = net.sw_rows[j];
        const double* tpl = net.sw_tpl.row(j * 2 + st);
        std::memcpy(G.row(r), tpl, static_cast<size_t>(dim) * sizeof(double));
        Su(r, net.ic) = net.sw_rhs[j * 2 + st];
    }
    for (int32_t c = 0; c < ncq; ++c) {
        int32_t s = key[nsw + nd + c];
        double Cs = net.cq_els[c].C[s];
        int32_t r = net.cq_els[c].row;
        Sx(r, net.cq_els[c].x_idx) = 1.0 / Cs;
        Su(r, net.ic) = net.cq_els[c].v[s] - net.cq_els[c].q[s] / Cs;
    }

    // Combined RHS [Sx, Su, Evf] -> (dim x (N + nd))
    rhs_all.assign_zeros(dim, N + nd);
    for (int32_t i = 0; i < dim; ++i) {
        double* rp = rhs_all.row(i);
        if (n > 0) std::memcpy(rp, Sx.row(i), static_cast<size_t>(n) * sizeof(double));
        if (m > 0) std::memcpy(rp + n, Su.row(i), static_cast<size_t>(m) * sizeof(double));
    }
    for (int32_t j = 0; j < nd; ++j) {
        int32_t st = key[nsw + j];
        int32_t r = net.sw_rows[nsw + j];
        rhs_all(r, N + j) = net.sw_def[static_cast<size_t>(nsw + j) * 2 + st];
    }

}


std::shared_ptr<const Alg> ConfigurationCache::build_alg_locked(const ConfigKey& key, int32_t uid) {
    timers::Scoped tm_(timers::ALG_BUILD);
    const CompiledNet& net = *net_;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    const int32_t n = net.n;
    const int32_t N = net.N;
    const int32_t dim = net.dim;

    Matrix G, rhs_all;
    assemble_locked(key, G, rhs_all);

    ConfigKey fkey;
    fkey.vals.assign(key.vals.begin(), key.vals.begin() + (nsw + nd));

    Matrix W_all;
    double rcond = 0.0;
    bool solved = false;
    FactorEntry* f_ent_p = nullptr;
    {
        timers::Scoped tm_lu(timers::ALG_LU);
        f_ent_p = &get_or_build_lu_locked(fkey, G);
    }
    FactorEntry& f_ent = *f_ent_p;
    if (f_ent.lu.valid) {
        timers::Scoped tm_so(timers::ALG_SOLVE);
        solved = solve_lu(f_ent.lu, rhs_all, W_all, rcond);
    }

    if (!solved) solved = certified_solve(net, key, G, rhs_all, W_all, rcond);
    RawCons raw_cons;
    if (!solved) {
        timers::Scoped tm_rd(timers::ALG_REDUCE);
        if (!opts_.reduce) {
            diagnose_singular(net, G, key);
        }
        const ReduceStruct& rstruct = get_or_build_struct_locked(fkey, G, key);
        Matrix rhs_base(dim, N);
        for (int32_t i = 0; i < dim; ++i) {
            std::memcpy(rhs_base.row(i), rhs_all.row(i), static_cast<size_t>(N) * sizeof(double));
        }
        Matrix G_red, rhs_red;
        reduce_configuration(net, G, rhs_base, key, rstruct, G_red, rhs_red, raw_cons);
        Matrix rhs_red_all(dim, N + nd, 0.0);
        for (int32_t i = 0; i < dim; ++i) {
            std::memcpy(rhs_red_all.row(i), rhs_red.row(i), static_cast<size_t>(N) * sizeof(double));
            std::memcpy(rhs_red_all.row(i) + N, rhs_all.row(i) + N, static_cast<size_t>(nd) * sizeof(double));
        }
        for (int32_t r : raw_cons.replaced) {
            std::fill_n(rhs_red_all.row(r) + N, nd, 0.0);
        }
        if (!try_solve(G_red, rhs_red_all, W_all, rcond)) {
            diagnose_singular(net, G_red, key);
        }
    }

    Matrix W(dim, N), Wvf(dim, nd);
    for (int32_t i = 0; i < dim; ++i) {
        const double* wp = W_all.row(i);
        if (N > 0) std::memcpy(W.row(i), wp, static_cast<size_t>(N) * sizeof(double));
        if (nd > 0) std::memcpy(Wvf.row(i), wp + N, static_cast<size_t>(nd) * sizeof(double));
    }

    auto alg = std::make_shared<Alg>();
    alg->key = key;
    alg->id = uid;
    alg->rcond = rcond;
    timers::Scoped tm_ss(timers::ALG_SSR);
    alg->cons = normalize_constraints(net, key, raw_cons);
    state_space_rows(net, key, W, Wvf, alg->cons,
                     alg->M, alg->A, alg->Y, alg->Ydi, alg->Ydv,
                     alg->Ydi_abs, alg->Ydv_abs, alg->d_sens, &alg->d_self, &alg->seg_u);

    alg->M_top.resize(n, N);
    if (n > 0 && N > 0) {
        std::memcpy(alg->M_top.ptr(), alg->M.ptr(), static_cast<size_t>(n) * N * sizeof(double));
    }
    {
        timers::Scoped tm_gr(timers::ALG_GUARD);
        build_guard_rows(net, *alg, triggers_);
    }

    alg->nbytes = alg->M.nbytes() + alg->A.nbytes() + alg->Y.nbytes() +
                  alg->Ydi.nbytes() + alg->Ydv.nbytes() +
                  alg->Ydi_abs.nbytes() + alg->Ydv_abs.nbytes() +
                  alg->Cev.nbytes() + alg->Cabs.nbytes() + alg->CevM.nbytes() +
                  alg->cons.nbytes() + alg->d_sens.size() * sizeof(double) + alg->d_self.size() * sizeof(double) +
                  alg->seg_u.nbytes();
    return alg;
}

std::shared_ptr<const Alg> ConfigurationCache::lookup(const ConfigKey& key) {
    return lookup_impl(key, SingularPolicy::Raise);
}

std::shared_ptr<const Alg> ConfigurationCache::lookup_candidate(const ConfigKey& key) {
    return lookup_impl(key, SingularPolicy::ReturnNull);
}

std::shared_ptr<const Alg> ConfigurationCache::lookup_impl(const ConfigKey& key, SingularPolicy policy) {
    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        auto it = by_key_.find(key);
        if (it != by_key_.end()) return it->second;
    }

    std::unique_lock<std::shared_mutex> lk(mtx_);
    auto it = by_key_.find(key);
    if (it != by_key_.end()) return it->second;

    size_t budget = static_cast<size_t>(std::max(0.0, opts_.alg_mb * 1048576.0));
    SingKey sk{key, opts_.reduce};
    auto sit = sing_map_.find(sk);
    if (sit != sing_map_.end()) {
        sing_lru_.splice(sing_lru_.end(), sing_lru_, sit->second);
        if (policy == SingularPolicy::ReturnNull) return nullptr;
        throw PwlException(PWL_ERR_SINGULAR, sit->second->second.first);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<const Alg> alg;
    if (next_uid_ == std::numeric_limits<int32_t>::max()) {
        throw PwlException(PWL_ERR_INTERNAL, "configuration numbers exhausted (2^31 configurations built)");
    }
    try {
        alg = build_alg_locked(key, next_uid_++);
    } catch (const PwlException& e) {
        if (e.info.status == PWL_ERR_SINGULAR) {
            size_t sz = 256 + 8 * key.size() + e.info.message.size();
            sing_lru_.push_back({sk, {e.info.message, sz}});
            auto lrit = std::prev(sing_lru_.end());
            sing_map_[lrit->first] = lrit;
            singular_bytes_ += sz;
            limit_algebraic_locked(budget);
            if (policy == SingularPolicy::ReturnNull) return nullptr;
        } else {
            limit_algebraic_locked(budget);
        }
        throw;
    } catch (...) {
        limit_algebraic_locked(budget);
        throw;
    }
    auto t1 = std::chrono::steady_clock::now();

    by_key_[key] = alg;
    configurations_.push_back(alg);
    alg_bytes_ += alg->nbytes;
    limit_algebraic_locked(budget);
    counters_.configs_built.fetch_add(1, std::memory_order_relaxed);
    counters_.n_alg.fetch_add(1, std::memory_order_relaxed);
    counters_.t_alg_ns.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
        std::memory_order_relaxed);
    return alg;
}

PreciseRows ConfigurationCache::precise_rows(const Alg& alg) {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    return precise_rows_locked(alg);
}

double ConfigurationCache::base_step(const Alg& alg) const {
    alg.ensure_eigvals();
    double h = opts_.h_base;
    constexpr double pi = 3.14159265358979323846;
    for (const auto& lm : alg.eig_A) {
        const double w = std::abs(lm.imag());
        if (w <= 0.0) continue;
        const double hc = pi / (opts_.n_osc * w);
        if (-lm.real() * hc < 30.0 && hc < h) h = hc;
    }
    return h;
}

namespace {

using cd = std::complex<double>;

// A cluster of decay_clusters: its fastest member's step, its members (indices into the diagonal of T), the Schur form
// with the members leading (column-major ts, qs) and the estimate of sep(T11, T22) (0: not separated)
struct DecayCluster {
    double hc = 0.0;
    std::vector<int32_t> members;
    std::vector<cd> ts, qs;
    double sep = 0.0;
};

// The clusters of the oscillatory modes that set the base step of state matrix A (python: config.decay_clusters), on
// the complex Schur form A_b = Q T Q^H of the balanced matrix A_b = D^-1 A D (zgees): every eigenvalue with Im > 0,
// step pi / (n_osc Im lambda) below h_base and -Re lambda times that step below 30 starts, fastest first, a cluster
// unless an earlier one holds it.  A cluster is the set of eigenvalues (Im > 0) whose invariant subspace is separated
// from the rest of the spectrum at the arithmetic's resolution: ztrsen's estimate sep of sep(T11, T22) above unit
// ||T||_F (unit = MODE_ROUNDING_UNIT n eps); while it is not, the eigenvalue (Im > 0, in no cluster) nearest to the
// cluster joins it; while the separated subspace's angle error eps ||T||_F / sep (LAPACK Users' Guide 4.8) exceeds unit,
// the nearest eigenvalue joins it if the joined subspace has a larger sep.  Ab: the balanced matrix.
bool decay_clusters(const Matrix& A, double h_base, double n_osc, std::vector<cd>& T, std::vector<double>& scale,
                    double& tnorm, double& unit, std::vector<DecayCluster>& clusters, Matrix& Ab) {
    const auto& bl = BlasLapack::instance();
    const int32_t n = A.rows;
    const size_t nn = static_cast<size_t>(n) * n;
    if (!bl.balance_scale(A, Ab, scale)) {
        Ab = A;
        scale.assign(static_cast<size_t>(n), 1.0);
    }
    T.assign(nn, cd(0.0, 0.0));
    std::vector<cd> Q(nn);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j) T[static_cast<size_t>(j) * n + i] = cd(Ab(i, j), 0.0);
    if (!bl.schur_complex(n, T.data(), Q.data())) return false;
    double ss = 0.0;
    for (const cd& c : T) ss += std::norm(c);
    tnorm = std::sqrt(ss);
    unit = MODE_ROUNDING_UNIT * n * MACHINE_EPSILON;
    constexpr double pi = 3.14159265358979323846;
    auto w = [&](int32_t i) { return T[static_cast<size_t>(i) * n + i]; };
    std::vector<int32_t> upper;
    std::vector<std::pair<double, int32_t>> resolved;
    for (int32_t i = 0; i < n; ++i) {
        if (!(w(i).imag() > 0.0)) continue;
        upper.push_back(i);
        const double hc = pi / (n_osc * w(i).imag());
        if (-w(i).real() * hc < 30.0 && hc < h_base) resolved.push_back({hc, i});
    }
    std::sort(resolved.begin(), resolved.end());
    std::vector<bool> assigned(static_cast<size_t>(n), false);
    for (const auto& [hc, i] : resolved) {
        if (assigned[static_cast<size_t>(i)]) continue;
        DecayCluster c;
        c.hc = hc;
        c.members.push_back(i);
        std::vector<bool> in(static_cast<size_t>(n), false);
        in[static_cast<size_t>(i)] = true;
        while (true) {
            c.ts = T;
            c.qs = Q;
            double sep = 0.0;
            const bool ok = bl.reorder_schur_complex(n, in, c.ts.data(), c.qs.data(), sep);
            c.sep = sep;
            if (ok && sep > unit * tnorm) break;
            int32_t best = -1;
            double best_d = 0.0;
            for (int32_t j : upper) {
                if (assigned[static_cast<size_t>(j)] || in[static_cast<size_t>(j)]) continue;
                double d = INF;
                for (int32_t q : c.members) d = std::min(d, std::abs(w(j) - w(q)));
                if (best < 0 || d < best_d) {
                    best = j;
                    best_d = d;
                }
            }
            if (best < 0) {
                c.sep = 0.0;
                break;
            }
            c.members.push_back(best);
            in[static_cast<size_t>(best)] = true;
        }
        // a separated cluster whose subspace's angle error eps ||T||_F / sep exceeds the rounding unit takes the
        // nearest eigenvalue while that separates the joined subspace better (a larger sep)
        while (c.sep > 0.0 && MACHINE_EPSILON * tnorm / c.sep > unit) {
            int32_t best = -1;
            double best_d = 0.0;
            for (int32_t j : upper) {
                if (assigned[static_cast<size_t>(j)] || in[static_cast<size_t>(j)]) continue;
                double d = INF;
                for (int32_t q : c.members) d = std::min(d, std::abs(w(j) - w(q)));
                if (best < 0 || d < best_d) {
                    best = j;
                    best_d = d;
                }
            }
            if (best < 0) break;
            std::vector<bool> in2 = in;
            in2[static_cast<size_t>(best)] = true;
            std::vector<cd> ts2 = T, qs2 = Q;
            double sep2 = 0.0;
            if (!bl.reorder_schur_complex(n, in2, ts2.data(), qs2.data(), sep2) || !(sep2 > c.sep)) break;
            c.members.push_back(best);
            in = std::move(in2);
            c.ts = std::move(ts2);
            c.qs = std::move(qs2);
            c.sep = sep2;
        }
        for (int32_t q : c.members) assigned[static_cast<size_t>(q)] = true;
        clusters.push_back(std::move(c));
    }
    return true;
}

// (Wb A_b - T11 Wb, A_b Q1 - Q1 T11) of a cluster's computed left map Wb (row-major m x n) and Schur basis Q1 (the
// first m columns of the column-major qs), T11 column-major m x m: each entry a compensated dot product (pair_dot, low
// words zero) on the real and imaginary parts, rounded once (python: config.subspace_residuals).  left row-major
// m x n, right row-major n x m.
void subspace_residuals(const Matrix& Ab, const std::vector<cd>& Wb, const std::vector<cd>& qs,
                        const std::vector<cd>& T11, int32_t m, std::vector<cd>& left, std::vector<cd>& right) {
    const int32_t n = Ab.rows, K = n + 2 * m;
    std::vector<double> a(static_cast<size_t>(K)), x(static_cast<size_t>(K)), zero(static_cast<size_t>(K), 0.0);
    auto dot = [&]() {
        double hi = 0.0, lo = 0.0;
        pair_dot(a.data(), zero.data(), x.data(), zero.data(), K, hi, lo);
        return hi + lo;
    };
    auto W = [&](int32_t i, int32_t c) { return Wb[static_cast<size_t>(i) * n + c]; };
    auto T = [&](int32_t i, int32_t j) { return T11[static_cast<size_t>(j) * m + i]; };
    auto Q = [&](int32_t r, int32_t j) { return qs[static_cast<size_t>(j) * n + r]; };
    left.assign(static_cast<size_t>(m) * n, cd(0.0, 0.0));
    for (int32_t i = 0; i < m; ++i)
        for (int32_t col = 0; col < n; ++col) {
            double re = 0.0, im = 0.0;
            for (int32_t part = 0; part < 2; ++part) {
                for (int32_t r = 0; r < n; ++r) {
                    a[static_cast<size_t>(r)] = part == 0 ? W(i, r).real() : W(i, r).imag();
                    x[static_cast<size_t>(r)] = Ab(r, col);
                }
                for (int32_t p = 0; p < m; ++p) {
                    a[static_cast<size_t>(n + p)] = -T(i, p).real();
                    x[static_cast<size_t>(n + p)] = part == 0 ? W(p, col).real() : W(p, col).imag();
                    a[static_cast<size_t>(n + m + p)] = part == 0 ? T(i, p).imag() : -T(i, p).imag();
                    x[static_cast<size_t>(n + m + p)] = part == 0 ? W(p, col).imag() : W(p, col).real();
                }
                (part == 0 ? re : im) = dot();
            }
            left[static_cast<size_t>(i) * n + col] = cd(re, im);
        }
    right.assign(static_cast<size_t>(n) * m, cd(0.0, 0.0));
    for (int32_t r = 0; r < n; ++r)
        for (int32_t j = 0; j < m; ++j) {
            double re = 0.0, im = 0.0;
            for (int32_t part = 0; part < 2; ++part) {
                for (int32_t k = 0; k < n; ++k) {
                    a[static_cast<size_t>(k)] = Ab(r, k);
                    x[static_cast<size_t>(k)] = part == 0 ? Q(k, j).real() : Q(k, j).imag();
                }
                for (int32_t p = 0; p < m; ++p) {
                    a[static_cast<size_t>(n + p)] = -Q(r, p).real();
                    x[static_cast<size_t>(n + p)] = part == 0 ? T(p, j).real() : T(p, j).imag();
                    a[static_cast<size_t>(n + m + p)] = part == 0 ? Q(r, p).imag() : -Q(r, p).imag();
                    x[static_cast<size_t>(n + m + p)] = part == 0 ? T(p, j).imag() : T(p, j).real();
                }
                (part == 0 ? re : im) = dot();
            }
            right[static_cast<size_t>(r) * m + j] = cd(re, im);
        }
}

}  // namespace

const StepTiers& ConfigurationCache::step_tiers(const Alg& alg, const Dyn& d0) const {
    std::lock_guard<std::mutex> lk(alg.tier_mtx);
    if (alg.has_tiers && alg.tiers.h0 == d0.h) return alg.tiers;
    timers::Scoped tm_t(timers::DYN_TIERS);
    StepTiers t;
    t.h0 = d0.h;
    const int32_t n = net_->n;
    const int32_t N = net_->N;
    const int32_t nev = alg.Cev.rows;
    // binary64 stepping only, and a coarser grid only where the a-priori criterion of the configuration's arithmetic
    // (ConfigurationCache::dynamics) still gives binary64 tables at its step
    const bool plain = !d0.extended && !d0.precise_M;
    if (plain && n > 0 && nev > 0) {
        std::vector<cd> T0;
        std::vector<double> scale;
        double tnorm = 0.0, unit = 0.0;
        std::vector<DecayCluster> clusters;
        Matrix Ab;
        if (!decay_clusters(alg.A, opts_.h_base, opts_.n_osc, T0, scale, tnorm, unit, clusters, Ab)) clusters.clear();
        int32_t K = 0;
        while (K < static_cast<int32_t>(clusters.size())) {
            const DecayCluster& c = clusters[static_cast<size_t>(K)];
            double sigma = INF;
            for (int32_t q : c.members) sigma = std::min(sigma, -T0[static_cast<size_t>(q) * n + q].real());
            if (!(c.sep > 0.0) || !(sigma > 0.0)) break;
            ++K;
        }
        // the arithmetic of the grid of 2^j base steps (error per step; false: not binary64 there)
        std::vector<int8_t> tried(64, 0);
        std::vector<double> errors(64, 0.0);
        double guard_rate = -1.0;
        auto binary64_at = [&](int32_t j) -> bool {
            if (tried[static_cast<size_t>(j)]) return tried[static_cast<size_t>(j)] > 0;
            const double H = std::ldexp(d0.h, j);
            const double first = MACHINE_EPSILON * d0.normM * H;
            const bool stiff = first > EVENT_RELATIVE_TOLERANCE;
            auto readout = [&]() {
                if (guard_rate < 0.0) guard_rate = current_guard_rate(*net_, alg.Cev, alg.ev_kind, alg.ev_el);
                return MACHINE_EPSILON * guard_rate * H;
            };
            bool ok = true;
            double err = first;
            if (opts_.precision == PRECISION_FAST) {
                if (stiff) err = std::max(first, readout());
            } else if (stiff) {
                ok = opts_.precision != PRECISION_FULL && readout() <= EVENT_RELATIVE_TOLERANCE;
                if (ok) {
                    err = structural_error(*net_, alg.M, H, d0.doubled(j), d0.L + j, &alg.slow_bounds);
                    ok = err <= EVENT_RELATIVE_TOLERANCE;
                }
            }
            tried[static_cast<size_t>(j)] = ok ? 1 : -1;
            errors[static_cast<size_t>(j)] = err;
            return ok;
        };
        t.K = K;
        t.rate.resize(static_cast<size_t>(K));
        t.size.resize(static_cast<size_t>(K));
        t.nu.resize(static_cast<size_t>(K));
        t.accuracy.resize(static_cast<size_t>(K));
        t.stride.resize(static_cast<size_t>(K));
        t.stride_error.resize(static_cast<size_t>(K));
        t.first.assign(static_cast<size_t>(K) + 1, 0);
        for (int32_t k = 0; k < K; ++k)
            t.first[static_cast<size_t>(k) + 1] =
                t.first[static_cast<size_t>(k)] + static_cast<int32_t>(clusters[static_cast<size_t>(k)].members.size());
        t.lre.assign_zeros(t.first[static_cast<size_t>(K)], N);
        t.lim.assign_zeros(t.first[static_cast<size_t>(K)], N);
        t.labs.assign_zeros(K, N);
        t.gain.assign_zeros(K, nev);
        t.wx.assign(static_cast<size_t>(K), 0.0);
        t.wu.assign(static_cast<size_t>(K), 0.0);
        t.uerr.assign_zeros(K, N - n);
        t.rounding = unit;
        t.dinv.resize(static_cast<size_t>(n));
        for (int32_t r = 0; r < n && K > 0; ++r) t.dinv[static_cast<size_t>(r)] = 1.0 / scale[static_cast<size_t>(r)];
        double bnorm = 0.0;   // ||D^-1 B||_F
        for (int32_t r = 0; r < n && K > 0; ++r)
            for (int32_t col = n; col < N; ++col) {
                const double v = alg.M_top(r, col) / scale[static_cast<size_t>(r)];
                bnorm += v * v;
            }
        bnorm = std::sqrt(bnorm);
        const auto& bl = BlasLapack::instance();
        for (int32_t k = 0; k < K; ++k) {
            const DecayCluster& c = clusters[static_cast<size_t>(k)];
            double step = opts_.h_base;
            if (k + 1 < static_cast<int32_t>(clusters.size()))
                step = std::min(step, clusters[static_cast<size_t>(k) + 1].hc);
            int32_t j = 0;
            while (j < 62 && std::ldexp(d0.h, j + 1) <= step) ++j;
            // the largest admissible j: searched from the step at which the base table error, scaled by the step
            // ratio, reaches the event tolerance (upwards while admissible, else downwards)
            const double err0 = d0.error - MACHINE_EPSILON;
            int32_t je = j;
            if (err0 > 0.0)
                while (je > 1 && std::ldexp(err0, je) > EVENT_RELATIVE_TOLERANCE) --je;
            if (je > 0 && binary64_at(je)) {
                while (je < j && binary64_at(je + 1)) ++je;
                j = je;
            } else {
                j = je;
                while (j > 0 && !binary64_at(j)) --j;
            }
            t.stride[static_cast<size_t>(k)] = j;
            t.stride_error[static_cast<size_t>(k)] = errors[static_cast<size_t>(j)];
            // T = [[T11, T12], [0, T22]] with the cluster leading; R from T11 R - R T22 = T12; Wb = [I R] Q^H
            const int32_t m = static_cast<int32_t>(c.members.size());
            const int32_t r2 = n - m;
            auto ts = [&](int32_t i, int32_t q) { return c.ts[static_cast<size_t>(q) * n + i]; };
            auto qs = [&](int32_t i, int32_t q) { return c.qs[static_cast<size_t>(q) * n + i]; };
            std::vector<cd> T11(static_cast<size_t>(m) * m), T22(static_cast<size_t>(r2) * r2),
                R(static_cast<size_t>(m) * r2);   // column-major
            for (int32_t q = 0; q < m; ++q)
                for (int32_t i = 0; i < m; ++i) T11[static_cast<size_t>(q) * m + i] = ts(i, q);
            for (int32_t q = 0; q < r2; ++q)
                for (int32_t i = 0; i < r2; ++i) T22[static_cast<size_t>(q) * r2 + i] = ts(m + i, m + q);
            for (int32_t q = 0; q < r2; ++q)
                for (int32_t i = 0; i < m; ++i) R[static_cast<size_t>(q) * m + i] = ts(i, m + q);
            double rscale = 1.0;
            bl.sylvester_complex(m, r2, T11.data(), T22.data(), R.data(), rscale);
            for (cd& x : R) x /= rscale;
            std::vector<cd> Wb(static_cast<size_t>(m) * n);   // row-major m x n
            for (int32_t i = 0; i < m; ++i)
                for (int32_t col = 0; col < n; ++col) {
                    cd acc = std::conj(qs(col, i));
                    for (int32_t p = 0; p < r2; ++p)
                        acc += R[static_cast<size_t>(p) * m + i] * std::conj(qs(col, m + p));
                    Wb[static_cast<size_t>(i) * n + col] = acc;
                }
            const double acc = unit + MACHINE_EPSILON * tnorm / c.sep;
            t.accuracy[static_cast<size_t>(k)] = acc;
            // one refinement of the left map from its residual res_l = Wb A_b - T11 Wb and the right residual
            // A_b Q1 - Q1 T11, compensated (subspace_residuals); with Tr = T11 + res_l Q1 (the first-order matrix of
            // the exact left subspace in this normalization, Wr Q1 = I), Y from T11 Y - Y T22 = (res_l Q1) R - res_l Q2
            // and Wr = Wb - Y Q2^H (python: config.step_tiers)
            std::vector<cd> res_l, res_r;
            subspace_residuals(Ab, Wb, c.qs, T11, m, res_l, res_r);
            std::vector<cd> shift(static_cast<size_t>(m) * m, cd(0.0, 0.0));   // res_l Q1, column-major
            for (int32_t q = 0; q < m; ++q)
                for (int32_t i = 0; i < m; ++i) {
                    cd s1(0.0, 0.0);
                    for (int32_t r = 0; r < n; ++r) s1 += res_l[static_cast<size_t>(i) * n + r] * qs(r, q);
                    shift[static_cast<size_t>(q) * m + i] = s1;
                }
            std::vector<cd> Y(static_cast<size_t>(m) * r2);   // column-major m x r2
            for (int32_t p = 0; p < r2; ++p)
                for (int32_t i = 0; i < m; ++i) {
                    cd s1(0.0, 0.0);
                    for (int32_t q = 0; q < m; ++q)
                        s1 += shift[static_cast<size_t>(q) * m + i] * R[static_cast<size_t>(p) * m + q];
                    for (int32_t r = 0; r < n; ++r) s1 -= res_l[static_cast<size_t>(i) * n + r] * qs(r, m + p);
                    Y[static_cast<size_t>(p) * m + i] = s1;
                }
            double yscale = 1.0;
            bl.sylvester_complex(m, r2, T11.data(), T22.data(), Y.data(), yscale);
            double y2 = 0.0;
            for (cd& x : Y) {
                x /= yscale;
                y2 += std::norm(x);
            }
            std::vector<cd> Tr(static_cast<size_t>(m) * m);   // column-major
            for (size_t q = 0; q < Tr.size(); ++q) Tr[q] = T11[q] + shift[q];
            std::vector<cd> l(static_cast<size_t>(m) * N, cd(0.0, 0.0));   // row-major m x N
            std::vector<cd> X(static_cast<size_t>(m) * n);                    // Y Q2^H, row-major m x n
            for (int32_t i = 0; i < m; ++i)
                for (int32_t col = 0; col < n; ++col) {
                    cd x(0.0, 0.0);
                    for (int32_t p = 0; p < r2; ++p) x += Y[static_cast<size_t>(p) * m + i] * std::conj(qs(col, m + p));
                    X[static_cast<size_t>(i) * n + col] = x;
                    l[static_cast<size_t>(i) * N + col] =
                        (Wb[static_cast<size_t>(i) * n + col] - x) / scale[static_cast<size_t>(col)];
                }
            // the input part Tr^-1 (Wb - X) D^-1 B with the product compensated on the pair (Wb, -X) (the rounding of
            // the stored Wr would be amplified by the cancellation in W B), and ||Tr^-1||_F (complex LU of Tr)
            std::vector<cd> lu = Tr;
            std::vector<int64_t> piv;
            const int32_t nin = N - n;
            std::vector<cd> rhs(static_cast<size_t>(m) * (nin + m), cd(0.0, 0.0));   // column-major [W B, I]
            std::vector<double> WBabs(static_cast<size_t>(m) * nin), terms(static_cast<size_t>(m) * nin);
            {
                std::vector<double> a(static_cast<size_t>(2 * n)), x(static_cast<size_t>(2 * n)),
                    zero(static_cast<size_t>(2 * n), 0.0);
                for (int32_t col = 0; col < nin; ++col) {
                    for (int32_t r = 0; r < n; ++r)
                        x[static_cast<size_t>(r)] = x[static_cast<size_t>(n + r)] =
                            alg.M_top(r, n + col) / scale[static_cast<size_t>(r)];
                    for (int32_t i = 0; i < m; ++i) {
                        double parts[2] = {0.0, 0.0}, t1 = 0.0;
                        for (int32_t part = 0; part < 2; ++part) {
                            for (int32_t r = 0; r < n; ++r) {
                                const cd w = Wb[static_cast<size_t>(i) * n + r], xx = X[static_cast<size_t>(i) * n + r];
                                a[static_cast<size_t>(r)] = part == 0 ? w.real() : w.imag();
                                a[static_cast<size_t>(n + r)] = part == 0 ? -xx.real() : -xx.imag();
                            }
                            double hi = 0.0, lo = 0.0;
                            pair_dot(a.data(), zero.data(), x.data(), zero.data(), 2 * n, hi, lo);
                            parts[part] = hi + lo;
                        }
                        for (int32_t r = 0; r < n; ++r)
                            t1 += (std::abs(Wb[static_cast<size_t>(i) * n + r]) +
                                   std::abs(X[static_cast<size_t>(i) * n + r])) * std::abs(x[static_cast<size_t>(r)]);
                        const cd p(parts[0], parts[1]);
                        rhs[static_cast<size_t>(col) * m + i] = p;
                        WBabs[static_cast<size_t>(col) * m + i] = std::abs(p);
                        terms[static_cast<size_t>(col) * m + i] = t1;
                    }
                }
            }
            for (int32_t i = 0; i < m; ++i) rhs[static_cast<size_t>(nin + i) * m + i] = cd(1.0, 0.0);
            double tinv = INF;
            if (bl.zgetrf_col(m, m, lu.data(), m, piv) == 0 &&
                bl.zgetrs_col('N', m, nin + m, lu.data(), m, piv, rhs.data(), m) == 0) {
                for (int32_t col = 0; col < nin; ++col)
                    for (int32_t i = 0; i < m; ++i)
                        l[static_cast<size_t>(i) * N + n + col] = rhs[static_cast<size_t>(col) * m + i];
                double t2 = 0.0;
                for (int32_t q = 0; q < m; ++q)
                    for (int32_t i = 0; i < m; ++i) t2 += std::norm(rhs[static_cast<size_t>(nin + q) * m + i]);
                tinv = std::sqrt(t2);
            }
            const int32_t row0 = t.first[static_cast<size_t>(k)];
            for (int32_t i = 0; i < m; ++i)
                for (int32_t col = 0; col < N; ++col) {
                    t.lre(row0 + i, col) = l[static_cast<size_t>(i) * N + col].real();
                    t.lim(row0 + i, col) = l[static_cast<size_t>(i) * N + col].imag();
                }
            for (int32_t col = 0; col < N; ++col) {
                double s2 = 0.0;
                for (int32_t i = 0; i < m; ++i) s2 += std::norm(l[static_cast<size_t>(i) * N + col]);
                t.labs(k, col) = std::sqrt(s2);
            }
            double sigma = INF, nu2 = 0.0;
            for (int32_t i = 0; i < m; ++i) {
                sigma = std::min(sigma, -ts(i, i).real());
                for (int32_t q = i + 1; q < m; ++q) nu2 += std::norm(ts(i, q));
            }
            t.rate[static_cast<size_t>(k)] = sigma;
            t.size[static_cast<size_t>(k)] = m;
            t.nu[static_cast<size_t>(k)] = std::sqrt(nu2);
            // the error of the refined map: the correction's own accuracy, the quadratic term of the invariant-subspace
            // equation (its coupling the right residual) and the term the correction leaves because it is solved with
            // T11, not Tr (Wr A_b - Tr Wr = S Y Q2^H - Y E21 Q1^H, S = res_l Q1), over D^-1 x; through Tr^-1 over
            // D^-1 B u
            double rl2 = 0.0, rr2 = 0.0, s2 = 0.0;
            for (const cd& v : res_l) rl2 += std::norm(v);
            for (const cd& v : res_r) rr2 += std::norm(v);
            for (const cd& v : shift) s2 += std::norm(v);
            const double y = std::sqrt(y2), rho_l = std::sqrt(rl2), rho_r = std::sqrt(rr2);
            const double dW = acc * y + 2.0 * y * y * rho_r / c.sep + y * std::sqrt(s2) / c.sep;
            const double dT = acc * rho_l + 2.0 * y * rho_r;
            t.wx[static_cast<size_t>(k)] = dW;
            t.wu[static_cast<size_t>(k)] = tinv * bnorm * dW;
            // the input columns Tr^-1 (W B), componentwise: the compensated product's error (unit^2 times the absolute
            // sums, its rounding unit |W B|) and the error of Tr (its rounding and dT) through |Tr^-1| (python:
            // config.step_tiers)
            for (int32_t col = 0; col < nin; ++col) {
                std::vector<double> v(static_cast<size_t>(m), 0.0);
                for (int32_t i = 0; i < m; ++i) {
                    const double p =
                        unit * terms[static_cast<size_t>(col) * m + i] + WBabs[static_cast<size_t>(col) * m + i];
                    double q2 = 0.0;
                    for (int32_t q = 0; q < m; ++q)
                        q2 += (unit * std::abs(Tr[static_cast<size_t>(q) * m + i]) + dT) *
                              std::abs(l[static_cast<size_t>(q) * N + n + col]);
                    v[static_cast<size_t>(i)] = unit * p + q2;
                }
                double e2 = 0.0;
                for (int32_t i = 0; i < m; ++i) {
                    double s1 = 0.0;
                    for (int32_t q = 0; q < m; ++q)
                        s1 += std::abs(rhs[static_cast<size_t>(nin + q) * m + i]) * v[static_cast<size_t>(q)];
                    e2 += s1 * s1;
                }
                t.uerr(k, col) = std::isfinite(tinv) ? std::sqrt(e2) : INF;
            }
            for (int32_t i = 0; i < nev; ++i) {
                const double* cr = alg.Cev.row(i);
                double g2 = 0.0;
                for (int32_t q = 0; q < m; ++q) {
                    cd g(0.0, 0.0);
                    for (int32_t r = 0; r < n; ++r) g += cr[r] * scale[static_cast<size_t>(r)] * qs(r, q);
                    g2 += std::norm(g);
                }
                double c2 = 0.0;
                for (int32_t r = 0; r < n; ++r) {
                    const double v = cr[r] * scale[static_cast<size_t>(r)];
                    c2 += v * v;
                }
                // the guard rows on the cluster's subspace, its angle error included (the same accuracy)
                t.gain(k, i) = 2.0 * (std::sqrt(g2) + acc * std::sqrt(c2));
            }
        }
    }
    alg.tiers = std::move(t);
    alg.has_tiers = true;
    return alg.tiers;
}

std::shared_ptr<const PairOperator> ConfigurationCache::field_generator(const Alg& alg) {
    // the decision is kept with what it depends on (the precision setting and the base step) and taken again when
    // they change
    const int32_t precision = opts_.precision;
    const double h = base_step(alg);
    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        const auto it = fields_.find(alg.id);
        if (it != fields_.end() && it->second.precision == precision && it->second.h == h) return it->second.generator;
    }
    std::shared_ptr<const PairOperator> generator;
    if (precision != PRECISION_FAST && MACHINE_EPSILON * alg.M_top.norm1() * h > EVENT_RELATIVE_TOLERANCE)
        generator = precise_rows(alg).first;
    std::unique_lock<std::shared_mutex> lk(mtx_);
    fields_[alg.id] = FieldDecision{precision, h, generator};
    return generator;
}

void ConfigurationCache::physical_system_locked(const Alg& alg, Matrix& G, Matrix& rhs,
                                                std::vector<int32_t>& replaced) {
    const int32_t N = net_->N;
    Matrix rhs_all;
    assemble_locked(alg.key, G, rhs_all);
    rhs.resize(net_->dim, N);
    for (int32_t i = 0; i < net_->dim; ++i) std::copy_n(rhs_all.row(i), N, rhs.row(i));
    replaced.clear();
    if (alg.cons.valid) {
        RawCons raw;
        ConfigKey fkey;
        fkey.vals.assign(alg.key.vals.begin(), alg.key.vals.begin() + net_->nsw + net_->nd);
        const auto& structure = get_or_build_struct_locked(fkey, G, alg.key);
        Matrix reduced_G, reduced_rhs;
        reduce_configuration(*net_, G, rhs, alg.key, structure, reduced_G, reduced_rhs, raw);
        G = std::move(reduced_G);
        rhs = std::move(reduced_rhs);
        replaced = raw.replaced;
    }
}

PreciseRows ConfigurationCache::precise_rows_locked(const Alg& alg) {
    // computed once per configuration (a function of the configuration and the stamps only), charged to the
    // algebraic budget like the configuration (python: _Alg.pair_rows)
    const auto it = rows_.find(alg.id);
    if (it != rows_.end()) return it->second;
    Matrix G, rhs;
    std::vector<int32_t> replaced;
    physical_system_locked(alg, G, rhs, replaced);
    PairMatrix generator, output;
    if (!physical_rows(*net_, alg.key, alg.cons, G, rhs, replaced, generator, output))
        throw PwlException(PWL_ERR_SINGULAR, "singular configuration [" + net_->describe_key(alg.key) +
                           "] in the solve from the exact resistor stamps");
    PreciseRows rows{std::make_shared<PairOperator>(std::move(generator)), std::make_shared<PairMatrix>(std::move(output))};
    alg_bytes_ += rows.first->nbytes() + 2 * rows.second->hi.nbytes();
    rows_.emplace(alg.id, rows);
    return rows;
}

const PairOperator& Dyn::precise_table(int32_t level) const {
    std::lock_guard<std::mutex> lk(precise_mtx);
    auto& table = projected_E[static_cast<size_t>(level)];
    if (!table) {
        table = std::make_shared<PairOperator>(pair_projected_table(precise_E[static_cast<size_t>(level)], proj));
        charge(static_cast<int64_t>(table->nbytes()));
    }
    return *table;
}

std::shared_ptr<const PairOperator> Dyn::pair_power(int32_t b) const {
    const PairOperator& base = precise_table(0);
    std::lock_guard<std::mutex> lk(precise_mtx);
    if (pair_powers.empty()) pair_powers.push_back(std::make_shared<PairOperator>(base));
    while (static_cast<int32_t>(pair_powers.size()) <= b) {
        auto next = std::make_shared<PairOperator>(pair_doubled(pair_powers.back()->rows));
        charge(static_cast<int64_t>(next->nbytes()));
        pair_powers.push_back(std::move(next));
    }
    return pair_powers[static_cast<size_t>(b)];
}

std::shared_ptr<const Dyn> ConfigurationCache::dynamics(const std::shared_ptr<const Alg>& alg) {
    timers::Scoped tm_(timers::DYN_LOOKUP);
    DynKey dk{
        alg->id,
        double_bits(opts_.h_base),
        double_bits(opts_.n_osc),
        opts_.levels,
        opts_.chunk,
        opts_.precision
    };

    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        auto it = dyn_map_.find(dk);
        if (it != dyn_map_.end()) {
            // Note: we avoid mutating list under shared_lock; fast read path without contention
            return it->second->second.first;
        }
    }

    std::unique_lock<std::shared_mutex> lk(mtx_);
    auto it = dyn_map_.find(dk);
    if (it != dyn_map_.end()) {
        dyn_lru_.splice(dyn_lru_.end(), dyn_lru_, it->second);
        return it->second->second.first;
    }

    auto t0 = std::chrono::steady_clock::now();
    timers::Scoped tm_b(timers::DYN_BUILD);
    {
        timers::Scoped tm_e(timers::DYN_EIG);
        alg->ensure_eigvals();
    }

    const double h = base_step(*alg);

    const int32_t n = net_->n;
    const int32_t N = net_->N;
    double nrm = alg->M_top.norm1();
    double nrmh = nrm * h;
    int32_t s = (nrmh <= TAYLOR_NORM_LIMIT)
                    ? 0
                    : static_cast<int32_t>(std::ceil(std::log2(nrmh / TAYLOR_NORM_LIMIT)));
    int32_t L = std::max(opts_.levels, s + 2);
    int32_t Lm = dyn_matrix_levels(nrmh, L, n, N);

    // The arithmetic of the configuration and its error per base step (python: config.ConfigurationCache.arithmetic):
    // binary64 tables where eps |M|_1 h, or above it the structural error of the binary64 tables, is within the event
    // tolerance; tables from the generator of the exact stamps in pair arithmetic otherwise (binary64 stepping); in a
    // stiff configuration, the precise flow where a diode current read from the state (current_guard_rate) misses the
    // tolerance.  Settings: fast (binary64 only), full (the precise flow wherever eps |M|_1 h misses the tolerance,
    // tables from the exact stamps everywhere else).
    std::vector<Matrix> E_top;
    std::shared_ptr<const PairOperator> precise_M;
    std::shared_ptr<const PairMatrix> precise_Y;
    std::vector<PairMatrix> precise_E;
    bool extended = false;
    int32_t precise_top = -1;
    const double first = MACHINE_EPSILON * nrmh;
    double table_error = first;
    const auto map = manifold_map(alg->cons, n, net_->m);
    // the current criterion within a stiff configuration only: there a turn-on or turn-off can fall inside a fast
    // transient that binary64 does not resolve; without a stiff mode the crossing is located as in any circuit
    const bool stiff = first > EVENT_RELATIVE_TOLERANCE;
    const double readout = stiff ? MACHINE_EPSILON * current_guard_rate(*net_, alg->Cev, alg->ev_kind, alg->ev_el) * h
                                 : 0.0;
    bool physical = false;
    if (opts_.precision == PRECISION_FAST) {
        table_error = std::max(first, readout);
    } else if (opts_.precision == PRECISION_FULL) {
        extended = stiff;
        physical = true;
    } else {
        extended = readout > EVENT_RELATIVE_TOLERANCE;
        physical = stiff;
    }
    if (extended) {
        // the precise flow locates a crossing on the grid of level s + 53: the state at its points is a sum of
        // table steps and one Taylor series below the Taylor level (2^-53 of its tile)
        L = std::max(L, s + std::numeric_limits<double>::digits);
        Lm = std::max(Lm, std::min(L, s + 2));
    }
    {
        timers::Scoped tm_l(timers::DYN_LEVELS);
        E_top = levels_locked(alg->M, alg->M_top, h, Lm);
    }
    for (int32_t l = 0; l <= Lm; ++l) project_top(E_top[static_cast<size_t>(l)], map, n, 0.0, 1.0);
    if (physical && !extended && opts_.precision == PRECISION_REQUIRED) {
        timers::Scoped tm_m(timers::DYN_STRUCTURE);
        const double structural = structural_error(*net_, alg->M, h, E_top[0], L, &alg->slow_bounds);
        if (structural <= EVENT_RELATIVE_TOLERANCE) {
            physical = false;
            table_error = structural;
        }
    }
    if (physical) {
        timers::Scoped tm_p(timers::DYN_PHYSICAL);
        auto rows = precise_rows_locked(*alg);
        precise_M = std::move(rows.first);
        precise_Y = std::move(rows.second);
        // the pair tables: levels 0 .. s + 2 (the Taylor level, |M|_1 h 2^-(s+2) <= TAYLOR_NORM_LIMIT / 4) in pair
        // arithmetic, rounded once per level for binary64 stepping; at a finer level l the generator's rounding
        // contributes eps |M| h 2^-l <= eps TAYLOR_NORM_LIMIT / 4 per use, so the binary64 levels serve there
        precise_top = std::min(L, s + 2);
        precise_E = physical_levels(precise_M->rows, n, h, precise_top);
        // binary64 stepping: the pair levels rounded once and projected like the other binary64 levels; the pair
        // stepping projects them on first use (Dyn::precise_table)
        for (int32_t l = 0; l <= precise_top && l <= Lm; ++l) {
            E_top[static_cast<size_t>(l)] = precise_E[static_cast<size_t>(l)].hi;
            project_top(E_top[static_cast<size_t>(l)], map, n, 0.0, 1.0);
        }
        if (extended) {
            timers::count(timers::DYN_EXTENDED);
            // the tables' pair rounding as for binary64 stepping on them, and the pair rounding of the stepped state
            // (relative PAIR_UNIT per step)
            table_error = PAIR_UNIT * (nrmh + 1.0);
        } else {
            table_error = PAIR_UNIT * nrmh;
        }
    }
    E_top.resize(static_cast<size_t>(L + 1));

    auto d = std::make_shared<Dyn>();
    d->n = n;
    d->N = N;
    d->h = h;
    d->L = L;
    d->Lm = Lm;
    d->M_src = alg->M;
    d->precise_M = std::move(precise_M);
    d->precise_Y = std::move(precise_Y);
    d->precise_E = std::move(precise_E);
    d->projected_E.resize(d->precise_E.size());
    d->extended = extended;
    d->precise_top = precise_top;
    if (Lm >= L) d->fine_ready.store(true, std::memory_order_relaxed);
    d->normM = nrm;
    d->rho = alg->eig_rho;
    d->error = MACHINE_EPSILON + table_error;
    d->jc = (nrmh <= 0.5) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrmh / 0.5)));
    d->use_blocks = opts_.use_blocks;
    d->E_top = std::move(E_top);
    d->proj = map;

    d->E0_xx.resize(n, n);
    for (int32_t i = 0; i < n; ++i) {
        std::memcpy(d->E0_xx.row(i), d->E_top[0].row(i), static_cast<size_t>(n) * sizeof(double));
    }

    size_t e_bytes = 0;
    for (const auto& em : d->E_top) e_bytes += em.nbytes();
    d->static_nbytes = e_bytes + d->E0_xx.nbytes() + d->M_src.nbytes() + d->proj.K.nbytes() + d->proj.P.nbytes();
    // the pair rows are the configuration's (charged with it, precise_rows_locked), the pair levels the propagator's
    for (const auto& e : d->precise_E) d->static_nbytes += 2 * e.hi.nbytes();
    d->power_width = opts_.chunk;

    // Chunk powers P_k = (Phi^(k+1) - I)_top are built on demand (Dyn::get_powers, the same recurrence block by
    // block, so the values do not depend on when they are built); most configurations of a diode chain are used for
    // intervals of a few steps only.  CacheOptions::lazy_powers is kept for the interface.
    if (false) {
        // Pre-populate eager chunk powers cleanly
        auto blk = std::make_shared<PowerBlock>();
        blk->width = opts_.chunk;
        blk->used = opts_.chunk;
        blk->n_top = n;
        blk->N = N;
        const size_t step_sz = static_cast<size_t>(n) * static_cast<size_t>(N);
        blk->data.resize(static_cast<size_t>(opts_.chunk) * step_sz);
        timers::Scoped tm_p(timers::DYN_POWERS);
        if (opts_.chunk > 0 && step_sz > 0) {
            std::memcpy(blk->data.data(), d->E_top[0].ptr(), step_sz * sizeof(double));
            if (opts_.chunk > 1) {
                fill_chunk_powers_top(BlasLapack::instance(), n, N, d->E0_xx, d->E_top[0].ptr(),
                                      blk->data, 1, opts_.chunk);
            }
        }
        d->p_blk = std::move(blk);
    }

    int32_t& bcnt = alg_dyn_builds_[alg->id];
    if (bcnt > 0) counters_.dyn_rebuilt.fetch_add(1, std::memory_order_relaxed);
    ++bcnt;

    d->sink = dyn_grown_;
    size_t res_nb = d->resident_bytes();
    dyn_lru_.push_back({dk, {d, res_nb}});
    auto dit = std::prev(dyn_lru_.end());
    dyn_map_[dit->first] = dit;
    active_bytes_ += res_nb;
    evict_dyn_locked(&dk);

    auto t1 = std::chrono::steady_clock::now();
    counters_.n_dyn.fetch_add(1, std::memory_order_relaxed);
    counters_.t_dyn_ns.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
        std::memory_order_relaxed);
    return d;
}

} // namespace pwlsim
