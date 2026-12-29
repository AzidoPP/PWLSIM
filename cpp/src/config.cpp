#include "pwlsim/config.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace pwlsim {

namespace {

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

std::vector<double> flow_rate(const Alg& a, const double* z) {
    std::vector<double> f(static_cast<size_t>(a.M_top.cols), 0.0);
    if (a.M_top.rows > 0)
        BlasLapack::instance().gemv(false, a.M_top.rows, a.M_top.cols, 1.0, a.M_top.ptr(), z, 0.0, f.data());
    return f;
}

// ============================================================================
// ConfigurationCache
// ============================================================================
ConfigurationCache::ConfigurationCache(std::shared_ptr<const CompiledNet> net,
                                       std::vector<TriggerDef> triggers,
                                       const CacheOptions& opts)
    : net_(std::move(net)), triggers_(std::move(triggers)), opts_(opts) {
    if (opts.precision < PRECISION_REQUIRED || opts.precision > PRECISION_FULL)
        throw PwlException(PWL_ERR_INPUT,
                           "Simulator.precision is not stated: the arithmetic of the stiff configurations is "
                           "'required', 'fast' or 'full'");
}

std::shared_ptr<ConfigurationCache> ConfigurationCache::new_generation(
    std::shared_ptr<const CompiledNet> new_net,
    std::vector<TriggerDef> triggers,
    const CacheOptions& opts) const {
    auto next = std::make_shared<ConfigurationCache>(std::move(new_net), std::move(triggers), opts);
    next->counters_.continue_from(counters_);
    if (net_ && next->net_ && net_->g_fingerprint == next->net_->g_fingerprint && net_->dim == next->net_->dim) {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        next->factors_ = factors_;
        next->lu_bytes_ = lu_bytes_;
        next->structure_bytes_ = structure_bytes_;
    }
    return next;
}


void ConfigurationCache::clear_locked() {
    factors_.clear();
    lu_bytes_ = 0;
    structure_bytes_ = 0;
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
    passages_.clear();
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
    s.alg_bytes = alg_bytes_;
    s.active_bytes = active_bytes_;
    s.lu_bytes = lu_bytes_;
    s.structure_bytes = structure_bytes_;
    return s;
}

void ConfigurationCache::clear_dyns() {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    detach_dyns_locked();
    dyn_lru_.clear();
    dyn_map_.clear();
    active_bytes_ = 0;
}

size_t ConfigurationCache::config_count() const {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    return configurations_.size();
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
}

void ConfigurationCache::evict_dyn_locked(int32_t keep) {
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
        if (it->first == keep) {
            dyn_lru_.splice(dyn_lru_.end(), dyn_lru_, it);
            continue;
        }
        const std::shared_ptr<Dyn>& dv = it->second;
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
        std::lock_guard<std::mutex> lk(ent.second->sink_mtx);
        ent.second->sink.reset();
    }
    dyn_grown_->store(0, std::memory_order_relaxed);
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


// what follows from the rows M, Y, Ydi, Ydv and seg_u of a configuration: the state part of M, the guard rows, the size
static void complete(const CompiledNet& net, Alg& a, const std::vector<TriggerDef>& triggers) {
    const int32_t n = net.n, N = net.N;
    a.M_top.resize(n, N);
    a.A.resize(n, n);
    for (int32_t i = 0; i < n; ++i) {
        std::copy_n(a.M.row(i), N, a.M_top.row(i));
        std::copy_n(a.M.row(i), n, a.A.row(i));
    }
    {
        timers::Scoped tm_gr(timers::ALG_GUARD);
        build_guard_rows(net, a, triggers);
    }
    a.norm = a.M_top.norm1();
    a.nbytes = a.M.nbytes() + a.A.nbytes() + a.Y.nbytes() + a.Ydi.nbytes() + a.Ydv.nbytes() + a.Ydi_abs.nbytes() +
               a.Ydv_abs.nbytes() + a.Cev.nbytes() + a.Cabs.nbytes() + a.CevM.nbytes() + a.cons.nbytes() + a.onto.nbytes() +
               a.d_sens.size() * sizeof(double) + a.d_self.size() * sizeof(double) + a.seg_u.nbytes();
}

std::shared_ptr<const Alg> on_exact_rows(const CompiledNet& net, const std::shared_ptr<const Alg>& solved, const Matrix& generator,
                                         const Matrix& output, const std::vector<TriggerDef>& triggers) {
    auto a = std::make_shared<Alg>();
    a->solved = solved;
    a->key = solved->key;
    a->id = solved->id;
    a->rcond = solved->rcond;
    a->cons = solved->cons;
    a->onto = solved->onto;
    a->d_sens = solved->d_sens;
    a->d_self = solved->d_self;
    a->M = generator;
    a->Y = output;
    diode_rows(net, a->Y, a->Ydi, a->Ydv, a->Ydi_abs, a->Ydv_abs);
    mode_input_rows(net, a->Y, a->seg_u);
    complete(net, *a, triggers);
    a->eig_A = solved->eig_A;
    a->eig_rho = solved->eig_rho;
    a->eig_omega_max = solved->eig_omega_max;
    a->eig_decay_max = solved->eig_decay_max;
    a->has_eig = true;
    return a;
}

std::shared_ptr<const Alg> ConfigurationCache::build_alg_locked(const ConfigKey& key, int32_t uid) {
    timers::Scoped tm_(timers::ALG_BUILD);
    const CompiledNet& net = *net_;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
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
    PairMatrix exact_constraints;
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
        exact_constraints = constraint_rows(rstruct, rhs_base);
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
    if (alg->cons.any()) alg->onto = exact_manifold(exact_constraints, alg->cons.P);
    state_space_rows(net, key, W, Wvf, alg->cons,
                     alg->M, alg->Y, alg->Ydi, alg->Ydv,
                     alg->Ydi_abs, alg->Ydv_abs, alg->d_sens, &alg->d_self, &alg->seg_u);

    complete(net, *alg, triggers_);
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
    auto sit = sing_map_.find(key);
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
            sing_lru_.push_back({key, {e.info.message, sz}});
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

Matrix ConfigurationCache::free_directions(const Alg& alg) {
    const int32_t dim = net_->dim;
    if (!alg.cons.any()) return Matrix(dim, 0);
    std::unique_lock<std::shared_mutex> lk(mtx_);
    Matrix G, rhs;
    assemble_locked(alg.key, G, rhs);
    ConfigKey states;
    states.vals.assign(alg.key.vals.begin(), alg.key.vals.begin() + (net_->nsw + net_->nd));
    const ReduceStruct& structure = get_or_build_struct_locked(states, G, alg.key);
    int32_t count = 0, at = 0;
    for (const ReduceBlock& block : structure.blocks) count += block.Vn.cols;
    Matrix free(dim, count);
    for (const ReduceBlock& block : structure.blocks) {
        for (int32_t i = 0; i < dim; ++i) std::copy_n(block.Vn.row(i), block.Vn.cols, free.row(i) + at);
        at += block.Vn.cols;
    }
    return free;
}

const StepTiers& ConfigurationCache::step_tiers(const Alg& alg, const Dyn& d0) const {
    std::lock_guard<std::mutex> lk(alg.tier_mtx);
    if (!alg.tiers) alg.tiers = build_step_tiers(*net_, alg, d0, opts_);
    return *alg.tiers;
}

std::shared_ptr<const PairOperator> ConfigurationCache::field_generator(const Alg& alg) {
    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        const auto it = fields_.find(alg.id);
        if (it != fields_.end()) return it->second;
    }
    std::shared_ptr<const PairOperator> generator;
    if (opts_.precision != PRECISION_FAST && stiff(alg, base_step(alg, opts_))) generator = precise_rows(alg).first;
    std::unique_lock<std::shared_mutex> lk(mtx_);
    fields_[alg.id] = generator;
    return generator;
}

std::shared_ptr<const Passage> ConfigurationCache::passage(const Alg& alg, double tolerance) {
    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        const auto it = passages_.find(alg.id);
        if (it != passages_.end() && it->second.tolerance == tolerance) return it->second.passage;
    }
    std::shared_ptr<const Passage> passage;
    // the norm bounds the rates; their computation is left to the configurations it does not decide
    if (opts_.precision != PRECISION_FAST && alg.norm * tolerance > 1.0) {
        alg.ensure_eigvals();
        if (alg.eig_rho * tolerance > 1.0) {
            const PreciseRows rows = precise_rows(alg);
            passage = make_passage(*net_, alg, rows.first->rows, *rows.second, tolerance);
        }
    }
    std::unique_lock<std::shared_mutex> lk(mtx_);
    if (passage) alg_bytes_ += passage->nbytes();
    passages_[alg.id] = PassageDecision{tolerance, passage};
    return passage;
}

PreciseRows ConfigurationCache::precise_rows_locked(const Alg& alg) {
    // computed once per configuration (a function of the configuration and the stamps only), charged to the
    // algebraic budget like the configuration
    const auto it = rows_.find(alg.id);
    if (it != rows_.end()) return it->second;
    Matrix G, rhs_all, rhs(net_->dim, net_->N);
    assemble_locked(alg.key, G, rhs_all);
    for (int32_t i = 0; i < net_->dim; ++i) std::copy_n(rhs_all.row(i), net_->N, rhs.row(i));
    const ReduceStruct* reduction = nullptr;
    if (alg.cons.valid) {
        ConfigKey fkey;
        fkey.vals.assign(alg.key.vals.begin(), alg.key.vals.begin() + net_->nsw + net_->nd);
        reduction = &get_or_build_struct_locked(fkey, G, alg.key);
    }
    PairMatrix generator, output;
    if (!physical_rows(*net_, alg.key, G, rhs, reduction, generator, output))
        throw PwlException(PWL_ERR_SINGULAR, "singular configuration [" + net_->describe_key(alg.key) +
                           "] in the solve from the exact resistor stamps");
    PreciseRows rows{std::make_shared<PairOperator>(std::move(generator)), std::make_shared<PairMatrix>(std::move(output))};
    alg_bytes_ += rows.first->nbytes() + 2 * rows.second->hi.nbytes();
    rows_.emplace(alg.id, rows);
    return rows;
}

std::shared_ptr<const Dyn> ConfigurationCache::dynamics(const std::shared_ptr<const Alg>& alg) {
    if (alg->solved) return dynamics(alg->solved);
    timers::Scoped tm_(timers::DYN_LOOKUP);

    {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        auto it = dyn_map_.find(alg->id);
        if (it != dyn_map_.end()) {
            // Note: we avoid mutating list under shared_lock; fast read path without contention
            return it->second->second;
        }
    }

    std::unique_lock<std::shared_mutex> lk(mtx_);
    auto it = dyn_map_.find(alg->id);
    if (it != dyn_map_.end()) {
        dyn_lru_.splice(dyn_lru_.end(), dyn_lru_, it->second);
        return it->second->second;
    }

    auto t0 = std::chrono::steady_clock::now();
    timers::Scoped tm_b(timers::DYN_BUILD);
    auto d = build_propagator(*net_, alg, opts_, triggers_, [&] { return precise_rows_locked(*alg); });

    int32_t& bcnt = alg_dyn_builds_[alg->id];
    if (bcnt > 0) counters_.dyn_rebuilt.fetch_add(1, std::memory_order_relaxed);
    ++bcnt;

    d->sink = dyn_grown_;
    dyn_lru_.push_back({alg->id, d});
    dyn_map_[alg->id] = std::prev(dyn_lru_.end());
    active_bytes_ += d->resident_bytes();
    evict_dyn_locked(alg->id);

    auto t1 = std::chrono::steady_clock::now();
    counters_.n_dyn.fetch_add(1, std::memory_order_relaxed);
    counters_.t_dyn_ns.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
        std::memory_order_relaxed);
    return d;
}

} // namespace pwlsim
