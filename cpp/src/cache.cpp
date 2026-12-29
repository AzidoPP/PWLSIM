#include "pwlsim/cache.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace pwlsim {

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
    }
    return next;
}

void ConfigurationCache::clear_locked() {
    factors_ = std::make_shared<FactorStore>();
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
    s.alg_bytes = alg_bytes_;
    s.active_bytes = active_bytes_;
    s.factors = factors_->usage();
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

void ConfigurationCache::limit_algebraic_locked(size_t budget) {
    const FactorStore::Usage factors = factors_->usage();
    size_t used_meta = factors.lu_bytes + factors.structure_bytes;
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
        alg = build_configuration(*net_, key, next_uid_++, opts_.reduce, triggers_, *factors_);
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
    if (opts_.precision != PRECISION_FAST && stiff(alg, base_step(alg, opts_))) generator = precise_rows(alg).generator;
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
        if (alg.eig_rho * tolerance > 1.0) passage = make_passage(*net_, alg, precise_rows(alg), tolerance);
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
    const PreciseRows rows = exact_rows(*net_, alg);
    alg_bytes_ += rows.nbytes();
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
