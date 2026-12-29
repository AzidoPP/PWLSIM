#pragma once

// The cache of the configurations of a network: it looks them, their propagators and what follows from them up, builds what is
// missing (config.hpp, propagator.hpp, tiers.hpp, precise_flow.hpp), charges it to a budget and evicts.
#include "pwlsim/config.hpp"

#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace pwlsim {

struct CacheCounters {
    std::atomic<int64_t> dyn_evicted{0};
    std::atomic<int64_t> dyn_rebuilt{0};
    std::atomic<int64_t> trims{0};
    std::atomic<int64_t> clears{0};           // explicit clear() (Simulator.clear_cache)
    std::atomic<int64_t> n_alg{0};            // configurations built
    std::atomic<int64_t> n_dyn{0};
    std::atomic<uint64_t> t_alg_ns{0};
    std::atomic<uint64_t> t_dyn_ns{0};

    void continue_from(const CacheCounters& o) {
        for (auto counter : {&CacheCounters::dyn_evicted, &CacheCounters::dyn_rebuilt, &CacheCounters::trims,
                             &CacheCounters::clears, &CacheCounters::n_alg, &CacheCounters::n_dyn})
            (this->*counter).store((o.*counter).load(std::memory_order_relaxed), std::memory_order_relaxed);
        for (auto counter : {&CacheCounters::t_alg_ns, &CacheCounters::t_dyn_ns})
            (this->*counter).store((o.*counter).load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
};

// The configurations of one network under one set of triggers and settings, which never change: an engine whose triggers or
// settings change takes the next generation, and the others that share the cache, and the results that query it, keep theirs.
class ConfigurationCache {
public:
    // PwlException (PWL_ERR_INPUT) without a stated precision
    ConfigurationCache(std::shared_ptr<const CompiledNet> net,
                       std::vector<TriggerDef> triggers,
                       const CacheOptions& opts);

    // an empty cache that goes on counting where this one stands and shares its factors where they are of the same matrix
    std::shared_ptr<ConfigurationCache> new_generation(
        std::shared_ptr<const CompiledNet> new_net,
        std::vector<TriggerDef> triggers,
        const CacheOptions& opts) const;

    void clear();
    void trim();
    void clear_dyns();

    struct StatsSnapshot {
        size_t configs = 0;
        size_t dyn_count = 0;
        size_t alg_bytes = 0;
        size_t active_bytes = 0;
        FactorStore::Usage factors;
    };
    StatsSnapshot stats_snapshot() const;

    std::shared_ptr<const Alg> lookup(const ConfigKey& key);
    // A singular trial is an outcome of a complementarity pivot. Other failures propagate.
    std::shared_ptr<const Alg> lookup_candidate(const ConfigKey& key);
    PreciseRows precise_rows(const Alg& alg);
    // the generator from the exact stamps of a stiff configuration (eps |M|_1 h above the event tolerance with its own
    // base step h), null for any other: the Lie fields of the instantaneous solver's verdicts at a crossing are read
    // in pair arithmetic for a stiff configuration, decided a priori, the same whether it is propagated or only
    // evaluated
    std::shared_ptr<const PairOperator> field_generator(const Alg& alg);
    // the configuration behind its transients that are over within the time resolution, null for one without a mode whose time
    // constant is below the event-time tolerance and with the precision setting fast
    std::shared_ptr<const Passage> passage(const Alg& alg, double tolerance);
    std::shared_ptr<const Dyn> dynamics(const std::shared_ptr<const Alg>& alg);
    // the decay tiers of alg's base step d0 = dynamics(alg) (built once per configuration)
    const StepTiers& step_tiers(const Alg& alg, const Dyn& d0) const;

    size_t config_count() const;
    std::shared_ptr<const CompiledNet> net() const { return net_; }
    const std::vector<TriggerDef>& triggers() const { return triggers_; }
    const CacheOptions& options() const { return opts_; }
    const CacheCounters& counters() const { return counters_; }

private:
    enum class SingularPolicy { Raise, ReturnNull };
    std::shared_ptr<const Alg> lookup_impl(const ConfigKey& key, SingularPolicy policy);

    const std::shared_ptr<const CompiledNet> net_;
    const std::vector<TriggerDef> triggers_;
    const CacheOptions opts_;
    CacheCounters counters_;

    mutable std::shared_mutex mtx_;

    std::shared_ptr<FactorStore> factors_ = std::make_shared<FactorStore>();

    // Singular negative cache (LRU)
    std::list<std::pair<ConfigKey, std::pair<std::string, size_t>>> sing_lru_;
    std::unordered_map<ConfigKey, decltype(sing_lru_)::iterator, ConfigKeyHash> sing_map_;
    size_t singular_bytes_ = 0;

    // Algebraic realizations
    std::unordered_map<ConfigKey, std::shared_ptr<const Alg>, ConfigKeyHash> by_key_;
    std::vector<std::shared_ptr<const Alg>> configurations_;
    size_t alg_bytes_ = 0;
    // identity of the next configuration: a running number over the life of the cache, never reset by
    // clear(), so that a configuration retained by an earlier record (old generation) and one built after a clear
    // never share the number that keys their propagators (dyn_map_)
    int32_t next_uid_ = 0;

    // Dynamic propagation payloads (LRU)
    std::list<std::pair<int32_t, std::shared_ptr<Dyn>>> dyn_lru_;      // by configuration id
    std::unordered_map<int32_t, decltype(dyn_lru_)::iterator> dyn_map_;
    size_t active_bytes_ = 0;
    std::shared_ptr<std::atomic<int64_t>> dyn_grown_ = std::make_shared<std::atomic<int64_t>>(0);
    void detach_dyns_locked();
    std::unordered_map<int32_t, int32_t> alg_dyn_builds_;
    std::unordered_map<int32_t, std::shared_ptr<const PairOperator>> fields_;    // field_generator, by configuration id
    struct PassageDecision {
        double tolerance = 0.0;
        std::shared_ptr<const Passage> passage;
    };
    std::unordered_map<int32_t, PassageDecision> passages_;
    std::unordered_map<int32_t, PreciseRows> rows_;    // precise_rows_locked, by configuration id

    void clear_locked();
    void limit_algebraic_locked(size_t budget);
    void evict_dyn_locked(int32_t keep);
    PreciseRows precise_rows_locked(const Alg& alg);
};

} // namespace pwlsim
