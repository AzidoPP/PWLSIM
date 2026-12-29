#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/propagator.hpp"
#include "pwlsim/tiers.hpp"
#include "pwlsim/types.hpp"

#include <atomic>
#include <complex>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace pwlsim {

// Simulator.precision: the arithmetic of stiff configurations (StepArithmetic); 0, not stated, has no cache
constexpr int32_t PRECISION_REQUIRED = 1;   // binary64 unless the configuration's criterion requires the precise arithmetic
constexpr int32_t PRECISION_FAST = 2;       // binary64 only
constexpr int32_t PRECISION_FULL = 3;       // the precise arithmetic for every configuration

// The settings a cache is built with (pwlsim/options.py, scope 'cache'): what its configurations and propagators depend on,
// and its budgets
struct CacheOptions {
    int32_t precision = 0;
    bool reduce = false;
    double h_base = 0.0;
    double n_osc = 0.0;
    int32_t levels = 0;
    int32_t chunk = 0;
    double cache_mb = 0.0;
    double alg_mb = 0.0;

    bool operator==(const CacheOptions&) const = default;
};

struct Alg {
    ConfigKey key;
    int32_t id = -1;
    // of a configuration whose rows are those of the exact stamps (Dyn::stepped): the one from the binary64 solve
    std::shared_ptr<const Alg> solved;
    double rcond = 0.0;

    Matrix M;       // N x N (top n rows non-zero)
    Matrix M_top;   // n x N
    Matrix A;       // n x n
    double norm = 0.0;   // |M|_1
    Matrix Y;       // n_out x N
    Matrix Ydi;     // nd x N
    Matrix Ydv;     // nd x N
    Matrix Ydi_abs; // nd x N
    Matrix Ydv_abs; // nd x N
    std::vector<double> d_sens; // nd
    std::vector<double> d_self; // nd signed self-sensitivity of each diode current to its own row source
    Matrix seg_u;   // nmode x N: the mode blocks' inputs u = seg_u z (segments.hpp)

    NormCons cons;
    PairManifold onto;       // the map onto the constraints by the least energy
    Matrix free;             // dim x k: the directions of the unknowns that the redundant equations of its constraints leave free

    // Guard / event rows
    Matrix Cev;     // n_ev x N
    Matrix Cabs;    // n_ev x N
    Matrix CevM;    // n_ev x N
    std::vector<EventId> ev_id;
    std::vector<int32_t> ev_kind;
    std::vector<int32_t> ev_el;
    std::vector<int32_t> ev_sk;
    std::unordered_map<EventId, int32_t, EventIdHash> ev_row;
    std::vector<int32_t> ev_irows;
    std::vector<int32_t> ev_iel;
    std::vector<int32_t> ev_vrows;
    std::vector<int32_t> ev_vel;

    size_t nbytes = 0;

    // Lazy cached eigenvalues of A & balanced flow of M
    mutable std::mutex eig_mtx;
    mutable bool has_eig = false;
    mutable std::vector<std::complex<double>> eig_A;
    mutable double eig_rho = 0.0;
    mutable double eig_omega_max = 0.0;
    mutable double eig_decay_max = 0.0;

    mutable std::mutex bf_mtx;
    mutable bool has_bf = false;
    mutable BalancedFlow bf;

    // the slow subspaces of the structural error of this configuration's tables at the steps met (precise_flow.hpp)
    mutable SlowBounds slow_bounds;

    mutable std::mutex tier_mtx;
    mutable std::optional<StepTiers> tiers;

    void ensure_eigvals() const;
    const BalancedFlow& get_balanced_flow() const;
};

// the currents and the voltages less the forward voltages of the diodes, with their absolute values, from the output rows Y
void diode_rows(const CompiledNet& net, const Matrix& Y, Alg& a);

// configuration `solved` with the generator and output rows of its exact stamps, rounded once, in place of those of the binary64
// solve (Dyn::stepped); the rates of its eigenvalues are those already found
std::shared_ptr<const Alg> on_exact_rows(const CompiledNet& net, const std::shared_ptr<const Alg>& solved, const Matrix& generator,
                                         const Matrix& output, const std::vector<TriggerDef>& triggers);

// the rate M z of the state z = [x; u] in configuration a, zero for the inputs
std::vector<double> flow_rate(const Alg& a, const double* z);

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

    // an empty cache that goes on counting where this one stands and takes over its factors where they are of the same matrix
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
        size_t factor_count = 0;
        size_t lu_count = 0;
        size_t struct_count = 0;
        size_t alg_bytes = 0;
        size_t active_bytes = 0;
        size_t lu_bytes = 0;
        size_t structure_bytes = 0;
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
    size_t dyn_count() const;
    size_t factor_count() const;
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

    // Factor entries keyed by switch/diode prefix (reusable across matching g_fingerprint!)
    std::unordered_map<ConfigKey, FactorEntry, ConfigKeyHash> factors_;
    size_t lu_bytes_ = 0;
    size_t structure_bytes_ = 0;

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

    FactorEntry& get_or_build_lu_locked(const ConfigKey& fkey, const Matrix& G);
    const ReduceStruct& get_or_build_struct_locked(const ConfigKey& fkey, const Matrix& G, const ConfigKey& key);
    void clear_locked();
    void limit_algebraic_locked(size_t budget);
    void evict_dyn_locked(int32_t keep);
    std::shared_ptr<const Alg> build_alg_locked(const ConfigKey& key, int32_t uid);
    PreciseRows precise_rows_locked(const Alg& alg);
};

} // namespace pwlsim
