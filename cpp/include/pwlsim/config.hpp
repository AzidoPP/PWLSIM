#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/types.hpp"

#include <atomic>
#include <complex>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace pwlsim {

class PreciseFlow;

// the generator (N x N, rows n.. zero, kept with its transpose) and the output rows from the exact stamps
using PreciseRows = std::pair<std::shared_ptr<const PairOperator>, std::shared_ptr<const PairMatrix>>;

// Simulator.precision: the arithmetic of stiff configurations (ConfigurationCache::dynamics; python: config.arithmetic)
constexpr int32_t PRECISION_REQUIRED = 0;   // binary64 unless the configuration's criterion requires the precise arithmetic
constexpr int32_t PRECISION_FAST = 1;       // binary64 only
constexpr int32_t PRECISION_FULL = 2;       // the precise arithmetic for every configuration

struct CacheOptions {
    bool reduce = true;
    double h_base = 1e-6;
    double n_osc = 16.0;
    int32_t levels = 4;
    int32_t chunk = 64;
    int32_t chunk_max = 512;
    double cache_mb = 256.0;
    double alg_mb = 128.0;
    bool use_blocks = true;
    bool lazy_powers = false;
    int32_t precision = PRECISION_REQUIRED;
};

struct DynKey {
    int32_t alg_id = -1;
    uint64_t h_base_bits = 0;
    uint64_t n_osc_bits = 0;
    int32_t levels = 0;
    int32_t chunk = 0;
    int32_t precision = PRECISION_REQUIRED;

    bool operator==(const DynKey& o) const noexcept {
        return alg_id == o.alg_id && h_base_bits == o.h_base_bits &&
               n_osc_bits == o.n_osc_bits && levels == o.levels && chunk == o.chunk && precision == o.precision;
    }
};

struct DynKeyHash {
    size_t operator()(const DynKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.alg_id));
        h = (h * 1315423911ULL) ^ k.h_base_bits;
        h = (h * 1315423911ULL) ^ k.n_osc_bits;
        h = (h * 1315423911ULL) ^ (static_cast<uint64_t>(k.levels) << 32) ^ static_cast<uint32_t>(k.chunk);
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.precision);
        return static_cast<size_t>(h);
    }
};

struct PowerBlock {
    int32_t width = 0;
    int32_t used = 0;
    int32_t n_top = 0;
    int32_t N = 0;
    // Contiguous row-major chunk powers P_top[k] = (Phi^(k+1) - I)[:n_top, :N], k = 0..used-1
    std::vector<double> data;

    const double* row_block(int32_t k) const noexcept {
        return data.data() + static_cast<size_t>(k) * static_cast<size_t>(n_top) * static_cast<size_t>(N);
    }
};

// Number of dyadic levels 0..Lm whose exponentials are built with a configuration's propagation data.  For state
// matrices of n x N >= JET_MIN_NN entries: the scaling level of the Taylor series (s + 2, ||M h 2^-s||_1 <=
// TAYLOR_NORM_LIMIT), or L if that is smaller.  The finer levels Lm+1..L of the dyadic grid (Simulator levels, default
// 50) are near-identity steps; they are evaluated as a Taylor jet of the trajectory (TaylorJet, events.hpp) by the
// start scan and the bisection, and built as matrices only when a consumer asks for one (Dyn::E, Dyn::ensure_fine:
// recorder, results, Jacobians, remainders).  Smaller systems keep all levels (Lm = L): for them the jet's scalar
// work costs about as much as the small products it replaces (measured: flyback / forward / llc 2-8 % slower).
constexpr int32_t JET_MIN_NN = 128;
int32_t dyn_matrix_levels(double norm1_h, int32_t L, int32_t n, int32_t N) noexcept;

// the manifold map of a configuration's normalized constraints (invalid without constraints)
ManifoldMap manifold_map(const NormCons& cons, int32_t n, int32_t m);

struct Dyn {
    int32_t n = 0;
    int32_t N = 0;
    double h = 0.0;
    int32_t L = 0;
    int32_t Lm = 0;     // levels 0..Lm built eagerly; Lm+1..L on demand (ensure_fine)
    int32_t jc = 0;
    double normM = 0.0;
    double rho = 0.0;
    bool use_blocks = true;

    // Compact E_top[0..L], each matrix is (n x N), representing exp(M * h * 2^-j) - I.  Entries Lm+1..L are empty
    // until ensure_fine() (read them through E(l)).
    mutable std::vector<Matrix> E_top;
    Matrix M_src;       // N x N state matrix, for the on-demand fine levels
    // map onto the configuration's constraint manifold: every table is that of the minimal coordinates
    // (levels Pi Phi Pi - I, integrals projected at their base level; kernels.hpp project_top); invalid without
    // constraints
    ManifoldMap proj;
    mutable std::mutex fine_mtx;
    mutable std::atomic<bool> fine_ready{false};
    mutable size_t fine_bytes = 0;

    const Matrix& E(int32_t l) const {
        if (parent && l >= shift) return parent->E(l - shift);
        if (l > Lm && !fine_ready.load(std::memory_order_acquire)) ensure_fine();
        return E_top[static_cast<size_t>(l)];
    }
    // a coarse grid (stride): its levels shift .. L are the levels 0 .. L - shift of parent, which holds it (whoever
    // steps on a stride holds its parent); E_top holds its own levels 0 .. shift - 1
    const Dyn* parent = nullptr;
    int32_t shift = 0;
    void ensure_fine() const;

    // E0_xx extracted for fast recurrence P_k = E0_top + P_{k-1} + E0_xx * P_{k-1}
    Matrix E0_xx; // n x n

    size_t static_nbytes = 0;

    // Lazy power prefix table & lazy first_integrals & lazy centered integral offsets
    mutable std::mutex p_mtx;
    mutable std::shared_ptr<const PowerBlock> p_blk;
    mutable int32_t power_width = 0;

    mutable std::mutex psi_mtx;
    mutable std::shared_ptr<const std::vector<Matrix>> psi1_top;
    mutable std::shared_ptr<const std::vector<Matrix>> pst_top;

    // Certified start-of-interval scan (integrate.cpp certify_scan), built on first use:
    //   scan_eabs   n x N, elementwise max over the levels l = 1..L of |E_top[l]|
    //   scan_rho / scan_sigma  per-level bounds relative to scan_eabs (see config.cpp)
    mutable std::mutex scan_mtx;
    mutable std::vector<double> scan_eabs;
    mutable std::vector<double> scan_rho;    // (L+1) x n: |E_l[k,:]| <= scan_rho[l][k] scan_eabs[k,:]
    mutable std::vector<double> scan_sigma;  // (L+1) x n: max of scan_rho over the levels l..L
    mutable size_t scan_bytes = 0;
    const double* scan_eabs_get() const;                                  // caller holds scan_mtx

    std::shared_ptr<const PowerBlock> get_powers(int32_t kc) const;
    int32_t get_power_width() const;
    std::shared_ptr<const std::vector<Matrix>> get_first_integrals(const Matrix& M) const;
    std::shared_ptr<const std::vector<Matrix>> get_integral_offsets(const Matrix& M) const;
    int32_t chunk_limit(double h_base, int32_t chunk, int32_t chunk_max) const noexcept;
    int32_t bisection_levels(double tol_t) const noexcept;
    size_t resident_bytes() const;
    size_t logical_bytes() const;

    // Cache accounting: the propagation cache charges a Dyn its resident bytes when it is inserted; tables built later
    // (chunk powers, fine levels, integral tables, scan bounds) add their bytes to the cache's growth counter `sink`
    // while the Dyn is in the cache (ConfigurationCache::evict_dyn_locked collects them).
    mutable std::mutex sink_mtx;
    mutable std::shared_ptr<std::atomic<int64_t>> sink;
    void charge(int64_t delta) const {
        std::lock_guard<std::mutex> lk(sink_mtx);
        if (sink) sink->fetch_add(delta, std::memory_order_relaxed);
    }
    // the generator and output rows from the exact stamps (pairs) and the pair tables of levels 0..precise_top (the
    // Taylor level s + 2, state rows, unprojected): set for binary64 stepping on tables from the exact stamps and for
    // the precise flow (extended: the state carried as a pair)
    std::shared_ptr<const PairOperator> precise_M;
    std::shared_ptr<const PairMatrix> precise_Y;
    std::vector<PairMatrix> precise_E;
    bool extended = false;
    int32_t precise_top = -1;
    mutable std::mutex precise_mtx;
    // the pair step table of level l projected, Pi (I + E) Pi - I (applied to any state it gives the stepped state on
    // the constraint manifold), built on first use (python: PreciseFlow.table)
    mutable std::vector<std::shared_ptr<const PairOperator>> projected_E;
    const PairOperator& precise_table(int32_t level) const;
    // the pair step table of 2^b base steps (the projected level 0 doubled b times), built on first use (python:
    // PreciseFlow.power)
    mutable std::vector<std::shared_ptr<const PairOperator>> pair_powers;
    std::shared_ptr<const PairOperator> pair_power(int32_t b) const;
    // the precise flow of the configuration (its guard and slope rows from the exact stamps; events.hpp
    // precise_flow_of), built on first use and kept with the tables it steps on
    mutable std::shared_ptr<const PreciseFlow> flow;
    double error = 0.0;   // relative error per base step of the propagated state (info['stiffness'])

    // The coarse grid of 2^j base steps (j >= 1) of a binary64 propagator: levels 0..j-1 doubled from level 0, levels
    // j..L+j those of this propagator (the same Taylor point), its own powers; built on first use and kept with this
    // propagator (its bytes charged to it).  Interval propagation steps on it once the oscillatory modes that set the
    // base step have decayed below the guards' event tolerances (StepTiers, choose_stride).
    std::shared_ptr<const Dyn> stride(int32_t j, double table_error) const;
    // the binary64 table of 2^i base steps: level 0 doubled i times, projected (built on first use, kept and charged
    // with this propagator; the coarse grids' levels and the arithmetic criterion of their steps read them)
    const Matrix& doubled(int32_t i) const;
    mutable std::mutex doubled_mtx;
    mutable std::vector<Matrix> doubled_levels;
    mutable std::mutex stride_mtx;
    mutable std::vector<std::shared_ptr<const Dyn>> strides;
};

// The decay tiers of a configuration's base step (ConfigurationCache::step_tiers; python: config.step_tiers): the
// clusters of the oscillatory modes that limit its base step (decay_clusters: invariant subspaces of the complex Schur
// form of the balanced state matrix, separated from the rest of the spectrum), fastest first.  Tier k, a cluster of m
// eigenvalues: its part of the state's deviation from the constant-input equilibrium w = l z (m x N, the left map
// refined once from its compensated residual), its part in guard i at time t bounded by gain_i |w|_2 e^{-rate t}
// sum_{q<m} (nu t)^q / q!.  stride[k]: the coarse grid
// 2^stride[k] base steps once tiers 0..k have decayed (0: no coarser grid).  Empty for a configuration that is not
// stepped in binary64 or whose fastest cluster does not decay or is not separated.
struct StepTiers {
    double h0 = 0.0;                 // the base step they belong to
    int32_t K = 0;
    std::vector<double> rate;        // sigma = -max Re lambda over the cluster > 0
    std::vector<int32_t> size;       // m
    std::vector<double> nu;          // ||N||_F of the cluster's triangular block (0 for m = 1)
    std::vector<double> accuracy;    // normwise accuracy of the cluster's subspace: unit + eps ||T||_F / sep
    double rounding = 0.0;           // unit: the rounding of the products l z (componentwise)
    std::vector<double> wx, wu;      // the refined left map's error dW over D^-1 x, and through Tr^-1 over D^-1 B u:
                                     // the error of l z is at most rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 +
                                     // uerr |u| (python: config.step_tiers)
    std::vector<double> dinv;        // n: D^-1 of the balancing
    Matrix uerr;                     // K x (N - n): the input coefficients' error per input column (|u| weights)
    std::vector<int32_t> first;      // K + 1: the rows of tier k in lre / lim are first[k] .. first[k + 1] - 1
    Matrix lre, lim;                 // (sum m) x N: real and imaginary part of l
    Matrix labs;                     // K x N: the column 2-norms of l
    Matrix gain;                     // K x n_ev: 2 (|Q1^T D c_i|_2 + accuracy |D c_i|_2)
    std::vector<int32_t> stride;     // K
    std::vector<double> stride_error;  // K: the table error per step of that grid (Dyn::error less the rounding)
};
// the margin of the decayed modes: their parts in every guard sum to below MODE_CONTENT_MARGIN times the guard's event
// tolerance (python: constants.MODE_CONTENT_MARGIN)
constexpr double MODE_CONTENT_MARGIN = 1e-3;
// rounding unit of the Schur form, its reordering and the mode coefficients, in units of n eps (python:
// constants.MODE_ROUNDING_UNIT)
constexpr double MODE_ROUNDING_UNIT = 64.0;
// real flops per n^3 of the decay tiers' complex Schur form with Schur vectors (25 n^3 complex multiply-adds; python:
// constants.MODE_TIER_COST)
constexpr double MODE_TIER_COST = 100.0;

struct Alg {
    ConfigKey key;
    int32_t id = -1;
    double rcond = 0.0;

    Matrix M;       // N x N (top n rows non-zero)
    Matrix M_top;   // n x N
    Matrix A;       // n x n
    Matrix Y;       // n_out x N
    Matrix Ydi;     // nd x N
    Matrix Ydv;     // nd x N
    Matrix Ydi_abs; // nd x N
    Matrix Ydv_abs; // nd x N
    std::vector<double> d_sens; // nd
    std::vector<double> d_self; // nd signed self-sensitivity of each diode current to its own row source
    Matrix seg_u;   // nmode x N: the mode blocks' inputs u = seg_u z (segments.hpp)

    NormCons cons;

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
    mutable bool has_tiers = false;
    mutable StepTiers tiers;

    void ensure_eigvals() const;
    const BalancedFlow& get_balanced_flow() const;
};

struct CacheCounters {
    std::atomic<int64_t> dyn_evicted{0};
    std::atomic<int64_t> dyn_rebuilt{0};
    std::atomic<int64_t> trims{0};
    std::atomic<int64_t> clears{0};           // explicit clear() (Simulator.clear_cache, add_trigger, ...)
    std::atomic<int64_t> trigger_clears{0};   // update_triggers(): the trigger signature changed at a sync
    std::atomic<int64_t> configs_built{0};
    std::atomic<int64_t> elementary_hits{0};
    std::atomic<int64_t> elementary_misses{0};
    std::atomic<int64_t> elementary_evicted{0};
    std::atomic<int64_t> n_alg{0};
    std::atomic<int64_t> n_dyn{0};
    std::atomic<uint64_t> t_alg_ns{0};
    std::atomic<uint64_t> t_dyn_ns{0};
};

class ConfigurationCache {
public:
    ConfigurationCache(std::shared_ptr<const CompiledNet> net,
                       std::vector<TriggerDef> triggers = {},
                       CacheOptions opts = {});

    std::shared_ptr<ConfigurationCache> new_generation(
        std::shared_ptr<const CompiledNet> new_net,
        std::vector<TriggerDef> triggers,
        CacheOptions opts) const;

    void update_triggers(std::vector<TriggerDef> triggers);
    void update_options(const CacheOptions& opts);
    void clear();
    void trim();
    void clear_dyns();

    struct StatsSnapshot {
        size_t configs = 0;
        size_t dyn_count = 0;
        size_t factor_count = 0;
        size_t lu_count = 0;
        size_t struct_count = 0;
        size_t elem_count = 0;
        size_t alg_bytes = 0;
        size_t active_bytes = 0;
        size_t lu_bytes = 0;
        size_t structure_bytes = 0;
        size_t elementary_bytes = 0;
        size_t singular_bytes = 0;
        double cache_mb = 0.0;
        double alg_mb = 0.0;
        int64_t dyn_evicted = 0;
        int64_t dyn_rebuilt = 0;
        int64_t trims = 0;
        int64_t clears = 0;
        int64_t trigger_clears = 0;
        int64_t configs_built = 0;
        int64_t elementary_hits = 0;
        int64_t elementary_misses = 0;
        int64_t elementary_evicted = 0;
    };
    StatsSnapshot stats_snapshot() const;

    std::shared_ptr<const Alg> lookup(const ConfigKey& key);
    // A singular trial is an outcome of a complementarity pivot. Other failures propagate.
    std::shared_ptr<const Alg> lookup_candidate(const ConfigKey& key);
    PreciseRows precise_rows(const Alg& alg);
    // the generator from the exact stamps of a stiff configuration (eps |M|_1 h above the event tolerance with its own
    // base step h), null for any other: the Lie fields of the instantaneous solver's verdicts at a crossing are read
    // in pair arithmetic for a stiff configuration, decided a priori, the same whether it is propagated or only
    // evaluated (python: ConfigurationCache.field_generator)
    std::shared_ptr<const PairOperator> field_generator(const Alg& alg);
    // the standard step h of a configuration as dynamics() chooses it (python: ConfigurationCache.base_step)
    double base_step(const Alg& alg) const;
    std::shared_ptr<const Dyn> dynamics(const std::shared_ptr<const Alg>& alg);
    // the decay tiers of alg's base step d0 = dynamics(alg) (built once per configuration)
    const StepTiers& step_tiers(const Alg& alg, const Dyn& d0) const;

    std::vector<std::shared_ptr<const Alg>> retain_configurations() const;
    size_t config_count() const;
    size_t alg_count() const;
    size_t dyn_count() const;
    size_t factor_count() const;
    std::shared_ptr<const CompiledNet> net() const { return net_; }
    CacheOptions options() const {
        std::shared_lock<std::shared_mutex> lk(mtx_);
        return opts_;
    }
    const CacheCounters& counters() const { return counters_; }

private:
    enum class SingularPolicy { Raise, ReturnNull };
    std::shared_ptr<const Alg> lookup_impl(const ConfigKey& key, SingularPolicy policy);
    struct ElemKey {
        int32_t n_top = 0;
        int32_t N = 0;
        uint64_t h_bits = 0;
        int32_t levels = 0;
        std::vector<double> m_top_data;
        bool operator==(const ElemKey& o) const noexcept {
            return n_top == o.n_top && N == o.N && h_bits == o.h_bits &&
                   levels == o.levels && m_top_data == o.m_top_data;
        }
    };
    struct ElemKeyHash {
        size_t operator()(const ElemKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.n_top) * 1315423911ULL ^ k.h_bits ^ k.levels;
            for (double v : k.m_top_data) {
                uint64_t u;
                std::memcpy(&u, &v, sizeof(u));
                h ^= u + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return static_cast<size_t>(h);
        }
    };

    struct SingKey {
        ConfigKey key;
        bool reduce = true;
        bool operator==(const SingKey& o) const noexcept {
            return reduce == o.reduce && key == o.key;
        }
    };
    struct SingKeyHash {
        size_t operator()(const SingKey& s) const noexcept {
            return ConfigKeyHash{}(s.key) ^ (s.reduce ? 0x55555555ULL : 0ULL);
        }
    };

    std::shared_ptr<const CompiledNet> net_;
    std::vector<TriggerDef> triggers_;
    CacheOptions opts_;
    CacheCounters counters_;

    mutable std::shared_mutex mtx_;

    // Factor entries keyed by switch/diode prefix (reusable across matching g_fingerprint!)
    std::unordered_map<ConfigKey, FactorEntry, ConfigKeyHash> factors_;
    size_t lu_bytes_ = 0;
    size_t structure_bytes_ = 0;

    // Singular negative cache (LRU)
    std::list<std::pair<SingKey, std::pair<std::string, size_t>>> sing_lru_;
    std::unordered_map<SingKey, decltype(sing_lru_)::iterator, SingKeyHash> sing_map_;
    size_t singular_bytes_ = 0;

    // Elementary expm snapshots (LRU)
    std::list<std::pair<ElemKey, std::pair<std::vector<Matrix>, size_t>>> elem_lru_;
    std::unordered_map<ElemKey, decltype(elem_lru_)::iterator, ElemKeyHash> elem_map_;
    size_t elementary_bytes_ = 0;

    // Algebraic realizations
    std::unordered_map<ConfigKey, std::shared_ptr<const Alg>, ConfigKeyHash> by_key_;
    std::vector<std::shared_ptr<const Alg>> configurations_;
    size_t alg_bytes_ = 0;
    // identity of the next configuration: a running number over the life of the cache, never reset by
    // clear(), so that a configuration retained by an earlier record (old generation) and one built after a clear
    // never share the number that keys their propagators (dyn_map_)
    int32_t next_uid_ = 0;

    // Dynamic propagation payloads (LRU)
    std::list<std::pair<DynKey, std::pair<std::shared_ptr<Dyn>, size_t>>> dyn_lru_;
    std::unordered_map<DynKey, decltype(dyn_lru_)::iterator, DynKeyHash> dyn_map_;
    size_t active_bytes_ = 0;
    std::shared_ptr<std::atomic<int64_t>> dyn_grown_ = std::make_shared<std::atomic<int64_t>>(0);
    void detach_dyns_locked();
    std::unordered_map<int32_t, int32_t> alg_dyn_builds_;
    // field_generator: the decision by configuration id, with the precision setting and base step it was taken for
    struct FieldDecision {
        int32_t precision = PRECISION_REQUIRED;
        double h = 0.0;
        std::shared_ptr<const PairOperator> generator;
    };
    std::unordered_map<int32_t, FieldDecision> fields_;
    std::unordered_map<int32_t, PreciseRows> rows_;    // precise_rows_locked, by configuration id

    FactorEntry& get_or_build_lu_locked(const ConfigKey& fkey, const Matrix& G);
    const ReduceStruct& get_or_build_struct_locked(const ConfigKey& fkey, const Matrix& G, const ConfigKey& key);
    void clear_locked();
    void limit_algebraic_locked(size_t budget);
    void trim_elementary_locked(size_t budget);
    void evict_dyn_locked(const DynKey* keep_key = nullptr);
    std::shared_ptr<const Alg> build_alg_locked(const ConfigKey& key, int32_t uid);

    void assemble_locked(const ConfigKey& key, Matrix& G, Matrix& rhs_all) const;
    PreciseRows precise_rows_locked(const Alg& alg);
    void physical_system_locked(const Alg& alg, Matrix& G, Matrix& rhs, std::vector<int32_t>& replaced);
    std::vector<Matrix> levels_locked(const Matrix& M, const Matrix& M_top, double h, int32_t levels);
};

} // namespace pwlsim
