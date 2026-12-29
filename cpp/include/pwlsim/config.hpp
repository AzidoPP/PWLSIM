#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/propagator.hpp"
#include "pwlsim/tiers.hpp"
#include "pwlsim/types.hpp"

#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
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

// The factors of the network matrices of the configurations met and the structures of their reductions, by the states of the
// switches and diodes: the matrix depends on neither the segments and modes nor the triggers and settings.  The generations of a
// cache with one matrix (CompiledNet::g_fingerprint) share a store; an entry stays as long as the store
class FactorStore {
public:
    const LUFactor& lu(const ConfigKey& states, const Matrix& G);
    // ... of a matrix G whose factors have been asked for
    const ReduceStruct& structure(const CompiledNet& net, const ConfigKey& states, const Matrix& G);
    struct Usage {
        size_t entries = 0, factors = 0, structures = 0;        // factors: the regular ones
        size_t lu_bytes = 0, structure_bytes = 0;
    };
    Usage usage() const;
private:
    struct Entry {
        std::optional<LUFactor> lu;
        std::optional<ReduceStruct> structure;
    };
    mutable std::mutex mtx_;
    std::unordered_map<ConfigKey, Entry, ConfigKeyHash> entries_;
    Usage usage_;
};

// configuration `key` from the solve of its equations, numbered id; without `reduce` one with redundant equations is singular
// (PwlException PWL_ERR_SINGULAR)
std::shared_ptr<const Alg> build_configuration(const CompiledNet& net, const ConfigKey& key, int32_t id, bool reduce,
                                               const std::vector<TriggerDef>& triggers, FactorStore& factors);
// the rows of configuration a from the exact stamps
PreciseRows exact_rows(const CompiledNet& net, const Alg& a);

} // namespace pwlsim
