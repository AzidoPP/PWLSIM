#pragma once

// The propagator of a configuration: the arithmetic and the base step it steps with and the tables of those steps.
#include "pwlsim/kernels.hpp"
#include "pwlsim/pair.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/types.hpp"

#include <atomic>
#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace pwlsim {

struct Alg;
struct CacheOptions;
class PreciseFlow;

// The arithmetic of the steps of a configuration and the relative error per step of the state on them
struct StepArithmetic {
    enum Kind {
        Binary64,       // tables of the binary64 generator
        ExactTables,    // tables of the generator from the exact stamps in pair arithmetic, rounded once for binary64 stepping
        PreciseFlow     // the precise flow: the state carried as a pair on those tables
    } kind = Binary64;
    double error = 0.0;
};
// whether the rounding of the rates of configuration a over the step h exceeds the event tolerance
bool stiff(const Alg& a, double h);
// The arithmetic of steps h of configuration a under a precision setting: binary64 where eps |M|_1 h, or above it the
// structural error of the binary64 tables (table(): that of h, `doublings` levels above its Taylor series), is within the event
// tolerance; in a stiff configuration the precise flow where a diode current read from the state (guard_rate) misses the
// tolerance: there a turn-on or turn-off can fall inside a fast transient that binary64 does not resolve, while without a stiff
// mode the crossing is located as in any circuit; else tables from the exact stamps.  Settings: fast, binary64 only; full, the
// precise flow for every stiff configuration and tables from the exact stamps for every other one.  The error of steps on
// tables from the exact stamps is their pair rounding, that of the precise flow has the one of the stepped state besides
StepArithmetic choose_arithmetic(const CompiledNet& net, const Alg& a, double h, int32_t doublings, int32_t precision,
                                 const std::function<const Matrix&()>& table);

constexpr double MODE_SURVIVES = 30.0;   // a mode that decays by e^-30 within the step it asks for asks for none
// the step pi / (n_osc |Im lambda|) that an oscillatory mode of eigenvalue lambda asks for, infinite for any other mode
double mode_step(std::complex<double> lambda, double n_osc);
// the base step of configuration a: that of its fastest oscillatory mode, at most the setting h_base
double base_step(const Alg& a, const CacheOptions& settings);

struct PowerBlock {
    int32_t used = 0;
    int32_t n_top = 0;
    int32_t N = 0;
    // Contiguous row-major chunk powers P_top[k] = (Phi^(k+1) - I)[:n_top, :N], k = 0..used-1
    std::vector<double> data;

    const double* row_block(int32_t k) const noexcept {
        return data.data() + static_cast<size_t>(k) * static_cast<size_t>(n_top) * static_cast<size_t>(N);
    }
};

// The dyadic levels 0..Lm whose exponentials are built with a propagator (Dyn::Lm).  For state matrices of n x N >=
// JET_MIN_NN entries: the scaling level of the Taylor series (s + 2, ||M h 2^-s||_1 <= TAYLOR_NORM_LIMIT), or L if that
// is smaller.  The finer levels Lm+1..L of the dyadic grid (Simulator levels, default 50) are near-identity steps; they are
// evaluated as a Taylor jet of the trajectory (TaylorJet, events.hpp) by the start scan and the bisection, and built as
// matrices only when a consumer asks for one (Dyn::E, Dyn::ensure_fine: recorder, results, Jacobians, remainders).  Smaller systems keep all levels (Lm = L): for them the jet's scalar
// work costs about as much as the small products it replaces (measured: flyback / forward / llc 2-8 % slower).
constexpr int32_t JET_MIN_NN = 128;

struct Dyn {
    int32_t n = 0;
    int32_t N = 0;
    double h = 0.0;
    int32_t L = 0;
    int32_t Lm = 0;     // levels 0..Lm built eagerly; Lm+1..L on demand (ensure_fine)
    double normM = 0.0;
    double rho = 0.0;

    // Compact E_top[0..L], each matrix is (n x N), representing exp(M * h * 2^-j) - I.  Entries Lm+1..L are empty
    // until ensure_fine() (read them through E(l)).
    mutable std::vector<Matrix> E_top;
    Matrix M_src;       // N x N state matrix the levels are of, for the on-demand fine ones (that of precise_M rounded, if set)
    // map onto the configuration's constraint manifold: every table is that of the minimal coordinates
    // (levels Pi Phi Pi - I; kernels.hpp project_top); invalid without constraints
    std::shared_ptr<const ManifoldMap> proj;
    std::shared_ptr<const PairManifold> precise_proj;   // the same map as pairs, of a propagator with precise_M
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

    // chunk powers, built on demand
    mutable std::mutex p_mtx;
    mutable std::shared_ptr<const PowerBlock> p_blk;
    mutable int32_t power_width = 0;

    std::shared_ptr<const PowerBlock> get_powers(int32_t kc) const;
    int32_t get_power_width() const;
    int32_t bisection_levels(double tol_t) const noexcept;
    size_t resident_bytes() const;

    // Cache accounting: the propagation cache charges a Dyn its resident bytes when it is inserted; tables built later
    // (chunk powers, fine levels) add their bytes to the cache's growth counter `sink` while the Dyn is in the cache
    // (ConfigurationCache::evict_dyn_locked collects them).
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
    // the configuration with the generator, output and guard rows of the exact stamps, rounded once: its states follow this
    // generator, and a rate |M| times a difference of them has a meaning in its rows only (null: the tables are those of
    // the binary64 solve)
    std::shared_ptr<const Alg> stepped;
    bool extended = false;
    int32_t precise_top = -1;
    mutable std::mutex precise_mtx;
    // the pair step table of level l projected, Pi (I + E) Pi - I (applied to any state it gives the stepped state on
    // the constraint manifold), built on first use
    mutable std::vector<std::shared_ptr<const PairOperator>> projected_E;
    const PairOperator& precise_table(int32_t level) const;
    // the pair step table of 2^b base steps (the projected level 0 doubled b times), built on first use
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

// the propagator of configuration a; exact_rows: its rows from the exact stamps, asked for only where its arithmetic takes them
std::shared_ptr<Dyn> build_propagator(const CompiledNet& net, const std::shared_ptr<const Alg>& a, const CacheOptions& settings,
                                      const std::vector<TriggerDef>& triggers, const std::function<PreciseRows()>& exact_rows);

} // namespace pwlsim
