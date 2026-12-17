#pragma once

#include "pwlsim/record.hpp"
#include "pwlsim/types.hpp"

#include <atomic>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pwlsim {

struct BalanceResult {
    double P_in = 0.0;
    double P_sink = 0.0;
    double P_diss = 0.0;
    double P_store = 0.0;
    double P_store_elements = 0.0;
    double residual = 0.0;
    double rel = 0.0;
    double tellegen = 0.0;
    double storage_check = 0.0;
};

struct PeakResult {
    double min = INF;
    double max = -INF;
    bool has_t_min = false;
    double t_min = 0.0;
    bool has_t_max = false;
    double t_max = 0.0;
};

struct FourierInfo {
    int32_t eform = 0;
    int32_t evaluations = 0;
    bool has_error_bound = false;
    double error_bound = 0.0;
    double scale = 0.0;
    bool has_parseval = false;
    double parseval = 0.0;
};

struct AuditResult {
    bool ok = true;
    double worst = 0.0;
    double v_excess = 0.0;
    std::string v_diode;
    bool has_v_t = false;
    double v_t = 0.0;
    double i_negative = 0.0;
    std::string i_diode;
    bool has_i_t = false;
    double i_t = 0.0;
    double reverse_charge = 0.0;
    std::string reverse_diode;
};

struct SplitStateStats {
    double t = 0.0;
    double int_i = 0.0;
    double int_i2 = 0.0;
    double int_vi = 0.0;
};

struct SplitResult {
    SplitStateStats on;
    SplitStateStats off;
};

// Output extras (Python options.py): exact_peaks, refine_moments, refine_samples; bit flags of the C API
enum : int32_t { EXTRA_EXACT_PEAKS = 1, EXTRA_REFINE_MOMENTS = 2, EXTRA_REFINE_SAMPLES = 4, EXTRAS_FULL = 7 };

struct ExtrasScope {
    bool m0, s0;
    ExtrasScope(bool moments, bool samples) : m0(g_refine_moments), s0(g_refine_samples) {
        g_refine_moments = moments;
        g_refine_samples = samples;
    }
    ~ExtrasScope() { g_refine_moments = m0; g_refine_samples = s0; }
};

class SimResult {
public:
    SimResult() = default;
    SimResult(Recorder&& rec, double period, std::string kind = "transient");

    double span() const noexcept { return t1 - t0; }

    // Lazy single-expression & single-element queries
    double integral_expr(const double* coef, double c0) const;
    double avg_expr(const double* coef, double c0) const;
    double integral_sq_expr(const double* coef, double c0) const;
    double mean_square_expr(const double* coef, double c0) const;
    double rms_expr(const double* coef, double c0) const;
    double integral_prod_expr(const double* coef_a, double c0_a,
                              const double* coef_b, double c0_b) const;

    double energy_element(const std::string& el_name) const;
    double power_element(const std::string& el_name) const;

    // Bulk totals, each part computed once on first request: ensure_vi (int v i dt of every element: balance,
    // losses, energies), ensure_I1 / ensure_I2 (int y dt, int y^2 dt of every output; the moments of the outputs
    // that cancel are refined per row, the expensive part).  ensure_totals = all three.
    void ensure_totals() const;
    void ensure_vi() const;
    void ensure_I1() const;
    void ensure_I2() const;
    const std::vector<double>& I1_all() const { ensure_I1(); return I1_; }
    const std::vector<double>& I2_all() const { ensure_I2(); return I2_; }
    const std::vector<std::pair<std::string, double>>& losses_list() const;
    BalanceResult balance() const;

    double stored_energy(const double* z_or_null, bool at_end = true) const;

    void wave(const double* coef, double c0, bool include_events,
              std::vector<double>& t_out, std::vector<double>& y_out) const;
    void uniform_samples(const double* coef, double c0,
                         std::vector<double>& t_out, std::vector<double>& y_out) const;
    void integral_wave(const double* coef, double c0,
                       std::vector<double>& t_out, std::vector<double>& y_out) const;
    double value(const double* coef, double c0, double t) const;

    // mode -1: the result's exact_peaks switch, 0: sampled (largest sampled value), 1: exact (extrema mesh)
    PeakResult peak(const double* coef, double c0, int32_t mode = -1, int32_t ncand = 3) const;
    PeakResult peak_sampled(const double* coef, double c0, int32_t ncand) const;
    // work of the peak queries so far (python Result.peak_work): root solves (a bisection of the sampled method counts
    // as one), states composed inside a piece
    int64_t peak_roots() const noexcept { return peak_roots_.load(std::memory_order_relaxed); }
    int64_t peak_states() const noexcept { return peak_states_.load(std::memory_order_relaxed); }

    // output extras of this record (from the engine at recording time)
    int32_t extras = EXTRAS_FULL;
    bool refine_moments() const noexcept { return (extras & EXTRA_REFINE_MOMENTS) != 0; }
    bool refine_samples() const noexcept { return (extras & EXTRA_REFINE_SAMPLES) != 0; }

    // method: 0=auto, 1=resolvent, 2=eform
    std::vector<std::complex<double>> fourier(
        const double* coef, double c0, int32_t nmax,
        double T_override = 0.0, int32_t method = 0,
        FourierInfo* info_out = nullptr) const;

    AuditResult audit(double rtol = 1e-6) const;
    SplitResult split(const std::string& sw_or_diode_name) const;

    std::shared_ptr<const CompiledNet> net;
    std::shared_ptr<ConfigurationCache> cache;
    std::vector<TriggerDef> triggers;
    std::vector<std::shared_ptr<FactoredPiece>> pieces;
    std::vector<SampleBlock> samples;
    std::vector<RecordedEvent> events;

    double t0 = 0.0;
    double t1 = 0.0;
    double T = 0.0;
    std::string kind = "transient";
    std::vector<double> z0;
    std::vector<double> z1;
    ConfigKey key_start;
    ConfigKey final_key;
    std::vector<int32_t> gv0;
    std::vector<int32_t> gv_end;

    std::vector<double> viq_audit;
    bool has_viq_audit = false;
    bool near_ideal = true;
    bool canonical_peaks = false;
    bool store_integrals = true;

    // the state of piece i at offset tau (a sliding segment: its flow)
    void piece_state(size_t i, double tau, std::vector<double>& z) const { state_at_piece(*pieces[i], tau, z, nullptr); }

private:
    mutable std::atomic<int64_t> peak_roots_{0};
    mutable std::atomic<int64_t> peak_states_{0};
    mutable std::mutex mtx_;
    mutable bool has_totals_ = false;   // I1_ and I2_ (both)
    mutable bool has_I1_ = false;
    mutable bool has_I2_ = false;
    mutable bool has_vi_ = false;
    mutable std::vector<double> I1_;
    mutable std::vector<double> I2_;
    mutable std::vector<std::pair<std::string, double>> vi_list_;
    mutable std::unordered_map<std::string, double> vi_map_;
    mutable std::vector<std::pair<std::string, double>> losses_cache_;
    mutable bool has_losses_ = false;

    // peak(): one-step propagators E(s) = e^{M s} - I (top n rows) of the extrema mesh, per configuration and
    // nominal mesh step (the same few steps recur on every piece of a configuration and in every query)
    struct StepKey {
        const Alg* alg = nullptr;
        uint64_t step_bits = 0;
        bool operator==(const StepKey& o) const noexcept { return alg == o.alg && step_bits == o.step_bits; }
    };
    struct StepKeyHash {
        size_t operator()(const StepKey& k) const noexcept {
            return std::hash<const void*>()(k.alg) ^ (std::hash<uint64_t>()(k.step_bits) * 0x9E3779B97F4A7C15ULL);
        }
    };
    mutable std::mutex step_mtx_;
    mutable std::unordered_map<StepKey, std::shared_ptr<const Matrix>, StepKeyHash> step_cache_;
    std::shared_ptr<const Matrix> mesh_step(const Alg& alg, double step) const;
    // fills mesh_step's cache with the dyadic chain top 2^-l, l = 0 .. levels (one exponential)
    void mesh_chain(const Alg& alg, double top, int32_t levels) const;
    // peak(): the extrema mesh of a piece and its states (rows), shared by the queries; kept per piece while the
    // grids of the result stay within the propagation cache budget (cache_mb)
    struct MeshGrid {
        std::vector<double> mesh;   // offsets from the piece start
        std::vector<double> grid;   // mesh.size() x N
    };
    mutable std::mutex grid_mtx_;
    mutable std::unordered_map<const FactoredPiece*, std::shared_ptr<const MeshGrid>> grid_cache_;
    mutable size_t grid_bytes_ = 0;
    std::shared_ptr<const MeshGrid> mesh_grid(const FactoredPiece& piece, int64_t& states) const;
    void eval_expr_row(const Alg& alg, const double* coef, double c0, std::vector<double>& r_out) const;
    // the expression row of a piece: N long, or 2N (configuration A's row, then B's) for a sliding piece
    void eval_piece_row(const FactoredPiece& p, const double* coef, double c0, std::vector<double>& r_out) const;
    // the output matrix of a piece: its configuration's Y, or [Y_A | Y_B] (n_out x 2N) for a sliding piece
    const Matrix& piece_Y(const FactoredPiece& p) const;
    mutable std::map<const FactoredPiece*, Matrix> pair_Y_;
    mutable std::mutex pair_mtx_;
    int32_t single_pure_output(const double* coef, double c0) const noexcept;
    std::shared_ptr<const Dyn> get_piece_dyn(const FactoredPiece& piece) const;
    void state_at_piece(const FactoredPiece& piece, double tau, std::vector<double>& z_out,
                        void* trie_memo = nullptr) const;
};

} // namespace pwlsim
