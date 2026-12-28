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
    int32_t v_diode = -1;        // indices of diodes, -1: none
    double v_t = 0.0;
    double i_negative = 0.0;
    int32_t i_diode = -1;
    double i_t = 0.0;
    double reverse_charge = 0.0;
    int32_t reverse_diode = -1;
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

class SimResult {
public:
    SimResult(Recorder&& rec, double period);

    double span() const noexcept { return t1 - t0; }

    double integral_expr(const double* coef, double c0) const;
    double integral_sq_expr(const double* coef, double c0) const;
    double integral_prod_expr(const double* coef_a, double c0_a,
                              const double* coef_b, double c0_b) const;

    double energy_element(const std::string& el_name) const;
    // int v i dt of every element that is no coupling, in the order of the elements
    void energies(double* out) const;

    void wave(const double* coef, double c0, bool include_events,
              std::vector<double>& t_out, std::vector<double>& y_out) const;
    void integral_wave(const double* coef, double c0,
                       std::vector<double>& t_out, std::vector<double>& y_out) const;
    // the output at the start (right limit) or the end (left limit) of the record
    double value(const double* coef, double c0, bool at_end) const;

    // mode -1: the result's exact_peaks switch, 0: sampled (largest sampled value), 1: exact (extrema mesh)
    PeakResult peak(const double* coef, double c0, int32_t mode = -1, int32_t ncand = 3) const;
    // work of the peak queries so far (Result.peak_work): root solves (a bisection of the sampled method counts
    // as one), states composed inside a piece
    int64_t peak_roots() const noexcept { return peak_roots_.load(std::memory_order_relaxed); }
    int64_t peak_states() const noexcept { return peak_states_.load(std::memory_order_relaxed); }

    // output extras of this record (from the engine at recording time)
    int32_t extras = EXTRAS_FULL;

    // method: 0=auto, 1=resolvent, 2=eform
    std::vector<std::complex<double>> fourier(
        const double* coef, double c0, int32_t nmax,
        double T_override = 0.0, int32_t method = 0,
        FourierInfo* info_out = nullptr) const;

    AuditResult audit(double rtol = 1e-6) const;
    SplitResult split(int32_t device) const;     // a switch or diode, in event-row order

    // the states at offsets of a piece, a row of N each
    void piece_states(const RecordedPiece& piece, const double* offsets, int32_t count, double* out) const;
    // the output at offsets of a piece, `states` those there
    void piece_values(const RecordedPiece& piece, const double* coef, double c0, const double* offsets, const double* states,
                      int32_t count, double* out) const;

    // the result as bytes, written to `out` (null: only counted), their number; and from them (result_io.cpp)
    size_t save(char* out) const;
    static std::shared_ptr<SimResult> load(const char* from, size_t size);

    std::shared_ptr<const CompiledNet> net;
    std::shared_ptr<ConfigurationCache> cache;
    std::vector<TriggerDef> triggers;       // and the options of the cache, as they were at the recording
    CacheOptions options;
    std::vector<std::shared_ptr<RecordedPiece>> pieces;
    std::vector<SampleBlock> samples;
    std::vector<RecordedEvent> events;

    double t0 = 0.0;
    double t1 = 0.0;
    double T = 0.0;
    std::vector<double> z0;
    std::vector<double> z1;
    ConfigKey key_start;
    ConfigKey final_key;
    std::vector<int32_t> gv0;

    std::vector<double> viq_audit;
    bool has_viq_audit = false;
    bool near_ideal = true;

    // the extrema mesh of a piece and its states, shared by the queries; kept per piece while the grids of the result stay
    // within the propagation cache budget (cache_mb)
    std::shared_ptr<const PeakSearch::Grid> mesh_grid(const OrdinaryPiece& piece, PeakSearch& search) const;

private:
    mutable std::atomic<int64_t> peak_roots_{0};
    mutable std::atomic<int64_t> peak_states_{0};
    // peak(): one-step propagators E(s) = e^{M s} - I (top n rows) of the extrema mesh, per generator and
    // nominal mesh step (the same few steps recur on every piece of a configuration and in every query)
    struct StepKey {
        const Matrix* generator = nullptr;
        uint64_t step_bits = 0;
        bool operator==(const StepKey& o) const noexcept { return generator == o.generator && step_bits == o.step_bits; }
    };
    struct StepKeyHash {
        size_t operator()(const StepKey& k) const noexcept {
            return std::hash<const void*>()(k.generator) ^ (std::hash<uint64_t>()(k.step_bits) * 0x9E3779B97F4A7C15ULL);
        }
    };
    mutable std::mutex step_mtx_;
    mutable std::unordered_map<StepKey, std::shared_ptr<const Matrix>, StepKeyHash> step_cache_;
    std::shared_ptr<const Matrix> mesh_step(const Matrix& generator, double step) const;
    // fills mesh_step's cache with the dyadic chain top 2^-l, l = 0 .. levels (one exponential)
    void mesh_chain(const Matrix& generator, double top, int32_t levels) const;
    mutable std::mutex grid_mtx_;
    mutable std::unordered_map<const OrdinaryPiece*, std::shared_ptr<const PeakSearch::Grid>> grid_cache_;
    mutable size_t grid_bytes_ = 0;
    void peak_sampled(const Expression& y, int32_t ncand, PeakSearch& search,
                      const std::function<void(double, double)>& record) const;
};

} // namespace pwlsim
