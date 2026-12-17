#pragma once

#include "pwlsim/config.hpp"
#include "pwlsim/integrate.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/types.hpp"

#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pwlsim {

// Whole steps of a step table by binary powers: z <- Phi^dk z and, with the step's first integral, I += int z dt over
// them (top rows; the input rows of I grow by dk h u).  The tables of each distinct dk are built once per owner.
class StepPowers {
public:
    StepPowers(int32_t n, int32_t N, double h, const Matrix& E0_top, const Matrix* psi0_top_or_null);
    void advance(int64_t dk, double* z, double* I_or_null);

private:
    struct Entry {
        int64_t dk = 0;
        Matrix E, P;
    };
    const Entry& get(int64_t dk);
    int32_t n_, N_;
    double h_;
    const Matrix* E0_;
    const Matrix* psi0_;
    std::vector<Entry> cache_;
};

class FactoredPiece {
public:
    FactoredPiece() = default;
    FactoredPiece(std::shared_ptr<const CompiledNet> net,
                  std::shared_ptr<const Alg> alg,
                  std::shared_ptr<const Dyn> dyn,
                  double ta, double tb,
                  const double* za_in, const double* zb_in,
                  double h_val,
                  bool canonical_peaks = false,
                  int32_t canon_levels = 0,
                  int32_t canon_chunk = 0);

    int32_t aid() const noexcept { return alg ? alg->id : -1; }
    // the piece continued to tb_new (end state zb_new): its moments are those of the longer interval
    void extend(double tb_new, const double* zb_new);
    double duration() const noexcept { return precise ? precise->duration : tb - ta; }

    double lin_one(const double* row_N) const;
    void lin_many(const Matrix& rows, std::vector<double>& out) const;
    void lin_many_ptr(const double* rows_ptr, int32_t nrows, std::vector<double>& out) const;

    double quad_one(const double* row_a_N, const double* row_b_N_or_null = nullptr) const;
    void quad_many(const Matrix& Ya, const Matrix* Yb_or_null, std::vector<double>& out) const;
    void quad_many_indexed(const Matrix& Y, const int32_t* rows_a, const int32_t* rows_b_or_null,
                           int32_t nrows, std::vector<double>& out) const;
    void quad_many_core(const Matrix& Ya, const Matrix* Yb_or_null, std::vector<double>& out) const;
    void quad_many_indexed_core(const Matrix& Y, const int32_t* rows_a, const int32_t* rows_b_or_null,
                                int32_t nrows, std::vector<double>& out) const;
    // a product with a row that is constant over the interval, from the first moments (record.cpp)
    bool constant_product(const double* ra, const double* rb, double& out) const;

    double partial_integral(const double* row_N, double dt) const;
    // partial_integral at several offsets (ascending runs are continued step by step, see record.cpp)
    void partial_integrals(const double* row_N, const double* dts, int32_t count, double* out) const;
    void output_values(const double* row_N, const double* durations, const double* states_kxN,
                       int32_t count, double* out) const;

    std::shared_ptr<const CompiledNet> net;
    std::shared_ptr<const Alg> alg;
    mutable std::shared_ptr<const Dyn> dyn;        // pinned only for canonical_peaks (own propagator); else empty
    mutable std::weak_ptr<const Dyn> dyn_weak;     // the cache's propagator, while the cache keeps it
    double ta = 0.0;
    double tb = 0.0;
    // a piece of a configuration on tables from the exact stamps: its pair ends, local duration, the generator and
    // output rows from the exact stamps, and its moments in pair arithmetic (pair_mean, pair_gramian; built on first
    // use; python: record._FactoredPiece, the same operations)
    struct PreciseRecord {
        double duration;
        int32_t top;                        // the Taylor level of the pair tables
        PairState start_pair, end_pair;     // the pair states at the ends (end: empty where read on the trajectory)
        std::shared_ptr<const PairOperator> pair_M;   // the generator from the exact stamps
        std::shared_ptr<const PairMatrix> Y;          // the output rows from the exact stamps
        PairState mean;             // pair_mean over the piece
        PairMatrix gramian;         // pair_gramian over the piece
        std::vector<int32_t> active;    // the states whose generator rows are not zero
        bool extended = false;      // the state of the piece was carried as a pair (the precise flow)
    };
    std::unique_ptr<PreciseRecord> precise;
    class PreciseSampler {
    public:
        explicit PreciseSampler(const FactoredPiece& piece) : piece_(piece) {}
        // Local offset from the opening. The state is valid until the next call.
        const PairState& state(double offset);

    private:
        const FactoredPiece& piece_;
        std::shared_ptr<const Dyn> cached_;
        std::vector<PairOperator> restored_, powers_;
        ManifoldMap map_;
        bool ready_ = false, cached_power_ = false;
        PairState opening_, sample_;
        // the projected start, the states after the leading dyadic steps of the last offset read (adjacent offsets
        // share them) and the Taylor terms of the last tile read (python: record._precise_sampler)
        PairState base_;
        std::vector<std::pair<int32_t, PairState>> prefix_;
        std::vector<PairState> tile_;
        size_t tile_length_ = 0;
        bool tile_valid_ = false;
    };
    // the pair row of an output expression on the output rows from the exact stamps (python: PreciseFlow.output_row)
    PairState precise_row(const double* coef, double c0) const;
    double precise_boundary(const double* coef, double c0, bool at_end) const;
    void precise_samples(const double* coef, double c0, const double* offsets, int32_t count, double* out) const;
    double precise_expression(const double* coef, double c0, double dt) const;
    double precise_output(int32_t row) const;
    double precise_output_product(int32_t a, int32_t b) const;
    double precise_expr_product(const double* a, double a0, const double* b, double b0) const;
    double h = 0.0;
    std::vector<double> za;
    std::vector<double> zb;
    bool canonical_peaks = false;
    double canon_h = 0.0;
    int32_t canon_levels = 0;
    int32_t canon_chunk = 0;

    // a Filippov sliding segment on k surfaces (python: record._SlidingPiece): algs are its 2^k configurations (bit i
    // of the index: surface i on its second side; alg = algs[0]); rows of expressions are 2^k N long (each
    // configuration's row in turn: eval_piece_row); outputs are the averages sum_b w_b y_b, squares / products the
    // averages of the squares / products; integrals by composite Gauss-Legendre quadrature on the nodes tq (weights
    // wq, states Zq, shares Lq, configuration weights Wq) from the segment's flow; extrema at the ends and the
    // stationary points along the flow
    bool sliding = false;
    bool numeric = false;
    std::vector<std::shared_ptr<const Alg>> algs;
    std::vector<double> tq, wq;
    Matrix Zq, Lq, Wq;
    SlidingMode mode;
    std::function<void(double, double*)> flow;
    void init_sliding(const SlidingMode& m, std::vector<std::shared_ptr<const Alg>> configs,
                      const std::function<void(double, double*)>& fl);
    int32_t sliding_width() const { return (1 << mode.k) * static_cast<int32_t>(za.size()); }
    // averaged value at z, integral / mean-square integral of mixed rows (2^k N each; b null: square of a)
    double sliding_value(const double* rowmN, const double* z) const;
    double sliding_lin(const double* rowmN) const;
    double sliding_quad(const double* amN, const double* bmN) const;
    std::vector<std::complex<double>> sliding_fourier(const std::vector<double>& y,
                                                      const std::vector<double>& kw) const;
    double sliding_partial(const double* rowmN, double dt) const;
    double sliding_share(int32_t which) const;
    void sliding_extremes(const std::function<double(double)>& f, double out[4], const Matrix* at_nodes = nullptr,
                          int32_t col = 0) const;
    void sliding_extrema(const double* rowmN, double out[4]) const;    // t_min, y_min, t_max, y_max (offsets)
    void sliding_lam_range(std::vector<double>& lo, std::vector<double>& hi) const;

private:
    struct RotatedEntry {
        Matrix projection; // k x k
        std::vector<CoordTransform> transforms;
        bool has_transforms = false;
    };

    struct RotKey {
        uint64_t hash = 0;
        bool refined = false;
        std::vector<double> vec;
        bool operator==(const RotKey& o) const noexcept {
            return refined == o.refined && hash == o.hash && vec == o.vec;
        }
    };
    struct RotKeyHash {
        size_t operator()(const RotKey& k) const noexcept {
            return static_cast<size_t>(k.hash ^ (k.refined ? 0x9e3779b97f4a7c15ULL : 0ULL));
        }
    };

    mutable std::mutex mtx_;
    mutable bool has_inc_ = false;
    mutable Matrix inc_flow_;
    mutable double inc_norm1_ = 0.0;

    mutable bool has_basis_ = false;
    mutable IncrementMoments basis_;
    // the first moments alone (linear integrals need no second-moment factor): basis_.mean where that is built
    mutable bool has_mean_ = false;
    mutable std::vector<double> mean_;

    mutable bool has_qflow_ = false;
    mutable QMatrix qflow_;

    mutable bool has_qmean_ = false;
    mutable std::vector<qreal> refined_mean_;

    mutable std::unordered_map<RotKey, std::shared_ptr<const RotatedEntry>, RotKeyHash> rot_cache_;

    const Matrix& ensure_inc_flow_locked() const;
    const IncrementMoments& ensure_basis_locked() const;
    const std::vector<double>& ensure_mean_locked() const;
    double precise_integral(const PairState& row, double dt) const;
    double precise_product(const PairState& a, const PairState& b) const;
    const QMatrix& ensure_qflow_locked() const;
    const std::vector<qreal>& ensure_refined_mean_locked() const;
    std::shared_ptr<const RotatedEntry> get_rotated_entry_locked(const double* obs_row, int32_t k, bool refined) const;
    void observe_row(const double* row_N, double* out_k) const;
    bool output_basis_direct(const double* obs_row, int32_t k, bool refined,
                             Matrix& flow_out, std::vector<double>& aligned_out,
                             std::vector<CoordTransform>& transforms_out) const;
};

// Refinement switches of the piece evaluations for the current query (thread-local; set by SimResult around its
// queries, ExtrasScope in result.hpp).  Off: cancelling rows / samples are evaluated by the plain products.
extern thread_local bool g_refine_moments;
extern thread_local bool g_refine_samples;

struct SampleBlock {
    int32_t aid = -1;
    std::shared_ptr<const Alg> alg;
    int32_t piece_idx = -1;
    std::vector<double> t;   // ns
    Matrix Z;                // ns x N
    bool has_Ic = false;
    Matrix Ic;               // ns x N (integral from piece start to t[i])
};

struct EventChange {
    std::string name;
    int32_t old_val = 0;
    int32_t new_val = 0;
};

struct EventQrr {
    std::string diode_name;
    double Qrr = 0.0;
    double t_rr = 0.0;
};

struct RecordedEvent {
    double t = 0.0;
    std::string kind; // "state" or "gate"
    int32_t piece_idx = 0;
    std::vector<EventChange> changes;
    std::vector<std::pair<std::string, std::string>> triggered;
    std::vector<double> v_before;
    std::vector<double> i_before;
    std::vector<double> v_after;
    std::vector<double> i_after;
    std::vector<double> didt_before;
    std::vector<double> dvdt_before;
    std::vector<EventQrr> qrr;
    // a 'sliding' entry: the segment's end, its surfaces (trigger pairs) and the range of every lam over the whole
    // segment, numerically integrated or exact
    double t_end = 0.0;
    std::vector<std::pair<std::string, std::string>> surfaces;
    std::vector<double> lam_min, lam_max;
    bool numeric = false;
};

class Recorder : public RecorderSink {
public:
    Recorder(std::shared_ptr<const CompiledNet> net,
             std::shared_ptr<ConfigurationCache> cache,
             std::vector<TriggerDef> triggers,
             std::vector<double> sample_times,
             bool store_integrals = true,
             int32_t piece_steps_full = 2048,
             bool canonical_peaks = false);

    void set_audit_info(const std::vector<double>& viq, bool has_viq, bool near_ideal);

    void on_begin(double t0, double t1, const double* z0, const ConfigKey& key0,
                  const int32_t* gv0, const ConfigKey* key_prev) override;

    bool needs_step_grid(int32_t K, double t_a, double t_b) const override;

    void on_piece(const std::shared_ptr<const Alg>& a, const std::shared_ptr<const Dyn>& d,
                  const std::shared_ptr<const Dyn>& base, bool continued,
                  double t_a, double t_b, const double* z_a, const double* z_b,
                  const double* Zg_or_null, int32_t ksteps,
                  const std::vector<int32_t>& path, PairState&& precise_start,
                  const PairState& precise_end) override;

    void on_event(double t, bool is_gate, const std::shared_ptr<const Alg>& a_old,
                  const ConfigKey& key_old, const ConfigKey& key_new, const double* z,
                  const int32_t* gv_old_or_null, const int32_t* gv_new,
                  const std::vector<std::pair<int32_t, int32_t>>& triggered_ke) override;

    void on_end(double t, const double* z, const ConfigKey& key, const int32_t* gv) override;

    void on_sliding(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs, double t_a,
                    double t_b, const double* z_a, const double* z_b, const std::function<void(double, double*)>& flow,
                    const std::vector<std::pair<std::string, std::string>>& surfaces) override;

    std::shared_ptr<const CompiledNet> net;
    std::shared_ptr<ConfigurationCache> cache;
    std::vector<TriggerDef> triggers;
    std::vector<double> ts;
    size_t ip = 0;
    bool store_integrals = true;
    int32_t piece_steps_full = 2048;
    bool canonical_peaks = false;

    std::vector<std::shared_ptr<FactoredPiece>> pieces;
    std::vector<SampleBlock> samples;
    std::vector<RecordedEvent> events;

    double t0 = 0.0;
    double t1 = 0.0;
    std::vector<double> z0;
    std::vector<double> z1;
    ConfigKey key_start;
    ConfigKey final_key;
    std::vector<int32_t> gv0;
    std::vector<int32_t> gv_end;

    std::vector<double> viq_audit;
    bool has_viq_audit = false;
    bool near_ideal = true;

private:
    struct IrrTrack {
        double t_start = 0.0;
        double charge = 0.0;
        double piece = 0.0;     // the share of the current piece
    };
    std::map<int32_t, IrrTrack> irr_;
    // the part of the current piece recorded last (the start of its continuation on a coarser grid): the integral of
    // the state from the piece's start to the part's start, the part's start state, whole steps and dyadic path on d,
    // and from its grid states their sum over the whole steps and the state after them (empty without the grid)
    struct PartStart {
        std::shared_ptr<const Dyn> d;
        std::vector<double> offset, z_a, grid_sum, grid_end;
        int64_t K = 0;
        std::vector<int32_t> path;
        void reset(const std::shared_ptr<const Dyn>& d_, std::vector<double>&& offset_, const double* z, int32_t N,
                   int64_t K_, const std::vector<int32_t>& path_);
        // the integral of the state from the piece's start to the part's end
        std::vector<double> integral(const Matrix& M, int32_t n, int32_t N) const;
    };
    PartStart part_;
};

} // namespace pwlsim
