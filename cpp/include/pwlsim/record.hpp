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

// Whole steps of a step table by binary powers, z <- Phi^dk z.  The table of each distinct dk is built once per owner.
class StepPowers {
public:
    explicit StepPowers(const Matrix& E0_top) : E0_(E0_top) {}
    void advance(int64_t dk, double* z);

private:
    const Matrix& get(int64_t dk);
    const Matrix& E0_;
    std::vector<std::pair<int64_t, Matrix>> powers_;
};

// Output extras (src/pwlsim/options.py): exact_peaks, refine_moments, refine_samples; bit flags of the C API
enum : int32_t { EXTRA_EXACT_PEAKS = 1, EXTRA_REFINE_MOMENTS = 2, EXTRA_REFINE_SAMPLES = 4, EXTRAS_FULL = 7 };

// An output expression y = c . Y z + c0 with the output extras of its query, and its rows on the state z in the
// configurations the query meets, each formed once.  One thread uses it.
class Expression {
public:
    struct Slopes {
        std::vector<double> first, second;   // the rows of y' and of y''
        bool curved = false;                 // y'' is not zero throughout
    };
    Expression(const CompiledNet& net, const double* coef, double c0, int32_t extras);
    const std::vector<double>& row(const Alg& alg) const;
    const Slopes& slopes(const Alg& alg) const;
    // the row on the output rows Y from the exact stamps, and the rows of y' and of y'' on their generator M: pairs, and as
    // they round to binary64
    struct PairSlopes {
        PairState first, second;
        Slopes rounded;
    };
    const PairState& pair_row(const PairMatrix& Y) const;
    const PairSlopes& pair_slopes(const PairMatrix& Y, const PairMatrix& M) const;
    bool refine_moments() const noexcept { return (extras_ & EXTRA_REFINE_MOMENTS) != 0; }
    bool refine_samples() const noexcept { return (extras_ & EXTRA_REFINE_SAMPLES) != 0; }

private:
    const CompiledNet& net_;
    std::vector<double> coef_;
    double c0_;
    int32_t extras_;
    mutable std::unordered_map<const Alg*, std::vector<double>> rows_;
    mutable std::unordered_map<const Alg*, Slopes> slopes_;
    mutable std::unordered_map<const PairMatrix*, PairState> pairs_;
    mutable std::unordered_map<const PairMatrix*, PairSlopes> pair_slopes_;
};

// The points after 0 of the mesh of [0, duration] on which the extrema of the outputs of a configuration are bracketed, each
// with the step that led to it (0: not a plain step).  The first step resolves the fastest decay; the oscillation frequency
// limits the spacing after the initial layer.
std::vector<std::pair<double, double>> extrema_mesh(const Alg& alg, double duration);

class OrdinaryPiece;
class SimResult;

// What the pieces take from their result for the extrema of an output: the propagator tables and states of a configuration
// (the steps two states share are composed once), the extrema mesh; roots, states: the work done
class PeakSearch {
public:
    struct Grid {
        std::vector<double> mesh;   // offsets from the piece start
        std::vector<double> states; // mesh.size() x N
    };
    explicit PeakSearch(const SimResult& result) : result_(result) {}
    const Dyn& tables(const OrdinaryPiece& piece) { return *start(piece).tables; }
    void state(const OrdinaryPiece& piece, double offset, std::vector<double>& z);
    std::shared_ptr<const Grid> grid(const OrdinaryPiece& piece);
    void next_piece() { starts_.clear(); }

    int64_t roots = 0, states = 0;

private:
    // the state after a sequence of steps from the start of the piece, and the steps that follow it
    struct Step {
        std::vector<double> z;
        std::unordered_map<int64_t, std::unique_ptr<Step>> after;
    };
    // the tables of a piece, held while the query reads it, and the steps from its start
    struct Start {
        std::shared_ptr<const Dyn> tables;
        Step steps;
    };
    Start& start(const OrdinaryPiece& piece);
    const SimResult& result_;
    std::unordered_map<const OrdinaryPiece*, Start> starts_;
    std::vector<double> increment_;
};

// of a Fourier query: the angular frequencies, the method (0 auto, 1 resolvent, 2 E-form), the error bound a coefficient
// may have, and the factors of M - j w of the generators it meets
struct FourierIntegrals {
    struct Factor {
        bool valid = false;
        std::vector<std::complex<double>> lu;
        std::vector<int64_t> pivots;
    };
    std::vector<double> kw;
    int32_t method = 0;
    double limit = 0.0;
    std::unordered_map<const Matrix*, std::vector<Factor>> factors;     // of a generator, per frequency
    // terms added to out[k], their error bounds to bound[k]; the number of terms by the doubling chain
    std::vector<std::complex<double>> out;
    std::vector<double> bound;
    int32_t eform = 0;
};

// the kinds of pieces (c_api.h pwl_result_pieces_meta)
enum : int32_t { PIECE_ORDINARY = 0, PIECE_STEPPED_ON_EXACT = 1, PIECE_PRECISE = 2, PIECE_SLIDING = 3 };

// One recorded interval [ta, tb] with its end states za, zb, and what it answers (duration() of a pulse shorter than an
// ulp of ta is not tb - ta).  offsets are times from the start of the piece, states rows of N, extras the output extras in
// force.
class RecordedPiece {
public:
    // the time a piece spends in a configuration and the integrals of a current i and a voltage v there
    struct Part {
        const Alg* alg;
        double time, i, ii, vi;
    };
    // of the diodes in a configuration: their charges, or their currents (conducting) and voltages less the forward voltage
    // (blocking), a row per state
    struct Diodes {
        const Alg* alg;
        std::vector<double> values;
    };
    RecordedPiece(std::shared_ptr<const CompiledNet> net, std::vector<std::shared_ptr<const Alg>> configurations, double ta,
                  double tb, const double* za, const double* zb);
    virtual ~RecordedPiece() = default;

    virtual int32_t kind() const noexcept { return PIECE_ORDINARY; }
    virtual double duration() const noexcept { return tb - ta; }
    // the states at offsets, a row of N each
    virtual void states(const double* offsets, int32_t count, PeakSearch& search, double* out) const = 0;
    // int y dt of every output; int y_a y_b dt of pairs of outputs (b null: the squares)
    virtual void integrals(int32_t extras, std::vector<double>& out) const = 0;
    virtual void products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t extras,
                          std::vector<double>& out) const = 0;
    virtual double linear(const Expression& y) const = 0;
    virtual double product(const Expression& a, const Expression* b = nullptr) const = 0;
    // int y dt from the start to each offset
    virtual void partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const = 0;
    virtual void values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const = 0;
    virtual double value(const Expression& y, bool at_end) const;
    // offsets and values among which the least and the largest value of y are
    virtual void extrema(const Expression& y, PeakSearch& search, std::vector<double>& offsets,
                         std::vector<double>& values) const = 0;
    // where sign y' falls through zero in [lo, hi]
    virtual bool sampled_extremum(const Expression& y, double sign, double lo, double hi, PeakSearch& search, double& offset,
                                  double& value) const = 0;
    virtual double magnitude(const Expression& y) const = 0;
    // int y exp(-j w s) ds over the piece times exp(-j w at), added to the query
    virtual void transform(const Expression& y, double at, FourierIntegrals& query) const = 0;
    virtual void parts(int32_t v_row, int32_t i_row, int32_t extras, std::vector<Part>& out) const = 0;
    virtual void conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const = 0;
    virtual void diode_readings(const double* offsets, const double* states, int32_t count, std::vector<Diodes>& out) const;

    std::shared_ptr<const CompiledNet> net;
    std::vector<std::shared_ptr<const Alg>> algs;   // of a sliding piece 2^k, else one
    double ta, tb;
    std::vector<double> za, zb;
};

// One configuration (h: the base step of its propagator): its moments in coordinates centered at the initial state give the
// exact integrals of any output expression.
class OrdinaryPiece : public RecordedPiece {
public:
    OrdinaryPiece(std::shared_ptr<const CompiledNet> net, std::shared_ptr<const Alg> alg, double ta, double tb,
                  const double* za, const double* zb, double h);
    // the piece continued to tb_new (end state zb_new): its moments are those of the longer interval
    void extend(double tb_new, const double* zb_new);

    void states(const double* offsets, int32_t count, PeakSearch& search, double* out) const override;
    void integrals(int32_t extras, std::vector<double>& out) const override;
    void products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t extras,
                  std::vector<double>& out) const override;
    double linear(const Expression& y) const override;
    double product(const Expression& a, const Expression* b) const override;
    void partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const override;
    void values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const override;
    void extrema(const Expression& y, PeakSearch& search, std::vector<double>& offsets,
                 std::vector<double>& values) const override;
    bool sampled_extremum(const Expression& y, double sign, double lo, double hi, PeakSearch& search, double& offset,
                          double& value) const override;
    double magnitude(const Expression& y) const override { return terms(y); }
    void transform(const Expression& y, double at, FourierIntegrals& query) const override;
    void parts(int32_t v_row, int32_t i_row, int32_t extras, std::vector<Part>& out) const override;
    void conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const override;
    // the matrix M of z' = M z that its states follow
    virtual const Matrix& generator() const { return alg->M; }

    const std::shared_ptr<const Alg>& alg;         // its configuration, algs[0]
    double h;
    mutable std::weak_ptr<const Dyn> dyn_weak;     // the cache's propagator, while the cache keeps it

protected:
    // the rows of y' and of y'' on the binary64 state
    virtual const Expression::Slopes& slopes(const Expression& y) const { return y.slopes(*alg); }
    // y' at an offset, in increment coordinates where it is a coordinate itself (formed in quadruple precision: that
    // coordinate is a difference of terms |M| times those of y)
    virtual std::function<double(double)> slope_reader(const Expression& y) const;
    // of the Fourier integrals: the row of y on its state, the integrals at the frequencies w by the doubling
    // chain of the exponential with the bounds of their errors, and what an error bound of the resolvent must exceed for the
    // chain to be the better one
    struct Chained {
        std::vector<std::complex<double>> terms;
        std::vector<double> bounds;
    };
    virtual const std::vector<double>& output(const Expression& y) const { return y.row(*alg); }
    virtual Chained chain(const Expression& y, const std::vector<double>& w) const;
    virtual double chain_bound(const Expression& y, double w) const;
    // of every state the larger of its mean magnitude at the ends and its rms over the piece, the bound of its mean magnitude
    // between them (a state can vanish at both ends); the sum of the magnitudes of the terms of y with them
    std::vector<double> sizes() const;
    double terms(const Expression& y) const;
    virtual std::vector<double> mean_squares() const;
    // of the state at the end, relative to its size: the roundings of the storage values in the generator and of its tables,
    // each eps times the phase that the fastest oscillation turns through
    double phase_error() const;

private:
    using Rows = std::vector<const double*>;       // rows over z, N each

    // an output in the coordinates of itself and its independent derivatives: the factor of the moments there, the output, and
    // the transforms that take another output there
    struct Rotated {
        Matrix projection; // k x k
        std::vector<double> aligned;
        std::vector<CoordTransform> transforms;
    };

    mutable std::mutex mtx_;
    mutable std::unique_ptr<Matrix> flow_;                        // increment flow and its 1-norm
    mutable double flow_norm_ = 0.0;
    mutable std::unique_ptr<IncrementMoments> moments_;
    mutable std::unique_ptr<std::vector<double>> first_;          // the first moments alone (linear integrals need no factor)
    mutable std::unique_ptr<QMatrix> qflow_;
    mutable std::unique_ptr<std::vector<qreal>> refined_mean_;
    mutable std::map<std::pair<bool, std::vector<double>>, Rotated> rotated_;
    mutable std::vector<double> sizes_;                           // of the states (terms)

    void linear_rows(const Rows& rows, bool refine, double* out) const;
    void product_rows(const Rows& a, const Rows* b, bool refine, double* out) const;
    const Matrix& increment_locked() const;
    const IncrementMoments& moments_locked() const;
    const std::vector<double>& mean_locked() const;
    const QMatrix& quad_flow_locked() const;
    const std::vector<qreal>& refined_mean_locked() const;
    const Rotated& rotated_locked(const double* output, int32_t k, bool refined) const;
    void observe(const double* row, double* out) const;
    Matrix output_basis_locked(const double* output, int32_t k, bool refined, std::vector<double>& aligned,
                               std::vector<CoordTransform>& transforms) const;
};

// One configuration on tables from the exact stamps: its integrals, and its outputs where they cancel, on the pair
// trajectory from the pair start of the interval, in pair arithmetic.
class PrecisePiece : public OrdinaryPiece {
public:
    // d: the propagator the interval was stepped on; end: empty for binary64 stepping, whose later states are read on the
    // trajectory
    PrecisePiece(std::shared_ptr<const CompiledNet> net, std::shared_ptr<const Alg> alg, double ta, double tb,
                 const double* za, const double* zb, double h, const Dyn& d, double duration, PairState start,
                 const PairState& end);

    int32_t kind() const noexcept override { return extended ? PIECE_PRECISE : PIECE_STEPPED_ON_EXACT; }
    double duration() const noexcept override { return duration_; }
    void integrals(int32_t extras, std::vector<double>& out) const override;
    void products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t extras,
                  std::vector<double>& out) const override;
    double linear(const Expression& y) const override;
    double product(const Expression& a, const Expression* b) const override;
    void partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const override;
    void values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const override;
    double value(const Expression& y, bool at_end) const override;
    void extrema(const Expression& y, PeakSearch& search, std::vector<double>& offsets,
                 std::vector<double>& values) const override;
    void parts(int32_t v_row, int32_t i_row, int32_t extras, std::vector<Part>& out) const override;
    void conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const override;
    void diode_readings(const double* offsets, const double* states, int32_t count, std::vector<Diodes>& out) const override;
    // from y itself at the ends and its rms: the terms of an output that cancels are no scale of it
    double magnitude(const Expression& y) const override;
    // that of the exact stamps, rounded once
    const Matrix& generator() const override { return M_->rows.hi; }

    const PairState start, end;
    const bool extended;          // the state was carried as a pair (the precise flow)

protected:
    // those from the exact stamps: the binary64 generator of a stiff configuration carries the condition of its solve
    const Expression::Slopes& slopes(const Expression& y) const override;
    // on the pair trajectory
    std::function<double(double)> slope_reader(const Expression& y) const override;
    // the row from the exact stamps, rounded once; the chain in pair arithmetic from the pair start.  The
    // rounding of a solve in binary64 is never below that of the chain's result
    const std::vector<double>& output(const Expression& y) const override { return y.pair_row(*Y_).hi; }
    Chained chain(const Expression& y, const std::vector<double>& w) const override;
    double chain_bound(const Expression&, double) const override { return 0.0; }
    std::vector<double> mean_squares() const override;

private:
    // the pair states of the piece at offsets, the leading steps of the last one kept
    class Sampler {
    public:
        explicit Sampler(const PrecisePiece& piece) : piece_(piece) {}
        // the state is valid until the next call
        const PairState& state(double offset);

    private:
        const PrecisePiece& piece_;
        std::shared_ptr<const Dyn> cached_;
        std::vector<PairOperator> restored_, powers_;
        bool cached_power_ = false;
        // the projected start, the states after the leading dyadic steps of the last offset read (adjacent offsets
        // share them) and the Taylor terms of the last tile read
        PairState base_, sample_;
        std::vector<std::pair<int32_t, PairState>> prefix_;
        std::vector<PairState> tile_;
        size_t tile_length_ = 0;
        bool tile_valid_ = false;
    };
    double duration_;
    int32_t top_;                                  // the Taylor level of the pair tables
    std::shared_ptr<const PairOperator> M_;        // the generator from the exact stamps
    std::shared_ptr<const PairManifold> map_;      // the projection of its propagator
    std::shared_ptr<const PairMatrix> Y_;          // the output rows from the exact stamps
    std::vector<int32_t> active_;                  // the states whose generator rows are not zero
    mutable std::mutex pair_mtx_;
    mutable PairState mean_;                       // pair_mean over the piece
    mutable PairMatrix gramian_;                   // pair_gramian over the piece

    const PairState& mean() const;
    const PairMatrix& gramian() const;
    double integral(const PairState& row) const;
    double pair_product(const PairState& a, const PairState& b) const;
    // whether y cancels at an end of the piece, or the rounding of the state reaches the sign of y' at a point of the mesh
    bool hidden(const Expression& y, PeakSearch& search) const;
};

// A Filippov sliding segment on k surfaces: algs are its 2^k configurations (bit i of the
// index: surface i on its second side); outputs are the averages sum_b w_b y_b, squares / products the averages of the
// squares / products; integrals by composite Gauss-Legendre quadrature on the nodes of its panels; extrema at the ends and
// the stationary points along the flow.
class SlidingPiece : public RecordedPiece {
public:
    SlidingPiece(std::shared_ptr<const CompiledNet> net, std::vector<std::shared_ptr<const Alg>> configurations,
                 SlidingMode mode, double ta, double tb, const double* za, const double* zb, SlidingFlow flow);

    int32_t kind() const noexcept override { return PIECE_SLIDING; }
    void states(const double* offsets, int32_t count, PeakSearch& search, double* out) const override;
    void integrals(int32_t extras, std::vector<double>& out) const override;
    void products(const std::vector<int32_t>& a, const std::vector<int32_t>* b, int32_t extras,
                  std::vector<double>& out) const override;
    double linear(const Expression& y) const override;
    double product(const Expression& a, const Expression* b) const override;
    void partial(const Expression& y, const std::vector<double>& offsets, std::vector<double>& out) const override;
    void values(const Expression& y, const double* offsets, const double* states, int32_t count, double* out) const override;
    void extrema(const Expression& y, PeakSearch& search, std::vector<double>& offsets,
                 std::vector<double>& values) const override;
    bool sampled_extremum(const Expression&, double, double, double, PeakSearch&, double&, double&) const override {
        return false;                              // (its sampled values alone)
    }
    double magnitude(const Expression& y) const override;
    void transform(const Expression& y, double at, FourierIntegrals& query) const override;
    void parts(int32_t v_row, int32_t i_row, int32_t extras, std::vector<Part>& out) const override;
    void conduction(const std::vector<int32_t>& diodes, std::vector<Diodes>& out) const override;
    // the range of every share over the whole segment
    void lam_range(std::vector<double>& lo, std::vector<double>& hi) const;

    const SlidingMode mode;
    const SlidingFlow flow;

private:
    // Gauss-Legendre nodes of panels: offsets in the segment, weights, states, shares of the surfaces, weights of the
    // configurations
    struct Nodes {
        std::vector<double> offsets, weights;
        Matrix states, shares, mix;
    };
    Nodes on_panels(const std::vector<double>& edges) const;
    // the integral of sum_b w_b f(b, z)
    template <class F>
    double integrated(const Nodes& nodes, F&& f) const;
    std::vector<const double*> rows(const Expression& y) const;     // per configuration
    double averaged(const std::vector<const double*>& rows, const double* z, const double* weights) const;
    std::vector<double> at_nodes(const Expression& y) const;
    void extremes(const std::function<double(double)>& f, const std::vector<double>& at_nodes, double t[2], double v[2]) const;

    std::vector<double> edges_;
    Nodes nodes_;
};

struct SampleBlock {
    int32_t piece_idx = -1;
    std::vector<double> t;   // ns
    Matrix Z;                // ns x N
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
             std::vector<double> sample_times);

    void set_audit_info(const std::vector<double>& viq, bool has_viq, bool near_ideal);

    void on_begin(double t0, double t1, const double* z0, const ConfigKey& key0,
                  const int32_t* gv0) override;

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

    void on_end(double t, const double* z, const ConfigKey& key) override;

    void on_sliding(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs, double t_a,
                    double t_b, const double* z_a, const double* z_b, const SlidingFlow& flow,
                    const std::vector<std::pair<std::string, std::string>>& surfaces) override;

    std::shared_ptr<const CompiledNet> net;
    std::shared_ptr<ConfigurationCache> cache;
    std::vector<TriggerDef> triggers;
    std::vector<double> ts;
    size_t ip = 0;

    std::vector<std::shared_ptr<RecordedPiece>> pieces;
    std::vector<SampleBlock> samples;
    std::vector<RecordedEvent> events;

    double t0 = 0.0;
    double t1 = 0.0;
    std::vector<double> z0;
    std::vector<double> z1;
    ConfigKey key_start;
    ConfigKey final_key;
    std::vector<int32_t> gv0;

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
};

} // namespace pwlsim
