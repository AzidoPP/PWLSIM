#pragma once

#include "pwlsim/integrate.hpp"
#include "pwlsim/result.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

struct SymmetrySpec {
    bool active = false;
    Matrix S;                    // n x n
    Matrix St;                   // n x n (transpose of S)
    std::vector<int32_t> sw;     // nsw
    std::vector<int32_t> d;      // nd
    std::vector<int32_t> d_flip; // nd, 1: the image pair takes the complementary state (ramp of an odd segment
                                 // element); empty: none
    std::vector<int32_t> cq;     // ncq
    std::vector<int32_t> gperm;  // ngates
    std::vector<int32_t> ginv;   // ngates

    ConfigKey permute_key(const CompiledNet& net, const ConfigKey& k) const;
};

struct OriginStateSnapshot {
    std::vector<double> x0;
    ConfigKey key0;
    std::vector<int32_t> gv0;
    std::vector<PendingAction> pending0; // relative times + gate + val
    std::vector<int32_t> suppress_trig_indices;
};

struct PeriodicOptions {
    double tol = 1e-9;
    int32_t max_iter = 300;
    int32_t n_init = 3;
    int32_t nsamp = 1000;
    bool record = true;
    bool lazy_recording = false;
    bool jacobian_exact = true; // true: exact saltation, false: fd
    int32_t max_transient = 3000;
    int32_t nper = 1;
    int32_t symmetry_mode = 0;  // 0=False, 1=True, 2='fallback'
    int32_t origin_mode = 0;    // 0='auto', 1=fixed s, 2=('auto', s)
    double origin_s = 0.0;
    int32_t shooting_mode = 0;  // 0='newton', 1='ptc', 2='picard', 3='transient'
    bool diagnose_subharmonics = true;
    double t_max = 0.0;         // for autonomous (<= 0 means default 10 * period)
    bool settle = false;        // Newton from a settled switching pattern (python: Simulator.steady_start)
    int32_t n_settle = 25;      // plain periods of one settling phase at most (Simulator.n_settle)
    bool orbit_any = false;     // orbit='any': the orbit Newton reaches whatever its stability (else 'stable')
    bool route_evolve = false;  // route='evolve': time evolution with local Newton attempts (else 'newton')

    bool has_x0 = false;
    std::vector<double> x0;
    bool has_key0 = false;
    ConfigKey key0;
    bool has_gv0 = false;
    std::vector<int32_t> gv0;
    std::vector<PendingAction> pending0;
    std::vector<EventId> suppress0;
};

struct PeriodicInfo {
    int32_t iterations = 0;
    double residual = 0.0;
    std::vector<double> history;
    double error_estimate = 0.0;
    bool has_error_estimate = false;
    std::vector<double> error_history;
    std::vector<std::string> modes;

    int32_t fd_jacobians = 0;
    int32_t ptc_steps = 0;
    int32_t picard_steps = 0;
    int32_t newton_steps = 0;
    int32_t newton_failures = 0;
    int32_t transient_periods = 0;
    int32_t picard_periods = 0;
    int32_t structure_changes = 0;
    double tol_event_core = 0.0;     // (compatibility) the event tolerance of the timing the core used
    int32_t settle_periods = 0;      // plain periods of the settling phases
    int32_t pattern_changes = 0;     // accepted iterates that changed the switching pattern
    bool settle_mode = false;        // info['start'] 'settled' (else 'direct')
    bool pattern_settled = false;    // the solution's pattern was settled (its own quantities held)
    std::vector<std::pair<std::string, double>> conserved;   // quantities held, value (sorted by label)
    double conserved_residual = 0.0;   // residual component along the held quantities, not part of r
    double conserved_rounding = 0.0;   // its rounding scale over the period (run stiffness_span)
    int64_t start_jumps = 0;
    int64_t configs = 0;
    int64_t events_per_period = 0;

    std::vector<PendingAction> pending; // relative to t = 0 (or section)
    std::vector<int32_t> gv0;
    std::vector<int32_t> suppress_trig_indices;
    ConfigKey key; // for autonomous

    bool symmetry = false;
    int32_t nper = 1;
    bool has_sym_metrics = false;
    // stability of the orbit (python periodic.floquet_report): largest multiplier modulus, 'stable' / 'neutral' /
    // 'unstable', the four largest moduli, the rounding bound of the monodromy
    bool has_floquet = false;
    double floquet_mu_max = 0.0;
    std::string floquet_stability;
    std::vector<double> floquet_mu_top;
    double floquet_bound = 0.0;
    int32_t floquet_held = 0;
    // an orbit on a border of the period map (stability 'grazing', python periodic.classify_orbit): the one-sided
    // reports and the probe distance
    struct FloquetSideInfo {
        int32_t side = 0;
        std::string stability;
        double mu_max = 0.0;
        std::vector<double> mu_top;
        bool singular = false;
    };
    std::vector<FloquetSideInfo> floquet_sides;
    double floquet_probe = 0.0;
    // the orbit search (python info['orbit_search']): the unstable orbits left (mu_max, mu_top, x0 at the shooting
    // origin, iterations of the Newton run that reached it), unstable orbits met by the evolution, displacement side
    bool has_search = false;
    struct LeftOrbit {
        double mu_max = 0.0;
        std::vector<double> mu_top;
        double origin = 0.0;
        std::vector<double> x0;
        int32_t iterations = 0;
        std::string stability;
    };
    std::vector<LeftOrbit> search_left;
    int32_t search_met = 0;
    int32_t search_grazing = 0;                 // of the orbits met: grazing ones with a growing side
    std::vector<std::vector<double>> search_grazing_orbits;   // the distinct ones: one-sided largest multipliers
    int32_t search_side = 0;
    int32_t search_evolve_periods = 0;
    int32_t search_local_attempts = 0;
    int32_t search_local_steps = 0;
    int64_t search_classify_runs = 0;      // runs of the stability classification (border-log run, probes)
    int64_t search_border_candidates = 0;  // border candidates from the orbit's record ...
    int64_t search_border_screened = 0;    // ... and those no probe can reach (screen_border_candidates)
    double symmetry_residual = 0.0;
    double symmetry_error = 0.0;
    bool has_sym_fallback = false;
    double sym_fb_error = 0.0;
    double sym_fb_residual = 0.0;
    int32_t sym_fb_iters = 0;
    double sym_fb_cpu_s = 0.0;

    double origin = 0.0;
    OriginStateSnapshot origin_state;
    bool has_origin_state = false;

    double period = 0.0; // autonomous period Tp
    double period_residual = 0.0;
    double stiffness = 0.0;
    double cpu_s = 0.0;
    double cpu_transfer_s = 0.0;
    double cpu_record_s = 0.0;
    double cpu_total_s = 0.0;

    std::string n_init_retry;
    bool has_complementarity = false;
    AuditResult complementarity;
    std::vector<WarningItem> warnings;
};

struct PeriodicOutput {
    bool has_result = false;
    std::shared_ptr<SimResult> result;
    std::vector<double> x0;
    ConfigKey key;
    double period = 0.0; // autonomous period when !has_result
    PeriodicInfo info;
};

struct PeriodMapOutput {
    std::vector<double> x;
    Matrix J; // n x n (if jac)
    bool has_jac = false;
    RunOutput raw;
};

std::vector<double> sample_times(double period, double t0, double t1, double nsamp, double T_override = 0.0);

std::vector<double> shooting_scales(const CompiledNet& net, const StateScales& scales, double period);

// conserved quantities of the configurations an orbit visits (python conserved.conserved_quantities):
// [(label, c over the n states)]; held quantities of a Newton step: C (p x n) and g = C x_user - C x
// every_state: each switching element in both states (quantities conserved in every configuration)
std::vector<std::pair<std::string, std::vector<double>>> conserved_quantities(
    const ConservationGraph& graph, const std::vector<ConfigKey>& configs, int32_t n, bool every_state = false);

struct HeldQuantities {
    Matrix C;                 // p x n
    std::vector<double> g;    // p
};

// python periodic.newton_correction.  products > 0 (the Newton step): singular values of the scaled system below
// products x eps x max |J_s| are directions of multiplier 1 to the rounding of J; the step has no component along
// them and *drift (when given) receives the largest component of the scaled residual along them (0 without any)
std::vector<double> newton_correction(
    const CompiledNet& net, ConfigurationCache& cache,
    const Matrix& J, const std::vector<double>& F,
    const ConfigKey& key_start, bool has_delta, double delta,
    const std::vector<double>& sc, const HeldQuantities* held = nullptr, int32_t products = 0,
    double* drift = nullptr, std::vector<double>* drift_components = nullptr);

// python periodic.held_residual: {r, r_held} of a residual F in the scales sc when quantities are held
// (held null: {max |F_i| / sc_i, 0}): F / sc without its component along the directions no Newton step can change
// (each held row C_k sc, normalised, without its part in the span of the scaled constraint normals of key_start,
// orthonormalised), and max |g_k| / |C_k sc|; r_held = max of the removed component.
std::pair<double, double> held_residual(
    const CompiledNet& net, ConfigurationCache& cache, const std::vector<double>& F, const std::vector<double>& sc,
    const HeldQuantities* held, const ConfigKey& key_start);

// python periodic.held_projection: the parts of held_residual -- F / sc without its components along the held
// directions (Fr), the largest distance of a held quantity to its value (rg), the removed component (Fp, empty
// without held quantities); an unknown with sc_i = 0 enters with 0
void held_projection(
    const CompiledNet& net, ConfigurationCache& cache, const std::vector<double>& F, const std::vector<double>& sc,
    const HeldQuantities* held, const ConfigKey& key_start, std::vector<double>& Fr, double& rg,
    std::vector<double>& Fp);

void check_half_schedule(const GateTiming& timing, const std::vector<std::string>& gate_names,
                         const SymmetrySpec& sym);

double check_half_trajectory(
    const CompiledNet& net, ConfigurationCache& cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    const SymmetrySpec& sym, IntegrateStats& stats,
    std::string& worst_desc_out, const double* x_or_null = nullptr, int32_t nper = 2);

PeriodMapOutput compute_period_map(
    const CompiledNet& net, ConfigurationCache& cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, const double* x0, const ConfigKey* key0_or_null, bool jac);

PeriodicOutput solve_driven_orbit(
    const CompiledNet& net, std::shared_ptr<ConfigurationCache> cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, const SymmetrySpec* sym_or_null,
    const PeriodicOptions& popts);

PeriodicOutput solve_section_orbit(
    const CompiledNet& net, std::shared_ptr<ConfigurationCache> cache,
    const std::vector<TriggerDef>& triggers, const GateTiming& timing,
    const RunOptions& run_opts, const double* u_vec,
    StateScales& scales, RunState& run_state, IntervalState& interval_state,
    IntegrateStats& stats, int32_t section_idx, const std::string& section_name,
    const PeriodicOptions& popts);

} // namespace pwlsim
