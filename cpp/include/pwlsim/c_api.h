#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #define PWL_API __declspec(dllexport)
#else
  #define PWL_API __attribute__((visibility("default")))
#endif

// Status codes (pwlsim::PwlStatus takes its values from them)
#define PWL_STATUS_OK             0
#define PWL_STATUS_ERR_PWL        1
#define PWL_STATUS_ERR_SINGULAR   2
#define PWL_STATUS_ERR_CHATTERING 3
#define PWL_STATUS_ERR_EV_DENSITY 4
#define PWL_STATUS_ERR_INPUT      5
#define PWL_STATUS_ERR_CONVERGE   6
#define PWL_STATUS_ERR_STRUCTURE  7
#define PWL_STATUS_ERR_SYMMETRY   8
#define PWL_STATUS_ERR_CONSIST    9
#define PWL_STATUS_ERR_INTERNAL   10
#define PWL_STATUS_ERR_NONUNIQUE  11   /* NonUniqueConfigError */

// ============================================================================
// Library Initialization & Diagnostics
// ============================================================================
PWL_API int32_t     pwl_abi_version(void);
// Build identity of this binary (provenance stamp): JSON {"compiler": ..., "flags": ..., "sources": sha256 of the
// compiled C++ sources (cpp/src, cpp/include/pwlsim) at build time, "arch": [...]}; flags / sources "unknown" when the
// build did not generate pwlsim_build_info.h.
PWL_API const char* pwl_build_info(void);
PWL_API const char* pwl_last_error_message(void);
PWL_API int32_t     pwl_init_blas(const char* dll_path);
PWL_API int32_t     pwl_blas_is_ilp64(void);
PWL_API const char* pwl_blas_loaded_path(void);

// Section timers of the core (wall clock, process-wide; off unless enabled or PWLSIM_CPP_TIMERS=1).
// pwl_timers_json: {"enabled":bool,"sections":{"name":[calls,ns],...}}
PWL_API void        pwl_timers_enable(int32_t on);
PWL_API void        pwl_timers_reset(void);
PWL_API const char* pwl_timers_json(void);

// ============================================================================
// Layer 0 Kernel Verification Endpoints (used by unit tests & diagnostics)
// ============================================================================
PWL_API int32_t pwl_test_expm_e(
    const double* M, int32_t N, int32_t n_top, double tau,
    int32_t levels, double* out_E_all);

PWL_API int32_t pwl_test_expm_e_complex(
    const double* M_re_im, int32_t N, double tau, double* out_E_re_im);

PWL_API int32_t pwl_test_balanced_flow(
    const double* M, int32_t n, int32_t* out_n_active,
    int32_t* out_active, double* out_scale, double* out_linear);

PWL_API int32_t pwl_test_increment_flow(
    const double* M, int32_t n, const double* initial, int32_t len_init,
    double* out_flow, int32_t* out_flow_dim);

PWL_API int32_t pwl_test_increment_moments(
    const double* flow, int32_t dim, double duration, int32_t square_root,
    double* out_mean, double* out_factor);

PWL_API int32_t pwl_test_refined_increment_mean(
    const double* flow, int32_t dim, double duration, double* out_mean);

// The pair kernels of the precise arithmetic on given inputs (precise_flow.hpp pair_kernel_test): op 0 matmul, 1 solve,
// 2 levels, 3 rows times a vector, 4 series and combine, 5 step; layouts there.
PWL_API int32_t pwl_test_pair_kernel(int32_t op, const int32_t* dims, const double* in, double* out);

PWL_API int32_t pwl_test_lu_solve(
    const double* G, int32_t n, const double* rhs, int32_t nrhs,
    double* out_X, double* out_rcond, int32_t* out_ok);

PWL_API int32_t pwl_test_pivots_tiesafe(
    const double* B, int32_t m, int32_t n, double rtol,
    int32_t* out_pivots, int32_t* out_rank);

PWL_API int32_t pwl_test_qr_pivoted(
    const double* A, int32_t m, int32_t n,
    double* out_Q, double* out_R, int32_t* out_piv);

PWL_API int32_t pwl_test_eigvals(
    const double* A, int32_t n, double* out_re_im);

PWL_API int32_t pwl_test_sym_eigh(
    const double* A, int32_t n, double* out_w, double* out_Q);

PWL_API int32_t pwl_test_balance_scale(
    const double* A, int32_t n, double* out_B, double* out_scale);

PWL_API int32_t pwl_test_lstsq(
    const double* A, int32_t m, int32_t n,
    const double* B, int32_t nrhs, double* out_X);

PWL_API int32_t pwl_test_zlu_solve(
    const double* A_re_im, int32_t n,
    const double* B_re_im, int32_t nrhs,
    int32_t trans_mode, double* out_X_re_im, int32_t* out_ok);

// ============================================================================
// Engine Lifecycle & Layer 1 Net Upload
// ============================================================================
typedef struct PwlEngineHandle PwlEngineHandle;

typedef struct PwlNetDesc {
    int32_t version;
    int32_t nn;
    int32_t nb;
    int32_t dim;
    int32_t n;
    int32_t m;
    int32_t ic;
    int32_t N;
    int32_t nsw;
    int32_t nd;
    int32_t ncq;
    int32_t n_out;
    int32_t num_kgroups;
    int32_t num_diag_elements;

    const double*  G0;       // dim * dim
    const double*  G0_tail;  // dim * dim or null: the two-sum low words of the G0 stamp sums
    const double*  Sx0;      // dim * n
    const double*  Su0;      // dim * m
    const uint8_t* rowV0;    // dim
    const uint8_t* colV;     // dim

    const int32_t* sw_rows;  // ns
    const double*  sw_tpl;   // ns * 2 * dim
    const double*  sw_rhs;   // ns * 2
    const uint8_t* sw_rowV;  // ns * 2
    const double*  sw_def;   // ns * 2
    const int32_t* sw_gate;  // nsw
    const int32_t* swl_vrow; // ns
    const int32_t* swl_irow; // ns

    const double*  d_tau;    // nd
    const double*  d_vf;     // nd
    const double*  d_ron;    // nd
    const int32_t* d_xq;     // nd
    const uint8_t* d_ni;     // nd
    const int32_t* d_br;     // nd

    const double*  Dsel;     // n * dim
    const double*  Ddir;     // n * N
    const double*  Ysel;     // n_out * dim
    const double*  Ydir;     // n_out * N

    const int32_t* x_kind_code; // n
    const double*  x_param;     // n
    const int32_t* x_cq_idx;    // n
    const int32_t* x_lgroup;    // n
    const double*  w_diag;      // n
    double L_min;
    double C_max;
    const double*  x0_default;  // n
    const double*  u0;          // m
    const uint8_t* u_is_V;      // m
    const uint8_t* u_is_I;      // m

    // CQ CSR
    const int32_t* cq_x;           // ncq
    const int32_t* cq_rows;        // ncq
    const int32_t* cq_pt_offsets;  // ncq + 1
    const double*  cq_v_flat;      // cq_pt_offsets[ncq]
    const double*  cq_q_flat;      // cq_pt_offsets[ncq]

    // KGroup CSR
    const int32_t* k_x_offsets;    // num_kgroups + 1
    const int32_t* k_x_flat;
    const int32_t* k_lm_offsets;   // num_kgroups + 1
    const double*  k_lm_flat;

    // Diagnostics
    const int32_t* diag_kind;       // num_diag_elements
    const int32_t* diag_swl_idx;
    const int32_t* diag_br_idx;
    const double*  diag_val;
    const double*  diag_ron;
    const double*  diag_roff;
    const double*  diag_vf;
    const int32_t* diag_xf_offsets; // num_diag_elements + 1
    const int32_t* diag_xf_flat;

    // NUL-separated string tables (each containing exact count entries)
    const char* x_names_z;
    const char* x_el_names_z;
    const char* out_names_z;
    const char* sw_names_z;
    const char* d_names_z;
    const char* gate_names_z;
    const char* cq_names_z;
    const char* k_names_z;
    const char* nodes_z;
    const char* row_owner_kind_z;
    const char* row_owner_name_z;
    const char* col_owner_kind_z;
    const char* col_owner_name_z;
    const char* diag_names_z;
    const char* diag_n1_z;
    const char* diag_n2_z;
} PwlNetDesc;

// What the configurations of an engine depend on beside its network, and the budgets of their cache: the settings of the
// scope 'cache' (pwlsim/options.py) and the triggers
typedef struct PwlCacheSettings {
    int32_t precision;             // 1 'required', 2 'fast', 3 'full'; another value is refused
    int32_t reduce;
    double  h_base;
    double  n_osc;
    int32_t levels;
    int32_t chunk;
    double  cache_mb;
    double  alg_mb;

    int32_t num_triggers;
    const double*  trig_coefs;     // num_triggers * n_out
    const double*  trig_consts;    // num_triggers
    const int32_t* trig_dirs;      // num_triggers
    const int32_t* trig_gates;     // num_triggers
    const int32_t* trig_values;    // num_triggers
    const double*  trig_delays;    // num_triggers
    const char*    trig_names_z;
} PwlCacheSettings;

// donor: an engine (or null) whose factors are taken over where the matrices are the same, and whose counters go on
PWL_API PwlEngineHandle* pwl_engine_create(const PwlNetDesc* desc, const PwlCacheSettings* settings,
                                           const PwlEngineHandle* donor);
// settings equal to those in force change nothing; others give the engine a cache of its own
PWL_API int32_t          pwl_engine_set_cache(PwlEngineHandle* eng, const PwlCacheSettings* settings);
// the engine takes the cache of another one of the same network, triggers and settings; else it keeps its own
PWL_API int32_t          pwl_engine_share_cache(PwlEngineHandle* eng, const PwlEngineHandle* other);
PWL_API void             pwl_engine_destroy(PwlEngineHandle* eng);
PWL_API const char*      pwl_engine_last_error(const PwlEngineHandle* eng);
PWL_API const char*      pwl_engine_error_details_json(const PwlEngineHandle* eng);
PWL_API int32_t          pwl_engine_clear_cache(PwlEngineHandle* eng);
PWL_API int32_t          pwl_engine_trim_cache(PwlEngineHandle* eng);
PWL_API int32_t          pwl_engine_cache_stats_json(PwlEngineHandle* eng, const char** out_json);
/* active elements (core controlled sources, blocks): the instantaneous solver checks non-uniqueness */
PWL_API int32_t          pwl_engine_set_active_elements(PwlEngineHandle* eng, int32_t active);
// The counters of an engine: configurations and propagators built (by all engines of its cache), events and runs, the times
// [s] they took, the configurations its cache holds; then those of the instantaneous solver
typedef struct PwlStats {
    int64_t n_alg;
    int64_t n_dyn;
    int64_t n_events;
    int64_t n_runs;
    int64_t start_jumps;
    int64_t near_ideal;
    int64_t configs;
    double  t_alg;
    double  t_dyn;
    double  t_simulated;
    double  drift_max;
    int64_t solves;
    int64_t pivots;
    int64_t exchanges;
    int64_t exact;
    int64_t window;
    int64_t max_level;
    int64_t jumps;
    int64_t checks;
    int64_t searched;
} PwlStats;
PWL_API int32_t          pwl_engine_get_stats(const PwlEngineHandle* eng, PwlStats* out);
PWL_API int32_t          pwl_engine_get_scales(
    const PwlEngineHandle* eng, double* out_max_n, double* out_viq_4,
    double* out_energy, int32_t* out_has_max, int32_t* out_has_viq);

// One configuration: the generator z' = M z of z = [x; u] (N x N), the output rows Y (n_out x N), the guard rows Cev (n_ev x
// N) with their ids (kind, element, sign), and of its constraints cons_x x + cons_u u = 0 the rows, the projector cons_P (n x
// n_cons), their kinds (0 loop, 1 cut-set, 2 mixed) and the directions of the network unknowns that the equations they make
// redundant leave free (dim x n_free).  A call sets the counts and fills the arrays that are not null.
typedef struct PwlConfiguration {
    int32_t  n_ev;
    int32_t  n_cons;
    int32_t  n_free;
    double*  M;
    double*  Y;
    double*  Cev;
    int32_t* ev_id;
    double*  cons_x;
    double*  cons_u;
    double*  cons_P;
    int32_t* cons_kind;
    double*  free;
} PwlConfiguration;
PWL_API int32_t pwl_engine_configuration(PwlEngineHandle* eng, const int32_t* key, int32_t key_len, PwlConfiguration* out);

// the configuration that the instantaneous solver enters at the augmented state z = [x; u], from key
PWL_API int32_t pwl_engine_consistent_key(PwlEngineHandle* eng, const double* z, const int32_t* key, int32_t key_len,
                                          int32_t* out_key);
// the gates a periodic solve starts from at t0 with the state x0, from gv0 or (null) from the schedule: the comparator levels
// and the combinational outputs of the left limit (integrate.hpp start_gates).  An engine with a discrete layer
PWL_API int32_t pwl_engine_start_gates(PwlEngineHandle* eng, const double* x0, double t0, const int32_t* gv0, int32_t* out_gv);

// Layer 1 verification endpoint
PWL_API int32_t pwl_test_lookup_config(
    PwlEngineHandle* eng, const int32_t* key, int32_t key_len,
    int32_t* out_alg_id, double* out_rcond,
    double* out_M_top, double* out_Y,
    int32_t* out_n_cons, double* out_cons_x, double* out_cons_u, double* out_cons_P,
    int32_t* out_n_ev, double* out_Cev,
    double* out_h, int32_t* out_L, double* out_rho,
    double* out_E0_top);

// The certified solve of a rejected factorization (precise_flow.hpp certified_solve) on the given matrix of
// configuration key and right-hand sides (dim x m): out_ok 1 with the solution (dim x m) and rcond, else 0.
PWL_API int32_t pwl_test_certified_solve(PwlEngineHandle* eng, const int32_t* key, int32_t key_len, const double* G,
                                         const double* rhs, int32_t m, double* out_W, double* out_rcond,
                                         int32_t* out_ok);

// ============================================================================
// Runtime Configuration Updates & Layer 2-3 Simulation
// ============================================================================
typedef struct PwlRunOptions {
    int32_t hump;
    int32_t scan;
    int32_t start_fire;
    int32_t near_ideal;
    int32_t max_same;
    int32_t max_cascade;
    int32_t max_events;
    int32_t max_events_period;
    int32_t rec_steps_max;
    double  loop_jump_rtol;
    double  bisect_rtol;
} PwlRunOptions;

// circuit graph of the structural conserved quantities (pwlsim.conserved.conservation_graph builds it)
PWL_API int32_t pwl_engine_set_conservation_graph(
    PwlEngineHandle* eng, int32_t n_nodes, const char* nodes_z,
    int32_t n_ce, const int32_t* ce_a, const int32_t* ce_b, const int32_t* ce_sw, const int32_t* ce_mask,
    int32_t n_cap, const int32_t* cap_a, const int32_t* cap_b, const int32_t* cap_x, const double* cap_coef,
    int32_t n_fe, const int32_t* fe_a, const int32_t* fe_b, const int32_t* fe_sw, const int32_t* fe_mask,
    const int32_t* fe_ofs, const int32_t* fe_lx, const double* fe_lc, const char* fe_names_z);
// circulating registers held in a periodic steady state (pwlsim.discrete.DiscreteNet.circulating)
PWL_API int32_t pwl_engine_set_held_registers(PwlEngineHandle* eng, int32_t count, const int32_t* x,
                                              const char* names_z);
// mode blocks (pwlsim.segments): per block ints (kind 0 clamped integrator / 1 rate limiter, state index) and
// reals (gain, lower, upper / rise, fall, 0; the input's constant; n_out input coefficients); their modes take the key
// positions after the CQ segments (key length nsw + nd + ncq + count)
PWL_API int32_t pwl_engine_set_mode_blocks(PwlEngineHandle* eng, int32_t count, const int32_t* ints,
                                           const double* reals, const char* names_z);
PWL_API int32_t pwl_engine_set_sources(PwlEngineHandle* eng, const double* u_vec, int32_t m_len);

// generators of the time-varying sources (state kind 6): layout and schedules; n_gen = 0 removes them
PWL_API int32_t pwl_engine_set_generators(
    PwlEngineHandle* eng, int32_t n_gen,
    const int32_t* gen_offset, const int32_t* gen_dim, const int32_t* gen_mode,
    const double* gen_td, const double* gen_P, const double* gen_f,
    const int32_t* gen_held, const int32_t* gen_act_jump,
    const int32_t* blk_off, const int32_t* blk_type, const int32_t* blk_len, const double* blk_p1, const double* blk_p2,
    const int32_t* knot_off, const double* knot_t, const int32_t* knot_jump,
    const double* vec_flat, const double* before_flat);

// the discrete layer of the network (clock streams, logic nodes, sampled blocks with held registers of state kind 5,
// comparator bits, initial bits): an int32 and a float64 array in the layout of pwlsim.discrete.DiscreteNet.pack;
// n_int = 0 removes it
PWL_API int32_t pwl_engine_set_discrete(PwlEngineHandle* eng, const int32_t* ints, int32_t n_int,
                                        const double* reals, int32_t n_real);

PWL_API int32_t pwl_engine_set_timing(
    PwlEngineHandle* eng, double period, double tol,
    const int32_t* init_gv, int32_t num_gates,
    const double* edge_t, const int32_t* edge_gate, const int32_t* edge_val, int32_t num_edges);


PWL_API int32_t pwl_engine_set_run_options(PwlEngineHandle* eng, const PwlRunOptions* opts);

// The start of a run or of a periodic solve.  A null pointer or a zero count: not given (x0: the default state of a run,
// key0: resolved from the state and the gates, gv0: the schedule at the start).  key0 is the configuration before the edges
// scheduled at the start, gv0 the gates after them, or before them with gates_left; the key of a circuit without switches,
// diodes and segments is a non-null pointer with key0_len 0.
typedef struct PwlRunStart {
    const double*  x0;              // n
    const int32_t* key0;
    int32_t        key0_len;
    const int32_t* gv0;             // one per gate
    int32_t        num_pending0;    // delayed gate actions: due time, gate, value
    const double*  pend0_t;
    const int32_t* pend0_gate;
    const int32_t* pend0_val;
    int32_t        gates_left;
    int32_t        num_fired;       // guards that crossed before the start and wait for their function to come back
    const int32_t* fired;           // (kind, element, sign) of each
    int32_t        num_armed;       // the guards that are armed at the start; -1: not a state that a run reached
    const int32_t* armed;
    int32_t        num_crossing;    // the guards that reached zero at the start: their events belong to this run
    const int32_t* crossing;
    const double*  x_low;           // n: of a run in more than binary64, its state is x0 + x_low
} PwlRunStart;

// What a run returns.  The arrays are the caller's (null: not wanted): n states, the key, one entry per gate, Jz N x
// (n + num_pending0).  meta_json holds until the next run of the engine: the section hit, pending actions with their
// time gradients, suppressed triggers, delayed actions, the jumps of the start and of source steps, "end_state", the
// start of a run that goes on (integrate.hpp RunState), "late_event" and "rounding_event" (integrate.hpp LateEvent,
// RoundingEvent, or null),
// "conserved_rounding" (RunOutput::stiffness_span) and "warnings".
typedef struct PwlRunOutput {
    double*     x;
    double*     x_start;
    double*     dx;
    int32_t*    key;
    int32_t*    key_start;          // of x_start: after the changes at t0 and the triggers that fire across them
    int32_t*    gv_end;             // the gates before the scheduled edges at the end time
    int32_t*    gv_next;            // ... and after them (a run that ends on a section: gv_end)
    double*     Jz;                 // N x jcols, with jac
    double      t_end;
    int64_t     n_ev;
    double      stiffness;
    int32_t     jcols;
    int32_t     jac_bad;
    int32_t     jac_nonsmooth;
    const char* meta_json;
} PwlRunOutput;

// a run from t0 to t1, or to the nsec-th crossing of the trigger `section` (-1: none); jac: with the state Jacobian
PWL_API int32_t pwl_engine_run_raw(
    PwlEngineHandle* eng, const PwlRunStart* start, double t0, double t1, int32_t jac, int32_t section, int32_t nsec,
    PwlRunOutput* out);

// ============================================================================
// Layer 4 Recorded Transient Simulation & SimResult API
// ============================================================================
typedef struct PwlResultHandle PwlResultHandle;

// the same run recorded, with the output samples at the times ts
PWL_API int32_t pwl_engine_run_recorded(
    PwlEngineHandle* eng, const PwlRunStart* start, double t0, double t1, const double* ts, int32_t num_ts,
    PwlResultHandle** out_res, PwlRunOutput* out);

PWL_API void        pwl_result_destroy(PwlResultHandle* res);
PWL_API const char* pwl_result_last_error(const PwlResultHandle* res);

PWL_API int32_t pwl_result_meta(
    const PwlResultHandle* res,
    double* out_t0, double* out_t1, double* out_span, double* out_T,
    int32_t* out_n_pieces, int32_t* out_n_samples, int32_t* out_n_events,
    int32_t* out_total_sample_rows);

PWL_API int32_t pwl_result_states(
    const PwlResultHandle* res,
    double* out_x0, double* out_x1, double* out_u,
    int32_t* out_key0, int32_t* out_key1,
    int32_t* out_gv0);

PWL_API int32_t pwl_result_integral(const PwlResultHandle* res, const double* coef, double c0, double* out_val);
PWL_API int32_t pwl_result_integral_sq(const PwlResultHandle* res, const double* coef, double c0, double* out_val);
PWL_API int32_t pwl_result_integral_prod(
    const PwlResultHandle* res,
    const double* coef_a, double c0_a,
    const double* coef_b, double c0_b, double* out_val);
PWL_API int32_t pwl_result_energy_element(const PwlResultHandle* res, const char* el_name, double* out_val);
// the energy absorbed by every element that is no coupling, in the order of the elements
PWL_API int32_t pwl_result_energies(const PwlResultHandle* res, double* out);

// waveform samples: one per sample of the record, and with include_events both ends of every piece
PWL_API int32_t pwl_result_wave(
    const PwlResultHandle* res, const double* coef, double c0, int32_t include_events,
    double* out_t, double* out_y);
PWL_API int32_t pwl_result_integral_wave(
    const PwlResultHandle* res, const double* coef, double c0,
    double* out_t, double* out_y);
// the output at the start (right limit) or the end (left limit) of the record
PWL_API int32_t pwl_result_value(const PwlResultHandle* res, const double* coef, double c0, int32_t at_end, double* out_val);

// Output extras: bit 1 exact_peaks, 2 refine_moments, 4 refine_samples (7 = 'full', 0 = 'search').
// peak mode: -1 the result's exact_peaks switch, 0 sampled (largest sampled value), 1 exact; ncand as Python peak().
PWL_API int32_t pwl_engine_set_extras(PwlEngineHandle* eng, int32_t flags);
// process-wide module settings (the order of pwlsim.constants.CORE_TUNABLES, n = 9), set before every call
PWL_API int32_t pwl_set_tunables(const double* values, int32_t n);
PWL_API int32_t pwl_get_tunables(double* out, int32_t n);
PWL_API int32_t pwl_result_get_extras(const PwlResultHandle* res);
// work of the peak queries on the result so far: [root solves, states composed inside a piece]
PWL_API int32_t pwl_result_peak_work(const PwlResultHandle* res, int64_t* out_2);
PWL_API int32_t pwl_result_peak(
    const PwlResultHandle* res, const double* coef, double c0, int32_t mode, int32_t ncand,
    double* out_min, double* out_max, double* out_tmin, double* out_tmax,
    int32_t* out_has_tmin, int32_t* out_has_tmax);
PWL_API int32_t pwl_result_fourier(
    const PwlResultHandle* res, const double* coef, double c0,
    int32_t nmax, double T_override, int32_t method,
    double* out_re_im, double* out_eb, double* out_scale, double* out_pars,
    int32_t* out_eform, int32_t* out_evals, int32_t* out_has_eb, int32_t* out_has_pars);

// the diodes by their index, -1 for none
PWL_API int32_t pwl_result_audit(
    const PwlResultHandle* res, double rtol,
    double* out_worst, double* out_v_ex, double* out_vt, double* out_i_neg, double* out_it, double* out_rev_q,
    int32_t* out_ok, int32_t* out_v_di, int32_t* out_i_di, int32_t* out_rev_di);

// time, int i dt, int i^2 dt, int v i dt in the on state, then in the off state of a switch or diode (index in event-row order)
PWL_API int32_t pwl_result_split(const PwlResultHandle* res, int32_t device, double* out_8);

// the configuration of a piece as recorded; side: of a sliding segment which of its 2^k (bit i: surface i on its second side),
// else 0
PWL_API int32_t pwl_result_configuration(const PwlResultHandle* res, int32_t piece, int32_t side, PwlConfiguration* out);

// the states (count x N) at offsets from the start of a piece, and an output there, read at these states
PWL_API int32_t pwl_result_piece_states(const PwlResultHandle* res, int32_t piece, const double* offsets, int32_t count,
                                        double* out);
PWL_API int32_t pwl_result_piece_values(const PwlResultHandle* res, int32_t piece, const double* coef, double c0,
                                        const double* offsets, const double* states, int32_t count, double* out);

// the whole result as bytes (out null: only their number), and a result from them, independent of any engine
PWL_API int32_t pwl_result_save(const PwlResultHandle* res, char* out, int64_t* out_size);
PWL_API int32_t pwl_result_load(const char* bytes, int64_t size, PwlResultHandle** out_res);

// kind: 0 a piece in binary64, 1 one stepped in binary64 on tables from the exact stamps, 2 one of the precise flow, 3 a
// sliding segment
PWL_API int32_t pwl_result_pieces_meta(
    const PwlResultHandle* res,
    int32_t* out_kind, double* out_ta, double* out_tb, double* out_duration,
    double* out_za, double* out_zb);

// the 2^k configuration keys of a piece of kind 3 on k surfaces (out_keys null: only k)
PWL_API int32_t pwl_result_sliding_keys(const PwlResultHandle* res, int32_t piece, int32_t* out_k, int32_t* out_keys);

// the configuration key of every piece, of a sliding segment its first
PWL_API int32_t pwl_result_piece_keys(
    const PwlResultHandle* res,
    int32_t* out_keys);

PWL_API int32_t pwl_result_sample_meta(
    const PwlResultHandle* res,
    int32_t* out_piece_idx, int32_t* out_counts);

PWL_API int32_t pwl_result_sample_grid(
    const PwlResultHandle* res,
    double* out_t, double* out_Z);

PWL_API int32_t pwl_result_events_data(
    PwlResultHandle* res,
    double* out_t, int32_t* out_piece_idx,
    double* out_vb, double* out_ib, double* out_va, double* out_ia,
    double* out_didt, double* out_dvdt,
    const char** out_json);

// ============================================================================
// Layer 5 Periodic Steady-State Shooting & Symmetry API
// ============================================================================
typedef struct PwlPeriodicOptions {
    double  tol;
    int32_t max_iter;
    int32_t n_init;
    int32_t nsamp;
    int32_t record;
    int32_t jacobian_exact;
    int32_t max_transient;
    int32_t nper;
    int32_t symmetry_mode;       // 0=False, 1=True, 2='fallback'
    int32_t origin_mode;         // 0='auto', 1=fixed s, 2=('auto', s)
    double  origin_s;
    int32_t diagnose_subharmonics;
    double  t_max;

    PwlRunStart    start;            // pending times relative to the start
    int32_t        steady_start;    // 1: Newton from a settled switching pattern; 0: at once ('direct')
    int32_t        n_settle;         // plain periods of one settling phase at most
    int32_t        orbit_any;        // 1: orbit='any' (whatever its stability); 0: 'stable'
    int32_t        route_evolve;     // 1: route='evolve' (time evolution with local Newton); 0: 'newton'
} PwlPeriodicOptions;

PWL_API int32_t pwl_engine_set_symmetry(
    PwlEngineHandle* eng, const double* S_n_by_n,
    const int32_t* sw, const int32_t* d, const int32_t* cq,
    const int32_t* gperm, const int32_t* ginv,
    const int32_t* d_flip);      // 1 where the image of a diode takes the complementary state (the ramps of an odd segment
                                 // element); null: none

PWL_API int32_t pwl_engine_clear_symmetry(PwlEngineHandle* eng);

PWL_API int32_t pwl_engine_check_symmetry_trajectory(
    PwlEngineHandle* eng, const double* x_or_null, int32_t nper,
    double* out_err, const char** out_worst_desc);

PWL_API int32_t pwl_engine_steady_state(
    PwlEngineHandle* eng, const PwlPeriodicOptions* popts,
    PwlResultHandle** out_res, double* out_x0, int32_t* out_key,
    const char** out_info_json);

PWL_API int32_t pwl_engine_steady_state_autonomous(
    PwlEngineHandle* eng, int32_t section_idx, const char* section_name,
    const PwlPeriodicOptions* popts,
    PwlResultHandle** out_res, double* out_x0, int32_t* out_key,
    double* out_period, const char** out_info_json);

#ifdef __cplusplus
}
#endif
