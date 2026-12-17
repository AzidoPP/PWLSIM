#pragma once
// Process-wide wall-clock section timers of the C++ core (off by default; pwl_timers_enable(1) or the environment
// variable PWLSIM_CPP_TIMERS=1 switch them on).  Each section accumulates nanoseconds and a call count; nested
// sections each count their own time (a parent includes its children).  Read with pwl_timers_json().

#include <atomic>
#include <chrono>
#include <cstdint>

namespace pwlsim::timers {

enum Id : int {
    // C API entry points (one crossing each)
    API_RUN_RAW = 0, API_RUN_RECORDED, API_PERIOD_MAP, API_STEADY, API_STEADY_AUTO, API_ENGINE_CREATE,
    API_RES_SCALAR, API_RES_TOTALS, API_RES_BALANCE, API_RES_LOSSES, API_RES_WAVE, API_RES_IWAVE, API_RES_VALUE,
    API_RES_PEAK, API_RES_PEAK_MANY, API_RES_FOURIER, API_RES_AUDIT, API_RES_SPLIT, API_RES_EXPORT, API_RES_OTHER,
    // inner sections
    PEAK_MESH, PEAK_ROOTS, PEAK_VALUES, OUTVAL_REFINE, RECORD_FINISH,
    RUN_CORE, RUN_CORE_RECORDED, ALG_BUILD, DYN_LOOKUP, SS_RECORD_RUN, SS_RESULT_BUILD, RES_TOTALS, RES_AUDIT,
    QROW_ROTATED, QROW_R2, QROW_R3, QROW_R4, QROW_R6, QROW_RBIG,
    P_LIN, P_QUAD, P_QUADX, P_BASIS, P_QMEAN, P_OBASIS, P_QFLOW, P_MEAN,
    // propagate_interval: start-of-interval scan (full / certified) and its outcomes (counts only)
    PI_SCAN_FULL, PI_SCAN_CERT, SC_QUIET, SC_ROWS, SC_CROSS, SC_FALLBACK, SC_FB_DERIV, SC_FB_CROSS, SC_FB_ARM, SC_FB_DZERO, SC_NU, SC_NUD, SC_ZROWS, DYN_EIG, DYN_LEVELS, DYN_POWERS, DYN_BUILD, DYN_STRUCTURE, DYN_EXTENDED, DYN_PHYSICAL,
    PI_STEPS, PI_REM, PI_BISECT, EV_RESOLVE, EV_SETTLE, EV_BOOK, EV_PROJECT, PI_START, CFG_LOOKUP, ALG_LU, ALG_SOLVE, ALG_REDUCE, ALG_SSR, ALG_GUARD, SC_JET, SC_JET_FAIL, BI_JET, BI_JET_FAIL, SC_T_JET, SC_T_FINE, SC_T_COARSE, SC_T_HUMP, SC_KSUM,
    // periodic solve: the stability classification (border-log run, border probes) and the local Newton attempts
    SS_CLASSIFY, SS_BORDER_LOG, SS_BORDER_PROBE, SS_LOCAL, SS_BORDER_CANDS, SS_BORDER_EXPM, SS_BORDER_SEARCH,
    DYN_FINE, PI_NSTEPS, PI_CHUNKS, DYN_TIERS, DYN_STRIDE, PI_SPLIT_STEPS,
    REC_PIECE, REC_SAMPLES, REC_EVENT,
    COUNT
};

inline const char* name(int id) {
    static const char* names[] = {
        "api.run_raw", "api.run_recorded", "api.period_map", "api.steady_state", "api.steady_state_autonomous",
        "api.engine_create",
        "api.result.scalar", "api.result.totals", "api.result.balance", "api.result.losses", "api.result.wave",
        "api.result.integral_wave", "api.result.value", "api.result.peak", "api.result.peak_many",
        "api.result.fourier", "api.result.audit", "api.result.split", "api.result.export", "api.result.other",
        "peak.mesh_states", "peak.roots", "peak.values", "output_values.refine", "record.finish",
        "run_core", "run_core.recorded", "config.build_alg", "config.dynamics", "steady.record_run",
        "steady.result_build", "result.totals", "result.audit",
        "quad.rotated_moments", "quad.refine_ratio<1e2", "quad.refine_ratio<1e3", "quad.refine_ratio<1e4",
        "quad.refine_ratio<1e6", "quad.refine_ratio>=1e6",
        "piece.lin_many", "piece.quad_many", "piece.quad_many_indexed", "piece.basis_moments",
        "piece.refined_mean(quad)", "piece.output_basis", "piece.qflow(quad)", "piece.first_moments",
        "interval.scan_full", "interval.scan_cert", "scan.cert_quiet", "scan.cert_rows", "scan.cert_cross",
        "scan.fallback", "scan.fallback_deriv", "scan.fallback_cross", "scan.fallback_arm", "scan.fallback_dzero", "scan.n_uncertain", "scan.n_uncertain_deriv", "scan.state_rows", "dyn.eig", "dyn.levels", "dyn.powers", "dyn.build", "dyn.structure", "dyn.extended", "dyn.physical",
        "interval.steps", "interval.remainder", "interval.bisect", "event.resolve", "event.settle", "event.book",
        "event.project", "interval.total", "config.lookup", "alg.lu", "alg.solve", "alg.reduce", "alg.ssr", "alg.guard",
        "scan.jet", "scan.jet_fail", "bisect.jet", "bisect.jet_fail", "scan.t_jet", "scan.t_fine", "scan.t_coarse", "scan.t_hump", "scan.ksum",
        "steady.classify", "steady.border_log_run", "steady.border_probe", "steady.local_newton",
        "steady.border_candidates", "steady.border_expm", "steady.border_max_search",
        "dyn.fine", "interval.base_steps", "interval.chunks", "dyn.tiers", "dyn.stride", "interval.split_steps",
        "record.piece", "record.samples", "record.event",
    };
    return (id >= 0 && id < COUNT) ? names[id] : "?";
}

struct Store {
    std::atomic<int64_t> ns[COUNT];
    std::atomic<int64_t> calls[COUNT];
    std::atomic<bool> enabled{false};
};

Store& store();   // defined in c_api.cpp

inline void count(int id, int64_t n = 1) noexcept {
    auto& s = store();
    if (s.enabled.load(std::memory_order_relaxed)) s.calls[id].fetch_add(n, std::memory_order_relaxed);
}

class Scoped {
public:
    explicit Scoped(int id) noexcept : id_(id), on_(store().enabled.load(std::memory_order_relaxed)) {
        if (on_) t0_ = std::chrono::steady_clock::now();
    }
    ~Scoped() {
        if (!on_) return;
        const auto dt = std::chrono::steady_clock::now() - t0_;
        auto& s = store();
        s.ns[id_].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count(),
                            std::memory_order_relaxed);
        s.calls[id_].fetch_add(1, std::memory_order_relaxed);
    }
    Scoped(const Scoped&) = delete;
    Scoped& operator=(const Scoped&) = delete;

private:
    int id_;
    bool on_;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace pwlsim::timers
