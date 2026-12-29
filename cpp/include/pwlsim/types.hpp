#pragma once

#include "pwlsim/c_api.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

// ============================================================================
// Physical and numerical constants, the defaults of src/pwlsim/constants.py
// ============================================================================
inline constexpr double INF = std::numeric_limits<double>::infinity();
inline constexpr double MACHINE_EPSILON = std::numeric_limits<double>::epsilon(); // 2.220446049250313e-16
inline constexpr double TAYLOR_NORM_LIMIT = 0.25;
// the module settings that user code may assign on the Python package (pwlsim._RTOL_G = ...):
// runtime values of the process, set by pwl_set_tunables before every call (src/pwlsim/constants.py CORE_TUNABLES, in
// this order); the defaults are the package's
inline double EVENT_RELATIVE_TOLERANCE = 1e-10;        // _RTOL_G
inline double RESOLUTION_RELATIVE_TOLERANCE = 1e-9;    // _RTOL_R
inline double CIRCUIT_SCALE_FLOOR = 1e-12;             // _FLOOR
inline double UNARMED_THRESHOLD_FACTOR = 100.0;        // _KTRIG
inline double NEAR_IDEAL_NOISE_FACTOR = 100.0;         // _NI_KG
inline double NEAR_IDEAL_CURRENT_FRACTION = 1e-5;      // _NI_THG
inline double STIFFNESS_WARNING_THRESHOLD = 1e-6;      // _STIFF_WARN
inline double FOURIER_RELATIVE_TOLERANCE = 1e-10;      // _FOURIER_RTOL
inline double SHOOTING_SCALE_FLOOR = 1e-3;             // _SHOOT_FLOOR
inline constexpr double PIVOT_TIE_TOLERANCE = 1e-9;
// the solve of a configuration's equations
inline constexpr double LU_RCOND_MIN = 1e-15;              // binary64 factors with a smaller reciprocal condition are rejected
inline constexpr double RANK_RTOL = 1e-13;                 // of the largest: a singular value (times the dimension) or a pivot of the
                                                           // reduction that counts as zero
inline constexpr double DERIVATIVE_RANK_RTOL = 1e-12;      // of the largest: a singular value of the constraints' rates on the free
                                                           // directions at which they leave one undetermined
inline constexpr double CONSTRAINT_MEMBER_RTOL = 1e-9;     // of the largest coefficient: a state takes part in a constraint
inline constexpr double MESSAGE_SUPPORT_RTOL = 1e-6;       // of the largest entry: a null vector names this row or column (message text)
inline constexpr int SIMULTANEOUS_STEP_LIMIT = 10;
inline constexpr double PASSAGE_CONTENT = 1e-9;   // of the amplitude that holds the stored energy: what transients shorter than the
                                                  // time resolution may hold of a state for the instant to stand behind them
inline constexpr int64_t OBSERVED_STEPS = 64;   // base steps of an interval without guards observed one by one

enum EventKind : int32_t {
    EV_DON  = 0,
    EV_QOFF = 1,
    EV_DOFF = 2,
    EV_IRR  = 3,
    EV_CQUP = 4,
    EV_CQDN = 5,
    EV_TRIG = 6,
    // mode blocks (segments.hpp): a limit reached / left by a clamped integrator, a rate limiter that starts
    // slewing / catches its input (the event id's sign: +1 the upper limit / slewing up, -1 the lower / down)
    EV_HOLD = 7,
    EV_RELEASE = 8,
    EV_SLEW = 9,
    EV_TRACK = 10
};

inline bool is_mode_event(int32_t kind) noexcept {
    return kind == EV_HOLD || kind == EV_RELEASE || kind == EV_SLEW || kind == EV_TRACK;
}

inline const char* event_kind_name(int32_t kind) {
    switch (kind) {
        case EV_DON:  return "diode on";
        case EV_QOFF: return "diode off (q=0)";
        case EV_DOFF: return "diode off (i=0)";
        case EV_IRR:  return "diode current zero (recovering)";
        case EV_CQUP: return "CQ segment up";
        case EV_CQDN: return "CQ segment down";
        case EV_TRIG: return "trigger";
        case EV_HOLD: return "integrator limit";
        case EV_RELEASE: return "integrator release";
        case EV_SLEW: return "rate limit";
        case EV_TRACK: return "rate limiter tracking";
        default:      return "unknown";
    }
}

inline int32_t event_scale_kind(int32_t kind) {
    switch (kind) {
        case EV_DON:  return 0; // voltage
        case EV_DOFF:
        case EV_IRR:  return 1; // current
        case EV_QOFF:
        case EV_CQUP:
        case EV_CQDN: return 2; // charge
        case EV_TRIG:
        default:      return 3; // zero floor
    }
}

// ============================================================================
// Dense Row-Major Matrix & Vector Helpers
// ============================================================================
struct Matrix {
    int32_t rows = 0;
    int32_t cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(int32_t r, int32_t c, double val = 0.0)
        : rows(r), cols(c), data(static_cast<size_t>(r) * static_cast<size_t>(c), val) {}

    static Matrix zeros(int32_t r, int32_t c) { return Matrix(r, c, 0.0); }

    static Matrix eye(int32_t n) {
        Matrix m(n, n, 0.0);
        for (int32_t i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }

    void resize(int32_t r, int32_t c, double val = 0.0) {
        rows = r;
        cols = c;
        data.assign(static_cast<size_t>(r) * static_cast<size_t>(c), val);
    }

    void assign_zeros(int32_t r, int32_t c) {
        rows = r;
        cols = c;
        data.assign(static_cast<size_t>(r) * static_cast<size_t>(c), 0.0);
    }

    double* ptr() { return data.data(); }
    const double* ptr() const { return data.data(); }
    size_t size() const { return data.size(); }
    bool empty() const { return rows == 0 || cols == 0; }
    size_t nbytes() const { return data.size() * sizeof(double); }

    double* row(int32_t r) { return data.data() + static_cast<size_t>(r) * cols; }
    const double* row(int32_t r) const { return data.data() + static_cast<size_t>(r) * cols; }

    double& operator()(int32_t r, int32_t c) {
        return data[static_cast<size_t>(r) * cols + c];
    }
    const double& operator()(int32_t r, int32_t c) const {
        return data[static_cast<size_t>(r) * cols + c];
    }

    double max_abs() const {
        double m = 0.0;
        for (double v : data) {
            double av = std::abs(v);
            if (av > m) m = av;
        }
        return m;
    }

    double norm1() const {
        if (rows == 0 || cols == 0) return 0.0;
        std::vector<double> col_sums(static_cast<size_t>(cols), 0.0);
        for (int32_t i = 0; i < rows; ++i) {
            const double* rp = row(i);
            for (int32_t j = 0; j < cols; ++j) {
                col_sums[j] += std::abs(rp[j]);
            }
        }
        double m = 0.0;
        for (double s : col_sums) {
            if (s > m) m = s;
        }
        return m;
    }

    bool all_finite() const {
        for (double v : data) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    }
};

struct CMatrix {
    int32_t rows = 0;
    int32_t cols = 0;
    std::vector<std::complex<double>> data;

    CMatrix() = default;
    CMatrix(int32_t r, int32_t c, std::complex<double> val = {0.0, 0.0})
        : rows(r), cols(c), data(static_cast<size_t>(r) * static_cast<size_t>(c), val) {}

    void resize(int32_t r, int32_t c, std::complex<double> val = {0.0, 0.0}) {
        rows = r;
        cols = c;
        data.assign(static_cast<size_t>(r) * static_cast<size_t>(c), val);
    }

    std::complex<double>* ptr() { return data.data(); }
    const std::complex<double>* ptr() const { return data.data(); }
    std::complex<double>* row(int32_t r) { return data.data() + static_cast<size_t>(r) * cols; }
    const std::complex<double>* row(int32_t r) const { return data.data() + static_cast<size_t>(r) * cols; }

    std::complex<double>& operator()(int32_t r, int32_t c) {
        return data[static_cast<size_t>(r) * cols + c];
    }
    const std::complex<double>& operator()(int32_t r, int32_t c) const {
        return data[static_cast<size_t>(r) * cols + c];
    }

    double max_abs() const {
        double m = 0.0;
        for (const auto& v : data) {
            double av = std::abs(v);
            if (av > m) m = av;
        }
        return m;
    }

    double norm1() const {
        if (rows == 0 || cols == 0) return 0.0;
        std::vector<double> col_sums(static_cast<size_t>(cols), 0.0);
        for (int32_t i = 0; i < rows; ++i) {
            const auto* rp = row(i);
            for (int32_t j = 0; j < cols; ++j) {
                col_sums[j] += std::abs(rp[j]);
            }
        }
        double m = 0.0;
        for (double s : col_sums) {
            if (s > m) m = s;
        }
        return m;
    }
};

// ============================================================================
// Keys & Hashes
// ============================================================================
struct ConfigKey {
    std::vector<int32_t> vals;

    bool operator==(const ConfigKey& o) const noexcept { return vals == o.vals; }
    bool operator!=(const ConfigKey& o) const noexcept { return vals != o.vals; }
    int32_t operator[](size_t i) const noexcept { return vals[i]; }
    int32_t& operator[](size_t i) noexcept { return vals[i]; }
    size_t size() const noexcept { return vals.size(); }
    bool empty() const noexcept { return vals.empty(); }
};

struct ConfigKeyHash {
    size_t operator()(const ConfigKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t v : k.vals) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct EventId {
    int32_t kind = 0;
    int32_t el = 0;
    int32_t sign = 0;

    bool operator==(const EventId& o) const noexcept {
        return kind == o.kind && el == o.el && sign == o.sign;
    }
    bool operator<(const EventId& o) const noexcept {
        if (kind != o.kind) return kind < o.kind;
        if (el != o.el) return el < o.el;
        return sign < o.sign;
    }
};

struct EventIdHash {
    size_t operator()(const EventId& e) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(e.kind));
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(e.el));
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(e.sign));
        return static_cast<size_t>(h);
    }
};

// ============================================================================
// Structured Errors & Warnings
// ============================================================================
enum PwlStatus : int32_t {
    PWL_OK = PWL_STATUS_OK,
    PWL_ERR_PWL = PWL_STATUS_ERR_PWL,
    PWL_ERR_SINGULAR = PWL_STATUS_ERR_SINGULAR,
    PWL_ERR_CHATTERING = PWL_STATUS_ERR_CHATTERING,
    PWL_ERR_EVENT_DENSITY = PWL_STATUS_ERR_EV_DENSITY,
    PWL_ERR_INPUT = PWL_STATUS_ERR_INPUT,
    PWL_ERR_CONVERGENCE = PWL_STATUS_ERR_CONVERGE,
    PWL_ERR_STRUCTURE = PWL_STATUS_ERR_STRUCTURE,
    PWL_ERR_SYMMETRY = PWL_STATUS_ERR_SYMMETRY,
    PWL_ERR_CONSISTENCY = PWL_STATUS_ERR_CONSIST,
    PWL_ERR_INTERNAL = PWL_STATUS_ERR_INTERNAL,
    PWL_ERR_NONUNIQUE = PWL_STATUS_ERR_NONUNIQUE      // the configuration at an instant is not decided (NonUniqueConfigError)
};

// An unstable orbit that a solve left or refuses
struct UnstableOrbit {
    double mu_max = 0.0;
    std::vector<double> mu_top{};
    std::vector<double> x0{};             // at the shooting origin or the section
    double origin = 0.0;                  // driven: the origin, the iterations of the Newton run that reached it, its class
    int32_t iterations = 0;
    std::string stability{};
    std::optional<double> period{};       // autonomous
};

struct ErrorInfo {
    PwlStatus status = PWL_OK;
    std::string message;
    // ConsistencyError payload
    std::vector<std::string> diodes;
    std::vector<int32_t> key;
    std::vector<int32_t> idx;
    // StructureError payload
    int32_t cycle = -1;
    std::string structures_json;
    // ConvergenceError payload
    int32_t subharmonic = -1;
    int32_t engine_errors = 0;
    std::string last_engine_error;
    std::string n_init_retry_error;
    // UnstableOrbitError payload (a ConvergenceError): the unstable orbits left (none: not this kind)
    std::optional<std::vector<UnstableOrbit>> unstable;
    std::string attractor;      // "aperiodic": the evolution settled on no period-k pattern (empty: not stated)
    // EventDensityError payload
    int32_t ev_count = 0;
    double periods = 0.0;
    int32_t ev_limit = 0;
    std::string top_json;

    void clear() {
        status = PWL_OK;
        message.clear();
        diodes.clear();
        key.clear();
        idx.clear();
        cycle = -1;
        structures_json.clear();
        subharmonic = -1;
        engine_errors = 0;
        last_engine_error.clear();
        n_init_retry_error.clear();
        unstable.reset();
        attractor.clear();
        ev_count = 0;
        periods = 0.0;
        ev_limit = 0;
        top_json.clear();
    }
};

class PwlException : public std::runtime_error {
public:
    ErrorInfo info;
    explicit PwlException(ErrorInfo err)
        : std::runtime_error(err.message), info(std::move(err)) {}
    PwlException(PwlStatus st, std::string msg)
        : std::runtime_error(msg) {
        info.status = st;
        info.message = std::move(msg);
    }
};

struct WarningItem {
    std::string category;
    std::string message;
};

} // namespace pwlsim
