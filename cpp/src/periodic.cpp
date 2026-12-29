#include "pwlsim/periodic.hpp"

#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/sliding_watch.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>

namespace pwlsim {

namespace {

// keeps a grazing orbit met by the search for the report of a refusal
constexpr size_t GRAZING_ORBITS_LISTED = 8;
void note_grazing(std::vector<std::vector<double>>& seen, const Floquet& f) {
    std::vector<double> v;
    for (const auto& s_ : f.sides) v.push_back(s_.mu_max);
    std::sort(v.begin(), v.end(), [](double a, double b) {
        const double a_ = a != a ? -INF : a, b_ = b != b ? -INF : b;
        return a_ > b_;
    });
    for (const auto& w : seen) {
        if (w.size() != v.size()) continue;
        bool same = true;
        for (size_t k = 0; k < v.size() && same; ++k) {
            same = (w[k] == v[k]) || std::abs(w[k] - v[k]) <= 1e-6 * std::max(1.0, std::abs(w[k]));
        }
        if (same) return;
    }
    if (seen.size() < GRAZING_ORBITS_LISTED) seen.push_back(std::move(v));
}

// ---- globalisation measure: every decision of the
// iteration is taken in the RMS of the unknowns in the circuit scale of their class (StateScales::kind_scale_vector,
// the period for pending-action times), without floors; the floored shooting scales serve the convergence test only
constexpr double NEWTON_LAMBDA_MIN = 0.0078125;    // 2^-7: smallest damping factor of a Newton step
constexpr int32_t NEWTON_TRIALS = 8;               // trial evaluations of one damped Newton step at most
constexpr double LOCAL_CONTRACTION = 0.5;          // local Newton: every full step contracts the correction so
constexpr double ESCAPE_DISPLACEMENT = 1e-3;       // leaving an unstable orbit: displacement in the measure
constexpr int32_t EVOLVE_BLOCK = 25;               // evolution: plain periods between two local Newton attempts
// the class scales ms of an iterate, where 0 the largest |v_i| over those unknowns (0 when that is 0 too)
std::vector<double> measure_scales(const std::vector<double>& ms, const std::vector<double>& v) {
    std::vector<double> s = ms;
    double vmax = -1.0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!(s[i] > 0.0)) {
            if (vmax < 0.0) {
                vmax = 0.0;
                for (size_t j = 0; j < s.size() && j < v.size(); ++j) {
                    if (!(ms[j] > 0.0)) vmax = std::max(vmax, std::abs(v[j]));
                }
            }
            s[i] = vmax;
        }
    }
    return s;
}

// RMS of v_i / s_i over the unknowns (those with s_i = 0 enter with 0)
double wnorm(const std::vector<double>& v, const std::vector<double>& s) {
    if (v.empty()) return 0.0;
    double acc = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (s[i] > 0.0) {
            const double q = v[i] / s[i];
            acc += q * q;
        }
    }
    return std::sqrt(acc / static_cast<double>(v.size()));
}

double wnorm_diff(const std::vector<double>& a, double ca, const std::vector<double>& b, double cb,
                  const std::vector<double>& s) {
    std::vector<double> d(a.size());
    for (size_t i = 0; i < a.size(); ++i) d[i] = ca * a[i] + cb * b[i];
    return wnorm(d, s);
}

inline double now_s() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double wrap_mod(double x, double period) noexcept {
    if (period <= 0.0) return x;
    double r = std::fmod(x, period);
    if (r < 0.0) r += period;
    return r;
}

void write_json_s(std::ostringstream& os, const std::string& s) {
    os << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') os << '\\' << static_cast<char>(c);
        else if (c == '\n') os << "\\n";
        else if (c == '\r') os << "\\r";
        else if (c == '\t') os << "\\t";
        else os << static_cast<char>(c);
    }
    os << '"';
}

// The discrete part of a start state: (gate, value) of the pending actions, the gates, the triggers that fired and wait for
// their function to come back to zero (sorted, each once)
struct DiscreteState {
    std::vector<std::pair<int32_t, int32_t>> pending{};
    std::vector<int32_t> gates{};
    std::vector<EventId> suppressed{};
    bool operator==(const DiscreteState&) const = default;
};

std::vector<EventId> canon_suppressed(std::vector<EventId> sp) {
    std::sort(sp.begin(), sp.end());
    sp.erase(std::unique(sp.begin(), sp.end()), sp.end());
    return sp;
}

std::string describe_discrete_readable(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const DiscreteState& ds) {
    std::ostringstream os;
    os << "gates {";
    for (size_t i = 0; i < net.gate_names.size() && i < ds.gates.size(); ++i) {
        if (i > 0) os << ", ";
        os << "'" << net.gate_names[i] << "': " << ds.gates[i];
    }
    os << "}, pending [";
    for (size_t i = 0; i < ds.pending.size(); ++i) {
        if (i > 0) os << ", ";
        os << "('" << net.gate_names[ds.pending[i].first] << "', " << ds.pending[i].second << ")";
    }
    os << "], suppressed [";
    std::set<std::string> sset;
    for (const auto& f : ds.suppressed) {
        if (f.el >= 0 && f.el < static_cast<int32_t>(triggers.size())) sset.insert(triggers[f.el].name);
    }
    bool first = true;
    for (const auto& sn : sset) {
        if (!first) os << ", ";
        os << "'" << sn << "'";
        first = false;
    }
    os << "]";
    return os.str();
}

std::string build_structures_json(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const std::vector<DiscreteState>& seq) {
    std::ostringstream os;
    os << "[";
    for (size_t k = 0; k < seq.size(); ++k) {
        if (k > 0) os << ",";
        const auto& ds = seq[k];
        os << "{\"gates\":{";
        for (size_t i = 0; i < net.gate_names.size() && i < ds.gates.size(); ++i) {
            if (i > 0) os << ",";
            write_json_s(os, net.gate_names[i]);
            os << ":" << ds.gates[i];
        }
        os << "},\"pending\":[";
        for (size_t i = 0; i < ds.pending.size(); ++i) {
            if (i > 0) os << ",";
            os << "[";
            write_json_s(os, net.gate_names[ds.pending[i].first]);
            os << "," << ds.pending[i].second << "]";
        }
        os << "],\"suppress\":[";
        std::set<std::string> sset;
        for (const auto& f : ds.suppressed) {
            if (f.el >= 0 && f.el < static_cast<int32_t>(triggers.size())) sset.insert(triggers[f.el].name);
        }
        bool first = true;
        for (const auto& sn : sset) {
            if (!first) os << ",";
            write_json_s(os, sn);
            first = false;
        }
        os << "]}";
    }
    os << "]";
    return os.str();
}

int32_t detect_cycle_period(const std::vector<DiscreteState>& seq, int32_t pmax = 8) {
    for (int32_t p = 1; p <= pmax; ++p) {
        if (seq.size() >= static_cast<size_t>(2 * p)) {
            bool ok = true;
            for (int32_t i = 0; i < p; ++i) {
                if (!(seq[seq.size() - 1 - i] == seq[seq.size() - 1 - i - p])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return p;
        }
    }
    return -1;
}

// maps from a start until its discrete state returns, at most
constexpr int32_t STRUCTURE_MAPS = 40;

ErrorInfo make_structure_error(
    const CompiledNet& net, const std::vector<TriggerDef>& triggers,
    const char* what, const std::string& where, const std::vector<DiscreteState>& seq) {
    int32_t p = detect_cycle_period(seq, 8);

    std::ostringstream how;
    if (p >= 2) {
        how << "it cycles with period " << p << " (";
        for (int32_t i = 0; i < p; ++i) {
            if (i > 0) how << "; ";
            how << describe_discrete_readable(net, triggers, seq[seq.size() - p + i]);
        }
        how << "): the physical iteration is attracted by a period-" << p
            << " pattern, so a period-1 orbit -- if one exists -- is unstable or has a different structure";
    } else {
        how << "it does not repeat (irregular pattern, last: ";
        size_t s0 = (seq.size() > 3) ? (seq.size() - 3) : 0;
        for (size_t i = s0; i < seq.size(); ++i) {
            if (i > s0) how << "; ";
            how << describe_discrete_readable(net, triggers, seq[i]);
        }
        how << ")";
    }

    ErrorInfo err;
    err.status = PWL_ERR_STRUCTURE;
    std::ostringstream msg;
    msg << "the discrete structure " << what << " (gates, pending delayed trigger actions, "
        << "suppressed triggers at " << where << ") does not settle in " << STRUCTURE_MAPS << " periods: "
        << how.str() << " -- start from a nearby orbit (x0 with its gv0 / pending0 / suppress0) "
        << "or use continuation() / homotopy= in a parameter (e.g. the trigger delay with a setter) "
        << "from a value at which the solve converges";
    err.message = msg.str();
    err.cycle = p;
    err.structures_json = build_structures_json(net, triggers, seq);
    return err;
}

const char* status_type_name(PwlStatus st) noexcept {
    switch (st) {
        case PWL_ERR_SINGULAR: return "SingularConfigError";
        case PWL_ERR_CHATTERING: return "ChatteringError";
        case PWL_ERR_EVENT_DENSITY: return "EventDensityError";
        case PWL_ERR_INPUT: return "InputError";
        case PWL_ERR_CONVERGENCE: return "ConvergenceError";
        case PWL_ERR_STRUCTURE: return "StructureError";
        case PWL_ERR_SYMMETRY: return "SymmetryError";
        case PWL_ERR_CONSISTENCY: return "ConsistencyError";
        case PWL_ERR_NONUNIQUE: return "NonUniqueConfigError";
        default: return "PWLError";
    }
}

// 'Type: message' of an engine error
std::string named(const ErrorInfo& err) { return std::string(status_type_name(err.status)) + ": " + err.message.substr(0, 240); }

// A solve goes on behind an engine error of one of its runs, except behind one beyond the event limit
void pass_over(const PwlException& err) {
    if (err.info.status == PWL_ERR_EVENT_DENSITY) throw err;
}

// The trial runs of a solve that raised an engine error
struct TrialFailures {
    int32_t count = 0;
    std::string last{};
    void add(const PwlException& err) {
        pass_over(err);
        ++count;
        last = named(err.info);
    }
};

void build_audit_warning(const CompiledNet& net, const AuditResult& au, std::vector<WarningItem>& out) {
    if (au.ok) return;
    auto diode = [&](int32_t j) { return j >= 0 ? net.d_names[static_cast<size_t>(j)] : std::string("None"); };
    std::ostringstream os;
    os << "steady state: diode complementarity violated on the recorded period ("
       << diode(au.v_diode) << " v_ak - vf = " << pyfmt::g(au.v_excess, 3) << " V at t = ";
    if (au.v_diode >= 0) os << au.v_t; else os << "None";
    os << "; " << diode(au.i_diode) << " i = " << pyfmt::g(-au.i_negative, 3) << " A at t = ";
    if (au.i_diode >= 0) os << au.i_t; else os << "None";
    if (au.reverse_charge > 1e-6) {
        os << "; " << diode(au.reverse_diode) << " conducts " << pyfmt::e(au.reverse_charge, 2)
           << " of its forward charge in the reverse direction";
    }
    os << ") -- a state event was missed";
    out.push_back({"UserWarning", os.str()});
}

// the rule and text of engine.warn_stiff
void build_stiff_warning(const char* what, double s, int32_t precision, std::vector<WarningItem>& out) {
    std::ostringstream os;
    if (precision == PRECISION_FAST && s > EVENT_RELATIVE_TOLERANCE) {
        os << what << ": stiff configurations, propagation error per base step = " << pyfmt::e(s, 1)
           << " in binary64 (precision='fast'), above the event tolerance " << pyfmt::e(EVENT_RELATIVE_TOLERANCE, 0)
           << ": event times and the switching sequence may be wrong; precision='required' propagates these "
              "configurations in the arithmetic they need (docs/reference.md, info['stiffness'])";
    } else if (s > STIFFNESS_WARNING_THRESHOLD) {
        os << what << ": stiff configurations, propagation error per base step = " << pyfmt::e(s, 1)
           << ": the relative error of the propagated state per base step in the arithmetic used ("
              "binary64 tables, tables from the exact resistor stamps or the precise flow; docs/reference.md, "
              "info['stiffness'])";
    } else {
        return;
    }
    out.push_back({"UserWarning", os.str()});
}

// ============================================================================
// The scales of the states and the Newton correction
// ============================================================================
// the running maximum of each state floored at 1e-3 of the circuit scale of its
// class (viq: V for capacitor voltages and generator states, A for inductor currents, C for charges; the signal
// scale for block states and registers)
std::vector<double> shooting_scales(const CompiledNet& net, const StateScales& scales, double period) {
    const int32_t n = net.n;
    std::vector<double> sc(n, 0.0);
    if (n == 0) return sc;

    std::array<double, 7> kind_max{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int32_t i = 0; i < n; ++i) {
        double xm = (i < static_cast<int32_t>(scales.maximum.size())) ? scales.maximum[i] : 0.0;
        int32_t kc = net.x_kind_code[i];
        kind_max[kc] = std::max(kind_max[kc], xm);
    }
    const int32_t k_viq[4] = {0, 2, 1, 2};
    for (int32_t i = 0; i < n; ++i) {
        double xm = (i < static_cast<int32_t>(scales.maximum.size())) ? scales.maximum[i] : 0.0;
        int32_t kc = net.x_kind_code[i];
        double fl;
        if (!scales.has_viq) {
            fl = SHOOTING_SCALE_FLOOR * kind_max[kc];
        } else {
            fl = SHOOTING_SCALE_FLOOR *
                 ((kc == 4 || kc == 5) ? scales.signal : (kc == 6 ? scales.viq[0] : scales.viq[k_viq[kc]]));
        }
        sc[i] = std::max(xm, std::max(fl, 1e-300));
    }
    if (scales.has_viq && scales.viq[0] > 0.0) {
        for (int32_t i = 0; i < n; ++i) {
            if (net.x_kind_code[i] == 2 && net.w_diag[i] > 0.0) {
                sc[i] = std::max(sc[i], 1e-6 * scales.viq[0] * period / net.w_diag[i]);
            }
        }
    }
    return sc;
}

// the entries of the registers whose period residual is within the arithmetic
// rounding of their own map set to 0 (a held register is a fixed point of its discrete map to that rounding)
void register_residual(std::vector<double>& F, const std::vector<double>& rr, int32_t n) {
    const size_t k = std::min({F.size(), rr.size(), static_cast<size_t>(n)});
    for (size_t i = 0; i < k; ++i) {
        if (rr[i] > 0.0 && std::abs(F[i]) <= rr[i]) F[i] = 0.0;
    }
}

// A Newton step, the largest component of the scaled residual along the directions of multiplier 1 and that residual
struct NewtonStep {
    std::vector<double> dx{};
    double drift = 0.0;
    std::vector<double> along{};
};

// The solution of (J - I) dx = -F, of ((1 / delta) I - (J - I)) dx = F with a pseudo-transient delta, that keeps the constraints
// of the configuration key_start and moves the held quantities by their distance.  products > 0: singular values of the scaled
// system below products x eps x max |J_s| are directions of multiplier 1 to the rounding of J, along which the step has no
// component
NewtonStep newton_correction(ConfigurationCache& cache, const Matrix& J, const std::vector<double>& F, const ConfigKey& key_start,
                             const std::vector<double>& sc, const HeldRows& held, int32_t products = 0,
                             std::optional<double> delta = {}) {
    const int32_t N_ = static_cast<int32_t>(F.size());
    if (N_ == 0) return {};
    if (!J.all_finite()) {
        throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: non-finite Jacobian or residual");
    }
    for (double f : F) {
        if (!std::isfinite(f)) throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: non-finite Jacobian or residual");
    }
    // held conserved quantities: bordered system [[A, w], [w^T, 0]] [y; mu] = [b; g], w = (C sc)^T
    const int32_t p = held.C.rows;
    const int32_t M_ = N_ + p;

    Matrix Am(N_, N_);
    std::vector<double> b(N_);
    if (!delta) {
        for (int32_t i = 0; i < N_; ++i) {
            const double* jr = J.row(i);
            double* ar = Am.row(i);
            for (int32_t j = 0; j < N_; ++j) ar[j] = jr[j] - ((i == j) ? 1.0 : 0.0);
            b[i] = -F[i];
        }
    } else {
        const double inv_d = 1.0 / *delta;
        for (int32_t i = 0; i < N_; ++i) {
            const double* jr = J.row(i);
            double* ar = Am.row(i);
            for (int32_t j = 0; j < N_; ++j) ar[j] = ((i == j) ? inv_d : 0.0) - (jr[j] - ((i == j) ? 1.0 : 0.0));
            b[i] = F[i];
        }
    }

    Matrix As(M_, M_, 0.0);
    Matrix bs(M_, 1, 0.0);
    for (int32_t i = 0; i < N_; ++i) {
        double si = sc[i];
        const double* ar = Am.row(i);
        double* asr = As.row(i);
        for (int32_t j = 0; j < N_; ++j) {
            double sj = sc[j];
            asr[j] = ar[j] * (sj / si);
        }
        bs(i, 0) = b[i] / si;
    }
    // each border row normalised, w_k = C_k sc / |C_k sc|, g_k / |C_k sc|: the same equations; C_k sc
    // is a charge / flux in circuit units (1e-8 C) against the O(1) scaled A, and the solve traded the held row away
    for (int32_t q = 0; q < p; ++q) {
        const double* cr = held.C.row(q);
        double nw2 = 0.0;
        for (int32_t j = 0; j < held.C.cols; ++j) {
            const double w = cr[j] * sc[j];
            nw2 += w * w;
        }
        double nw = std::sqrt(nw2);
        if (nw == 0.0) nw = 1.0;
        for (int32_t j = 0; j < held.C.cols; ++j) {
            double w = cr[j] * sc[j] / nw;
            As(N_ + q, j) = w;
            As(j, N_ + q) = w;
        }
        bs(N_ + q, 0) = held.g[q] / nw;
    }

    const auto& bl = BlasLapack::instance();
    auto a = cache.lookup(key_start);
    const bool cons = a->cons.any();
    Matrix Nn, AN;
    int32_t nul = M_;
    if (cons) {
        const int32_t r = a->cons.x.rows;
        Matrix Cs_T(M_, r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            const double* cx = a->cons.x.row(i);
            for (int32_t j = 0; j < a->cons.x.cols; ++j) {
                double sj = sc[j];
                Cs_T(j, i) = cx[j] * sj;
            }
        }
        Matrix Q, R;
        if (!bl.qr_full(Cs_T, Q, R)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: QR null-space failed");
        }
        nul = std::max<int32_t>(0, M_ - r);
        if (nul == 0) return {std::vector<double>(N_, 0.0)};
        Nn.resize(M_, nul);
        for (int32_t i = 0; i < M_; ++i) {
            std::memcpy(Nn.row(i), Q.row(i) + r, static_cast<size_t>(nul) * sizeof(double));
        }
        AN.resize(M_, nul);
        bl.gemm(false, false, M_, nul, M_, 1.0, As.ptr(), M_, Nn.ptr(), nul, 0.0, AN.ptr(), nul);
    }
    if (products > 0) {
        // neutral directions: singular values below the rounding floor of J
        const Matrix& A_ = cons ? AN : As;
        double jmax = 1.0;
        for (int32_t i = 0; i < N_; ++i) {
            for (int32_t j = 0; j < N_; ++j) jmax = std::max(jmax, std::abs(As(i, j) + ((i == j) ? 1.0 : 0.0)));
        }
        const double floor_ = static_cast<double>(products) * std::numeric_limits<double>::epsilon() * jmax;
        Matrix U, Vt;
        std::vector<double> sv;
        if (!bl.svd(A_, true, false, &U, &sv, &Vt)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: SVD failed");
        }
        const int32_t kk = static_cast<int32_t>(sv.size());
        bool weak_any = false;
        for (double v : sv) if (v <= floor_) { weak_any = true; break; }
        if (weak_any) {
            std::vector<double> c(kk, 0.0);
            for (int32_t q = 0; q < kk; ++q) {
                double acc = 0.0;
                for (int32_t i = 0; i < M_; ++i) acc += U(i, q) * bs(i, 0);
                c[q] = acc;
            }
            std::vector<double> y(cons ? nul : M_, 0.0);
            double dmax = 0.0;
            std::vector<double> dvec(N_, 0.0);
            for (int32_t q = 0; q < kk; ++q) {
                if (sv[q] > floor_) {
                    const double w = c[q] / sv[q];
                    for (size_t j = 0; j < y.size(); ++j) y[j] += Vt(q, static_cast<int32_t>(j)) * w;
                } else {
                    for (int32_t i = 0; i < N_; ++i) dvec[i] += U(i, q) * c[q];
                }
            }
            for (int32_t i = 0; i < N_; ++i) dmax = std::max(dmax, std::abs(dvec[i]));
            std::vector<double> out(N_, 0.0);
            if (cons) {
                std::vector<double> full(M_, 0.0);
                bl.gemv(false, M_, nul, 1.0, Nn.ptr(), y.data(), 0.0, full.data());
                for (int32_t i = 0; i < N_; ++i) out[i] = sc[i] * full[i];
            } else {
                for (int32_t i = 0; i < N_; ++i) out[i] = sc[i] * y[i];
            }
            return {std::move(out), dmax, std::move(dvec)};
        }
    }
    if (cons) {
        Matrix u_sol;
        if (!bl.lstsq(AN, bs, u_sol)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: least-squares solve failed");
        }
        std::vector<double> y(M_, 0.0);
        bl.gemv(false, M_, nul, 1.0, Nn.ptr(), u_sol.ptr(), 0.0, y.data());
        y.resize(N_);
        for (int32_t i = 0; i < N_; ++i) y[i] *= sc[i];
        return {std::move(y)};
    }

    // Try direct LU solve (matching numpy.linalg.solve), falling back to
    // minimum-norm lstsq only if LU fails or produces non-finite entries.
    // Line search's baseline-scale guard (r_base) rejects inflated null-space steps
    // so singular problems transition cleanly into pseudo-transient continuation.
    {
        std::vector<double> colA(static_cast<size_t>(M_) * M_);
        for (int32_t j = 0; j < M_; ++j) {
            for (int32_t i = 0; i < M_; ++i) {
                colA[static_cast<size_t>(j) * M_ + i] = As(i, j);
            }
        }
        std::vector<double> colB(M_);
        for (int32_t i = 0; i < M_; ++i) colB[i] = bs(i, 0);
        std::vector<int64_t> ipiv;
        if (bl.dgetrf_col(M_, M_, colA.data(), M_, ipiv) == 0 &&
            bl.dgetrs_col('N', M_, 1, colA.data(), M_, ipiv, colB.data(), M_) == 0) {
            bool ok_lu = true;
            for (int32_t i = 0; i < M_; ++i) {
                if (!std::isfinite(colB[i])) { ok_lu = false; break; }
            }
            if (ok_lu) {
                std::vector<double> out(N_);
                for (int32_t i = 0; i < N_; ++i) out[i] = sc[i] * colB[i];
                return {std::move(out)};
            }
        }
    }
    Matrix y;
    if (!bl.lstsq(As, bs, y)) {
        throw PwlException(PWL_ERR_CONVERGENCE, "Newton step: least-squares solve failed");
    }
    std::vector<double> out(N_);
    for (int32_t i = 0; i < N_; ++i) out[i] = sc[i] * y(i, 0);
    return {std::move(out)};
}


// k dt of [t0, t1), dt = period / count
std::vector<double> sample_times(double period, double t0, double t1, double nsamp) {
    if (nsamp <= 0.0 || t1 <= t0 || period <= 0.0) return {};
    double dt = period / nsamp;
    int64_t k0 = static_cast<int64_t>(std::ceil(t0 / dt - 1e-9));
    int64_t k1 = static_cast<int64_t>(std::ceil(t1 / dt - 1e-9));
    std::vector<double> ts;
    if (k1 > k0) ts.reserve(static_cast<size_t>(k1 - k0));
    for (int64_t k = k0; k < k1; ++k) {
        double t = static_cast<double>(k) * dt;
        if (t >= t0 && t < t1) ts.push_back(t);
    }
    return ts;
}

// ============================================================================
// The map from one start state of an orbit to the next
// ============================================================================
// A start state: x holds the states of the network and, after them, the times of the pending actions behind the start; key the
// configuration before the changes due there (none: the run resolves it from the gates)
struct OrbitState {
    std::vector<double> x{};
    std::optional<ConfigKey> key{};
    DiscreteState discrete{};
};

// One map: its run, the start state as the run took it and the start state it leads to
struct MapStep {
    RunOutput run{};
    OrbitState start{}, image{};
    std::vector<PendingAction> pending{};     // the actions of the image, their times behind it, with the gradients of the run
    std::vector<double> raw{};                // image - start; the entries of the pending times 0 where not regular
    bool closed = false;                      // the image has the discrete state of the start
    bool regular = false;                     // image - start and the sensitivity are defined for the pending times

    // image - x of a start state x that the run took as start
    std::vector<double> displacement(const std::vector<double>& x) const {
        std::vector<double> d(raw);
        for (size_t i = 0; i < d.size(); ++i) d[i] += start.x[i] - x[i];
        return d;
    }
};

// the switching pattern of one map: its configurations in the order visited and the discrete state it starts from
struct Pattern {
    std::vector<ConfigKey> configurations{};
    DiscreteState start{};
    bool operator==(const Pattern&) const = default;
};
Pattern pattern_of(const MapStep& m) { return {m.run.pattern, m.start.discrete}; }

struct Evaluation : MapStep {
    int64_t number = 0;          // of the evaluations of its solve: copies of one share it
    std::vector<double> F;       // the residual: raw without the rounding of the register writes
    std::vector<double> sc;      // n + npd (convergence test)
    std::vector<double> ms;      // n + npd: class scales of the globalisation measure
    std::vector<double> maximum; // n: the state maxima behind the run
    double r = 0.0;
    double r_held = 0.0;                    // residual component along the held quantities (not in r)
    std::optional<Matrix> J;                // the sensitivity of the map (ReturnMap::jacobian) ...
    bool exact = false;                     // ... that of the run, not differences
    HeldRows held;                          // conserved quantities held in the Newton steps of this orbit
    std::optional<Floquet> floquet;         // its stability (ReturnMap::stability)
    std::shared_ptr<std::vector<BorderEntry>> log;     // the run's record for the border test (the last evaluation keeps it)

    // the start x in the discrete state of this evaluation
    OrbitState from(std::vector<double> x) const { return {std::move(x), image.key, start.discrete}; }
    OrbitState displaced(const std::vector<double>& dx, double lambda = 1.0) const {
        OrbitState s = from(start.x);
        for (size_t i = 0; i < dx.size(); ++i) s.x[i] += lambda * dx[i];
        return s;
    }
};

// What the two routes do differently on purpose
struct RouteRules {
    // A displaced start whose pending actions change, in a difference of the map.  True: refused, no derivative, while any other
    // change of the discrete state leaves the pending times comparable.  False: their residual counts as 0 at every change
    bool refuses_change;
    bool own_maxima;            // the runs of a difference start from the state maxima of the evaluation
    bool neutral_directions;    // directions of multiplier 1: a Newton correction tells a drift along them, and those held are
                                // left out of the multipliers
    bool border_record;         // the borders of the map are looked for in the record of a run
    // the search of a period-k pattern: the most maps; whether a pattern that is still emerging after 48 is followed (else the
    // distances are read in the maxima of the maps too); whether the waiting triggers belong to the state
    int32_t search_maps;
    bool search_emerging, search_suppressed;
};

// A period-k pattern that plain maps settle to
struct Subharmonic {
    bool found = false;
    int32_t periods = 0;
    double residual = 0.0;
    int32_t maps = 0;           // after which it was read
    bool emerging = false;      // one that stands out, above the closure asked for
};

// A start of its search; sc: the scales of the states (empty: those in force)
struct SearchStart {
    OrbitState state;
    std::vector<double> sc{};
};

// While it lives, runs beside the solve leave its running state maxima as they were
class BesideTheSolve {
public:
    explicit BesideTheSolve(StateScales& scales) : scales_(scales), maximum_(scales.maximum) {}
    ~BesideTheSolve() { scales_.maximum = std::move(maximum_); }
    BesideTheSolve(const BesideTheSolve&) = delete;
    BesideTheSolve& operator=(const BesideTheSolve&) = delete;

private:
    StateScales& scales_;
    std::vector<double> maximum_;
};

struct ReturnMap {
    const RunContext& run;
    const CompiledNet& net;
    const PeriodicOptions& options;
    const int32_t n;
    const int32_t products;                   // step matrices composed in one base period: the scale of the rounding of a map

    const SymmetrySpec* const symmetry;       // the half-wave symmetry that the map takes in (null: none)
    const RouteRules rules;
    const bool exact;                         // sensitivities from the runs, else differences
    std::optional<HeldQuantities> conserved{};    // set before the first evaluation
    PeriodicInfo info{};                      // of the solve

    ReturnMap(const RunContext& run_, const PeriodicOptions& options_, const SymmetrySpec* symmetry_, bool exact_,
              RouteRules rules_)
        : run(run_), net(run_.net), options(options_), n(run_.net.n),
          products(std::max<int32_t>(
              1, static_cast<int32_t>(std::lround(run_.timing.period / run_.cache->options().h_base)))),
          symmetry(symmetry_), rules(rules_), exact(exact_) {}
    virtual ~ReturnMap() = default;

    // log: the run adds its record for the border test
    virtual MapStep step(const OrbitState& from, bool jac, std::vector<BorderEntry>* log = nullptr) const = 0;
    virtual double time_scale(const MapStep& m) const = 0;       // of the pending times
    // no start whose discrete state returns; seen: those of the maps
    virtual ErrorInfo unsettled(const std::vector<DiscreteState>& seen) const = 0;
    virtual std::vector<EventId> surface() const { return {}; }  // the guards that a start stands on
    // changes of a start before its evaluation goes on (DrivenMap)
    virtual bool moves_origin(OrbitState&) { return false; }
    virtual bool completes(OrbitState&, const MapStep&) const { return false; }

    // the map from the state, or from the first of its images whose discrete state returns; along: the settled pattern whose
    // quantities are held (null: none)
    Evaluation evaluate(OrbitState state, const Pattern* along);
    void hold(Evaluation& o, const Pattern* along);

    // the sensitivity of the map at an evaluation: that of its run, differences only where it has none.  A kink (jac_nonsmooth:
    // simultaneous transitions whose orders disagree) keeps that of the realized order
    const Matrix& jacobian(Evaluation& o);
    // the map of a start x beside an evaluation, in its discrete state
    MapProbe probe(const Evaluation& o, const std::vector<double>& x, bool jac);
    // the stability of an evaluation with the border test, once per evaluation
    const Floquet& stability(Evaluation& o);
    // the period-k pattern (k = 2..8 maps) that the plain maps from the first of these starts to show one settle to
    Subharmonic find_pattern(std::vector<SearchStart> starts);
    Subharmonic period_pattern(const std::vector<OrbitState>& seen, const std::vector<double>& sc, bool evolving = false) const;
    // of evaluations, each once
    std::vector<SearchStart> starts_from(std::initializer_list<const Evaluation*> evaluations) const;

    // the scales of the states for the convergence test
    std::vector<double> shooting() const { return folded(shooting_scales(net, run.scales, run.timing.period)); }
    // scales s of the states over a period from those of a map of half of it: max(s, |S| s)
    std::vector<double> folded(std::vector<double> s) const;

    // the start state x with these gates and the discrete state asked for
    OrbitState asked(std::vector<double> x, std::vector<int32_t> gates) const {
        std::vector<PendingAction> pending = options.pending0;
        std::stable_sort(pending.begin(), pending.end(),
                         [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
        OrbitState s;
        s.x = std::move(x);
        if (options.has_key0) s.key = options.key0;
        for (const auto& action : pending) {
            s.x.push_back(action.t);
            s.discrete.pending.emplace_back(action.gate, action.value);
        }
        s.discrete.gates = std::move(gates);
        s.discrete.suppressed = canon_suppressed(options.suppress0);
        return s;
    }

    // the pending actions of a state at t
    std::vector<PendingAction> actions(const OrbitState& s, double t) const {
        std::vector<PendingAction> out;
        for (size_t k = 0; k < s.discrete.pending.size(); ++k)
            out.push_back({t + s.x[n + k], s.discrete.pending[k].first, s.discrete.pending[k].second, false, {}});
        return out;
    }

    // the state that a run reached at t
    OrbitState reached(const RunOutput& oo, double t) const {
        OrbitState s{oo.x, oo.key, {{}, oo.gv, canon_suppressed(oo.suppress)}};
        for (const auto& action : oo.pending) {
            s.x.push_back(action.t - t);
            s.discrete.pending.emplace_back(action.gate, action.value);
        }
        return s;
    }

    // the run from a state at t0 to t1; more: what else it is asked for
    RunOutput run_from(const OrbitState& from, double t0, double t1, RunRequest more = {}) const {
        const std::vector<PendingAction> pending = actions(from, t0);
        const std::vector<int32_t>& gates = from.discrete.gates;
        more.x0 = from.x.data();
        more.t0 = t0;
        more.t1 = t1;
        more.key0 = from.key ? &*from.key : nullptr;
        more.gv0 = gates.empty() ? nullptr : gates.data();
        more.pending0 = &pending;
        more.suppress0 = &from.discrete.suppressed;
        return run_core(run, more);
    }

    static MapSignature signature(const MapStep& m) {
        return {m.run.pattern, *m.image.key, m.image.discrete.gates, m.image.discrete.pending};
    }

    // a state as the search of a pattern compares it
    OrbitState observed(const OrbitState& s) const {
        OrbitState out{{s.x.begin(), s.x.begin() + n}, std::nullopt, s.discrete};
        if (!rules.search_suppressed) out.discrete.suppressed.clear();
        return out;
    }

protected:
    // the step of a run that ended at t: the image as the run reached it, without raw
    MapStep taken(const OrbitState& from, RunOutput oo, double t) const {
        MapStep m;
        m.start = from;
        std::copy(oo.x_start.begin(), oo.x_start.end(), m.start.x.begin());
        m.start.discrete.suppressed = canon_suppressed(oo.suppress_start);
        m.image = reached(oo, t);
        m.pending = oo.pending;
        for (auto& action : m.pending) action.t -= t;
        m.run = std::move(oo);
        m.raw.assign(m.start.x.size(), 0.0);
        return m;
    }

    // the verdicts on the discrete state of the image and raw for the pending times
    void compare(MapStep& m) const {
        m.closed = m.image.discrete == m.start.discrete;
        m.regular = m.closed || (rules.refuses_change && m.image.discrete.pending == m.start.discrete.pending);
        for (size_t i = static_cast<size_t>(n); m.regular && i < m.raw.size(); ++i) m.raw[i] = m.image.x[i] - m.start.x[i];
    }

private:
    std::optional<Matrix> run_jacobian(const MapStep& m) const;
    Matrix difference_jacobian(const Evaluation& o) const;

    std::weak_ptr<std::vector<BorderEntry>> logged_;    // the log kept: of one evaluation at a time (evaluate)
    int64_t evaluations_ = 0;
    friend class KeptLog;
};

// While it lives, another evaluation leaves the log of evaluation o
class KeptLog {
public:
    KeptLog(ReturnMap& map, const Evaluation& o) : map_(map), o_(o) { map_.logged_.reset(); }
    ~KeptLog() {
        if (o_.log) map_.logged_ = o_.log;
    }
    KeptLog(const KeptLog&) = delete;
    KeptLog& operator=(const KeptLog&) = delete;

private:
    ReturnMap& map_;
    const Evaluation& o_;
};

std::vector<double> ReturnMap::folded(std::vector<double> s) const {
    if (!symmetry) return s;
    std::vector<double> out(s);
    for (int32_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int32_t j = 0; j < n; ++j) acc += std::abs(symmetry->S(i, j)) * s[j];
        out[i] = std::max(s[i], acc);
    }
    return out;
}

Evaluation ReturnMap::evaluate(OrbitState state, const Pattern* along) {
    StateScales& scales = run.scales;
    std::vector<DiscreteState> seen;
    for (int32_t k = 0; k < STRUCTURE_MAPS; ++k) {
        if (k == 8 && moves_origin(state)) seen.clear();
        scales.maximum.resize(n);
        for (int32_t i = 0; i < n; ++i) scales.maximum[i] = std::abs(state.x[i]);
        std::shared_ptr<std::vector<BorderEntry>> log;
        if (rules.border_record && exact) log = std::make_shared<std::vector<BorderEntry>>();
        MapStep m = step(state, exact, log.get());
        if (completes(state, m)) continue;
        if (!m.closed) {
            ++info.structure_changes;
            seen.push_back(m.start.discrete);
            state = std::move(m.image);
            continue;
        }
        Evaluation o;
        static_cast<MapStep&>(o) = std::move(m);
        o.number = ++evaluations_;
        if (log && !log->empty()) {
            if (auto last = logged_.lock()) std::vector<BorderEntry>().swap(*last);
            logged_ = log;
            o.log = std::move(log);
        }
        scales.track(o.run.x.data());
        o.maximum = scales.maximum;
        o.F = o.raw;
        register_residual(o.F, o.run.register_rounding, n);
        o.sc = shooting();
        o.sc.resize(o.F.size(), time_scale(o));
        scales.kind_scale_vector(net, o.ms);
        o.ms = folded(std::move(o.ms));
        o.ms.resize(o.F.size(), time_scale(o));
        hold(o, along);
        return o;
    }
    seen.push_back(state.discrete);
    throw PwlException(unsettled(seen));
}

// the quantities held at an evaluation and r of the equations that the bordered system solves (held_residual)
void ReturnMap::hold(Evaluation& o, const Pattern* along) {
    o.held = conserved->rows(o.run.x_start, along ? &along->configurations : nullptr);
    std::tie(o.r, o.r_held) = held_residual(*run.cache, o.run.key_start, o.F, o.sc, o.held);
}

// the sensitivity of a map from that of its run, none where one is not defined
std::optional<Matrix> ReturnMap::run_jacobian(const MapStep& m) const {
    const int32_t N_ = static_cast<int32_t>(m.start.x.size());
    if (!m.run.has_jac || m.run.jac_bad || !m.regular) return std::nullopt;
    for (const PendingAction& action : m.pending)
        if (!action.has_dtdx || static_cast<int32_t>(action.dtdx.size()) != N_) return std::nullopt;
    Matrix J(N_, N_);
    if (symmetry && n > 0) {
        BlasLapack::instance().gemm(false, false, n, N_, n, 1.0, symmetry->St.ptr(), n, m.run.Jz.ptr(), m.run.Jz.cols, 0.0,
                                    J.ptr(), N_);
    } else {
        for (int32_t i = 0; i < n; ++i) std::copy_n(m.run.Jz.row(i), N_, J.row(i));
    }
    for (size_t k = 0; k < m.pending.size(); ++k)
        std::copy_n(m.pending[k].dtdx.data(), N_, J.row(n + static_cast<int32_t>(k)));
    return J;
}

Matrix ReturnMap::difference_jacobian(const Evaluation& o) const {
    const int32_t N_ = static_cast<int32_t>(o.start.x.size());
    Matrix J = Matrix::eye(N_);
    if (rules.own_maxima) run.scales.maximum = o.maximum;
    for (int32_t j = 0; j < N_; ++j) {
        const double h = 1e-7 * o.sc[j];
        OrbitState at = o.start;
        at.x[j] += h;
        const MapStep m = step(at, false);
        if (rules.refuses_change && !m.regular)
            throw PwlException(PWL_ERR_PWL, "structure change in the finite-difference Jacobian");
        const std::vector<double> d = m.displacement(at.x);
        for (int32_t i = 0; i < N_; ++i) J(i, j) += (d[i] - o.raw[i]) / h;
    }
    return J;
}

const Matrix& ReturnMap::jacobian(Evaluation& o) {
    if (o.J) return *o.J;
    o.J = run_jacobian(o);
    o.exact = o.J.has_value();
    if (!o.exact) {
        o.J = difference_jacobian(o);
        ++info.fd_jacobians;
    }
    return *o.J;
}

MapProbe ReturnMap::probe(const Evaluation& o, const std::vector<double>& x, bool jac) {
    timers::Scoped timer(timers::SS_BORDER_PROBE);
    const BesideTheSolve beside(run.scales);
    MapProbe out;
    MapStep m;
    try {
        m = step({x, o.start.key, o.start.discrete}, jac);
    } catch (const PwlException& err) {
        pass_over(err);
        return out;
    }
    out.ok = true;
    out.signature = signature(m);
    if (m.regular || !rules.refuses_change) {
        out.image = m.displacement(x);
        for (size_t i = 0; i < x.size(); ++i) (*out.image)[i] += x[i];
    }
    out.J = run_jacobian(m);
    return out;
}

const Floquet& ReturnMap::stability(Evaluation& o) {
    if (o.floquet) return *o.floquet;
    timers::Scoped timer(timers::SS_CLASSIFY);
    const int64_t runs = run.stats.n_runs;
    const Matrix& J = jacobian(o);
    std::vector<BorderEntry> record;              // that of the evaluated run, else of one run with it
    if (rules.border_record && o.log && !o.log->empty()) {
        record.swap(*o.log);
        o.log.reset();
    } else if (rules.border_record) {
        timers::Scoped log_timer(timers::SS_BORDER_LOG);
        const BesideTheSolve beside(run.scales);
        try {
            step(o.start, true, &record);
        } catch (const PwlException& err) {
            pass_over(err);
            record.clear();
        }
    }
    o.floquet = orbit_stability(
        {.cache = *run.cache, .key = o.run.key_start, .x = o.start.x, .z = o.run.z, .sc = o.sc, .J = J, .exact = o.exact,
         .nonsmooth = o.run.jac_nonsmooth, .signature = signature(o), .held = rules.neutral_directions ? &o.held : nullptr,
         .half_wave = symmetry != nullptr, .products = products, .tol = options.tol, .time_tolerance = run.timing.tolerance,
         .surface = surface(), .record = &record,
         .probe = [&](const std::vector<double>& x, bool jac) { return probe(o, x, jac); }},
        info.search_border_candidates, info.search_border_screened);
    info.search_classify_runs += run.stats.n_runs - runs;
    return *o.floquet;
}

// the largest distance of the states of the last p maps (whole: of all) to those p maps before them, in the scales sc; INF where
// their discrete states differ
double pattern_distance(const std::vector<OrbitState>& seen, int32_t p, const std::vector<double>& sc, bool whole = false) {
    const int32_t size = static_cast<int32_t>(seen.size());
    if (2 * p > size) return INF;
    double d = 0.0;
    for (int32_t i = size - 1; i >= (whole ? p : size - p); --i) {
        if (!(seen[i].discrete == seen[i - p].discrete)) return INF;
        for (size_t c = 0; c < sc.size(); ++c) d = std::max(d, std::abs(seen[i].x[c] - seen[i - p].x[c]) / sc[c]);
    }
    return d;
}

// Closure on the last cycle; its phases stand apart by more than 100 times that, during an evolution than the spread of the whole
// sequence
Subharmonic ReturnMap::period_pattern(const std::vector<OrbitState>& seen, const std::vector<double>& sc, bool evolving) const {
    Subharmonic out;
    const double apart = pattern_distance(seen, 1, sc);
    // tol, at least the rounding of the composed map
    const double resolution = std::max(options.tol, products * MACHINE_EPSILON);
    for (int32_t p = 2; p <= 8 && static_cast<size_t>(2 * p) <= seen.size(); ++p) {
        const double closure = pattern_distance(seen, p, sc);
        if (!(apart > 100.0 * std::max(evolving ? pattern_distance(seen, p, sc, true) : closure, resolution))) continue;
        out.emerging = true;
        if (closure > std::max(1e3 * options.tol, 1e-4)) continue;
        return {true, p * options.nper, closure, static_cast<int32_t>(seen.size()), true};
    }
    return out;
}

std::vector<SearchStart> ReturnMap::starts_from(std::initializer_list<const Evaluation*> evaluations) const {
    std::vector<SearchStart> out;
    std::set<int64_t> numbers;
    for (const Evaluation* o : evaluations)
        if (o && numbers.insert(o->number).second) out.push_back({o->image, {o->sc.begin(), o->sc.begin() + n}});
    return out;
}

Subharmonic ReturnMap::find_pattern(std::vector<SearchStart> starts) {
    if (!options.diagnose_subharmonics || symmetry) return {};
    for (auto& [state, sc] : starts) {
        std::vector<OrbitState> seen;
        bool none = false;
        try {
            if (sc.empty()) sc = shooting();
            for (int32_t k = 1; k <= rules.search_maps && !none; ++k) {
                state = step(state, false).image;
                seen.push_back(observed(state));
                if (k == 24) {
                    double closest = INF;
                    for (int32_t p = 2; p <= 8; ++p) closest = std::min(closest, pattern_distance(seen, p, sc));
                    none = closest > 1e-2;
                } else if (k >= 48 && k % 16 == 0) {
                    const Subharmonic pattern = period_pattern(seen, sc);
                    if (pattern.found || !pattern.emerging) break;
                }
            }
        } catch (const PwlException&) {
            continue;
        }
        if (!rules.search_emerging) {
            if (none) continue;
            const std::vector<double> widened = shooting();
            for (int32_t i = 0; i < n; ++i) sc[i] = std::max(sc[i], widened[i]);
        }
        const Subharmonic pattern = period_pattern(seen, sc);
        if (pattern.found || (rules.search_emerging && pattern.emerging)) return pattern;
    }
    return {};
}

// The map of a given period, nper base periods, or of its half with the half-wave symmetry, from an origin in it
struct DrivenMap final : ReturnMap {
    const GateTiming& timing;
    const double period, span;                // of the orbit, of the map
    double origin = 0.0;
    bool origin_moves = true;                 // delayed actions that straddle the origin move it (move_origin)
    int32_t shifts = 0;

    DrivenMap(const RunContext& run_, const PeriodicOptions& options_, const SymmetrySpec* symmetry_)
        : ReturnMap(run_, options_, symmetry_, options_.jacobian_exact,
                    {.refuses_change = false, .own_maxima = true, .neutral_directions = true, .border_record = true,
                     .search_maps = 48, .search_emerging = false, .search_suppressed = false}),
          timing(run_.timing), period(options_.nper * run_.timing.period),
          span(symmetry_ ? 0.5 * run_.timing.period : period), origin_moves(options_.origin_mode != 1) {
        if (options.origin_mode != 0) origin = wrap_mod(options.origin_s, period);
    }

    // the gates of a start state are those before the changes at the origin; without a configuration (the first run of a solve)
    // the run is given those after them, from which it resolves it
    OrbitState given(const OrbitState& from) const {
        OrbitState s = from;
        if (!s.key) s.discrete.gates = timing.gates_after(origin, std::move(s.discrete.gates));
        return s;
    }

    MapStep step(const OrbitState& from, bool jac, std::vector<BorderEntry>* log = nullptr) const override {
        const double end = origin + span;
        const RunRequest request{.jac = jac, .left = from.key.has_value(), .border_log = log};
        MapStep m = taken(from, run_from(given(from), origin, end, request), end);
        const std::vector<double>& x = m.run.x_start;
        if (!symmetry) {
            std::copy(m.run.dx.begin(), m.run.dx.end(), m.raw.begin());
        } else if (n > 0) {
            const auto& bl = BlasLapack::instance();
            std::vector<double> Sdx(n, 0.0), Sx(n, 0.0);
            bl.gemv(false, n, n, 1.0, symmetry->St.ptr(), m.run.dx.data(), 0.0, Sdx.data());
            bl.gemv(false, n, n, 1.0, symmetry->St.ptr(), x.data(), 0.0, Sx.data());
            for (int32_t i = 0; i < n; ++i) m.raw[i] = Sdx[i] + (Sx[i] - x[i]);
        }
        if (symmetry) {
            const std::vector<int32_t> gates = m.image.discrete.gates;
            for (size_t i = 0; i < gates.size(); ++i) m.image.discrete.gates[i] = gates[symmetry->gperm[i]];
            for (size_t k = 0; k < m.pending.size(); ++k)
                m.image.discrete.pending[k].first = m.pending[k].gate = symmetry->ginv[m.pending[k].gate];
            m.image.key = symmetry->permute_key(net, *m.image.key);
        }
        for (int32_t i = 0; i < n; ++i) m.image.x[i] = x[i] + m.raw[i];
        compare(m);
        return m;
    }

    // the gates before the changes at the origin that a solve starts with
    std::vector<int32_t> first_gates() const {
        std::vector<int32_t> gates = options.has_gv0 ? options.gv0 : timing.gates_at(origin);
        if (options.left) return gates;
        for (const auto& [gate, value] : timing.edges_at(origin)) {
            gates[gate] = 1 - value;
            for (int32_t j = net.nsw - 1; options.has_key0 && j >= 0; --j)       // of several switches the first one counts
                if (net.sw_gate[j] == gate) gates[gate] = options.key0[j];
        }
        return gates;
    }

    double time_scale(const MapStep&) const override { return timing.period; }
    bool moves_origin(OrbitState& s) override { return origin_moves && shifts < 4 && move_origin(s); }

    ErrorInfo unsettled(const std::vector<DiscreteState>& seen) const override {
        ErrorInfo err = make_structure_error(net, run.triggers, "at the end of the period",
                                             "the shooting origin s = " + pyfmt::g(origin / timing.period, 6) + " T", seen);
        if (!symmetry && err.cycle >= 2) {
            err.subharmonic = err.cycle * options.nper;
            err.message += "; the attracting period-" + std::to_string(err.subharmonic) +
                           " pattern itself: steady_state(nper=" + std::to_string(err.subharmonic) + ")";
        }
        return err;
    }

    // whether m, the map of a start without the configuration before the changes at the origin, completes that start: the end of
    // the run gives it with the levels of their gates, the state being kept
    bool completes(OrbitState& s, const MapStep& m) const override {
        if (s.key || run.triggers.empty() || timing.edges_at(origin).empty()) return false;
        s.key = m.image.key;
        for (const auto& [gate, value] : timing.edges_at(origin)) s.discrete.gates[gate] = m.image.discrete.gates[gate];
        s.discrete.suppressed = m.start.discrete.suppressed;
        return true;
    }

    // moves the origin, and the state on it, to a place in the period that no delayed action straddles; false: it stays
    bool move_origin(OrbitState& s) {
        const double s0 = origin;
        const RunRequest left{.left = s.key.has_value()};
        const OrbitState from = given(s);
        const RunOutput oo = run_from(from, s0, s0 + 2.0 * span, left);
        std::vector<std::pair<double, double>> busy;
        for (const auto& [tf, tdue] : oo.delayed) {
            if (tdue - tf >= span) return false;
            double a_ = wrap_mod(tf - s0, span);
            double b_ = wrap_mod(tdue - s0, span);
            if (b_ >= a_) busy.emplace_back(a_, b_);
            else {
                busy.emplace_back(a_, span);
                busy.emplace_back(0.0, b_);
            }
        }
        std::sort(busy.begin(), busy.end());
        std::vector<std::pair<double, double>> merged;
        for (const auto& [a_, b_] : busy) {
            if (!merged.empty() && a_ <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, b_);
            } else {
                merged.emplace_back(a_, b_);
            }
        }
        auto dist_fn = [&](double t_) -> double {
            if (merged.empty()) return span;
            double d_ = INF;
            for (const auto& [a_, b_] : merged) {
                if (a_ <= t_ && t_ <= b_) return -1.0;
                d_ = std::min({d_, wrap_mod(a_ - t_, span), wrap_mod(t_ - b_, span)});
            }
            return d_;
        };
        std::set<int32_t> tg;
        for (const auto& tr : run.triggers) tg.insert(tr.gate);
        std::set<double> cand_set;
        for (const auto& ed : timing.edges) {
            if (tg.count(ed.gate)) cand_set.insert(wrap_mod(ed.t - s0, span));
        }
        for (const auto& [gi, _v] : timing.edges_at(0.0)) {
            if (tg.count(gi)) { cand_set.insert(wrap_mod(-s0, span)); break; }
        }
        double best_rel = -1.0, best_d = -1.0;
        for (double c_ : cand_set) {
            double d_ = dist_fn(c_);
            if (d_ > 4.0 * timing.tolerance && d_ > best_d) {
                best_d = d_;
                best_rel = c_;
            }
        }
        double rel = 0.0;
        if (best_d > 0.0) {
            rel = best_rel;
        } else if (!merged.empty()) {
            double best_gap = -1.0, best_ga = 0.0, best_gb = 0.0;
            for (size_t k = 0; k + 1 < merged.size(); ++k) {
                double gl = merged[k + 1].first - merged[k].second;
                if (gl > best_gap) { best_gap = gl; best_ga = merged[k].second; best_gb = merged[k + 1].first; }
            }
            double wrap_gap = merged[0].first + span - merged.back().second;
            if (wrap_gap > best_gap) { best_gap = wrap_gap; best_ga = merged.back().second; best_gb = merged[0].first + span; }
            if (best_gap <= 4.0 * timing.tolerance) return false;
            rel = wrap_mod(0.5 * (best_ga + best_gb), span);
        } else {
            return false;
        }
        if (rel == 0.0) return false;

        const double s_new = s0 + rel;
        s = reached(run_from(from, s0, s_new, left), s_new);
        origin = wrap_mod(s_new, period);
        ++shifts;
        return true;
    }
};

// The map from one firing of a trigger, the section, to the nper-th one after it
struct SectionMap final : ReturnMap {
    const int32_t section;
    const std::string& name;
    const double limit;                       // the longest time of one map

    SectionMap(const RunContext& run_, const PeriodicOptions& options_, int32_t section_, const std::string& name_)
        : ReturnMap(run_, options_, nullptr, true,
                    {.refuses_change = true, .own_maxima = false, .neutral_directions = false, .border_record = false,
                     .search_maps = 192, .search_emerging = true, .search_suppressed = true}),
          section(section_), name(name_),
          limit((options_.t_max > 0.0 ? options_.t_max : 10.0 * run_.timing.period) * static_cast<double>(options_.nper)) {}

    double time_scale(const MapStep& m) const override { return std::max(m.run.t, 1e-300); }
    std::vector<EventId> surface() const override { return {{EV_TRIG, section, 1}, {EV_TRIG, section, -1}}; }

    ErrorInfo unsettled(const std::vector<DiscreteState>& seen) const override {
        ErrorInfo err = make_structure_error(net, run.triggers, "at the section", "the Poincare section", seen);
        if (err.cycle >= 2) {
            err.subharmonic = err.cycle * options.nper;
            err.message += "; its period-" + std::to_string(err.subharmonic) +
                           " orbit: steady_state_autonomous(section, nper=" + std::to_string(err.subharmonic) + ")";
        }
        return err;
    }

    MapStep step(const OrbitState& from, bool jac, std::vector<BorderEntry>* log = nullptr) const override {
        const RunRequest request{.jac = jac, .section = section, .nsec = options.nper, .border_log = log};
        RunOutput oo = run_from(from, 0.0, limit, request);      // applies the section's own action
        if (!oo.has_sec_hit)
            throw PwlException(PWL_ERR_PWL,
                               "section trigger '" + name + "' did not fire within t_max = " + pyfmt::g(limit, 6) + " s");
        const double t = oo.t;
        MapStep m = taken(from, std::move(oo), t);
        for (int32_t i = 0; i < n; ++i) m.raw[i] = m.image.x[i] - m.start.x[i];
        compare(m);
        return m;
    }
};

// ============================================================================
// One solve
// ============================================================================
// While it lives, the runs record the largest values of the states (StateScales)
struct TrackedMaxima {
    StateScales& scales;
    explicit TrackedMaxima(StateScales& s) : scales(s) { scales.tracking = true; }
    ~TrackedMaxima() { scales.tracking = false; }
    TrackedMaxima(const TrackedMaxima&) = delete;
    TrackedMaxima& operator=(const TrackedMaxima&) = delete;
};

constexpr double NONE = std::numeric_limits<double>::quiet_NaN();

// A Newton correction and its largest entry in the scales of the iterate
struct Correction : NewtonStep {
    double size = 0.0;
};

// What the solves of both routes have: the iterate, its history and the report
template <class Map>
struct OrbitSolve {
    Map& map;
    const char* const what;
    const RunContext& run = map.run;
    const PeriodicOptions& options = map.options;
    PeriodicInfo& info = map.info;
    const int32_t n = map.n;
    const double tol = options.tol;
    const double started = now_s();
    const int64_t start_jumps = run.stats.start_jumps;

    TrialFailures failures{};
    Evaluation o{}, best{};              // the iterate, that with the smallest residual
    double e = NONE;                     // the size of the iterate's Newton correction
    int32_t it = 0;
    int32_t refine = 0, weak = 0;        // accepted steps from a residual within tol, and in a row with a damping below 1/4

    OrbitSolve(Map& map_, const char* what_) : map(map_), what(what_) {}

    Correction correction(Evaluation& at, const std::vector<double>& F, const HeldRows& held) {
        const Matrix& J = map.jacobian(at);
        Correction c{newton_correction(*run.cache, J, F, at.run.key_start, at.sc, held,
                                       map.rules.neutral_directions ? map.products : 0)};
        for (size_t i = 0; i < c.dx.size(); ++i) c.size = std::max(c.size, std::abs(c.dx[i]) / at.sc[i]);
        return c;
    }

    // the evaluation of a trial at + lambda dx, refused where its pending actions are not those of at
    Evaluation trial(const Evaluation& at, const std::vector<double>& dx, double lambda, const Pattern* along) {
        Evaluation t = map.evaluate(at.displaced(dx, lambda), along);
        if (t.F.size() != at.F.size()) throw PwlException(PWL_ERR_PWL, "structure change");
        return t;
    }

    void note(double r, double size) {
        info.history.push_back(r);
        info.error_history.push_back(size);
    }

    // the refusal of an orbit that is not stable; orbits: those left or reached
    PwlException unstable(std::string message, std::vector<UnstableOrbit> orbits) const {
        ErrorInfo err;
        err.status = PWL_ERR_CONVERGENCE;
        err.message = std::move(message);
        err.unstable = std::move(orbits);
        err.engine_errors = failures.count;
        err.last_engine_error = failures.last;
        return PwlException(std::move(err));
    }

    // the info that both routes give of the converged iterate; held: what is held at it
    void report(const HeldRows& held, const char* map_name) {
        info.iterations = static_cast<int32_t>(info.history.size()) - 1;
        info.residual = info.history.back();
        info.error_estimate = e;
        info.tol_event_core = run.timing.tolerance;
        info.bisect_rtol = run.opts.bisect_rtol;
        info.conserved.assign(held.values.begin(), held.values.end());
        info.conserved_residual = o.r_held;
        info.conserved_rounding = o.run.stiffness_span;
        check_conserved_residual(o.r_held, info.conserved_rounding, tol, held, what);
        info.start_jumps = run.stats.start_jumps - start_jumps;
        info.cpu_s = now_s() - started;
        info.configs = static_cast<int64_t>(run.cache->config_count());
        info.pending = map.actions(o.start, 0.0);
        info.nper = options.nper;
        info.stiffness = o.run.stiffness;
        info.late = o.run.late;
        info.on_rounding = o.run.on_rounding;
        if (e > std::max(1e3 * tol, 1e-6))
            info.warnings.push_back({"UserWarning", std::string(what) + ": residual " + pyfmt::e(info.residual, 2) +
                                                        " converged but the Newton error estimate is " + pyfmt::e(e, 2) +
                                                        " (non-smooth " + map_name + ")"});
    }

    // the recorded run of the orbit from its state at t = 0
    RunOutput recorded_run(Recorder& rec, const OrbitState& begin, double t_end, RunRequest more) {
        more.rec = &rec;
        RunOutput oo = map.run_from(begin, 0.0, t_end, more);
        rec.set_audit_info({run.scales.viq.begin(), run.scales.viq.end()}, run.scales.has_viq, run.opts.near_ideal);
        info.stiffness = oo.stiffness;
        info.late = oo.late;
        info.on_rounding = oo.on_rounding;
        build_stiff_warning(what, info.stiffness, run.cache->options().precision, info.warnings);
        build_late_warning(what, oo, info.warnings);
        build_rounding_warning(what, oo, info.warnings);
        info.end_state = oo.end_state;
        info.start_state = {0.0, states(begin), *begin.key, begin.discrete.gates, info.pending, oo.end_state.fired};
        return oo;
    }

    std::vector<double> states(const OrbitState& s) const { return {s.x.begin(), s.x.begin() + n}; }

    static std::vector<int32_t> elements(const std::vector<EventId>& events) {
        std::vector<int32_t> out;
        for (const auto& f : events) out.push_back(f.el);
        return out;
    }

    // the text of a pattern that the plain maps of a failed solve approach
    static std::string approached(const Subharmonic& s, const char* of, const char* residual, const char* maps) {
        const std::string k = std::to_string(s.periods);
        return "the transient approaches a period-" + k + " pattern" + of + " (" + k + residual + pyfmt::e(s.residual, 1) +
               " after " + std::to_string(s.maps) + maps;
    }
};

// ============================================================================
// Driven orbits
// ============================================================================
struct DrivenSolve : OrbitSolve<DrivenMap> {
    enum class Mode { Newton, Ptc, Picard, Transient };
    static const char* name(Mode mode) {
        switch (mode) {
            case Mode::Newton: return "newton";
            case Mode::Ptc: return "ptc";
            case Mode::Picard: return "picard";
            default: return "transient";
        }
    }

    // Newton from a settled switching pattern (options.steady_start), until a settling phase ends without a repeat
    bool follows_pattern = options.steady_start;
    std::optional<Pattern> settled{};        // the settled pattern, whose quantities are held
    std::optional<Pattern> previous{};       // that of the iterate before

    // the globalised iteration: Newton, and what follows when no damped step is accepted
    Mode mode = Mode::Newton, fallback = Mode::Ptc;
    double best_residual = INF, best_size = INF;      // in the globalisation measure ...
    int32_t best_it = 0;                              // ... and when one of them was halved last
    double last_drift = 0.0;                          // the neutral drift of the last iterate with a Newton correction
    struct Step {
        std::vector<double> dx, simplified;           // the correction, the simplified one at its end
        double lambda;
    };
    std::optional<Step> last_step{};                  // the Newton step accepted before this pass
    int32_t transient_left = options.max_transient;
    bool transient_failed = false;
    double retry = INF;                               // the residual at which a fallback hands back to Newton
    double delta = 1.0, ptc_best = INF;               // pseudo-transient continuation
    int32_t ptc_stall = 0;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> picard{};     // the last (x, F) of the Picard iteration
    double picard_best = INF;
    int32_t picard_stall = 0;

    explicit DrivenSolve(DrivenMap& m) : OrbitSolve(m, "steady state") {
        map.conserved.emplace(map.net, options.has_x0 ? options.x0 : map.net.x0_default,
                              map.symmetry ? &map.symmetry->S : nullptr);
    }

    const Pattern* along() const { return settled ? &*settled : nullptr; }

    // ---- the measure of the iteration
    // the period residual in the scales s, held components removed: RMS, or the largest distance of a held quantity if larger
    double global_residual(const Evaluation& at, const std::vector<double>& s) const {
        if (at.F.empty()) return 0.0;
        const HeldProjection parts = held_projection(*run.cache, at.run.key_start, at.F, s, at.held);
        double acc = 0.0;
        for (double v : parts.rest) acc += v * v;
        return std::max(std::sqrt(acc / static_cast<double>(parts.rest.size())), parts.distance);
    }

    // T max_config |M| max_t |z| measures the drive of each continuous state over the period
    std::vector<double> motion_scales(const Evaluation& at) const {
        auto sc = at.sc;
        std::vector<double> peak(at.run.z), drive(n, 0.0);
        for (auto& x : peak) x = std::abs(x);
        for (int32_t i = 0; i < n; ++i) peak[i] = std::max(peak[i], at.maximum[i]);
        for (const auto& key : at.run.pattern) {
            const auto a = run.cache->lookup(key);
            for (int32_t i = 0; i < n; ++i) {
                double rate = 0.0;
                for (int32_t k = 0; k < map.net.N; ++k) rate += std::abs(a->M_top(i, k)) * peak[k];
                drive[i] = std::max(drive[i], rate);
            }
        }
        for (int32_t i = 0; i < n; ++i)
            if (drive[i] > 0.0) sc[i] = std::min(sc[i], map.span * drive[i]);
        return sc;
    }

    bool motion_closed(const Evaluation& at) const {
        return held_residual(*run.cache, at.run.key_start, at.F, motion_scales(at), at.held).first <= tol;
    }

    // the residual along directions of multiplier 1 in the scales of the states or, if larger, of their motion; 0 within rounding.
    // Beyond it there is no orbit within the pattern of the evaluation, whatever r says against the states' own scale
    double neutral_drift(const Evaluation& at, const Correction& c) const {
        double drift = c.drift;
        if (drift > 0.0) {
            const auto scale = motion_scales(at);
            for (size_t i = 0; i < c.along.size(); ++i) drift = std::max(drift, std::abs(c.along[i]) * (at.sc[i] / scale[i]));
        }
        const double bound = std::max(HELD_ROUNDING_FACTOR * at.run.stiffness_span, map.products * MACHINE_EPSILON);
        return drift > bound ? drift : 0.0;
    }

    // ---- the settled pattern
    // plain maps until two consecutive ones have the same pattern (before: that of the map that ended in the state), at least
    // at_least, at most limit and n_settle (or at_least); returns the maps run
    int32_t settle(OrbitState& state, std::optional<Pattern> before, int32_t at_least, int32_t limit) {
        limit = std::min(limit, std::max(options.n_settle, at_least));
        int32_t k = 0;
        while (k < limit) {
            MapStep m = map.step(state, false);
            ++info.settle_periods;
            ++k;
            Pattern now = pattern_of(m);
            state = std::move(m.image);
            if (before && now == *before && k >= at_least) {
                settled = std::move(now);
                break;
            }
            before = std::move(now);
        }
        return k;
    }

    // the pattern of the iterate against that of the one before: the same settles it; a changed one is followed by plain maps
    // until it repeats
    void compare_pattern() {
        Pattern now = pattern_of(o);
        if (previous && !(now == *previous)) {
            settled.reset();
            ++info.pattern_changes;
            follows_pattern = transient_left > 0;
            if (follows_pattern) {
                try {
                    OrbitState from = o.image;
                    transient_left -= settle(from, now, 0, transient_left);
                    follows_pattern = settled.has_value();
                    o = map.evaluate(std::move(from), along());
                    now = pattern_of(o);
                    if (settled && !(now == *settled)) settled.reset();
                } catch (const PwlException& err) {
                    failures.add(err);
                    settled.reset();
                    follows_pattern = false;
                }
            }
        } else if (!settled) {
            settled = now;
        }
        map.hold(o, along());
        previous = std::move(now);
    }

    // ---- Newton steps
    struct Trial {
        double lambda = 1.0;
        std::optional<Evaluation> accepted{};
        std::vector<double> simplified{};
    };

    // one Newton step with affine covariant damping (restricted monotonicity theta <= 1 - lambda / 4 of the simplified
    // correction in the measure s; lambda -> min(lambda / 2, 1 / h)); local: the full step only, theta <= 1/2
    Trial newton_trial(Evaluation& at, const std::vector<double>& dx, const std::vector<double>& s, double lambda, bool local,
                       const Pattern* along) {
        Trial out;
        const double size = wnorm(dx, s);
        // a null correction (J - I singular with the residual outside its range) cannot reduce the residual
        if (!(size > 0.0)) return out;
        out.lambda = local ? 1.0 : std::max(std::min(1.0, lambda), NEWTON_LAMBDA_MIN);
        for (int32_t k = 0; k < (local ? 1 : NEWTON_TRIALS) && out.lambda >= NEWTON_LAMBDA_MIN; ++k) {
            const double lam = out.lambda;
            Evaluation t;
            try {
                t = trial(at, dx, lam, along);
            } catch (const PwlException& err) {
                failures.add(err);
                out.lambda = 0.5 * lam;
                continue;
            }
            out.simplified = correction(at, t.F, t.held).dx;
            if (wnorm(out.simplified, s) / size <= (local ? LOCAL_CONTRACTION : 1.0 - 0.25 * lam)) {
                out.accepted = std::move(t);
                return out;
            }
            const double h = 2.0 * wnorm_diff(out.simplified, 1.0, dx, -(1.0 - lam), s) / (lam * lam * size);
            out.lambda = h > 0.0 ? std::min(0.5 * lam, 1.0 / h) : 0.5 * lam;
        }
        return out;
    }

    // one more full Newton step from a converged iterate when the correction is above 1e-3 tol: taken when the new iterate passes
    // the convergence test and its correction is not larger in the measure (scales s); along a settled pattern not when its
    // switching pattern differs from that of the iterate it polishes
    void polish(Evaluation& at, double& size, const Correction& newton, const std::vector<double>& s, const Pattern* along) {
        if (!(size > 1e-3 * tol)) return;
        const KeptLog kept(map, at);              // a rejected trial leaves the iterate its log
        try {
            Evaluation t = map.evaluate(at.displaced(newton.dx), along);
            const Correction c = correction(t, t.F, t.held);
            const double drift = neutral_drift(t, c);
            if (t.F.size() == at.F.size() && t.r <= tol && c.size <= tol && !(drift > 0.0) &&
                wnorm(c.dx, s) <= wnorm(newton.dx, s) && (!along || pattern_of(t) == pattern_of(at))) {
                at = std::move(t);
                size = c.size;
                note(at.r, size);
                info.modes.push_back("polish");
            }
        } catch (const PwlException& err) {
            failures.add(err);
        }
    }

    // ---- the globalised iteration
    void iterate(OrbitState state) {
        previous = settled;                       // by the initial periods
        o = map.evaluate(std::move(state), along());
        best = o;
        while (pass()) {}
    }

    // one pass from the iterate; false: it is the orbit
    bool pass() {
        if (follows_pattern && mode != Mode::Transient) compare_pattern();
        const bool small = o.r <= tol;
        std::optional<Correction> newton;
        double drift = 0.0;
        if (!o.F.empty() && (mode == Mode::Newton || small)) {
            newton = correction(o, o.F, o.held);
            last_drift = drift = neutral_drift(o, *newton);
        }
        e = newton ? newton->size : NONE;
        note(o.r, e);
        info.modes.push_back(name(mode));

        const std::vector<double> s = measure_scales(o.ms, o.F);
        const std::vector<double> s_newton = newton ? measure_scales(o.ms, newton->dx) : std::vector<double>();
        const double g = global_residual(o, s), size = newton ? wnorm(newton->dx, s_newton) : INF;
        if (g < 0.5 * best_residual || size < 0.5 * best_size) best_it = it;
        if (g < best_residual) best = o;
        best_residual = std::min(best_residual, g);
        best_size = std::min(best_size, size);

        const bool drifting = drift > 0.0;
        if (small && (!newton || e <= tol) && !drifting) {
            if (newton && refine < 8) polish(o, e, *newton, s_newton, along());
            return false;
        }
        if (small && refine >= 6 && !drifting && motion_closed(o)) return false;

        // stagnation: no halving of the residual or the correction in 60 iterations.  The plain periods of the transient, which
        // follow a constant drift per period to the orbit it ends in, are bounded by max_transient instead.  A drift along a
        // neutral direction goes there at once: Newton has no step along it and a pseudo-transient step would extrapolate it
        bool stagnant = it - best_it > 60 && fallback != Mode::Transient;
        if ((stagnant || (drifting && mode != Mode::Transient)) && fallback != Mode::Transient && options.max_transient > 0) {
            fallback = mode = Mode::Transient;
            best_it = it;
            stagnant = false;
        }
        if (drifting && fallback == Mode::Transient && transient_left > 0) mode = Mode::Transient;
        if (it >= options.max_iter || stagnant || (mode == Mode::Transient && transient_left <= 0)) throw not_converged(stagnant);

        ++it;
        if (mode == Mode::Transient) {
            transient_block();
        } else if (mode == Mode::Newton) {
            return newton_step(*newton, s_newton, drifting);
        } else {
            last_step.reset();
            if (mode == Mode::Picard) picard_step(s, g);
            else ptc_step(s, g);
        }
        return true;
    }

    void enter(Mode next, double g) {
        mode = next;
        delta = 1.0;
        ptc_best = g;
        ptc_stall = 0;
    }

    // false: no step reduces the correction of an iterate within tol, which is the orbit to the resolution of the map
    bool newton_step(const Correction& newton, const std::vector<double>& s, bool drifting) {
        const bool small = o.r <= tol;
        // first damping factor: Deuflhard's predictor from the previous accepted step
        double lambda = 1.0;
        if (last_step && last_step->dx.size() == newton.dx.size()) {
            const double den = wnorm_diff(last_step->simplified, 1.0, newton.dx, -1.0, s) * wnorm(newton.dx, s);
            if (den > 0.0)
                lambda = std::min(1.0, last_step->lambda * wnorm(last_step->dx, s) * wnorm(last_step->simplified, s) / den);
        }
        Trial t = newton_trial(o, newton.dx, s, lambda, false, along());
        if (t.accepted) {
            ++info.newton_steps;
            last_step = Step{newton.dx, std::move(t.simplified), t.lambda};
            weak = t.lambda < 0.25 ? weak + 1 : 0;
            if (small) ++refine;
            o = std::move(*t.accepted);
            if (weak < 3) return true;
        }
        last_step.reset();
        if (small && !t.accepted && !drifting && motion_closed(o)) return false;
        ++info.newton_failures;
        weak = 0;
        const double g = global_residual(o, measure_scales(o.ms, o.F));
        retry = 0.1 * g;
        enter(fallback, g);
        return true;
    }

    // 25 plain periods, then Newton again
    void transient_block() {
        const int32_t block = std::min(25, transient_left);
        try {
            OrbitState from = o.image;
            for (int32_t j = 0; j < block; ++j) {
                from = map.step(from, false).image;
                ++info.transient_periods;
            }
            transient_left -= block;
            o = map.evaluate(std::move(from), along());
        } catch (const PwlException& err) {
            failures.add(err);
            transient_left = 0;
            transient_failed = true;
            return;
        }
        mode = Mode::Newton;
        previous.reset();                         // the pattern is compared from this iterate on
    }

    // the plain map with Anderson extrapolation over the last six iterates; g: the residual of the iterate in the scales s
    void picard_step(const std::vector<double>& s, double g) {
        ++info.picard_steps;
        const std::vector<double>& x = o.start.x;
        if (!picard.empty() && picard.back().first.size() != x.size()) picard.clear();
        picard.emplace_back(x, o.F);
        if (picard.size() > 6) picard.erase(picard.begin());
        const int32_t N_ = static_cast<int32_t>(x.size()), columns = static_cast<int32_t>(picard.size()) - 1;
        // in the scales s of the iterate; an image with other pending actions in its own: its unknowns are not those of s
        auto measured = [&](const Evaluation& t) { return global_residual(t, t.F.size() == s.size() ? s : measure_scales(t.ms, t.F)); };
        std::optional<Evaluation> next;
        auto attempt = [&](OrbitState from, bool any) {
            try {
                Evaluation t = map.evaluate(std::move(from), along());
                if (any || measured(t) < 2.0 * picard_best) next = std::move(t);
            } catch (const PwlException& err) {
                failures.add(err);
            }
        };
        if (columns >= 1 && N_ > 0) {
            Matrix dF(N_, columns), rhs(N_, 1), gamma;
            for (int32_t i = 0; i < N_; ++i) {
                const double scale = s[i] > 0.0 ? s[i] : 1.0;
                rhs(i, 0) = o.F[i] / scale;
                for (int32_t j = 0; j < columns; ++j) dF(i, j) = (picard[j + 1].second[i] - picard[j].second[i]) / scale;
            }
            if (BlasLapack::instance().lstsq(dF, rhs, gamma)) {
                std::vector<double> extrapolated(N_);
                for (int32_t i = 0; i < N_; ++i) {
                    extrapolated[i] = x[i] + o.F[i];
                    for (int32_t j = 0; j < columns; ++j)
                        extrapolated[i] -= ((picard[j + 1].first[i] + picard[j + 1].second[i]) -
                                            (picard[j].first[i] + picard[j].second[i])) * gamma(j, 0);
                }
                attempt(o.from(std::move(extrapolated)), false);
            }
        }
        if (!next) attempt(o.image, true);
        if (!next) {
            enter(Mode::Ptc, g);
            return;
        }
        o = std::move(*next);
        const double reached = measured(o);
        if (reached < 0.9 * picard_best) {
            picard_best = reached;
            picard_stall = 0;
        } else {
            ++picard_stall;
        }
        if (reached <= retry || o.r <= tol) mode = Mode::Newton;
        else if (picard_stall >= 15) enter(Mode::Ptc, reached);
    }

    // a pseudo-transient step, whose delta follows the ratio of the residuals in the scales s (g: that of the iterate)
    void ptc_step(const std::vector<double>& s, double g) {
        ++info.ptc_steps;
        const std::vector<double> dx =
            newton_correction(*run.cache, map.jacobian(o), o.F, o.run.key_start, o.sc, o.held, 0, delta).dx;
        std::optional<Evaluation> t;
        try {
            t = trial(o, dx, 1.0, along());
        } catch (const PwlException& err) {
            failures.add(err);
        }
        bool to_picard = false;
        const double reached = t ? global_residual(*t, s) : INF;
        if (!t || (reached > 2.0 * g && delta > 1e-3)) {
            delta *= 0.25;
            to_picard = delta < 1e-3;
        } else {
            const double q = g / std::max(reached, 1e-300);
            delta = std::clamp(delta * (q >= 1.0 ? std::clamp(q, 2.0, 10.0) : std::max(q, 0.5)), 1e-2, 1e15);
            o = std::move(*t);
            if (reached < 0.9 * ptc_best) {
                ptc_best = reached;
                ptc_stall = 0;
            } else {
                ++ptc_stall;
            }
            if (delta > 1e8 || reached <= retry) mode = Mode::Newton;
            to_picard = ptc_stall >= 20;
        }
        if (to_picard) {
            mode = Mode::Picard;
            picard_best = global_residual(o, s);
            picard_stall = 0;
            retry = std::min(retry, 0.1 * picard_best);
        }
    }

    // the last 15 of a list as text
    template <class Item>
    static std::string tail(const std::vector<Item>& items, const char* between, std::string (*text)(const Item&)) {
        std::string out;
        for (size_t k = items.size() > 15 ? items.size() - 15 : 0; k < items.size(); ++k)
            out += (out.empty() ? "" : between) + text(items[k]);
        return out;
    }

    PwlException not_converged(bool stagnant) {
        std::vector<SearchStart> starts = map.starts_from({&best, &o});
        starts.push_back(from_rest());
        const Subharmonic pattern = map.find_pattern(std::move(starts));
        const char* reason = stagnant ? "stagnation"
                             : it >= options.max_iter ? "iteration limit"
                             : transient_failed ? "engine error in the transient fallback" : "transient budget";
        std::ostringstream os;
        os << "steady state not converged after " << it << " iterations and " << info.transient_periods << " transient periods ("
           << reason << "), residual history ["
           << tail<double>(info.history, ", ", [](const double& r) { return "'" + pyfmt::e(r, 2) + "'"; })
           << "]; largest scaled residuals: " << largest(o.F, o.sc, true) << "; modes "
           << tail<std::string>(info.modes, " ", [](const std::string& m) { return m; })
           << " -- far from the orbit with very slow modes (e.g. a voltage multiplier at very light load from rest): "
           << "start from a nearby solution, e.g. continuation(sim, <load element>, <value>) / sim.steady_state_continuation(...), "
           << "or steady_state(x0=res.x0, key0=res.key_start)";
        if (failures.count > 0) os << "; " << failures.count << " trial runs raised engine errors, last: " << failures.last;
        if (pattern.found) {
            os << "; " << approached(pattern, "", "-period residual ", " periods): no period-1 orbit attracts here -- its period-")
               << pattern.periods << " orbit: steady_state(nper=" << pattern.periods << ")";
        }
        if (last_drift > 0.0) {
            os << "; the period map has a direction of multiplier 1 (J - I singular to rounding) along which the "
               << "state drifts by " << pyfmt::e(last_drift, 2)
               << " of its scale per period: no periodic orbit within this switching pattern";
        }
        ErrorInfo err;
        err.status = PWL_ERR_CONVERGENCE;
        err.message = os.str();
        err.engine_errors = failures.count;
        err.last_engine_error = failures.last;
        err.subharmonic = pattern.found ? pattern.periods : -1;
        return PwlException(std::move(err));
    }

    // the four states with the largest |v_i| / sc_i and that number (absolute: without its sign)
    std::string largest(const std::vector<double>& v, const std::vector<double>& sc, bool absolute) const {
        std::vector<int32_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int32_t a, int32_t b) { return std::abs(v[a]) / sc[a] > std::abs(v[b]) / sc[b]; });
        std::string out;
        for (size_t k = 0; k < std::min<size_t>(order.size(), 4); ++k) {
            const int32_t i = order[k];
            out += (k ? ", " : "") + map.net.x_names[i] + " " + pyfmt::e((absolute ? std::abs(v[i]) : v[i]) / sc[i], 2);
        }
        return out;
    }

    // ---- the time evolution
    // Newton from an evaluated iterate with full steps only, each contracting the correction by LOCAL_CONTRACTION; the
    // convergence test and polish of the main iteration.  None when a step does not contract, raises, changes the structure, or
    // the residual drifts along a neutral direction.  The orbit and the size of its correction
    std::optional<std::pair<Evaluation, double>> local_newton(Evaluation at, const Pattern* along) {
        ++info.search_local_attempts;
        timers::Scoped timer(timers::SS_LOCAL);
        for (int32_t k = 0; k < std::max(1, options.max_iter); ++k) {
            const Correction newton = correction(at, at.F, at.held);
            const double drift = neutral_drift(at, newton);
            double size = newton.size;
            note(at.r, size);
            info.modes.push_back("local");
            if (drift > 0.0) return std::nullopt;
            const auto s = measure_scales(at.ms, newton.dx);
            if (at.r <= tol && size <= tol) {
                polish(at, size, newton, s, along);
                return std::pair{std::move(at), size};
            }
            Trial t = newton_trial(at, newton.dx, s, 1.0, true, along);
            if (!t.accepted) {
                // the residual meets tol and the full step no longer contracts: the iterate is the orbit to the resolution of
                // the map
                if (at.r <= tol && motion_closed(at)) return std::pair{std::move(at), size};
                return std::nullopt;
            }
            ++info.search_local_steps;
            at = std::move(*t.accepted);
        }
        return std::nullopt;
    }

    // plain periods from the state, a local Newton attempt before each block of EVOLVE_BLOCK (attempt: also before the first);
    // the first stable or neutral orbit (any orbit with orbit='any') is the result, an unstable one met is passed by; the budget
    // spent or a period-k pattern (k >= 2) settled: UnstableOrbitError
    void evolve(OrbitState state, int32_t budget, bool attempt) {
        int32_t used = 0;
        std::optional<Evaluation> last;
        std::vector<OrbitState> seen;
        for (;; attempt = true) {
            std::optional<Evaluation> at;
            if (attempt) {
                try {
                    at = map.evaluate(state, along());
                } catch (const PwlException& err) {
                    failures.add(err);
                }
            }
            if (at) {
                ++used;
                // the attempt holds the quantities conserved along the evaluated period's switching pattern at the iterate's
                // value (the time evolution keeps them), whatever the start mode
                const Pattern own = pattern_of(*at);
                map.hold(*at, &own);
                last = std::move(at);
                if (auto orbit = local_newton(*last, &own)) {
                    const Floquet& f = map.stability(orbit->first);
                    if (options.orbit_any || orbit_acceptable(f)) {
                        info.search_evolve_periods += used;
                        std::tie(o, e) = std::move(*orbit);
                        return;
                    }
                    ++info.search_met;
                    if (f.stability == "grazing") {
                        ++info.search_grazing;
                        note_grazing(info.search_grazing_orbits, f);
                    }
                }
                state = last->image;
            }
            Subharmonic pattern;
            if (seen.size() >= 16)
                pattern = map.period_pattern(
                    seen, last ? std::vector(last->sc.begin(), last->sc.begin() + n) : map.shooting(), true);
            if (used >= budget || pattern.found) {
                info.search_evolve_periods += used;
                if (!pattern.found) pattern = map.find_pattern(last ? map.starts_from({&*last}) : std::vector{from_rest()});
                throw no_stable_orbit(used, pattern, seen, last);
            }
            seen.clear();
            for (const int32_t end = used + std::min(EVOLVE_BLOCK, budget - used); used < end; ++used) {
                try {
                    state = map.step(state, false).image;
                } catch (const PwlException& err) {
                    failures.add(err);
                    // the circuit's own transient from the start fails: its error
                    if (info.search_left.empty()) throw;
                    PwlException refusal = unstable("steady state: no stable or neutral orbit reached: the time evolution " +
                                                        evolved_from() + " raised " + status_type_name(err.info.status) + " after " +
                                                        std::to_string(used) + " periods: " + err.info.message,
                                                    info.search_left);
                    refusal.info.periods = used;
                    throw refusal;
                }
                seen.push_back(map.observed(state));
            }
            info.modes.push_back("evolve");
        }
    }

    std::string evolved_from() const {
        if (info.search_left.empty()) return "from the start state";
        return "from the unstable orbit left along its unstable direction (largest multiplier " +
               pyfmt::g(info.search_left[0].mu_max, 6) + ")";
    }

    // seen: the states of the last block, last: the last evaluation
    PwlException no_stable_orbit(int32_t used, const Subharmonic& pattern, const std::vector<OrbitState>& seen,
                                 const std::optional<Evaluation>& last) const {
        std::ostringstream os;
        os << "steady state: no stable or neutral orbit reached by " << used << " periods of time evolution " << evolved_from();
        if (info.search_met > 0) {
            os << "; unstable orbits met on the way: " << info.search_met;
            if (info.search_grazing > 0) {
                os << " (" << info.search_grazing
                   << " of them grazing: on a border of the period map with a growing or undetermined side; "
                   << "one-sided largest multipliers of the distinct ones: ";
                auto listed = info.search_grazing_orbits;
                std::sort(listed.begin(), listed.end());
                for (size_t q = 0; q < listed.size(); ++q) {
                    os << (q ? "; " : "");
                    for (size_t k = 0; k < listed[q].size(); ++k) os << (k ? " / " : "") << pyfmt::g(listed[q][k], 6);
                }
                os << ")";
            }
        }
        os << " -- steady_state(orbit='any') returns the orbit Newton reaches whatever its stability";
        std::string attractor;
        if (pattern.found) {
            os << "; " << approached(pattern, "", "-period residual ", " periods): steady_state(nper=") << pattern.periods << ")";
        } else {
            attractor = "aperiodic";
            if (seen.size() >= 4 && last && n > 0) {
                const bool drifts = steady_drift(seen, last->sc);
                if (drifts) attractor = "drift";
                os << (drifts ? drift_text(seen, last->sc) : spread_text(seen, last->sc));
            }
        }
        PwlException refusal = unstable(os.str(), info.search_left);
        refusal.info.periods = used;
        refusal.info.subharmonic = pattern.found ? pattern.periods : -1;
        refusal.info.attractor = attractor;
        return refusal;
    }

    // the states of an evolution block advance by one increment per period (every scaled increment within 1/10 of the last one's
    // largest component, same gates, at least two increments)
    static bool steady_drift(const std::vector<OrbitState>& seq, const std::vector<double>& sc_) {
        if (seq.size() < 3) return false;
        for (const auto& s : seq) {
            if (s.discrete.gates != seq.back().discrete.gates) return false;
        }
        const size_t m = seq.back().x.size();
        std::vector<double> last(m);
        double big = 0.0;
        for (size_t i = 0; i < m; ++i) {
            last[i] = (seq.back().x[i] - seq[seq.size() - 2].x[i]) / sc_[i];
            big = std::max(big, std::abs(last[i]));
        }
        if (!(big > 0.0)) return false;
        for (size_t k = 1; k < seq.size(); ++k) {
            for (size_t i = 0; i < m; ++i) {
                if (std::abs((seq[k].x[i] - seq[k - 1].x[i]) / sc_[i] - last[i]) > 0.1 * big) return false;
            }
        }
        return true;
    }

    std::string drift_text(const std::vector<OrbitState>& seen, const std::vector<double>& sc) const {
        std::vector<double> increment(n);
        for (int32_t i = 0; i < n; ++i) increment[i] = seen.back().x[i] - seen[seen.size() - 2].x[i];
        return "; nearly constant drift over the final block, largest scaled increments: " + largest(increment, sc, false);
    }

    std::string spread_text(const std::vector<OrbitState>& seen, const std::vector<double>& sc) const {
        const size_t L = seen.size();
        double spread = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            double lo = INF, hi = -INF;
            for (const auto& s : seen) {
                lo = std::min(lo, s.x[i] / sc[i]);
                hi = std::max(hi, s.x[i] / sc[i]);
            }
            spread = std::max(spread, hi - lo);
        }
        int32_t kb = 1;
        double db = INF, d1 = INF;
        for (int32_t k = 1; k <= 8 && static_cast<size_t>(2 * k) <= L; ++k) {
            double d = 0.0;
            for (size_t j = static_cast<size_t>(k); j < L; ++j) {
                for (int32_t i = 0; i < n; ++i) d = std::max(d, std::abs(seen[j].x[i] - seen[j - k].x[i]) / sc[i]);
            }
            if (k == 1) d1 = d;
            if (d < db) {
                db = d;
                kb = k;
            }
        }
        std::ostringstream os;
        os << "; no periodic pattern: the period-end states of the last " << L << " periods spread over "
           << pyfmt::e(spread, 2) << " of their scale, the closest k-period repetition is k = " << kb << " with "
           << pyfmt::e(db, 2) << " (k = 1: " << pyfmt::e(d1, 2) << "), none within the pattern tolerance for k = 2..8 (a "
           << "non-periodic attractor, a periodic one beyond 8 periods, or an approach slower than the budget): "
              "transient() shows it";
        return os.str();
    }

    // the start of the solve without a state given
    SearchStart from_rest() const { return {map.asked(map.net.x0_default, map.first_gates())}; }

    // the start beside an unstable orbit o: x + side ESCAPE_DISPLACEMENT d, d the unstable direction (eigenvector of the largest
    // multiplier of J, real part after the phase that makes its largest measure component real positive), unit in the measure;
    // side towards seed (+1 when orthogonal)
    OrbitState escape(const Matrix& J, const std::vector<double>& seed) {
        const std::vector<double>& X = o.start.x;
        const int32_t N_ = J.rows;
        std::vector<double> s = o.ms;
        for (auto& v : s) if (!(v > 0.0)) v = 1.0;
        Matrix Jm(N_, N_);
        for (int32_t i = 0; i < N_; ++i) {
            for (int32_t c = 0; c < N_; ++c) Jm(i, c) = J(i, c) * (s[c] / s[i]);
        }
        Matrix Q;
        const bool defl = o.held.C.rows > 0;
        if (defl) Jm = deflate_held(Jm, o.held.C, s, Q);
        const int32_t m = Jm.rows;
        std::vector<std::complex<double>> mu;
        Matrix VR;
        if (!BlasLapack::instance().eig(Jm, mu, VR)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "steady state: eigen-decomposition of the monodromy failed");
        }
        int32_t k = 0;
        for (int32_t i = 1; i < m; ++i) if (std::abs(mu[i]) > std::abs(mu[k])) k = i;
        std::vector<std::complex<double>> w(m);
        for (int32_t i = 0; i < m; ++i) {
            if (mu[k].imag() > 0.0) w[i] = {VR(i, k), VR(i, k + 1)};
            else if (mu[k].imag() < 0.0) w[i] = {VR(i, k - 1), -VR(i, k)};
            else w[i] = {VR(i, k), 0.0};
        }
        std::vector<std::complex<double>> u(N_, {0.0, 0.0});
        for (int32_t i = 0; i < N_; ++i) {
            if (defl) {
                for (int32_t c = 0; c < m; ++c) u[i] += Q(i, c) * w[c];
            } else {
                u[i] = w[i];
            }
        }
        int32_t j = 0;
        for (int32_t i = 1; i < N_; ++i) if (std::abs(u[i]) > std::abs(u[j])) j = i;
        const std::complex<double> ph = std::conj(u[j]) / std::abs(u[j]);
        std::vector<double> du(N_);
        double nrm = 0.0, dot = 0.0;
        for (int32_t i = 0; i < N_; ++i) {
            du[i] = (u[i] * ph).real();
            nrm += du[i] * du[i];
        }
        nrm = std::sqrt(nrm / static_cast<double>(N_));
        for (int32_t i = 0; i < N_; ++i) {
            du[i] /= nrm;
            dot += (seed[i] - X[i]) / s[i] * du[i];
        }
        info.search_side = dot < 0.0 ? -1 : 1;
        std::vector<double> Xd(X);
        for (int32_t i = 0; i < N_; ++i) Xd[i] += info.search_side * ESCAPE_DISPLACEMENT * s[i] * du[i];
        return o.from(std::move(Xd));
    }

    // an orbit that Newton reached and that is not acceptable is left along its unstable direction (a grazing one along that of
    // its worst side) on the side of the start state, seed, and the time evolution goes on from there
    void leave_unstable(const std::vector<double>& seed) {
        const Floquet f = map.stability(o);
        if (orbit_acceptable(f)) return;
        info.search_left.push_back({.mu_max = f.mu_max, .mu_top = f.mu_top, .x0 = states(o.start), .origin = map.origin,
                                    .iterations = static_cast<int32_t>(info.history.size()) - 1, .stability = f.stability});
        settled.reset();
        evolve(escape(f.growing ? *f.growing : map.jacobian(o), seed), options.max_transient - info.transient_periods, false);
    }

    // ---- from the start to the result
    OrbitState start() {
        OrbitState state = map.asked(options.has_x0 ? options.x0 : map.net.x0_default, map.first_gates());
        if (!options.has_x0 && options.steady_start) {
            // the n_init initial periods continue until the switching pattern repeats (n_settle at most)
            settle(state, std::nullopt, options.n_init, std::numeric_limits<int32_t>::max());
            follows_pattern = settled.has_value();
        } else if (!options.has_x0) {
            for (int32_t i = 0; i < options.n_init; ++i) state = map.step(state, false).image;
        }
        if (!state.discrete.pending.empty() && map.origin_moves) map.move_origin(state);
        return state;
    }

    // The quantities held at the solution.  An orbit reached by the time evolution holds those of its own switching pattern
    // (info pattern_settled keeps the settling phase's verdict).  A solution reached where the pattern is not compared (a
    // transient block) may have left the settled one, whose quantities its orbit does not conserve: it holds the structural
    // ones only and stands if its residual stays within tol
    void settle_held() {
        info.pattern_settled = settled.has_value();
        if (options.route_evolve || !info.search_left.empty()) settled = pattern_of(o);
        if (!settled || pattern_of(o) == *settled) return;
        settled.reset();
        map.hold(o, nullptr);
        if (o.r > tol)
            throw PwlException(PWL_ERR_CONVERGENCE, "steady state: the solution left the settled switching pattern and its "
                                                    "residual without the quantities held along that pattern is " +
                                                        pyfmt::e(o.r, 2) + " > tol");
        info.history.back() = std::max(info.history.back(), o.r);
    }

    PeriodicOutput solve() {
        {
            const OrbitState state = start();
            const TrackedMaxima tracked(run.scales);
            if (options.route_evolve) {
                evolve(state, options.max_transient, true);
            } else {
                iterate(state);
                if (!options.orbit_any) leave_unstable(state.x);
            }
            settle_held();
        }
        const HeldRows held = map.conserved->rows(o.run.x_start, along() ? &settled->configurations : nullptr);
        report(held, "period map");
        info.settle_mode = options.steady_start;
        info.symmetry = map.symmetry != nullptr;
        info.events_per_period = map.symmetry ? 2 * o.run.n_ev : o.run.n_ev;
        info.gv0 = map.timing.gates_after(map.origin, o.start.discrete.gates);
        info.floquet = map.stability(o);
        return record(held);
    }

    // the solution at t = 0 and its recorded period
    PeriodicOutput record(const HeldRows& held) {
        const double t1 = now_s(), T = map.timing.period;
        const OrbitState at_origin = o.from(o.start.x);
        const bool moved = map.origin != 0.0;
        if (map.symmetry && (!options.record || moved)) {
            const RunOutput whole = map.run_from(at_origin, map.origin, map.origin + T, {.left = true});
            if (auto other = symmetry_fallback(whole.dx, held)) return std::move(*other);
        }
        info.origin = map.origin;
        info.origin_state = {states(at_origin), *at_origin.key, info.gv0, info.pending, elements(at_origin.discrete.suppressed)};
        OrbitState begin = at_origin;
        if (moved) {
            begin = map.reached(map.run_from(at_origin, map.origin, map.period, {.left = true}), map.period);
            info.pending = map.actions(begin, 0.0);
            info.gv0 = map.timing.gates_after(map.period, begin.discrete.gates);
            info.cpu_transfer_s = now_s() - t1;
        }
        info.suppress_trig_indices = elements(begin.discrete.suppressed);
        PeriodicOutput out{.x0 = states(begin), .key = *begin.key};
        if (!options.record) {
            build_stiff_warning(what, info.stiffness, run.cache->options().precision, info.warnings);
            build_late_warning(what, o.run, info.warnings);
            build_rounding_warning(what, o.run, info.warnings);
            out.info = std::move(info);
            return out;
        }
        Recorder rec(run.cache, sample_times(T, 0.0, map.period, options.nsamp));
        timers::Scoped record_timer(timers::SS_RECORD_RUN);
        const RunOutput whole = recorded_run(rec, begin, map.period, {.left = true});
        if (whole.end_state.crossing.empty()) info.start_state->armed = whole.end_state.armed;
        info.cpu_record_s = now_s() - t1;
        info.cpu_total_s = now_s() - started;
        info.period_residual = 0.0;
        for (int32_t i = 0; i < n; ++i) info.period_residual = std::max(info.period_residual, std::abs(whole.dx[i]) / o.sc[i]);
        if (map.symmetry && !moved)
            if (auto other = symmetry_fallback(whole.dx, held)) return std::move(*other);
        timers::Scoped build_timer(timers::SS_RESULT_BUILD);
        out.result = std::make_shared<SimResult>(std::move(rec), T);
        info.complementarity = out.result->audit(1e-6);
        build_audit_warning(map.net, *info.complementarity, info.warnings);
        out.info = std::move(info);
        return out;
    }

    // The half-wave symmetry judged by the residual F of the whole period from the symmetric solution.  Where it does not hold:
    // the solve over the whole period from there (symmetry='fallback') or SymmetryError
    std::optional<PeriodicOutput> symmetry_fallback(const std::vector<double>& F, HeldRows held) {
        const Matrix& J = map.jacobian(o);
        Matrix whole(n, n, 0.0);
        if (n > 0) BlasLapack::instance().gemm(false, false, n, n, n, 1.0, J.ptr(), n, J.ptr(), n, 0.0, whole.ptr(), n);
        std::fill(held.g.begin(), held.g.end(), 0.0);
        const std::vector<double> dx = newton_correction(*run.cache, whole, F, o.run.key_start, o.sc, held).dx;
        double residual = 0.0, error = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            residual = std::max(residual, std::abs(F[i]) / o.sc[i]);
            error = std::max(error, std::abs(dx[i]) / o.sc[i]);
        }
        info.symmetry_check = {error, residual};
        const std::string distance = pyfmt::e(error, 2) + " of the state scales from the periodic orbit (full-period residual " +
                                     pyfmt::e(residual, 2) + ")";
        if (error <= std::max(1e3 * tol, 1e-6)) {
            if (error > std::max(1e2 * tol, 1e-7))
                info.warnings.push_back({"UserWarning",
                                         "steady state with half-period symmetry: the symmetric solution is " + distance +
                                             ": the declared map holds only approximately at this operating point"});
            return std::nullopt;
        }
        const std::string refusal = "the declared half-period symmetry does not hold at this operating point: the symmetric "
                                    "solution is " + distance +
                                    ", e.g. a source or element changed after set_symmetry() or an asymmetric parasitic";
        if (options.symmetry_mode != 2)
            throw PwlException(PWL_ERR_SYMMETRY, refusal + "; solve without symmetry or with symmetry='fallback'");
        PeriodicOptions again = options;
        again.symmetry_mode = 0;
        again.has_x0 = again.has_key0 = again.has_gv0 = again.left = true;
        again.x0 = states(o.start);
        for (int32_t i = 0; i < n; ++i) again.x0[i] += dx[i];
        again.key0 = *o.image.key;
        again.gv0 = o.start.discrete.gates;
        again.origin_mode = map.origin == 0.0 ? 0 : (map.origin_moves ? 2 : 1);
        again.origin_s = map.origin;
        PeriodicOutput out = solve_driven_orbit(run, nullptr, again);
        out.info.warnings.push_back({"UserWarning", "steady state: " + refusal + " -- solved over the full period"});
        out.info.symmetry_fallback = {error, residual, info.iterations, info.cpu_s};
        return out;
    }
};

// ============================================================================
// Autonomous orbits
// ============================================================================
// What a run around a short orbit shows: whether it holds the threshold of a trigger in a sliding segment, and the largest move
// of a state from the start, in its scale, at the ends of the intervals
struct ShortOrbit final : RecorderSink {
    const std::string& trigger;
    const std::vector<double>& start;
    const std::vector<double>& scale;
    bool slides = false;
    double moved = 0.0;
    ShortOrbit(const std::string& trigger_, const std::vector<double>& start_, const std::vector<double>& scale_)
        : trigger(trigger_), start(start_), scale(scale_) {}
    void on_begin(double, double, const double*, const ConfigKey&, const int32_t*) override {}
    bool needs_step_grid(int32_t, double, double) const override { return false; }
    void on_piece(const std::shared_ptr<const Alg>&, const std::shared_ptr<const Dyn>&, const std::shared_ptr<const Dyn>&, bool,
                  double, double, const double*, const double* z, const double*, int32_t, const std::vector<int32_t>&, PairState&&,
                  const PairState&) override {
        for (size_t i = 0; i < start.size(); ++i) moved = std::max(moved, std::abs(z[i] - start[i]) / scale[i]);
    }
    void on_event(double, bool, const std::shared_ptr<const Alg>&, const ConfigKey&, const ConfigKey&, const double*,
                  const int32_t*, const int32_t*, const std::vector<std::pair<int32_t, int32_t>>&) override {}
    void on_end(double, const double*, const ConfigKey&) override {}
    void on_sliding(const SlidingMode&, const std::vector<std::shared_ptr<const Alg>>&, double, double, const double*,
                    const double*, const SlidingFlow&, const std::vector<std::pair<std::string, std::string>>& pairs) override {
        for (const auto& [a, b] : pairs) slides = slides || a == trigger || b == trigger;
    }
};

struct SectionSolve : OrbitSolve<SectionMap> {
    Evaluation first{};                          // the start of the iteration ...
    std::optional<Evaluation> transient{};       // ... and the last iterate that the transient from it reached
    bool moved = false;                          // the iterate is a Newton point, not on that transient
    int32_t transient_left = options.max_transient, block = 25;

    explicit SectionSolve(SectionMap& m) : OrbitSolve(m, "autonomous steady state") {}

    PwlException not_converged(const char* reason) {
        const Subharmonic pattern = map.find_pattern(map.starts_from({transient ? &*transient : nullptr, &best, &o}));
        std::string more;
        if (failures.count > 0)
            more += "; " + std::to_string(failures.count) + " trial runs raised engine errors (attribute last_engine_error)";
        if (pattern.found) {
            const std::string k = std::to_string(pattern.periods);
            more += "; " + approached(pattern, " of the section map", "-map residual ", " maps): no period-") +
                    std::to_string(options.nper) + " orbit attracts here, its period-" + k +
                    " orbit: steady_state_autonomous(section, nper=" + k + ")";
        }
        ErrorInfo err;
        err.status = PWL_ERR_CONVERGENCE;
        err.message = "autonomous steady state " + (more.empty() ? "" : "(" + (reason + more) + ") ") + "not converged [";
        for (size_t k = 0; k < info.history.size(); ++k) err.message += (k ? ", " : "") + pyfmt::repr(info.history[k]);
        err.message += "]";
        err.engine_errors = failures.count;
        err.last_engine_error = failures.last;
        err.subharmonic = pattern.found ? pattern.periods : -1;
        return PwlException(std::move(err));
    }

    // one pass from the iterate; false: it is the orbit
    bool pass() {
        if (o.r < best.r) best = o;
        std::optional<Correction> newton;
        try {
            newton = correction(o, o.F, o.held);
        } catch (const PwlException& err) {
            failures.add(err);
        }
        e = newton ? newton->size : NONE;
        note(o.r, e);
        const bool small = o.r <= tol;
        if (small && (!newton || e <= tol)) {
            if (newton && e > 1e-3 * tol && refine < 8) polish(*newton);
            return false;
        }
        if (small && refine >= 6) return false;
        if (it >= options.max_iter) throw not_converged("iteration limit");
        ++it;
        double lambda = 1.0;
        std::optional<Evaluation> next;
        if (newton) next = line_search(newton->dx, lambda);
        if (next) {
            ++info.newton_steps;
            weak = lambda < 0.25 ? weak + 1 : 0;
            if (small) ++refine;
            o = std::move(*next);
            moved = true;
            if (weak < 3) return true;
            if (o.r <= tol) {
                try {
                    e = correction(o, o.F, o.held).size;
                } catch (const PwlException&) {
                    e = NONE;
                }
                note(o.r, e);
                return false;
            }
        } else if (small) {
            return false;
        }
        ++info.newton_failures;
        weak = 0;
        if (transient_left <= 0) throw not_converged("transient budget");
        transient_block();
        return true;
    }

    void polish(const Correction& newton) {
        try {
            Evaluation t = map.evaluate(o.displaced(newton.dx), nullptr);
            if (t.F.size() != o.F.size()) return;
            const double size = correction(t, t.F, t.held).size;
            if (t.r > o.r || size > e) return;
            o = std::move(t);
            e = size;
            note(o.r, e);
        } catch (const PwlException& err) {
            failures.add(err);
        }
    }

    // the step lambda dx, lambda = 1, 1/2, ...: the first that reduces the residual or the simplified correction, else the one of
    // the smallest residual if that is below the iterate's.  A step beyond 10 scales must halve the residual also in the scales
    // of the iterate
    std::optional<Evaluation> line_search(const std::vector<double>& dx, double& lambda) {
        const double r = o.r;
        std::optional<Evaluation> smallest;
        double its_lambda = 1.0;
        for (int32_t k = 0; k < 12; ++k, lambda *= 0.5) {
            try {
                Evaluation t = trial(o, dx, lambda, nullptr);
                const double r_base = held_residual(*run.cache, t.run.key_start, t.F, o.sc, t.held).first;
                const bool contracts = correction(o, t.F, t.held).size <= (1.0 - 0.25 * lambda) * e;
                const bool admitted = lambda * e <= 10.0 || (r_base <= 0.5 * r && contracts);
                if (admitted && (!smallest || t.r < smallest->r)) {
                    smallest = t;
                    its_lambda = lambda;
                }
                if ((admitted && t.r <= (1.0 - 0.5 * lambda) * r) ||
                    (contracts && (lambda * e <= 1.0 || (t.r <= 2.0 * r && r_base <= 2.0 * r))))
                    return t;
            } catch (const PwlException& err) {
                failures.add(err);
            }
        }
        if (!smallest || !(smallest->r < r)) return std::nullopt;
        lambda = its_lambda;
        return smallest;
    }

    // a block of plain periods, twice as long each time
    void transient_block() {
        const int32_t periods = std::min(block, transient_left);
        auto behind = [&](const Evaluation& from) {
            OrbitState at = from.image;
            for (int32_t j = 0; j < periods; ++j) {
                at = map.step(at, false).image;
                ++info.picard_periods;
            }
            return map.evaluate(std::move(at), nullptr);
        };
        try {
            o = behind(o);
        } catch (const PwlException& err) {
            if (!moved) throw;
            // a Newton point from which the circuit does not come back to the section: the transient from the start state goes on
            // instead
            failures.add(err);
            o = behind(transient ? *transient : first);
        }
        moved = false;
        transient_left -= periods;
        block *= 2;
        transient = o;
    }

    PeriodicOutput solve() {
        OrbitState state = map.asked(options.has_x0 ? options.x0 : map.net.x0_default,
                                     options.has_gv0 ? options.gv0 : run.timing.initial);
        for (int32_t i = 0; i < options.n_init; ++i) state = map.step(state, false).image;
        // held at their value in the user's state after the initial periods, which conserve them
        map.conserved.emplace(map.net, states(state));
        {
            const TrackedMaxima tracked(run.scales);
            first = best = o = map.evaluate(std::move(state), nullptr);
            while (pass()) {}
        }
        if (!std::isfinite(e)) e = NONE;
        const double period = info.period = o.run.t;
        judge_short_orbit(period);
        report(o.held, "Poincare map");
        info.gv0 = o.start.discrete.gates;
        info.key = *o.image.key;
        info.suppress_trig_indices = elements(o.start.discrete.suppressed);
        try {
            map.jacobian(o);
        } catch (const PwlException& err) {
            pass_over(err);
        }
        if (o.J) {
            // the Poincare map's monodromy (the phase direction is projected out by the section)
            info.floquet = map.stability(o);
            if (!options.orbit_any && !orbit_acceptable(*info.floquet)) throw refused(*info.floquet);
        }
        const OrbitState begin = o.from(o.start.x);
        PeriodicOutput out{.x0 = states(begin), .key = *begin.key, .period = period};
        if (options.record) {
            Recorder rec(run.cache, sample_times(period, 0.0, period, options.nsamp));
            out.key = recorded_run(rec, begin, map.limit, {.section = map.section, .nsec = options.nper}).key_start;
            out.result = std::make_shared<SimResult>(std::move(rec), period);
        }
        out.info = std::move(info);
        return out;
    }

    // an orbit whose motion is close to what the firings are resolved to (bisect_rtol of the scales of the states).  A map ends
    // at the next firing of the section, before a comparator that slides is recognised, and closes on one alternation of it: a
    // run that goes on from there slides, and the section is refused.  Else the error of the period is reported
    void judge_short_orbit(double period) {
        const OrbitState begin = o.from(o.start.x);
        std::vector<double> z(o.run.z);
        std::copy_n(begin.x.begin(), n, z.begin());
        const std::vector<double> rate = flow_rate(*run.cache->lookup(o.run.key_start), z.data());
        // the rate at the start against a move that would be reported, with room for a start on the fast part of the orbit
        const double least = 100.0 * run.opts.bisect_rtol / STIFFNESS_WARNING_THRESHOLD;
        for (int32_t i = 0; i < n; ++i)
            if (std::abs(rate[i]) * period > least * o.sc[i]) return;
        const std::vector<double> x = states(begin);
        ShortOrbit watch(map.name, x, o.sc);
        try {
            const BesideTheSolve beside(run.scales);
            map.run_from(begin, 0.0, std::max(8.0 * period, 16.0 * run.timing.tolerance), {.rec = &watch});
        } catch (const PwlException& err) {
            pass_over(err);
        }
        if (watch.slides)
            throw PwlException(PWL_ERR_INPUT,
                               "autonomous steady state: the section trigger '" + map.name + "' is that of a comparator that "
                               "slides: it holds its input on the threshold by switching without end, and the map from one "
                               "firing to the next closes on one of these switchings (" + pyfmt::g(period, 3) + " s), not on a "
                               "period of the circuit.  Put the section on a trigger that fires once per period, e.g. an "
                               "add_trigger on a state that oscillates; if no state does, the circuit rests there and a "
                               "transient shows it");
        const double error = watch.moved > 0.0 ? run.opts.bisect_rtol / watch.moved : 0.0;
        if (!(error > STIFFNESS_WARNING_THRESHOLD)) return;
        info.period_error = error;
        info.warnings.push_back({"UserWarning", "autonomous steady state: the orbit moves no state by more than " +
                                                    pyfmt::e(watch.moved, 1) + " of its largest value, and its period " +
                                                    pyfmt::g(period, 6) + " s is resolved to about " + pyfmt::e(error, 1) +
                                                    " of itself (info['period_error']); a smaller tol locates the firings "
                                                    "more finely"});
    }

    // an unstable orbit is refused, carried by the error
    PwlException refused(const Floquet& f) const {
        const char* kind = f.stability == "unstable"
                               ? "unstable" : "grazing (on a border of the Poincare map) with a growing or undetermined side";
        return unstable("autonomous steady state: the orbit Newton reached is " + std::string(kind) +
                            " (largest Floquet multiplier |mu| = " + pyfmt::g(f.mu_max, 6) +
                            "): a solution of the periodic equations that a transient leaves -- "
                            "steady_state_autonomous(orbit='any') returns it; a transient from the start state shows where the "
                            "circuit goes",
                        {{.mu_max = f.mu_max, .mu_top = f.mu_top, .x0 = states(o.start), .period = o.run.t}});
    }
};

void check_half_schedule(const GateTiming& timing, const std::vector<std::string>& gate_names,
                         const SymmetrySpec& sym) {
    const double T = timing.period;
    std::vector<double> ts{0.0, 0.5 * T, T};
    for (const auto& ed : timing.edges) {
        ts.push_back(ed.t);
        ts.push_back(wrap_mod(ed.t + 0.5 * T, T));
    }
    std::sort(ts.begin(), ts.end());
    for (size_t i = 0; i + 1 < ts.size(); ++i) {
        double ta = ts[i], tb = ts[i + 1];
        if (tb - ta <= 1e-12 * T) continue;
        double tm = 0.5 * (ta + tb);
        auto g1 = timing.gates_at(tm);
        auto g2 = timing.gates_at(tm + 0.5 * T);
        bool eq = true;
        for (size_t j = 0; j < g1.size(); ++j) {
            if (g2[sym.gperm[j]] != g1[j]) { eq = false; break; }
        }
        if (!eq) {
            std::ostringstream os;
            os << "set_symmetry: the gate schedule is not half-period symmetric under the gate map at t = "
               << pyfmt::g(tm, 6) << " s (gates {";
            for (size_t j = 0; j < gate_names.size(); ++j) {
                if (j > 0) os << ", ";
                os << "'" << gate_names[j] << "': " << g1[j];
            }
            os << "})";
            throw PwlException(PWL_ERR_INPUT, os.str());
        }
    }
}

} // namespace

ConfigKey SymmetrySpec::permute_key(const CompiledNet& net, const ConfigKey& k) const {
    ConfigKey out = k;
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    for (int32_t j = 0; j < nsw; ++j) out.vals[sw[j]] = k[j];
    for (int32_t j = 0; j < nd; ++j) {
        const bool flip = !d_flip.empty() && d_flip[j] != 0;
        out.vals[nsw + d[j]] = flip ? 1 - k[nsw + j] : k[nsw + j];
    }
    for (int32_t c = 0; c < net.ncq; ++c) out.vals[nsw + nd + cq[c]] = k[nsw + nd + c];
    return out;
}

double check_half_trajectory(
    const RunContext& of, const SymmetrySpec& sym,
    std::string& worst_desc_out, const double* x_or_null, int32_t nper) {
    const CompiledNet& net = of.net;
    const int32_t n = net.n;
    if (n == 0) return 0.0;
    const double T = of.timing.period;
    const auto& bl = BlasLapack::instance();
    StateScales scales;                       // of these runs alone
    PublicCall call;
    const RunContext run{net, of.cache, of.triggers, of.timing, of.opts, of.u, scales, of.stats, call};

    std::vector<double> x = x_or_null
                                ? std::vector<double>(x_or_null, x_or_null + n)
                                : net.x0_default;
    if (!x_or_null) {
        for (int32_t i = 0; i < nper; ++i) {
            auto oo = run_core(run, {.x0 = x.data(), .t0 = 0.0, .t1 = T});
            x = std::move(oo.x);
        }
    }
    auto o1 = run_core(run, {.x0 = x.data(), .t0 = 0.0, .t1 = 0.5 * T});
    std::vector<double> Sx(n);
    bl.gemv(false, n, n, 1.0, sym.S.ptr(), x.data(), 0.0, Sx.data());
    auto o2 = run_core(run, {.x0 = Sx.data(), .t0 = 0.5 * T, .t1 = T});
    std::vector<double> Sx1(n);
    bl.gemv(false, n, n, 1.0, sym.S.ptr(), o1.x.data(), 0.0, Sx1.data());

    std::vector<double> svec;
    scales.state_scale_vector(net, svec);
    std::vector<double> sc(n);
    std::array<double, 7> kmax{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int32_t i = 0; i < n; ++i) {
        double sv = std::max({std::abs(o1.x[i]), std::abs(o2.x[i]), std::abs(x[i]), svec[i]});
        sc[i] = sv;
        int32_t kc = net.x_kind_code[i];
        kmax[kc] = std::max(kmax[kc], sv);
    }
    double max_e = 0.0;
    int32_t worst_i = 0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t kc = net.x_kind_code[i];
        sc[i] = std::max(sc[i], 1e-6 * kmax[kc] + 1e-300);
        double e = std::abs(o2.x[i] - Sx1[i]) / sc[i];
        if (e > max_e) { max_e = e; worst_i = i; }
    }
    std::ostringstream os;
    os << net.x_names[worst_i] << ": " << pyfmt::g(o2.x[worst_i], 6)
       << " (mirrored run) vs " << pyfmt::g(Sx1[worst_i], 6) << " (S x(T/2))";
    worst_desc_out = os.str();
    return max_e;
}

PeriodicOutput solve_driven_orbit(const RunContext& run, const SymmetrySpec* symmetry, const PeriodicOptions& options) {
    if (options.nper < 1) throw PwlException(PWL_ERR_INPUT, "steady_state: nper must be a positive integer");
    if (options.symmetry_mode > 0) {
        if (!symmetry || !symmetry->active)
            throw PwlException(PWL_ERR_INPUT, "steady_state(symmetry=True) needs set_symmetry() first");
        if (!run.triggers.empty())
            throw PwlException(PWL_ERR_INPUT, "the half-period symmetry does not support state-triggered gating");
        check_half_schedule(run.timing, run.net.gate_names, *symmetry);
        if (options.nper > 1) throw PwlException(PWL_ERR_INPUT, "steady_state: nper > 1 cannot be combined with symmetry");
    }
    DrivenMap map(run, options, options.symmetry_mode > 0 ? symmetry : nullptr);
    return DrivenSolve(map).solve();
}

PeriodicOutput solve_section_orbit(
    const RunContext& run, int32_t section, const std::string& name, const PeriodicOptions& options) {
    if (section < 0 || section >= static_cast<int32_t>(run.triggers.size()))
        throw PwlException(PWL_ERR_INPUT, "unknown trigger '" + name + "'");
    if (options.nper < 1) throw PwlException(PWL_ERR_INPUT, "steady_state_autonomous: nper must be a positive integer");
    auto solve = [&](const PeriodicOptions& asked) {
        SectionMap map(run, asked, section, name);
        return SectionSolve(map).solve();
    };
    try {
        return solve(options);
    } catch (const PwlException& err) {
        if (err.info.status == PWL_ERR_INPUT || err.info.status == PWL_ERR_EVENT_DENSITY || !options.has_x0 ||
            options.n_init == 0)
            throw;
        PeriodicOptions again = options;
        again.n_init = 0;
        try {
            PeriodicOutput out = solve(again);
            out.info.n_init_retry = named(err.info);
            return out;
        } catch (const PwlException& second) {
            ErrorInfo both = err.info;
            both.n_init_retry_error = named(second.info);
            throw PwlException(std::move(both));
        }
    }
}

} // namespace pwlsim
