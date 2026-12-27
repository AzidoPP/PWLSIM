// An instant of a run (python: pwlsim.instant); see instant.hpp
#include "pwlsim/run.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/lcp.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace pwlsim {

// (diag) a constraint residual above this relative size at a source step is reported as a source jump
// (python: instant.SOURCE_JUMP_REPORT_RTOL)
static constexpr double SOURCE_JUMP_REPORT_RTOL = 1e-12;

// ============================================================================
// Constraints
// ============================================================================

static std::string constraint_label(const Alg& a, int32_t i, const char* loop, const char* cut, const char* other) {
    std::ostringstream os;
    os << (a.cons.kinds[i] == 0 ? loop : a.cons.kinds[i] == 1 ? cut : other) << " [";
    for (size_t k = 0; k < a.cons.names[i].size(); ++k) os << (k ? ", '" : "'") << a.cons.names[i][k] << "'";
    os << "]";
    return os.str();
}

void project_state(Run& run, const Alg& a, bool strict, const Bracket& bracket, const PairState* reached, const PairState* stood) {
    if (!a.cons.any()) {
        if (reached) run.reach(a, *reached, *stood);
        return;
    }
    const int32_t n = run.context.net.n, r = a.cons.x.rows;
    std::vector<double> v;
    if (strict) {
        std::vector<double> allowed, scale;
        if (run.context.refused_constraints(a, reached ? reached->hi.data() : run.z.data(), bracket, v, allowed, scale)) {
            int32_t worst = 0;
            for (int32_t i = 1; i < r; ++i)
                if (std::abs(v[i]) / allowed[i] > std::abs(v[worst]) / allowed[worst]) worst = i;
            std::string label = constraint_label(a, worst, "capacitor-loop constraint on", "inductor cut-set constraint on",
                                                 "loop / cut-set constraint on");
            std::ostringstream os;
            os << "configuration [" << run.context.net.describe_key(a.key) << "] at t = " << pyfmt::repr(run.t)
               << " requires a state jump: " << label << " is violated (jump energy "
               << pyfmt::g(0.5 * v[worst] * v[worst], 3) << " J, relative "
               << pyfmt::e(std::abs(v[worst]) / (scale[worst] + 1e-300), 2)
               << ") -- an inductor current would be interrupted or capacitors with different voltages "
                  "connected without resistance; add resistance (finite roff / nonzero ron / ESR)";
            throw PwlException(PWL_ERR_SINGULAR, os.str());
        }
    } else {
        constraint_residual(a, run.z.data(), v);
    }
    if (!reached && std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; })) {
        const std::vector<double> move = constraint_correction(a, run.z.data());
        for (int32_t i = 0; i < n; ++i) {
            run.z[i] += move[i];
            run.increments[i] += move[i];
        }
    }
    if (run.jac && run.Jz.cols > 0 && n > 0) {
        const auto& bl = BlasLapack::instance();
        const int32_t jcols = run.Jz.cols;
        Matrix cxJ(r, jcols, 0.0);
        bl.gemm(false, false, r, jcols, n, 1.0, a.cons.x.ptr(), n, run.Jz.ptr(), jcols, 0.0, cxJ.ptr(), jcols);
        bl.gemm(false, false, n, jcols, r, -1.0, a.cons.P.ptr(), r, cxJ.ptr(), jcols, 1.0, run.Jz.ptr(), jcols);
    }
    if (reached) run.reach(a, *reached, *stood);
}

// the state arrives on the manifold of configuration a, just propagated, to the rounding of one step: that is checked, not
// repaired; the strict projection onto the constraints of configuration an follows (python: instant.enter_constraints)
static void enter_constraints(Run& run, const Alg& a, const Alg& an, const Bracket& bracket, const PairState* reached,
                              const PairState* stood) {
    if (an.cons.any()) run.context.check_arrival(a, run.z.data());
    project_state(run, an, true, bracket, reached, stood);
}

// (diag) the energy of the constraints of configuration a that a jump of the inputs violates (python:
// instant.report_source_jump)
static void report_source_jump(Run& run, const Alg& a) {
    if (!a.cons.any()) return;
    std::vector<double> v, scale;
    constraint_residual(a, run.z.data(), v, &scale);
    bool big = false;
    for (size_t i = 0; i < v.size(); ++i) big = big || std::abs(v[i]) > SOURCE_JUMP_REPORT_RTOL * (scale[i] + 1e-300);
    if (big) run.source_jumps.emplace_back(run.t, 0.5 * dot_n(static_cast<int32_t>(v.size()), v.data(), v.data()));
}

ConfigKey Run::resolve(const ConfigKey& k, const Decision& decision, std::optional<PairState>* reached) const {
    timers::Scoped tm_rs(timers::EV_RESOLVE);
    try {
        return context.resolve(z.data(), k, decision, reached);
    } catch (const PwlException& e) {
        if (e.info.status != PWL_ERR_SINGULAR) throw;
        throw PwlException(PWL_ERR_SINGULAR, e.info.message + " (at t = " + pyfmt::g(t, 12) + ")");
    }
}

void Run::reach(const Alg& a, const PairState& state, const PairState& stood) {
    const int32_t n = context.net.n;
    for (int32_t i = 0; i < n; ++i) {
        const DD moved = two_sum(state.hi[i], -stood.hi[i]);
        increments[i] += moved.hi + (moved.lo + (state.lo[i] - stood.lo[i]));
        z[i] = state.hi[i];
    }
    const auto passage = context.cache->passage(a, context.timing.tolerance);
    if (!jac || !passage) return;
    const int32_t N = context.net.N, columns = Jz.cols;
    const PairMatrix passed = pair_matmul(passage->held.rows, PairMatrix(Jz), n, N);
    for (int32_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < columns; ++c) Jz(i, c) -= passed.hi(i, c);
}

// a matrix with one more column
static void append_column(Matrix& J, const std::vector<double>& column) {
    Matrix Je(J.rows, J.cols + 1, 0.0);
    for (int32_t i = 0; i < J.rows; ++i) {
        std::memcpy(Je.row(i), J.row(i), static_cast<size_t>(J.cols) * sizeof(double));
        Je(i, J.cols) = column[i];
    }
    J = std::move(Je);
}

// the last column of a matrix, taken off it
static std::vector<double> take_column(Matrix& J) {
    Matrix Jn(J.rows, J.cols - 1, 0.0);
    std::vector<double> column(static_cast<size_t>(J.rows));
    for (int32_t i = 0; i < J.rows; ++i) {
        std::memcpy(Jn.row(i), J.row(i), static_cast<size_t>(Jn.cols) * sizeof(double));
        column[static_cast<size_t>(i)] = J(i, Jn.cols);
    }
    J = std::move(Jn);
    return column;
}

// the last column of the sensitivity, the field before a timed jump carried through its projections, minus the field after it
// in configuration a, times the time gradient of the jump
static void close_saltation(Run& run, const Alg& a, const std::vector<double>& gradient) {
    const std::vector<double> before = take_column(run.Jz);
    apply_saltation(run.Jz, before, run.flow(a), gradient);
}

// ============================================================================
// The triggers that fired
// ============================================================================

// the triggers that fired at an instant wait for their function to come back to zero, all but those that the instant left
// armed again (armed: the arming of the guards of the configuration a it ends in; python: suppress_fired)
static void suppress_fired(std::unordered_set<EventId, EventIdHash>& suppress, const std::vector<EventId>& fired,
                    const std::vector<uint8_t>& armed, const Alg& a) {
    for (const EventId& f : fired) {
        const auto row = a.ev_row.find(f);
        if (row != a.ev_row.end() && static_cast<size_t>(row->second) < armed.size() &&
            armed[static_cast<size_t>(row->second)])
            suppress.erase(f);
        else
            suppress.insert(f);
    }
}

void release_turned(std::unordered_set<EventId, EventIdHash>& suppress, const Alg& a, const double* z,
                    const double* viq, const double* field) {
    for (auto it = suppress.begin(); it != suppress.end();) {
        const auto row = it->kind == EV_TRIG ? a.ev_row.find(*it) : a.ev_row.end();
        bool turned = row != a.ev_row.end() &&
                      (field ? dot_n(a.Cev.cols, a.Cev.row(row->second), field)
                             : dot_n(a.CevM.cols, a.CevM.row(row->second), z)) <= 0.0;
        if (turned) {
            const auto [value, tol] = read_guard(a, row->second, z, viq);
            turned = value <= tol;
        }
        it = turned ? suppress.erase(it) : std::next(it);
    }
}

std::vector<EventId> standing_above(const Alg& a, const double* z, const double* viq) {
    std::vector<EventId> out;
    for (size_t i = 0; i < a.ev_id.size(); ++i) {
        if (a.ev_id[i].kind != EV_TRIG) continue;
        const auto [value, tolerance] = read_guard(a, static_cast<int32_t>(i), z, viq);
        if (value > UNARMED_THRESHOLD_FACTOR * tolerance) out.push_back(a.ev_id[i]);
    }
    return out;
}

// ============================================================================
// Sensed gates
// ============================================================================

std::optional<EventId> trigger_partner(const Alg& a, const EventId& id, const double* z, const double* viq,
                                       const std::vector<TriggerDef>& triggers) {
    const TriggerDef& own = triggers[static_cast<size_t>(id.el)];
    std::optional<EventId> best;
    std::pair<bool, double> best_rank{true, INF};
    const int32_t r = a.ev_row.at(id), N = a.Cev.cols;
    const double* c = a.Cev.row(r);
    std::vector<uint8_t> varies;            // per coordinate: it has a rate
    double band = 0.0;
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        if (a.ev_id[static_cast<size_t>(i)].kind != EV_TRIG || i == r) continue;
        const double* o = a.Cev.row(i);
        bool opposite = true;
        double distance = 0.0;
        for (int32_t j = 0; j < N && opposite; ++j) opposite = o[j] == -c[j];
        if (!opposite) {
            if (varies.empty()) {
                varies.assign(static_cast<size_t>(N), 0);
                for (int32_t q = 0; q < a.M_top.rows && q < N; ++q)
                    for (int32_t j = 0; j < a.M_top.cols && !varies[static_cast<size_t>(q)]; ++j)
                        if (a.M_top(q, j) != 0.0) varies[static_cast<size_t>(q)] = 1;
                band = UNARMED_THRESHOLD_FACTOR * read_guard(a, r, z, viq).second;
            }
            opposite = true;
            for (int32_t j = 0; j < N && opposite; ++j) {
                const double d = o[j] + c[j];
                if (d == 0.0) continue;
                opposite = !varies[static_cast<size_t>(j)];
                distance += std::abs(d) * std::abs(z[j]);
            }
            opposite = opposite && distance <= band;
        }
        if (!opposite) continue;
        const EventId& other = a.ev_id[static_cast<size_t>(i)];
        const TriggerDef& tr = triggers[static_cast<size_t>(other.el)];
        const std::pair<bool, double> rank{tr.gate != own.gate || tr.value == own.value, distance};
        if (!best || rank < best_rank) {
            best = other;
            best_rank = rank;
        }
        if (!rank.first && distance == 0.0) break;
    }
    return best;
}

// the comparator bits nv read from their inputs (a bit changes where its input contradicts it by more than the guard's event
// tolerance; one whose delayed write is still to come in the schedule stands); returns whether any changed (python:
// instant._comparator_reading)
static bool comparator_reading(const RunContext& context, const GuardReading& reading, std::vector<int32_t>& nv,
                               const Schedule* schedule = nullptr) {
    const std::vector<TriggerDef>& triggers = context.triggers;
    const Alg& a = *reading.a;
    std::vector<double> margin(triggers.size(), 0.0);
    for (size_t i = 0; i < a.ev_id.size(); ++i)
        if (a.ev_id[i].kind == EV_TRIG) margin[static_cast<size_t>(a.ev_id[i].el)] = reading.tolerance[i];
    for (size_t i = 0; schedule && i < triggers.size(); ++i)
        if (triggers[i].delay > 0.0 && schedule->waits(triggers[i].gate, triggers[i].value)) margin[i] = INF;
    return context.timing.discrete->comparator_levels(triggers, a, reading.z, nv, &margin);
}

// the comparator bits from their inputs where an input contradicts its bit by more than the
// guard's event tolerance; gv0 / held0: the bits at the start of the instant and their reading there (a comparator
// whose bit is still its starting one and whose input already contradicted it at the start is left to the
// propagation); a comparator without delay takes the level now (write(bit, value)), a delayed one gets its write scheduled
// (unless pending); returns the event ids of the triggers that act (python: instant.reread_comparators)
template <class Write>
static std::vector<EventId> reread_comparators(const RunContext& context, const GuardReading& reading,
                                               const std::vector<int32_t>& gv0, const std::vector<int32_t>& held0,
                                               const std::vector<int32_t>& gv, double t, Schedule& schedule,
                                               const std::vector<double>* delay_grad, const Write& write) {
    const DiscreteNet& d = *context.timing.discrete;
    std::vector<int32_t> nv = gv;
    std::vector<EventId> out;
    if (!comparator_reading(context, reading, nv)) return out;
    for (size_t k = 0; k < d.comparators.size(); ++k) {
        const int32_t bit = d.comparators[k];
        // a comparator whose bit is still its starting one and whose input already contradicted it at the start of
        // the instant is left to the propagation (a crossing of the flow inside its arming band)
        if (nv[bit] == gv[bit] || (gv[bit] == gv0[bit] && held0[bit] != gv0[bit])) continue;
        const int32_t idx = nv[bit] == 1 ? static_cast<int32_t>(2 * k) : static_cast<int32_t>(2 * k + 1);
        const auto& tr = context.triggers[static_cast<size_t>(idx)];
        const EventId fid{EV_TRIG, idx, tr.direction > 0 ? 1 : -1};
        if (tr.delay > 0.0) {
            if (schedule.waits(bit, nv[bit])) continue;
            schedule.add(t, tr.delay, bit, nv[bit], delay_grad);
        } else {
            write(bit, nv[bit]);
        }
        out.push_back(fid);
    }
    return out;
}

void correct_comparators(Run& run, ConfigKey& key, const double* z, std::vector<int32_t>& gv, ClockedBlocks& clocked) {
    const auto a = run.configuration(key);
    run.ws.instant.read(*a, z, run.context.viq());
    const std::vector<int32_t> before = gv;
    if (!comparator_reading(run.context, run.ws.instant, gv, &run.schedule)) return;
    run.discrete()->settle(run.t, before, gv, run.schedule, run.fixed_gradient());
    run.discrete()->clocked(before, gv, a, clocked);
    key = run.context.scheduled_key(key, gv);
}

// whether the rounds j0.. of an instant (key, triggers that fired and changed their gate) are the alternation of
// zero-hysteresis comparator pairs: every round has such a trigger, none has a delay, and the partner of each (the
// trigger whose guard is the same function with the opposite sign, in configuration a) fires in the cycle too (python:
// instant._sliding_cycle)
static bool sliding_cycle(const std::vector<std::pair<ConfigKey, std::vector<EventId>>>& rounds, size_t j0,
                          const std::vector<TriggerDef>& triggers, const Alg& a) {
    std::vector<EventId> ids;
    for (size_t j = j0; j < rounds.size(); ++j) {
        if (rounds[j].second.empty()) return false;
        ids.insert(ids.end(), rounds[j].second.begin(), rounds[j].second.end());
    }
    if (ids.size() < 2) return false;
    const int32_t N_ = a.Cev.cols;
    for (const auto& f : ids) {
        if (triggers[static_cast<size_t>(f.el)].delay > 0.0) return false;
        auto rf = a.ev_row.find(f);
        if (rf == a.ev_row.end()) return false;
        bool partner = false;
        for (const auto& g : ids) {
            if (g == f) continue;
            auto rg = a.ev_row.find(g);
            if (rg == a.ev_row.end()) continue;
            bool neg = true;
            for (int32_t c = 0; c < N_ && neg; ++c)
                if (a.Cev(rg->second, c) != -a.Cev(rf->second, c)) neg = false;
            if (neg) { partner = true; break; }
        }
        if (!partner) return false;
    }
    return true;
}

// the arming of the guards where the configuration changes at an instant from before to that of the reading: the guards
// clearly below zero, and of the triggers in armed (guards of before) those still below it (below: GuardReading::below of
// every guard) (python: instant.still_armed)
static std::vector<uint8_t> still_armed(const Alg& before, const std::vector<uint8_t>& armed, const GuardReading& reading,
                                        const std::vector<uint8_t>& below) {
    std::vector<uint8_t> out = reading.all(&GuardReading::clear_below);
    for (size_t i = 0; i < before.ev_id.size(); ++i) {
        if (before.ev_id[i].kind != EV_TRIG || !armed[i]) continue;
        const int32_t row = reading.a->ev_row.at(before.ev_id[i]);
        out[row] = out[row] || below[row];
    }
    return out;
}

// what the sensed gates settled on: the configuration, the triggers that fired, the arming of its guards (empty where that of
// the instant was and nothing changed), and the sampled blocks that the comparators and the logic network clocked, each with
// the configuration that stood when they did: a block reads the left limit of its clock edge.  reached: the pair state behind the
// transients of the instant that the solver went on to; none: the state stands (python: Decision.reached)
struct Settled {
    ConfigKey key;
    std::vector<EventId> fired;
    std::vector<uint8_t> armed;
    ClockedBlocks clocked;
    std::optional<PairState> reached;
};

// the configuration after the changes of an instant at a fixed storage state, that of the run, with the directed jumps of
// sensed outputs (python: instant.settle_sensed_gates).  gv, schedule: the gates after the edges, the actions and the crossed
// triggers, and the actions ahead, which the triggers and the logic network write, those of the run or of a trial.  Where the
// state itself jumps the left values are the guards at instant.z_left and the jump is judged also when the configuration does
// not change. disc: the discrete layer (null: none, or a trial without it).  The combinational nodes without delay are part of
// the bits they read.  A switch is answered by the network, at once: it has no delay of its own; then the comparators read the
// network, and only where no switch and no comparator is left to be answered do the nodes with a state or a delay act, on all
// the changes since they acted last: a flip-flop clocked by an edge sees the reset that a comparator gives after that edge,
// whether a source, a register or a switch moved its input.  Where the network has no configuration before they act nothing
// stands between: they act with the switches.  A pulse has two edges, however short: they act on a change before a trigger
// takes it back. decision: how the configurations of the instant are decided, all of them at its one time; its state goes on
// behind the transients that are over within the time resolution (Settled::reached)
static Settled settle_sensed_gates(Run& run, const Instant& instant, std::vector<int32_t>& gv, Schedule& schedule, const DiscreteNet* disc,
                            Decision decision) {
    const RunContext& context = run.context;
    const std::vector<TriggerDef>& triggers = context.triggers;
    const double* viq = context.viq();
    const double* z = run.z.data();
    const double t = run.t;
    GuardReading& reading = run.ws.instant;

    std::vector<EventId> fired;
    std::shared_ptr<const Alg> before = instant.a;
    std::vector<uint8_t> armed = instant.armed;
    const std::vector<double>* gradient = instant.time();
    const ConfigKey& key0 = instant.a->key;
    const std::vector<int32_t>& gv0 = instant.gv;
    const bool history = !armed.empty();
    const bool jumped = instant.z_left.has_value();

    std::optional<PairState> reached;
    auto at = [&] { return reached ? reached->hi.data() : z; };          // the state that the instant has reached
    ClockedBlocks clocked;
    std::vector<int32_t> acted = gv0, sampled = gv;        // the bits that the logic network and the sampled blocks saw last
    bool opening = instant.start;                          // a start: the bits given may contradict the nodes
    // whether the logic network has changes to act on
    auto waits = [&] { return disc && (opening || gv != acted); };
    auto clock = [&] {
        if (disc->blocks.empty()) return;
        disc->clocked(sampled, gv, before, clocked);
        sampled = gv;
    };
    auto act = [&](const ConfigKey& from) {
        disc->settle(t, acted, gv, schedule, gradient);
        acted = gv;
        opening = false;
        clock();
        return context.scheduled_key(from, gv);
    };
    // the write of a trigger: a pulse has two edges, however short, the nodes act on a change before it is taken back
    auto write = [&](int32_t gate, int32_t value) {
        if (waits() && gv[gate] != value && value == acted[gate]) act(key0);
        gv[gate] = value;
    };
    // the configuration after the next answer to the bits (stands: the network stands in `from` already; decided: at the state
    // of the instant)
    auto answered = [&](const ConfigKey& from, bool stands, bool decided = true) {
        if (disc) {
            disc->combine(gv);
            clock();
        }
        ConfigKey moved = context.scheduled_key(from, gv);
        if (stands && moved == from && waits()) moved = act(from);
        if (decided && moved == from) return moved;
        if (waits()) {
            const std::optional<PairState> before_trial = reached;
            try {
                ConfigKey between = run.resolve(moved, decision, &reached);
                if (context.strict_jump_ok(*run.configuration(between), at(), decision.bracket)) return between;
            } catch (const PwlException& e) {
                if (e.info.status != PWL_ERR_SINGULAR) throw;
            }
            reached = before_trial;
            moved = act(from);
        }
        return run.resolve(moved, decision, &reached);
    };

    ConfigKey key = instant.key ? *instant.key : key0;
    key = answered(key, !jumped && key == key0, false);
    decision.jump = instant.start;                  // the state jumps with the inputs, not with what the instant switches then
    bool first = jumped || key != key0 || waits();
    if (triggers.empty())
        while (waits()) key = answered(key, true);
    if (triggers.empty() || !first) return {key, fired, armed, clocked, reached};
    const double* zl = jumped ? instant.z_left->data() : z;

    const int32_t N = context.net.N;
    const bool comparators = disc && !disc->comparators.empty();
    reading.read(*before, zl, viq);
    if (!history) armed = reading.all(&GuardReading::point_armed);
    // a guard within its zero band is on the side of its exact derivative: one that lands on zero and leaves
    // downward is below zero (no crossing), and a later jump of the same instant that lifts it fires
    std::vector<uint8_t> left = reading.all(&GuardReading::below), on_zero(left.size(), 0), own_time(left.size(), 0);
    for (int32_t i = 0; i < before->Cev.rows; ++i) {
        // a jump that lifts a guard sitting on zero crosses zero whatever its arming when the guard is not rising
        // (falling, or stationary: a held register on its threshold) or its trigger's gate does not hold the
        // trigger's value yet (python: settle_sensed_gates)
        // without a jump: a guard on zero armed by its propagation (history, not the arming of a point) whose
        // trigger's gate does not hold the trigger's value yet has its crossing due at this instant as well.
        // A guard that rests on zero (not moved by the jump beyond its tolerance, not rising after it) crosses
        // nothing: the comparator keeps its bit
        const double value = reading.value[i], tolerance = reading.tolerance[i];
        if ((jumped || (history && armed[i])) && !left[i] && std::abs(value) <= tolerance &&
            before->ev_kind[i] == EV_TRIG) {
            const auto& tr_ = triggers[before->ev_el[i]];
            const bool moved = jumped && std::abs(dot_n(N, before->Cev.row(i), z) - value) > tolerance;
            const double rate_left = reading.rate(i);
            const double rate_right = jumped ? dot_n(N, before->CevM.row(i), z) : rate_left;
            const bool due = gv[tr_.gate] != tr_.value;
            if ((moved && (rate_left <= 0.0 || due)) || (due && rate_right > 0.0)) left[i] = 1;
        }
        if (jumped && left[i] && value >= -tolerance) on_zero[i] = 1;
        // a guard that the flow brought to zero at the instant crosses at a time of its own, whose gradient is not that of the
        // instant, where it depends on the state
        if (left[i] && before->ev_kind[i] == EV_TRIG && std::abs(value) <= tolerance) {
            const std::vector<double> by_state = run.jac ? row_times(before->Cev.row(i), run.Jz) : std::vector<double>();
            own_time[i] = moves_time(&by_state);
        }
    }

    // the states (key, gates) the comparators were read in, and their reading before the instant
    std::set<std::pair<std::vector<int32_t>, std::vector<int32_t>>> seen;
    std::vector<int32_t> held0;
    size_t settled = 0;                               // the triggers that had fired before the first reading
    for (;;) {
        std::unordered_set<ConfigKey, ConfigKeyHash> visited;
        std::vector<std::pair<ConfigKey, std::vector<EventId>>> rounds;   // (key, the triggers fired from it) per round
        while (first || key != before->key) {
            first = false;
            if (visited.count(key)) {
                size_t j0 = 0;
                while (j0 < rounds.size() && rounds[j0].first != key) ++j0;
                auto ak = run.configuration(key);
                reading.read(*ak, at(), viq);
                bool on_zero_all = true, single = true;
                for (size_t j = j0; j < rounds.size(); ++j) {
                    single = single && rounds[j].second.size() == 1;
                    for (const auto& f : rounds[j].second) {
                        const int32_t row = ak->ev_row.at(f);
                        on_zero_all = on_zero_all && std::abs(reading.value[row]) <= reading.tolerance[row];
                    }
                }
                const bool reread = comparators && single;
                if (sliding_cycle(rounds, j0, triggers, *before) && (reread || on_zero_all)) {
                    // the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                    // functions on zero: the instant continues a sliding motion; it settles in the configuration the cycle
                    // closes on (reread: one comparator whose input jumps with its own switching is judged below; python:
                    // settle_sensed_gates)
                    armed = reading.all(&GuardReading::clear_below);
                    left = reading.all(&GuardReading::below);
                    before = std::move(ak);
                    break;
                }
                std::ostringstream os;
                os << "sensed gate changes cycle at t = " << pyfmt::g(t, 12) << " s: ";
                std::set<std::string> names;
                for (size_t j = j0; j < rounds.size(); ++j)
                    for (const auto& event : rounds[j].second) names.insert(triggers[event.el].name);
                for (const auto& name : names) os << (name == *names.begin() ? "" : ", ") << name;
                throw PwlException(PWL_ERR_CHATTERING, os.str());
            }
            visited.insert(key);
            rounds.push_back({key, {}});
            auto after = run.configuration(key);
            reading.read(*after, at(), viq);
            std::vector<uint8_t> below_a = reading.all(&GuardReading::below);
            // the triggers that fire where they are not below zero any more
            std::vector<uint8_t> waiting(left.size());
            for (size_t i = 0; i < waiting.size(); ++i) waiting[i] = (armed[i] || on_zero[i]) && left[i];
            std::vector<uint8_t> following = still_armed(*before, waiting, reading, below_a);

            const auto from = std::exchange(before, after);
            for (size_t i = 0; i < from->ev_id.size(); ++i) {
                const EventId& ev = from->ev_id[i];
                if (ev.kind != EV_TRIG || !waiting[i] || below_a[after->ev_row.at(ev)]) continue;
                const auto& trg = triggers[ev.el];
                fired.push_back(ev);
                if (trg.delay > 0.0 || gv[trg.gate] != trg.value) rounds.back().second.push_back(ev);
                if (trg.delay > 0.0) {
                    schedule.add(t, trg.delay, trg.gate, trg.value, own_time[i] ? nullptr : gradient);
                } else {
                    write(trg.gate, trg.value);
                }
            }
            armed = std::move(following);
            left = std::move(below_a);
            on_zero.assign(left.size(), 0);
            own_time.assign(left.size(), 0);
            key = answered(key, true);
        }
        if (!comparators || !(jumped || !seen.empty() || key != key0)) break;
        // the comparators read their inputs in the configuration the instant settled on (event iteration on the
        // relations), and the triggers are judged across the switching it leads to; back at the state the instant started
        // from: refused (python: settle_sensed_gates)
        if (seen.empty()) {
            seen.insert({key0.vals, gv0});
            settled = fired.size();
            held0 = gv0;
            reading.read(*instant.a, zl, viq);
            comparator_reading(context, reading, held0);
        }
        auto a_ = run.configuration(key);
        reading.read(*a_, at(), viq);
        std::vector<EventId> changed = reread_comparators(context, reading, gv0, held0, gv, t, schedule, gradient, write);
        if (changed.empty()) break;
        fired.insert(fired.end(), changed.begin(), changed.end());
        key = answered(key, true);
        if (!seen.insert({key.vals, gv}).second) {
            std::set<std::string> names;                  // of the comparators that acted since
            for (size_t i = settled; i < fired.size(); ++i) {
                if (fired[i].el >= 2 * static_cast<int32_t>(disc->comparators.size())) continue;
                const std::string& nm = triggers[fired[i].el].name;
                names.insert(nm.substr(0, nm.rfind('.')));
            }
            std::ostringstream os;
            os << "inconsistent instant at t = " << pyfmt::g(t, 12) << " s: the comparator ";
            bool first_n = true;
            for (const auto& nm : names) { os << (first_n ? "" : ", ") << nm; first_n = false; }
            os << " reads an input that the switching it commands moves across its threshold by a jump, and no "
                  "configuration of the instant agrees with its bit (an algebraic loop through the switching; with "
                  "a delay the loop oscillates and its limit depends on the delay): use a delay, hysteresis wider "
                  "than the jump, or an input that does not jump with the switching";
            throw PwlException(PWL_ERR_CHATTERING, os.str());
        }
    }
    // a trigger that fired at this instant and whose partner, the trigger of the opposite direction on the same threshold,
    // wrote its gate back, its function on zero and rising: the crossing is due again (a comparator held on its threshold
    // over the instant).  It fires as the next interval starts, where the run enters the sliding segment.  A gate written
    // back by anything else leaves the trigger as fired: once per crossing (python: settle_sensed_gates)
    std::shared_ptr<const Alg> at_end;
    for (const auto& f : fired) {
        const auto& tr = triggers[static_cast<size_t>(f.el)];
        if (tr.delay != 0.0 || gv[tr.gate] == tr.value) continue;
        if (!at_end) at_end = run.configuration(key);
        const auto row = at_end->ev_row.find(f);
        if (row == at_end->ev_row.end() || !(dot_n(N, at_end->CevM.row(row->second), at()) > 0.0)) continue;
        const auto [value, tolerance] = read_guard(*at_end, row->second, at(), viq);
        if (!(std::abs(value) <= tolerance)) continue;
        const auto partner = trigger_partner(*at_end, f, at(), viq, triggers);
        if (partner && std::find(fired.begin(), fired.end(), *partner) != fired.end())
            armed[static_cast<size_t>(row->second)] = 1;
    }
    return {key, fired, armed, clocked, reached};
}

// ============================================================================
// Simultaneous changes
// ============================================================================

struct UnorderedStep : std::exception {};

std::vector<PendingAction> effective_writes(const std::vector<PendingAction>& writes, const std::vector<int32_t>& gv_old) {
    std::unordered_map<int32_t, int32_t> cnt;
    for (const auto& w : writes) ++cnt[w.gate];
    std::vector<PendingAction> out;
    for (const auto& w : writes) {
        if (w.value != gv_old[w.gate] || cnt[w.gate] > 1) out.push_back(w);
    }
    return out;
}

// the vector field does not jump at the transition state z: |M_new z - M_old z| within the rounding of the two
// products (4 N eps sum_j |M_ij z_j| each) in every state row; the saltation matrix of such a transition is the
// identity whatever the crossing rate (python instant.field_continuous)
static bool field_continuous(int32_t n, int32_t N, const Matrix& M_old, const Matrix& M_new, const double* z) {
    const double k = 4.0 * static_cast<double>(N) * MACHINE_EPSILON;
    for (int32_t i = 0; i < n; ++i) {
        const double* ro = M_old.row(i);
        const double* rn = M_new.row(i);
        double fo = 0.0, fn = 0.0, so = 0.0, sn = 0.0;
        for (int32_t j = 0; j < N; ++j) {
            fo += ro[j] * z[j];
            fn += rn[j] * z[j];
            so += std::abs(ro[j] * z[j]);
            sn += std::abs(rn[j] * z[j]);
        }
        if (!(std::abs(fn - fo) <= k * (so + sn))) return false;
    }
    return true;
}

std::vector<TransitionStep> write_steps(const std::vector<PendingAction>& writes) {
    std::vector<TransitionStep> steps;
    for (const auto& w : writes) {
        bool grouped = false;
        for (auto& st : steps) {
            if (!w.has_dtdx && !st.has_grad) {
                st.writes.emplace_back(w.gate, w.value);
                grouped = true;
                break;
            }
            if (w.has_dtdx && st.has_grad && w.dtdx == st.grad) {
                st.writes.emplace_back(w.gate, w.value);
                grouped = true;
                break;
            }
        }
        if (!grouped) {
            TransitionStep st;
            st.is_guard = false;
            st.writes.emplace_back(w.gate, w.value);
            st.has_grad = w.has_dtdx;
            st.grad = w.dtdx;
            steps.push_back(std::move(st));
        }
    }
    return steps;
}

bool moves_time(const std::vector<double>* gradient) {
    return gradient && std::any_of(gradient->begin(), gradient->end(), [](double g) { return g != 0.0; });
}

// the time gradient of an instant whose writes have the steps `steps`: that of the only step, that of a fixed time without
// any, none where there are several or it is not known
std::optional<std::vector<double>> instant_gradient(const Run& run, const std::vector<TransitionStep>& steps) {
    if (!run.jac || steps.size() > 1 || (!steps.empty() && !steps[0].has_grad)) return std::nullopt;
    return steps.empty() ? run.fixed : steps[0].grad;
}

// a jump of the state together with gate writes of different time gradients has no sensitivity (python:
// instant.mark_jump_times)
static void mark_jump_times(Run& run, const std::vector<TransitionStep>& steps) {
    if (run.jac && steps.size() > 1 &&
        std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return s.has_grad && moves_time(&s.grad); }))
        run.jacobian_bad = true;
}

// what the orders of a simultaneous transition say of its sensitivity: they agree, they disagree (the realized order), or
// some order is not represented
enum class Composition { Smooth, OneSided, Undefined };

// a set of steps of a simultaneous transition passed: the configuration reached, the sensitivity composed and its size
struct PassedSteps {
    ConfigKey key;
    std::vector<int32_t> gv;
    std::vector<uint8_t> armed;
    std::shared_ptr<const Alg> alg;
    Matrix J;
    Matrix size;
};

// one step of a simultaneous transition from the steps passed (python: instant.advance_step)
static PassedSteps advance_step(Run& run, const Alg& a, const TransitionStep& step, const PassedSteps& from,
                                const ConfigKey& target, const Bracket& bracket) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    std::vector<int32_t> gv = from.gv;
    ConfigKey candidate = from.key;
    for (int32_t row : step.rows) {
        const EventId& id = a.ev_id[row];
        if (id.kind == EV_TRIG) {
            if (context.triggers[id.el].delay == 0.0) gv[context.triggers[id.el].gate] = context.triggers[id.el].value;
        } else if (id.kind != EV_IRR) {
            const int32_t first = id.kind == EV_CQUP || id.kind == EV_CQDN ? net.nsw + net.nd
                                  : is_mode_event(id.kind)                 ? net.moff()
                                                                           : net.nsw;
            candidate.vals[first + id.el] = target.vals[first + id.el];
        }
    }
    for (const auto& [gate, value] : step.writes) gv[gate] = value;
    Schedule trial;
    Settled settled = settle_sensed_gates(run, {.a = from.alg, .gv = gv, .armed = from.armed, .key = candidate}, gv, trial, nullptr,
                                          {.bracket = bracket});
    if (!trial.pending.empty()) throw UnorderedStep();
    if (settled.key == from.alg->key)
        return {std::move(settled.key), std::move(gv), std::move(settled.armed), from.alg, from.J, from.size};
    auto following = run.configuration(settled.key);
    if (settled.key != target && constraints_violated(*following, run.z.data()))
        throw PwlException(PWL_ERR_CONSISTENCY, "intermediate configuration violates constraints");
    const std::vector<double> flow = run.flow(*from.alg), flow_new = run.flow(*following);
    std::vector<double> gradient = step.grad;
    if (step.is_guard) {
        const auto row = from.alg->ev_row.find(a.ev_id[step.rows[0]]);
        if (row == from.alg->ev_row.end()) throw UnorderedStep();
        auto timing = crossing_time_gradient(from.alg->Cev.row(row->second), flow, from.J);
        if (!timing) throw UnorderedStep();        // a tangent guard
        gradient = std::move(*timing);
    }
    PassedSteps to{std::move(settled.key), std::move(gv), std::move(settled.armed), std::move(following), from.J, from.size};
    apply_saltation(to.J, flow, flow_new, gradient);
    for (int32_t i = 0; i < net.n; ++i)
        for (int32_t c = 0; c < to.size.cols; ++c) to.size(i, c) += std::abs((flow[i] - flow_new[i]) * gradient[c]);
    return to;
}

// the sensitivity of simultaneous changes at one instant (state fixed), out of its left limit to the key target: every order
// of the steps, given in the realized order, is composed over the subsets of steps (python: instant.compose_simultaneous)
static std::pair<Matrix, Composition> compose_simultaneous(Run& run, const Instant& instant,
                                                           const std::vector<TransitionStep>& steps, const ConfigKey& target,
                                                           const Bracket& bracket) {
    const auto& a = instant.a;
    const Matrix& Jz = run.Jz;
    const int32_t count = static_cast<int32_t>(steps.size());
    if (count > SIMULTANEOUS_STEP_LIMIT) return {Jz, Composition::Undefined};
    const uint32_t full = (1u << count) - 1u;

    Matrix absJz(Jz.rows, Jz.cols);
    for (size_t i = 0; i < Jz.size(); ++i) absJz.data[i] = std::abs(Jz.data[i]);

    std::unordered_map<uint32_t, PassedSteps> reached;
    reached.emplace(0u, PassedSteps{a->key, instant.gv, instant.armed, a, Jz, std::move(absJz)});

    Composition status = Composition::Smooth;
    bool blocked = false;

    std::vector<uint32_t> masks(full);
    std::iota(masks.begin(), masks.end(), 0u);
    std::stable_sort(masks.begin(), masks.end(), [](uint32_t x, uint32_t y) {
        return std::popcount(x) < std::popcount(y);
    });

    const double sqrt_eps = std::sqrt(MACHINE_EPSILON);

    for (uint32_t mask : masks) {
        auto it = reached.find(mask);
        if (it == reached.end()) continue;
        const PassedSteps from = it->second; // copy because reached might rehash

        for (int32_t s = 0; s < count; ++s) {
            uint32_t bit = (1u << s);
            if (mask & bit) continue;
            try {
                PassedSteps to = advance_step(run, *a, steps[s], from, target, bracket);
                const auto known = reached.find(mask | bit);
                if (known == reached.end()) {
                    reached.emplace(mask | bit, std::move(to));
                } else {
                    const PassedSteps& other = known->second;
                    bool agree = other.key == to.key;
                    for (size_t e = 0; agree && e < to.J.size(); ++e)
                        agree = std::abs(other.J.data[e] - to.J.data[e]) <=
                                sqrt_eps * std::max(other.size.data[e], to.size.data[e]);
                    if (!agree) status = Composition::OneSided;
                }
            } catch (const UnorderedStep&) {
                return {Jz, Composition::Undefined};
            } catch (const PwlException&) {
                blocked = true;
            }
        }
    }

    auto fit = reached.find(full);
    if (fit == reached.end()) {
        bool all_writes = true;
        for (const auto& st : steps) {
            if (st.is_guard || !st.has_grad) { all_writes = false; break; }
        }
        if (!all_writes || steps.empty()) return {Jz, Composition::Undefined};
        std::vector<double> mean(static_cast<size_t>(Jz.cols), 0.0);
        for (const auto& st : steps)
            for (size_t c = 0; c < mean.size(); ++c) mean[c] += st.grad[c];
        for (double& g : mean) g *= 1.0 / static_cast<double>(steps.size());
        Matrix J = Jz;
        apply_saltation(J, run.flow(*a), run.flow(*run.configuration(target)), mean);
        return {std::move(J), Composition::Smooth};
    }

    if (fit->second.key != target) return {Jz, Composition::Undefined};
    return {std::move(fit->second.J), blocked ? Composition::Undefined : status};
}

// the sensitivity a composition gives, with its status (python: instant.record_composition)
static void record_composition(Run& run, std::pair<Matrix, Composition> composed) {
    run.Jz = std::move(composed.first);
    if (composed.second == Composition::Undefined) run.jacobian_bad = true;
    if (composed.second == Composition::OneSided) run.jacobian_nonsmooth = true;
}

// the crossings of one time are one group; a fixed time has the gradient zero.  Two times are one where their gradients agree
// to sqrt(eps), or differ by a shift that, for a change of the start state by its scale (of a pending time by its own shift),
// moves the states at their largest rates by less than their rounding (python: instant.join_equal_times)
static std::vector<TransitionStep> join_equal_times(std::vector<TransitionStep> groups, const std::vector<double>& f_old,
                                            const std::vector<double>& f_new, const std::vector<double>& scale) {
    const size_t n = scale.size();
    double speed = 0.0;
    for (size_t i = 0; i < n; ++i)
        if (scale[i] > 0.0) speed = std::max(speed, std::max(std::abs(f_old[i]), std::abs(f_new[i])) / scale[i]);
    auto nothing = [&](const std::vector<double>& shift) {
        double states = 0.0, times = 0.0;
        for (size_t c = 0; c < shift.size(); ++c) (c < n ? states : times) += std::abs(shift[c]) * (c < n ? scale[c] : 1.0);
        return speed * states + times <= 4.0 * static_cast<double>(f_old.size()) * MACHINE_EPSILON;
    };
    std::vector<TransitionStep> joined;
    for (auto& g : groups) {
        if (nothing(g.grad)) std::fill(g.grad.begin(), g.grad.end(), 0.0);
        const auto to = std::find_if(joined.begin(), joined.end(), [&](const TransitionStep& other) {
            std::vector<double> shift(g.grad.size());
            for (size_t c = 0; c < shift.size(); ++c) {
                const double d = g.grad[c] - other.grad[c];
                const double size = std::max(std::abs(g.grad[c]), std::abs(other.grad[c]));
                shift[c] = std::abs(d) <= std::sqrt(MACHINE_EPSILON) * size ? 0.0 : d;
            }
            return nothing(shift);
        });
        if (to == joined.end()) joined.push_back(std::move(g));
        else to->rows.insert(to->rows.end(), g.rows.begin(), g.rows.end());
    }
    return joined;
}

// the crossings of the instant grouped by their time, in the order they were realized; one without a time gradient (tangent)
// marks the sensitivity.  an: the configuration the instant leads to (python: instant.crossing_groups)
static std::vector<TransitionStep> crossing_groups(Run& run, const Instant& instant, const Alg& an) {
    const Alg& a = *instant.a;
    const std::vector<double> flow = run.flow(a);
    std::vector<TransitionStep> groups;
    for (int32_t row : timing_guards(a, *instant.crossing, instant.rows, run.z.data())) {
        auto timing = crossing_time_gradient(a.Cev.row(row), flow, run.Jz);
        if (!timing) {
            run.jacobian_bad = true;
            continue;
        }
        const auto same = std::find_if(groups.begin(), groups.end(), [&](const TransitionStep& g) {
            for (size_t c = 0; c < timing->size(); ++c) {
                const double size = std::max(std::abs((*timing)[c]), std::abs(g.grad[c]));
                if (std::abs((*timing)[c] - g.grad[c]) > std::sqrt(MACHINE_EPSILON) * size) return false;
            }
            return true;
        });
        if (same == groups.end())
            groups.push_back({.is_guard = true, .rows = {row}, .has_grad = true, .grad = std::move(*timing)});
        else same->rows.push_back(row);
    }
    if (instant.steps.empty() && groups.size() < 2) return groups;
    std::vector<double> scale;
    run.context.scales.state_scale_vector(run.context.net, scale);
    return join_equal_times(std::move(groups), flow, run.flow(an), scale);
}

// the sensitivity across the change to configuration an at a fixed state: the saltation at the one time of the crossings and
// the gate writes, or the composition of their orders where they have several (python: instant.change_sensitivity)
static void change_sensitivity(Run& run, const Instant& instant, const Alg& an, const Bracket& bracket) {
    const Alg& a = *instant.a;
    std::vector<TransitionStep> steps;
    if (instant.crossing) {
        if (instant.steps.empty() &&
            field_continuous(run.context.net.n, run.context.net.N, a.M_top, an.M_top, run.z.data()))
            return;
        steps = crossing_groups(run, instant, an);
    }
    steps.insert(steps.end(), instant.steps.begin(), instant.steps.end());
    if (std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return !s.has_grad; }))
        run.jacobian_bad = true;                                 // a write without a time gradient
    else if (std::none_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return moves_time(&s.grad); }))
        return;                                                  // everything at one fixed time
    else if (steps.size() == 1)
        apply_saltation(run.Jz, run.flow(a), run.flow(an), steps[0].grad);
    else
        record_composition(run, compose_simultaneous(run, instant, steps, an.key, bracket));
}

std::vector<PendingAction> collect_due_gates(Run& run) {
    std::vector<PendingAction> writes = run.schedule.take_gates(run.t, run.gv, run.fixed_gradient());
    for (const auto& w : writes)
        if (run.jac && !w.has_dtdx) run.jacobian_bad = true;
    return writes;
}

void set_generators(Run& run, const std::vector<double>& z, std::initializer_list<PairState*> unrounded) {
    const SourceSet* sources = run.context.timing.sources.get();
    for (size_t k = 0; sources && k < sources->gens.size(); ++k) {
        const SourceGenerator& g = sources->gens[k];
        const auto first = z.begin() + g.offset;
        if (std::equal(first, first + g.dim, run.z.begin() + g.offset)) continue;
        std::copy_n(first, g.dim, run.z.begin() + g.offset);
        run.written(g);
        for (PairState* pair : unrounded) {
            if (pair->empty()) continue;
            std::copy_n(first, g.dim, pair->hi.begin() + g.offset);
            std::fill_n(pair->lo.begin() + g.offset, g.dim, 0.0);
        }
    }
}

// ============================================================================
// The procedure
// ============================================================================

// how the configurations of the instant are decided (jump: the state jumps with its inputs) (python: instant.decision_at).
// A state event: on the unrounded state, or else with the Lie fields of its stiff candidates on the pair state of the
// crossing. A scheduled instant: where the state was not moved since the end of the interval, the current of a conducting pair
// of finite resistance, read from the state through its conductance, is decided on the unrounded state.  A blocking pair's
// voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a constraint projected
// in binary64: both keep the banded verdicts of the binary64 state
static Decision decision_at(const Run& run, const Instant& instant, const Bracket& bracket, bool jump) {
    const CompiledNet& net = run.context.net;
    const Alg& a = *instant.a;
    if (instant.start) return {.jump = true, .exact = true, .bracket = bracket};
    Decision decision{.jump = jump, .bracket = bracket};
    if (instant.pair && !instant.pair->empty() && instant.pair->hi == run.z) decision.precise_z = instant.pair;
    if (instant.crossing) {
        const EventCrossing& ev = *instant.crossing;
        if (decision.precise_z) {
            for (int32_t row : instant.rows)
                if (a.ev_kind[row] == EV_DON || a.ev_kind[row] == EV_DOFF) decision.roots.push_back(a.ev_el[row]);
            decision.precise_crossing = true;
            if (instant.rows.size() == 1 && instant.rows.front() == ev.bracketed_guard) decision.contact_key = &a.key;
        } else if (!jump && !ev.field_z.empty()) {
            decision.field_z = &ev.field_z;
        }
    } else if (decision.precise_z) {
        for (int32_t j = 0; j < net.nd; ++j)
            if (!a.key[net.nsw + j] || !net.d_ni[j]) decision.banded.push_back(j);
    }
    return decision;
}

// the inputs of the network jump: the generators have done so, the sampled blocks write their registers, all of them after the
// generators and reading the state before any write; then the constraints of the configuration left, whose inputs they are,
// are projected.  Where the time of the instant moves, the rate of the state before the jump, carried through the writes (R
// f-), becomes a column of the sensitivity: it passes the projections, and the new rate f+ closes the reset-map saltation
// (R f- - f+) g (python: instant.take_inputs)
static void take_inputs(Run& run, Instant& instant) {
    const Alg& a = *instant.a;
    if (!instant.z_left) instant.z_left = run.z;
    std::vector<std::vector<double>> field;
    if (run.jac) {
        std::vector<TransitionStep> times;
        if (instant.crossing) times = crossing_groups(run, instant, a);
        times.insert(times.end(), instant.steps.begin(), instant.steps.end());
        mark_jump_times(run, times);
        if (moves_time(instant.time())) field.push_back(run.flow(a));
    }
    if (!instant.clocked.empty()) {
        if (run.jac && !instant.gradient) run.jacobian_bad = true;   // registers written without one time gradient
        run.write_registers(instant.clocked, field, instant.pair);
    }
    if (!field.empty()) append_column(run.Jz, field[0]);
    report_source_jump(run, a);
    project_state(run, a, false);
}

// whether the order of a source step (z_left -> z) at a fixed time and a change from configuration a to an whose time moves has a
// part in the sensitivity: before the step the change bends the flow by (a.M - an.M) z_left, after it by (a.M - an.M) z.  The
// run takes the step first, so its sensitivity is that of a later change (python: instant.step_order_matters)
static bool step_order_matters(const Alg& a, const Alg& an, const std::vector<double>& z_left, const std::vector<double>& z) {
    for (int32_t i = 0; i < a.M.rows; ++i) {
        double bend = 0.0, size = 0.0;
        for (int32_t j = 0; j < a.M.cols; ++j) {
            const double step = z[j] - z_left[j];
            bend += (a.M(i, j) - an.M(i, j)) * step;
            size += (std::abs(a.M(i, j)) + std::abs(an.M(i, j))) * std::abs(step);
        }
        if (std::abs(bend) > std::sqrt(MACHINE_EPSILON) * size) return true;
    }
    return false;
}

void resolve_instant(Run& run, Instant instant, RecorderSink* rec) {
    const DiscreteNet* disc = run.discrete();
    // the state before a source step at an instant whose own time moves
    std::optional<std::vector<double>> stepped;
    if (moves_time(instant.time())) stepped = instant.z_left;
    if (disc) {
        disc->combine(run.gv);
        disc->clocked(instant.gv, run.gv, instant.a, instant.clocked);
    }
    const std::vector<double> z = run.z;                             // of an event: the right end of its bracket
    PairState beyond;                                                // the state reached behind the transients of the instant
    while (true) {
        const auto a = instant.a;
        const bool jump = instant.z_left || !instant.clocked.empty();
        Bracket bracket;
        if (instant.crossing) {
            bracket.lo = instant.crossing->zlo.data();
            bracket.hi = z.data();
        }
        if (jump) take_inputs(run, instant);
        const Decision decision = decision_at(run, instant, bracket, jump);
        Settled settled = settle_sensed_gates(run, instant, run.gv, run.schedule, disc, decision);
        auto an = run.configuration(settled.key);
        std::optional<std::vector<double>> z_left;                       // of the next round
        suppress_fired(run.suppress, settled.fired, settled.armed, *an);
        if (instant.start) {
            if (settled.key != a->key && jump) report_source_jump(run, *an);
            else if (settled.key != a->key && run.jac) change_sensitivity(run, instant, *an, bracket);
            run.key = settled.key;
            std::vector<double> given = run.z;
            consistent_start(run, true, &a->key, bracket);
            if (run.key != settled.key) {
                settled.key = run.key;
                an = run.configuration(run.key);
                settled.armed.clear();
            }
            if (!run.start_energy.empty()) z_left = std::move(given);
        } else if (settled.key != a->key || settled.reached) {
            const PairState* reached = settled.reached ? &*settled.reached : nullptr;
            // the pair state from which the solver started (python: Decision.stood)
            const PairState* given = decision.precise_z ? decision.precise_z : decision.field_z;
            const PairState stood = !reached || given ? PairState() : PairState(run.z.data(), run.context.net.N);
            if (!given) given = &stood;
            if (jump) {
                // the jump into the new configuration is reported like the projection of the one left
                report_source_jump(run, *an);
                project_state(run, *an, false, {}, reached, given);
            } else {
                if (run.jac && settled.key != a->key) change_sensitivity(run, instant, *an, bracket);
                enter_constraints(run, *a, *an, bracket, reached, given);
            }
            if (reached) {
                beyond = std::move(*settled.reached);
                instant.pair = &beyond;
            }
        }
        if (jump) {
            if (stepped) {
                run.jacobian_nonsmooth = run.jacobian_nonsmooth || step_order_matters(*a, *an, *stepped, z);
                stepped.reset();
            }
            if (moves_time(instant.time())) close_saltation(run, *an, *instant.gradient);
            run.context.scales.update(run.context.net, run.z.data());
        }
        if (rec && (!instant.rows.empty() || !instant.steps.empty() || !instant.clocked.empty() || !settled.fired.empty() ||
                    settled.key != a->key || run.gv != instant.gv)) {
            EventList events;
            for (int32_t i : instant.rows) events.emplace_back(a->ev_kind[i], a->ev_el[i]);
            for (const auto& e : settled.fired) events.emplace_back(e.kind, e.el);
            rec->on_event(run.t, instant.rows.empty() || !instant.steps.empty(), a, a->key, settled.key, run.z.data(),
                          instant.gv.data(), run.gv.data(), events);
        }
        run.key = std::move(settled.key);
        if (settled.clocked.empty() && !z_left) {
            run.carry = Carry{.armed = std::move(settled.armed)};
            if (instant.pair) std::swap(run.carry.pair, *instant.pair);
            return;
        }
        instant = {.a = an, .gv = run.gv, .armed = std::move(settled.armed), .gradient = std::move(instant.gradient),
                   .z_left = std::move(z_left), .clocked = std::move(settled.clocked), .pair = instant.pair};
    }
}

// ============================================================================
// A state event
// ============================================================================

void anchor_source_corner(Run& run, const Alg& a, IntervalResult& end) {
    const int32_t N = run.context.net.N;
    std::vector<double> z = run.z;
    run.context.timing.sources->anchor_into(z.data(), run.t, run.schedule.width);
    for (int32_t i = 0; i < a.Cev.rows; ++i) {
        const double* c = a.Cev.row(i);
        double change = 0.0;
        for (int32_t q = 0; q < N; ++q) change += c[q] * (z[q] - run.z[q]);
        if (std::abs(change) > 1e-12 * abs_dot_n(N, c, run.z.data())) return;
    }
    set_generators(run, z, {&end.pair, &end.ev.field_z});
}

ConfigKey apply_state_actions(Run& run, const Alg& a, const std::vector<int32_t>& rows) {
    const CompiledNet& net = run.context.net;
    ConfigKey newkey = run.key;
    for (int32_t i : rows) {
        const int32_t kind = a.ev_kind[i], el = a.ev_el[i];
        if (kind == EV_DON) newkey.vals[net.nsw + el] = 1;
        else if (kind == EV_DOFF || kind == EV_QOFF) newkey.vals[net.nsw + el] = 0;
        else if (kind == EV_CQUP) newkey.vals[net.nsw + net.nd + el] += 1;
        else if (kind == EV_CQDN) newkey.vals[net.nsw + net.nd + el] -= 1;
        else if (is_mode_event(kind)) newkey.vals[net.moff() + el] = mode_target(a.ev_id[i]);
        else if (kind == EV_TRIG) {
            const TriggerDef& trigger = run.context.triggers[el];
            const bool at_section = run.section >= 0 && el == run.section && run.t > run.t0 && ++run.hits >= run.nsec;
            if (trigger.delay > 0.0) {
                std::optional<std::vector<double>> gradient;
                if (run.jac) {
                    gradient = crossing_time_gradient(a.Cev.row(i), run.flow(a), run.Jz);
                    if (!gradient) run.jacobian_bad = true;
                }
                run.schedule.add(run.t, trigger.delay, trigger.gate, trigger.value, gradient ? &*gradient : nullptr);
            } else if (!at_section) {
                run.gv[trigger.gate] = trigger.value;
            }
            if (at_section) run.section_hit = {i, el};
        }
    }
    return newkey;
}

std::optional<std::vector<double>> event_time_gradient(const Run& run, const Alg& a, const EventCrossing& ev,
                                                       const std::vector<int32_t>& rows) {
    if (!run.jac) return std::nullopt;
    return crossing_time_gradient(a.Cev.row(timing_guards(a, ev, rows, run.z.data()).front()), run.flow(a), run.Jz);
}

// the sensitivity of the state at the section, the zero of guard `row` of configuration a, at the time it is reached; the
// times of the pending actions relative to the section (python: instant.project_section_crossing)
static void project_section_crossing(Run& run, const Alg& a, int32_t row) {
    if (!run.jac) return;
    const std::vector<double> flow = run.flow(a);
    const auto gradient = crossing_time_gradient(a.Cev.row(row), flow, run.Jz);
    if (!gradient) {
        run.jacobian_bad = true;
        return;
    }
    apply_saltation(run.Jz, flow, std::vector<double>(flow.size(), 0.0), *gradient);
    for (auto& p : run.schedule.pending)
        for (size_t c = 0; p.has_dtdx && c < p.dtdx.size(); ++c) p.dtdx[c] -= (*gradient)[c];
}

void section_instant(Run& run, const std::shared_ptr<const Alg>& a) {
    project_section_crossing(run, *a, run.section_hit->first);
    const TriggerDef& trigger = run.context.triggers[run.section_hit->second];
    if (trigger.delay > 0.0) return;
    const std::vector<int32_t> before = run.gv;
    run.gv[trigger.gate] = trigger.value;
    if (run.discrete()) resolve_instant(run, {.a = a, .gv = before, .gradient = run.fixed_time()}, run.rec);
}

// ============================================================================
// A scheduled instant
// ============================================================================

bool instant_jumps(const Run& run, double t) {
    if (run.schedule.has_source && run.schedule.source.jump_due(t)) return true;
    const DiscreteNet* disc = run.discrete();
    if (!disc || disc->blocks.empty()) return false;
    std::vector<int32_t> after = run.schedule.preview_gates(t, run.gv);
    disc->combine(after);
    return !disc->clocked(run.gv, after).empty();
}

// ============================================================================
// The start of a run
// ============================================================================

std::optional<std::vector<double>> left_sources(const Run& run) {
    const GateTiming& timing = run.context.timing;
    if (!timing.sources || !timing.sources->any_active()) return std::nullopt;
    std::vector<double> left = run.z;
    timing.sources->left_into(left.data(), run.t, timing.tolerance, BOUNDARY_RTOL * timing.period);
    return left == run.z ? std::nullopt : std::optional(std::move(left));
}

std::optional<ConfigKey> network_before(const Run& run, const std::vector<int32_t>& gates) {
    const RunContext& context = run.context;
    const auto left = left_sources(run);
    const double* z = left ? left->data() : run.z.data();
    try {
        ConfigKey key = context.resolve(z, context.scheduled_key(run.key, gates), {.jump = true, .exact = true});
        if (context.strict_jump_ok(*run.configuration(key), z, {})) return key;
    } catch (const PwlException& e) {
        if (e.info.status != PWL_ERR_SINGULAR && e.info.status != PWL_ERR_CONSISTENCY) throw;
    }
    return std::nullopt;
}

// the arming of a point z in configuration a with the triggers that reached their zero there, within the timing tolerance before
// it, rise and have not fired; empty without any (python: instant.due_triggers)
static std::vector<uint8_t> due_triggers(const Run& run, const Alg& a, const double* z) {
    GuardReading reading;
    reading.read(a, z, run.context.viq());
    std::vector<uint8_t> armed;
    for (int32_t i = 0; i < reading.size(); ++i) {
        const double value = reading.value[i], tolerance = reading.tolerance[i], rate = reading.rate(i);
        if (a.ev_kind[i] != EV_TRIG || value < -tolerance || value - rate * run.schedule.width > tolerance || !(rate > 0.0) ||
            run.suppress.contains(a.ev_id[i]))
            continue;
        if (armed.empty()) armed = reading.all(&GuardReading::point_armed);
        armed[static_cast<size_t>(i)] = 1;
    }
    return armed;
}

Instant start_instant(Run& run, const ConfigKey& key0, bool left) {
    const RunContext& context = run.context;
    const DiscreteNet* disc = run.discrete();
    const std::vector<int32_t> given = run.gv;
    const size_t ngates = given.size();
    Instant start{.gv = left ? given : context.timing.gates_before(run.t, given), .z_left = left_sources(run), .start = true};
    const double* z = start.z_left ? start.z_left->data() : run.z.data();
    auto edges = context.timing.edges_at(run.t);
    if (!left) {
        std::vector<uint8_t> scheduled(ngates, 0), stands(ngates, 0);
        if (disc) {
            for (const auto& c : disc->clocks) stands[c.bit] = 1;
            for (const auto& node : disc->nodes)
                for (int32_t bit : node.outs) stands[bit] = 1;
            for (int32_t bit : disc->comparators) stands[bit] = 1;
        }
        for (const auto& [gate, _] : edges) {
            scheduled[gate] = 1;
            stands[gate] = 0;
        }
        for (int32_t j = context.net.nsw - 1; j >= 0; --j)           // of several switches of a gate the first one counts
            if (!stands[context.net.sw_gate[j]]) start.gv[context.net.sw_gate[j]] = key0[j];
        edges.clear();
        for (size_t i = 0; i < ngates; ++i)
            if (scheduled[i] || start.gv[i] != given[i]) edges.emplace_back(static_cast<int32_t>(i), given[i]);
    }
    // the configuration with the switches at the gates of the left limit: key where they stand there, otherwise its
    // diodes and modes are resolved for them
    auto standing = [&](const ConfigKey& from) {
        ConfigKey forced = context.scheduled_key(from, start.gv);
        return forced == from ? forced : context.resolve(z, forced, {.jump = true});
    };
    run.key = standing(key0);
    if (disc && !disc->comparators.empty()) {
        ConfigKey corrected = run.key;
        correct_comparators(run, corrected, z, start.gv, start.clocked);
        run.key = standing(run.key);
    }
    start.a = run.configuration(run.key);
    run.gv = start.gv;
    std::vector<PendingAction> writes;
    for (const auto& [gate, value] : edges) {
        run.gv[gate] = value;
        writes.push_back({run.t, gate, value, run.jac, run.fixed});
    }
    run.schedule.take_actions(run.t, run.gv, writes);
    if (run.gv != start.gv) start.steps = write_steps(effective_writes(writes, start.gv));
    start.gradient = instant_gradient(run, start.steps);
    if (left) start.armed = due_triggers(run, *start.a, z);
    return start;
}

// the projection of consistent_start onto the constraints of configuration a, from the key entered, with its report (python:
// instant.project_start)
static void project_start(Run& run, std::shared_ptr<const Alg> a, const ConfigKey& entered, const Decision& decision) {
    const RunContext& context = run.context;
    const CompiledNet& net = context.net;
    const std::vector<double> x_b(run.z.begin(), run.z.begin() + net.n);
    std::vector<double> v, allowed, scale;
    constraint_residual(*a, run.z.data(), v);
    context.jump_allowance(*a, run.z.data(), decision.bracket, allowed, scale);
    int32_t worst = -1;
    double worst_ratio = 1.0;
    for (int32_t i = 0; i < static_cast<int32_t>(v.size()); ++i) {
        const double ratio = std::abs(v[i]) / allowed[i];
        if (std::abs(v[i]) > allowed[i] && ratio > worst_ratio) {
            worst_ratio = ratio;
            worst = i;
        }
    }
    std::string label;
    ConfigKey key_j;
    if (worst >= 0) {
        label = constraint_label(*a, worst, "capacitor-loop", "inductor cut-set", "constraint");
        key_j = a->key;
    }
    double e_res = 0.0;
    for (int it = 0; it < 40; ++it) {
        constraint_residual(*a, run.z.data(), v);
        e_res += 0.5 * dot_n(static_cast<int32_t>(v.size()), v.data(), v.data());
        project_state(run, *a, false);
        ConfigKey key = run.resolve(run.key, decision);
        if (key == run.key) break;
        run.key = std::move(key);
        a = run.configuration(run.key);
        if (!a->cons.any()) break;
    }
    if (worst >= 0) {
        double e_vf = 0.0;
        try {
            e_vf = threshold_jump_loss(net, key_j, x_b.data(), run.z.data());
        } catch (...) {
            e_vf = std::numeric_limits<double>::quiet_NaN();
        }
        std::string changed;
        for (int32_t j = 0; j < net.nd; ++j)
            if (key_j[net.nsw + j] != entered[net.nsw + j]) changed += (changed.empty() ? "" : ", ") + net.d_names[j];
        (changed.empty() ? run.start_projections : run.start_jumps).emplace_back(changed.empty() ? label : changed, e_res);
        run.start_energy.push_back({changed.empty() ? label : changed, e_res, e_vf, e_res + e_vf});
    }
}

void consistent_start(Run& run, bool exact, const ConfigKey* entered, const Bracket& bracket) {
    const RunContext& context = run.context;
    const Decision decision{.jump = true, .exact = exact, .bracket = bracket};
    const ConfigKey from = entered ? *entered : run.key;
    if (!entered) run.key = run.resolve(run.key, decision);
    const auto a = run.configuration(run.key);
    if (a->cons.any()) project_start(run, a, from, decision);
    context.scales.update(context.net, run.z.data());
    if (!run.start_jumps.empty()) ++context.stats.start_jumps;
    run.key_start = run.key;
    const std::vector<double> given = std::exchange(run.z_start, run.z);
    run.increments.assign(run.z.size(), 0.0);
    if (!run.discrete()) return;
    for (int32_t q : run.discrete()->reg_index) {
        run.z_start[q] = given[q];
        run.written(q);
    }
}

} // namespace pwlsim
