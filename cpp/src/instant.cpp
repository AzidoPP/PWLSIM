// An instant of a run (python: pwlsim.instant); see instant.hpp
#include "pwlsim/run.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/lcp.hpp"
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

std::string constraint_label(const Alg& a, int32_t i, const char* loop, const char* cut, const char* other) {
    std::ostringstream os;
    os << (a.cons.kinds[i] == 0 ? loop : a.cons.kinds[i] == 1 ? cut : other) << " [";
    for (size_t k = 0; k < a.cons.names[i].size(); ++k) os << (k ? ", '" : "'") << a.cons.names[i][k] << "'";
    os << "]";
    return os.str();
}

void project_state(Run& run, const Alg& a, bool strict, const Allowance& allowance) {
    if (!a.cons.any()) return;
    const int32_t n = run.context.net.n, r = a.cons.x.rows;
    std::vector<double> v;
    if (strict) {
        std::vector<double> allowed, scale;
        if (run.context.refused_constraints(a, run.z.data(), allowance, v, allowed, scale)) {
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
    if (std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; })) {
        const std::vector<double> move = constraint_correction(a, run.z.data(), std::move(v));
        for (int32_t i = 0; i < n; ++i) {
            run.z[i] += move[i];
            if (!run.increments.empty()) run.increments[i] += move[i];
        }
    }
    if (run.jac && run.Jz.cols > 0 && n > 0) {
        const auto& bl = BlasLapack::instance();
        const int32_t jcols = run.Jz.cols;
        Matrix cxJ(r, jcols, 0.0);
        bl.gemm(false, false, r, jcols, n, 1.0, a.cons.x.ptr(), n, run.Jz.ptr(), jcols, 0.0, cxJ.ptr(), jcols);
        bl.gemm(false, false, n, jcols, r, -1.0, a.cons.P.ptr(), r, cxJ.ptr(), jcols, 1.0, run.Jz.ptr(), jcols);
    }
}

// the state arrives on the manifold of configuration a, just propagated, to the rounding of one step: that is checked, not
// repaired; the strict projection onto the constraints of configuration an follows (python: instant.enter_constraints)
static void enter_constraints(Run& run, const Alg& a, const Alg& an, const Allowance& allowance) {
    if (!an.cons.any()) return;
    run.context.check_arrival(a, run.z.data());
    project_state(run, an, true, allowance);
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

void append_column(Matrix& J, const std::vector<double>& column) {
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

void suppress_fired(std::unordered_set<EventId, EventIdHash>& suppress, const std::vector<EventId>& fired,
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
// propagation); a comparator without delay takes the level now, a delayed one gets its write scheduled (unless
// pending); returns the event ids of the triggers that act (python: instant.reread_comparators)
static std::vector<EventId> reread_comparators(const RunContext& context, const GuardReading& reading,
                                               const std::vector<int32_t>& gv0, const std::vector<int32_t>& held0,
                                               std::vector<int32_t>& gv, double t, Schedule& schedule,
                                               const std::vector<double>* delay_grad) {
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
            gv[bit] = nv[bit];
        }
        out.push_back(fid);
    }
    return out;
}

void correct_comparators(Run& run, ConfigKey& key, const double* z, std::vector<int32_t>& gv) {
    const auto a = run.configuration(key);
    run.ws.instant.read(*a, z, run.context.viq());
    const std::vector<int32_t> before = gv;
    if (!comparator_reading(run.context, run.ws.instant, gv, &run.schedule)) return;
    run.logic.settle(run.t, before, gv, run.fixed_gradient());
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

Settled settle_sensed_gates(
    Run& run, const std::shared_ptr<const Alg>& before_in, const ConfigKey& key_in, std::vector<int32_t>& gv,
    std::vector<uint8_t> armed, Schedule& schedule, LogicHook* logic, const std::vector<double>* delay_grad_or_null,
    const Allowance& allowance, const double* z_left_or_null, const std::vector<int32_t>* gv_left,
    const std::vector<int32_t>* gv_start) {
    const RunContext& context = run.context;
    const std::vector<TriggerDef>& triggers = context.triggers;
    const double* viq = context.viq();
    const double* z = run.z.data();
    const double t = run.t;
    GuardReading& reading = run.ws.instant;

    std::vector<EventId> fired;
    std::shared_ptr<const Alg> before = before_in;
    ConfigKey key = key_in;
    // the state the instant started from (python: key0, gv0; gv_start: the bits before the instant)
    const ConfigKey key0 = before_in->key;
    const std::vector<int32_t> gv0 = gv_start ? *gv_start : (gv_left ? *gv_left : gv);
    const bool history = !armed.empty();
    const Decision decision{.allowance = allowance};

    const bool jumped = (z_left_or_null != nullptr);
    const bool bits_in = gv_left != nullptr && *gv_left != gv;
    if (triggers.empty() || (key == before->key && !jumped)) {
        if (bits_in && logic) {
            // no guard to judge: the logic network acts on the scheduled bit changes of the instant
            std::vector<int32_t> gv_before = gv;
            logic->settle(t, *gv_left, gv, delay_grad_or_null);
            if (gv != gv_before) key = context.resolve(z, context.scheduled_key(key, gv), decision);
        }
        return {key, fired, armed};
    }
    const double* zl = jumped ? z_left_or_null : z;

    const int32_t N = context.net.N;
    const bool comparators = logic && !logic->d->comparators.empty();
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

    bool first = jumped;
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
                reading.read(*ak, z, viq);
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
            const std::vector<int32_t> gv_of_key = gv;   // the gates the configuration stands for
            const std::vector<int32_t> gv_before = gv_left ? *gv_left : gv;
            gv_left = nullptr;
            reading.read(*after, z, viq);
            std::vector<uint8_t> below_a = reading.all(&GuardReading::below);
            // the triggers that fire where they are not below zero any more
            std::vector<uint8_t> waiting(left.size());
            for (size_t i = 0; i < waiting.size(); ++i) waiting[i] = (armed[i] || on_zero[i]) && left[i];
            std::vector<uint8_t> following = still_armed(*before, waiting, reading, below_a);

            for (size_t i = 0; i < before->ev_id.size(); ++i) {
                const EventId& ev = before->ev_id[i];
                if (ev.kind != EV_TRIG || !waiting[i] || below_a[after->ev_row.at(ev)]) continue;
                const auto& trg = triggers[ev.el];
                fired.push_back(ev);
                if (trg.delay > 0.0 || gv[trg.gate] != trg.value) rounds.back().second.push_back(ev);
                if (trg.delay > 0.0) {
                    schedule.add(t, trg.delay, trg.gate, trg.value, own_time[i] ? nullptr : delay_grad_or_null);
                } else {
                    gv[trg.gate] = trg.value;
                }
            }
            if (logic) logic->settle(t, gv_before, gv, delay_grad_or_null);
            before = std::move(after);
            armed = std::move(following);
            left = std::move(below_a);
            on_zero.assign(left.size(), 0);
            own_time.assign(left.size(), 0);
            if (gv == gv_of_key) break;
            key = context.resolve(z, context.scheduled_key(key, gv), decision);
        }
        if (!comparators || !(jumped || !seen.empty() || key != key0)) break;
        // the comparators read their inputs in the configuration the instant settled on (event iteration on the
        // relations), and the triggers are judged across the switching it leads to; back at the state the instant started
        // from: refused (python: settle_sensed_gates)
        if (seen.empty()) {
            seen.insert({key0.vals, gv0});
            settled = fired.size();
            held0 = gv0;
            reading.read(*before_in, zl, viq);
            comparator_reading(context, reading, held0);
        }
        auto a_ = run.configuration(key);
        std::vector<int32_t> gv_b = gv;
        reading.read(*a_, z, viq);
        std::vector<EventId> changed = reread_comparators(context, reading, gv0, held0, gv, t, schedule,
                                                          delay_grad_or_null);
        if (changed.empty()) break;
        fired.insert(fired.end(), changed.begin(), changed.end());
        logic->settle(t, gv_b, gv, delay_grad_or_null);
        key = context.resolve(z, context.scheduled_key(key, gv), decision);
        if (!seen.insert({key.vals, gv}).second) {
            std::set<std::string> names;                  // of the comparators that acted since
            for (size_t i = settled; i < fired.size(); ++i) {
                if (fired[i].el >= 2 * static_cast<int32_t>(logic->d->comparators.size())) continue;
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
        if (row == at_end->ev_row.end() || !(dot_n(N, at_end->CevM.row(row->second), z) > 0.0)) continue;
        const auto [value, tolerance] = read_guard(*at_end, row->second, z, viq);
        if (!(std::abs(value) <= tolerance)) continue;
        const auto partner = trigger_partner(*at_end, f, z, viq, triggers);
        if (partner && std::find(fired.begin(), fired.end(), *partner) != fired.end())
            armed[static_cast<size_t>(row->second)] = 1;
    }
    return {key, fired, armed};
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

static std::vector<TransitionStep> write_steps(const std::vector<PendingAction>& writes) {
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

// the time gradient of an instant whose writes have the steps `steps`: that of the only step, that of a fixed time without any,
// null where there are several or it is not known
static const std::vector<double>* instant_gradient(const Run& run, const std::vector<TransitionStep>& steps) {
    if (steps.empty()) return run.fixed_gradient();
    return steps.size() == 1 && steps[0].has_grad ? &steps[0].grad : nullptr;
}

// a jump of the state together with gate writes of different time gradients has no sensitivity (python:
// instant.mark_jump_times)
static void mark_jump_times(Run& run, const std::vector<TransitionStep>& steps) {
    if (run.jac && steps.size() > 1 &&
        std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return s.has_grad && moves_time(&s.grad); }))
        run.jacobian_bad = true;
}

static EventList event_list(const std::vector<EventId>& fired) {
    EventList out;
    for (const auto& e : fired) out.emplace_back(e.kind, e.el);
    return out;
}

// what the orders of a simultaneous transition say of its sensitivity: they agree, they disagree (the realized order), or
// some order is not represented
enum class Composition { Smooth, OneSided, Undefined };

// where a simultaneous transition starts
struct TransitionStart {
    const ConfigKey& key;
    const std::vector<int32_t>& gv;
    const std::vector<uint8_t>& armed;
};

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
                                const ConfigKey& target, const Allowance& allowance) {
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
    const ConfigKey key = run.resolve(context.scheduled_key(candidate, gv), {.allowance = allowance});
    Schedule trial;
    Settled settled = settle_sensed_gates(run, from.alg, key, gv, from.armed, trial, nullptr, nullptr, allowance);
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

// the sensitivity of simultaneous changes at one instant (state fixed), out of configuration a: every order of the steps,
// given in the realized order, is composed over the subsets of steps (python: instant.compose_simultaneous)
static std::pair<Matrix, Composition> compose_simultaneous(
    Run& run, const std::shared_ptr<const Alg>& a, const std::vector<TransitionStep>& steps, const TransitionStart& start,
    const ConfigKey& target, const Allowance& allowance) {
    const Matrix& Jz = run.Jz;
    const int32_t count = static_cast<int32_t>(steps.size());
    if (count > SIMULTANEOUS_STEP_LIMIT) return {Jz, Composition::Undefined};
    const uint32_t full = (1u << count) - 1u;

    Matrix absJz(Jz.rows, Jz.cols);
    for (size_t i = 0; i < Jz.size(); ++i) absJz.data[i] = std::abs(Jz.data[i]);

    std::unordered_map<uint32_t, PassedSteps> reached;
    reached.emplace(0u, PassedSteps{start.key, start.gv, start.armed, a, Jz, std::move(absJz)});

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
                PassedSteps to = advance_step(run, *a, steps[s], from, target, allowance);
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
// A jump of the inputs
// ============================================================================

// the configuration from key at a scheduled instant, on the unrounded state pair where the state was not moved since (null: none):
// the current of a conducting pair of finite resistance, read from the state through its conductance, is decided on it.  A
// blocking pair's voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a
// constraint projected in binary64: both keep the banded verdicts of the binary64 state (python: instant.unrounded_decision)
static ConfigKey resolve_unrounded(const Run& run, const ConfigKey& key, const PairState* pair, Decision decision) {
    const CompiledNet& net = run.context.net;
    std::vector<int32_t> banded;
    if (pair && !pair->empty() && pair->hi == run.z) {
        for (int32_t j = 0; j < net.nd; ++j)
            if (!run.key[net.nsw + j] || !net.d_ni[j]) banded.push_back(j);
        decision.precise_z = pair;
        decision.banded_pairs = &banded;
    }
    return run.resolve(key, decision);
}

std::vector<uint8_t> input_jump(Run& run, const std::shared_ptr<const Alg>& a, const std::vector<double>& z_left,
                                std::vector<uint8_t> armed, const Saltation* saltation, const std::vector<double>* gradient,
                                RecorderSink* rec, bool record_jump, const std::vector<int32_t>* gv_left,
                                const PairState* pair) {
    const Allowance allowance{a->cons.rounding};
    if (run.jac && saltation) append_column(run.Jz, saltation->before);
    const std::vector<int32_t> gv_old = gv_left ? *gv_left : run.gv;
    report_source_jump(run, *a);
    project_state(run, *a, false);
    // a source step is an impulsive input: the solver decides the configuration including the jumps it
    // needs, and the jump into the new configuration is reported like the projection of the current one
    ConfigKey key_new = resolve_unrounded(run, run.scheduled_key(run.key), pair, {.jump = true, .allowance = allowance});
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, std::move(armed), run.schedule, run.logic_hook(), gradient,
                                          allowance, z_left.data(), gv_left);
    key_new = std::move(settled.key);
    const auto an = run.configuration(key_new);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (key_new != run.key) {
        report_source_jump(run, *an);
        project_state(run, *an, false);
    }
    if (run.jac && saltation) close_saltation(run, *an, saltation->gradient);
    if (rec && (key_new != run.key || !settled.fired.empty() || run.gv != gv_old || record_jump))
        rec->on_event(run.t, true, a, run.key, key_new, run.z.data(), gv_old.data(), run.gv.data(), event_list(settled.fired));
    run.key = std::move(key_new);
    return std::move(settled.armed);
}

std::vector<uint8_t> flush(Run& run, const std::vector<double>* gradient, std::vector<uint8_t> armed, RecorderSink* rec) {
    while (!run.logic.clocked.empty()) {
        const std::vector<int32_t> blocks = std::exchange(run.logic.clocked, {});
        const auto a = run.configuration(run.key);
        const bool timed = run.jac && moves_time(gradient);
        const std::vector<double> z_left = run.z;
        std::vector<std::vector<double>> vectors;
        if (timed) vectors.push_back(run.flow(*a));
        run.write_registers(blocks, *a, vectors);
        std::optional<Saltation> saltation;
        if (timed) saltation = Saltation{std::move(vectors[0]), *gradient};
        armed = input_jump(run, a, z_left, std::move(armed), saltation ? &*saltation : nullptr, gradient, rec, true);
        run.context.scales.update(run.context.net, run.z.data());
    }
    return armed;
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

struct CrossingGroup {
    std::vector<double> timing;          // the time gradient of the crossings
    std::vector<int32_t> members;        // the guards
};

// the crossings of one time are one group; a fixed time has the gradient zero.  Two times are one where their gradients agree
// to sqrt(eps), or differ by a shift that, for a change of the start state by its scale (of a pending time by its own shift),
// moves the states at their largest rates by less than their rounding (python: instant.join_equal_times)
static std::vector<CrossingGroup> join_equal_times(std::vector<CrossingGroup> groups, const std::vector<double>& f_old,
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
    std::vector<CrossingGroup> joined;
    for (auto& g : groups) {
        if (nothing(g.timing)) std::fill(g.timing.begin(), g.timing.end(), 0.0);
        const auto to = std::find_if(joined.begin(), joined.end(), [&](const CrossingGroup& other) {
            std::vector<double> shift(g.timing.size());
            for (size_t c = 0; c < shift.size(); ++c) {
                const double d = g.timing[c] - other.timing[c];
                const double size = std::max(std::abs(g.timing[c]), std::abs(other.timing[c]));
                shift[c] = std::abs(d) <= std::sqrt(MACHINE_EPSILON) * size ? 0.0 : d;
            }
            return nothing(shift);
        });
        if (to == joined.end()) joined.push_back(std::move(g));
        else to->members.insert(to->members.end(), g.members.begin(), g.members.end());
    }
    return joined;
}

std::optional<std::vector<double>> event_time_gradient(const Run& run, const Alg& a, const EventCrossing& ev,
                                                       const std::vector<int32_t>& rows) {
    if (!run.jac) return std::nullopt;
    return crossing_time_gradient(a.Cev.row(timing_guards(a, ev, rows, run.z.data()).front()), run.flow(a), run.Jz);
}

Settled project_event_transition(Run& run, const std::shared_ptr<const Alg>& a, const IntervalResult& end,
                                 const std::vector<int32_t>& rows, const ConfigKey& newkey, const std::vector<int32_t>& gv_old,
                                 const std::vector<PendingAction>& writes, const std::vector<double>* gradient) {
    const EventCrossing& ev = end.ev;
    const std::vector<double> z = run.z;                         // of the event: the right end of the bracket
    const Allowance allowance{a->cons.rounding, ev.zlo.data(), z.data()};
    ConfigKey key_new;
    {
        timers::Scoped tm_rs(timers::EV_RESOLVE);
        Decision decision{.allowance = allowance};
        std::vector<int32_t> root_diodes;
        if (!end.pair.empty()) {
            for (int32_t row : rows)
                if (a->ev_kind[row] == EV_DON || a->ev_kind[row] == EV_DOFF) root_diodes.push_back(a->ev_el[row]);
            decision.precise_z = &end.pair;
            decision.precise_crossing = true;
            decision.root_diodes = &root_diodes;
            if (rows.size() == 1 && rows.front() == ev.bracketed_guard && root_diodes.size() == 1)
                decision.contact_key = &a->key;
        } else if (!ev.field_z.empty()) {
            // the Lie fields of the crossing's stiff candidates on the pair state of the crossing
            decision.field_z = &ev.field_z;
        }
        key_new = run.resolve(run.scheduled_key(newkey), decision);
    }
    // functions that cross at this event are actions of the event, not jumps of a sensed value
    std::vector<uint8_t> armed(ev.armed.size());
    for (size_t i = 0; i < armed.size(); ++i) armed[i] = ev.armed[i] && !ev.crossed[i];
    timers::Scoped tm_se(timers::EV_SETTLE);
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, armed, run.schedule, run.logic_hook(), gradient, allowance,
                                          nullptr, nullptr, &gv_old);
    if (settled.key == run.key) return settled;
    const auto an = run.configuration(settled.key);
    if (run.jac && (!writes.empty() ||
                    !field_continuous(run.context.net.n, run.context.net.N, a->M_top, an->M_top, z.data()))) {
        const std::vector<double> f_old = run.flow(*a), f_new = run.flow(*an);
        std::vector<CrossingGroup> groups;                       // in the order the crossings were realized
        for (int32_t row : timing_guards(*a, ev, rows, z.data())) {
            auto timing = crossing_time_gradient(a->Cev.row(row), f_old, run.Jz);
            if (!timing) {
                run.jacobian_bad = true;
                continue;
            }
            const auto same = std::find_if(groups.begin(), groups.end(), [&](const CrossingGroup& g) {
                for (size_t c = 0; c < timing->size(); ++c) {
                    const double size = std::max(std::abs((*timing)[c]), std::abs(g.timing[c]));
                    if (std::abs((*timing)[c] - g.timing[c]) > std::sqrt(MACHINE_EPSILON) * size) return false;
                }
                return true;
            });
            if (same == groups.end()) groups.push_back({std::move(*timing), {row}});
            else same->members.push_back(row);
        }
        bool all_fixed = false;
        if (!writes.empty() || groups.size() > 1) {
            std::vector<double> scale;
            run.context.scales.state_scale_vector(run.context.net, scale);
            groups = join_equal_times(std::move(groups), f_old, f_new, scale);
            all_fixed = std::none_of(groups.begin(), groups.end(), [](const CrossingGroup& g) { return moves_time(&g.timing); }) &&
                        std::all_of(writes.begin(), writes.end(),
                                    [](const PendingAction& w) { return w.has_dtdx && !moves_time(&w.dtdx); });
        }
        if (all_fixed) {
            // everything at one fixed time: the sensitivity does not change
        } else if (!writes.empty() || groups.size() > 1) {
            std::vector<TransitionStep> steps;
            for (auto& g : groups) steps.push_back({.is_guard = true, .rows = std::move(g.members)});
            for (auto& step : write_steps(writes)) steps.push_back(std::move(step));
            if (std::any_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return !s.is_guard && !s.has_grad; }))
                run.jacobian_bad = true;                         // a write without a time gradient
            else if (steps.size() == 1)
                apply_saltation(run.Jz, f_old, f_new, steps[0].grad);
            else
                record_composition(run, compose_simultaneous(run, a, steps, {run.key, gv_old, armed}, settled.key, allowance));
        } else if (!groups.empty()) {
            apply_saltation(run.Jz, f_old, f_new, groups[0].timing);
        }
    }
    enter_constraints(run, *a, *an, allowance);
    return settled;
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

void section_instant(Run& run, const Alg& a) {
    project_section_crossing(run, a, run.section_hit->first);
    const TriggerDef& trigger = run.context.triggers[run.section_hit->second];
    if (trigger.delay > 0.0) return;
    const std::vector<int32_t> before = run.gv;
    run.gv[trigger.gate] = trigger.value;
    if (!run.logic.d) return;
    run.logic.settle(run.t, before, run.gv, run.fixed_gradient());
    flush(run, nullptr, {}, run.rec);
}

// ============================================================================
// A scheduled instant
// ============================================================================

bool instant_jumps(const Run& run, double t) {
    if (run.schedule.has_source && run.schedule.source.jump_due(t)) return true;
    const DiscreteNet* disc = run.discrete();
    if (!disc || disc->blocks.empty()) return false;
    std::vector<int32_t> clocked;
    disc->clocked_blocks(run.gv, run.schedule.preview_gates(t, run.gv), clocked);
    return !clocked.empty();
}

InstantOutcome apply_instant(Run& run, const std::shared_ptr<const Alg>& a, IntervalResult& end) {
    const RunContext& context = run.context;
    std::vector<double> z_left;                     // the state before a jump
    bool jump = false;
    if (run.schedule.source_due(run.t)) {
        z_left = run.z;
        std::vector<double> z = run.z;
        jump = run.schedule.source.apply(run.t, z.data());
        set_generators(run, z, {&end.pair});
    }
    const std::vector<int32_t> gv_old = run.gv;
    const std::vector<PendingAction> writes = collect_due_gates(run);
    const bool bits = run.gv != gv_old;
    std::vector<TransitionStep> steps;
    std::vector<int32_t> clocked;
    if (bits) {
        steps = write_steps(effective_writes(writes, gv_old));
        if (run.discrete()) run.discrete()->clocked_blocks(gv_old, run.gv, clocked);
    }
    InstantOutcome out;
    const std::vector<double>* gradient = instant_gradient(run, steps);
    if (gradient) out.gradient = *gradient;
    std::optional<Saltation> saltation;             // of a jump at a time that moves
    if (run.jac && moves_time(gradient)) saltation.emplace(std::vector<double>(), *gradient);
    if (!clocked.empty()) {
        if (run.jac && !gradient) run.jacobian_bad = true;   // registers written without one time gradient
        if (z_left.empty()) z_left = run.z;
        std::vector<std::vector<double>> vectors;
        if (saltation) vectors.push_back(run.flow(*a));
        run.write_registers(clocked, *a, vectors);
        if (saltation) saltation->before = std::move(vectors[0]);
        jump = true;
    }
    if (jump) {
        if (saltation && clocked.empty()) saltation->before = run.flow(*a);
        mark_jump_times(run, steps);
        out.armed = input_jump(run, a, z_left, std::move(end.armed), saltation ? &*saltation : nullptr, gradient, run.rec,
                               !clocked.empty(), bits ? &gv_old : nullptr, &end.pair);
        run.logic.written(clocked);
        context.scales.update(context.net, run.z.data());
        return out;
    }
    if (!bits) {
        out.armed = std::move(end.armed);
        out.same_flow = true;
        return out;
    }
    if (run.logic.d) run.logic.settle(run.t, gv_old, run.gv, gradient);
    const Allowance allowance{a->cons.rounding};
    ConfigKey key_new;
    try {
        key_new = resolve_unrounded(run, run.scheduled_key(run.key), &end.pair, {.allowance = allowance});
    } catch (const PwlException& e) {
        // the configuration the edges of this instant need is singular: the message names the instant
        if (e.info.status != PWL_ERR_SINGULAR) throw;
        throw PwlException(PWL_ERR_SINGULAR, e.info.message + " (at the gate edges at t = " + pyfmt::g(run.t, 12) + ")");
    }
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, end.armed, run.schedule, run.logic_hook(), gradient,
                                          allowance, nullptr, nullptr, &gv_old);
    const auto an = run.configuration(settled.key);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (settled.key != run.key) {
        if (run.jac && std::all_of(steps.begin(), steps.end(), [](const TransitionStep& s) { return s.has_grad; })) {
            if (steps.size() > 1)
                record_composition(run, compose_simultaneous(run, a, steps, {run.key, gv_old, end.armed}, settled.key, allowance));
            else if (saltation)
                apply_saltation(run.Jz, run.flow(*a), run.flow(*an), *gradient);
        }
        enter_constraints(run, *a, *an, allowance);
    }
    if (run.rec)
        run.rec->on_event(run.t, true, a, run.key, settled.key, run.z.data(), gv_old.data(), run.gv.data(),
                          event_list(settled.fired));
    run.key = std::move(settled.key);
    out.armed = std::move(settled.armed);
    return out;
}

// ============================================================================
// The start of a continued run
// ============================================================================

std::vector<double> left_sources(const Run& run) {
    const GateTiming& timing = run.context.timing;
    std::vector<double> left;
    if (timing.sources && timing.sources->any_active()) {
        left = run.z;
        timing.sources->left_into(left.data(), run.t, timing.tolerance, BOUNDARY_RTOL * timing.period);
        if (left == run.z) left.clear();
    }
    return left;
}

StartInstant::StartInstant(Run& run, const ConfigKey& key0) {
    const RunContext& context = run.context;
    const DiscreteNet* disc = run.discrete();
    const std::vector<int32_t> given = run.gv;
    const size_t ngates = given.size();
    z_given = run.z;
    z = left_sources(run);
    const bool source = !z.empty();
    if (!source) z = run.z;
    gv = given;
    std::vector<uint8_t> scheduled(ngates, 0), stands(ngates, 0);
    if (disc) {
        for (const auto& c : disc->clocks) stands[c.bit] = 1;
        for (const auto& node : disc->nodes)
            for (int32_t bit : node.outs) stands[bit] = 1;
        for (int32_t bit : disc->comparators) stands[bit] = 1;
    }
    for (const auto& [gate, value] : context.timing.edges_at(run.t)) {
        gv[gate] = 1 - value;
        scheduled[gate] = 1;
        stands[gate] = 0;
    }
    for (int32_t j = context.net.nsw - 1; j >= 0; --j)               // of several switches of a gate the first one counts
        if (!stands[context.net.sw_gate[j]]) gv[context.net.sw_gate[j]] = key0[j];
    for (size_t i = 0; i < ngates; ++i)
        if (gv[i] != given[i]) scheduled[i] = 1;
    // the configuration with the switches at the gates of the left limit: key where they stand there, otherwise its
    // diodes and modes are resolved for them
    auto standing = [&](const ConfigKey& from) {
        ConfigKey forced = context.scheduled_key(from, gv);
        return forced == from ? forced : context.resolve(z.data(), forced, {.jump = true});
    };
    key = standing(key0);
    if (disc && !disc->comparators.empty()) {
        ConfigKey corrected = key;
        correct_comparators(run, corrected, z.data(), gv);
        key = standing(key);
    }
    run.gv = gv;
    std::vector<PendingAction> writes;
    for (size_t i = 0; i < ngates; ++i)
        if (scheduled[i]) {
            run.gv[i] = given[i];
            writes.push_back({run.t, static_cast<int32_t>(i), given[i], run.jac, run.fixed});
        }
    run.schedule.take_actions(run.t, run.gv, writes);
    bits = run.gv != gv;
    if (bits) steps = write_steps(effective_writes(writes, gv));
    timed = run.jac && moves_time(gradient(run));
    if (disc && bits) disc->clocked_blocks(gv, run.gv, clocked);
    jump = source || !clocked.empty();
}

const std::vector<double>* StartInstant::gradient(const Run& run) const {
    return instant_gradient(run, steps);
}

const std::shared_ptr<const Alg>& StartInstant::configuration(const Run& run) {
    if (!a) a = run.configuration(key);
    return a;
}

std::vector<uint8_t> start_transition(Run& run, StartInstant& start, RecorderSink* rec) {
    const auto a = start.configuration(run);
    const std::vector<double>* gradient = start.gradient(run);
    const Allowance allowance{a->cons.rounding};
    ConfigKey key_new = run.key;
    if (!start.clocked.empty()) {
        std::vector<double> written = start.z_given;
        std::vector<std::vector<double>> vectors;
        run.discrete()->write(start.clocked, *a, written, run.jac ? &start.Jz_given : nullptr, vectors, &run.register_rounding);
        for (int32_t q : run.discrete()->reg_index) {
            run.z[q] = written[q];
            run.written(q);
            if (run.jac) std::copy_n(start.Jz_given.row(q), run.Jz.cols, run.Jz.row(q));
        }
        if (run.jac && !gradient) run.jacobian_bad = true;   // registers written without one time gradient
        key_new = run.resolve(run.scheduled_key(run.key), {.jump = true, .allowance = allowance});
    }
    if (start.jump) mark_jump_times(run, start.steps);
    const bool moved = start.jump || !run.start_jumps.empty() || !run.start_projections.empty();
    Settled settled = settle_sensed_gates(run, a, key_new, run.gv, {}, run.schedule, run.logic_hook(), gradient, allowance,
                                          moved ? start.z.data() : nullptr, start.jump && start.bits ? &start.gv : nullptr);
    key_new = std::move(settled.key);
    const auto an = run.configuration(key_new);
    suppress_fired(run.suppress, settled.fired, settled.armed, *an);
    if (run.jac && !start.jump && start.steps.size() > 1 && key_new != start.key)
        record_composition(run, compose_simultaneous(run, a, start.steps, {start.key, start.gv, {}}, key_new, allowance));
    if (key_new != run.key || !start.clocked.empty()) {
        if (start.jump) report_source_jump(run, *an);
        project_state(run, *an, !start.jump, allowance);
    }
    if (start.timed) close_saltation(run, *an, *gradient);
    run.logic.written(start.clocked);
    if (start.jump) run.context.scales.update(run.context.net, run.z.data());
    run.key = std::move(key_new);
    if (rec && (start.bits || run.key != start.key || !settled.fired.empty() || run.gv != start.gv))
        rec->on_event(run.t, true, a, start.key, run.key, run.z.data(), start.gv.data(), run.gv.data(), event_list(settled.fired));
    return std::move(settled.armed);
}

} // namespace pwlsim
