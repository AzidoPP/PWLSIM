// Sliding in a run; see sliding_watch.hpp
#include "pwlsim/run.hpp"
#include "pwlsim/pyfmt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <sstream>
#include <tuple>

namespace pwlsim {

std::vector<double> SlidingWatch::scale(const RunContext& context) {
    std::vector<double> out;
    context.scales.state_scale_vector(context.net, out);
    for (size_t i = 0; i < out.size(); ++i)
        if (context.net.x_kind_code[i] == 6) out[i] = 0.0;
    return out;
}

bool SlidingWatch::still(const SlidingStep& s0, const SlidingStep& s1, const std::vector<double>& scale) {
    const int32_t n = static_cast<int32_t>(scale.size());
    for (int32_t i = 0; i < n; ++i) {
        const double sc = scale[i];
        if (sc > 0.0 && std::abs(s1.z[i] - s0.z[i]) / sc > SLIDING_STATE_FRACTION) return false;
    }
    // the ends agree; the dwell between the firings must be short as well: the state's rate times the dwell is
    // within the same fraction (a periodic orbit touching the threshold once per period returns to the same
    // state after a whole period)
    const double dwell = s1.t - s0.t;
    for (int32_t i = 0; i < n && i < static_cast<int32_t>(s1.rate.size()); ++i)
        if (scale[i] > 0.0 && std::abs(s1.rate[static_cast<size_t>(i)]) * dwell / scale[i] > SLIDING_STATE_FRACTION)
            return false;
    return true;
}

void SlidingWatch::push(const std::shared_ptr<SlidingStep>& st, const Alg& a, const std::vector<double>& scale) {
    if (last && last_pseudo && st->t - last->t <= context.timing.tolerance) {
        st->rate = last->rate;
    } else {
        st->rate = flow_rate(a, st->z.data());
    }
    if (!st->has_id || (last && (st->key_before != last->key_after || st->gv_before != last->gv))) {
        reset();
        if (!st->has_id) return;
    }
    const auto found = a.ev_row.count(st->id)
                           ? trigger_partner(a, st->id, st->z.data(), context.viq(), context.triggers) : std::nullopt;
    if (!found) {
        reset();
        return;
    }
    const EventId partner = *found;
    st->set_flip();
    int32_t gi = -1;
    for (size_t i = 0; i < groups.size(); ++i)
        if (groups[i].has(st->id) && groups[i].has(partner)) gi = static_cast<int32_t>(i);
    st->group = gi;
    last = st;
    last_pseudo = false;
    if (gi >= 0) {
        SlidingGroup& g = groups[gi];
        const SlidingStep& pv = *g.alt.back();
        if (!(pv.id == st->id) && !st->flip.empty() && st->flip == pv.flip.reversed()) {
            g.count = still(pv, *st, scale) ? g.count + 1 : 0;
            g.alt.push_back(st);
            if (static_cast<int32_t>(g.alt.size()) > SLIDING_ALTERNATIONS + 2) g.alt.erase(g.alt.begin());
        } else {
            g.count = 0;
            g.alt.assign(1, st);
        }
    } else {
        SlidingGroup g;
        g.a = st->id;
        g.b = partner;
        g.alt.push_back(st);
        groups.push_back(std::move(g));
        gi = static_cast<int32_t>(groups.size()) - 1;
        st->group = gi;
    }
    if (groups[gi].count >= SLIDING_ALTERNATIONS) {
        std::ostringstream os;
        os << "sliding at t = " << pyfmt::g(st->t, 12) << " s: the triggers " << pair_names(groups[gi])
           << " fire in alternation " << groups[gi].count
           << " times while no state moves by more than " << pyfmt::g(SLIDING_STATE_FRACTION)
           << " of its scale -- a zero-hysteresis comparator whose action reverses its own input at the "
           << "threshold, and no sliding segment can be formed: " << reason;
        throw PwlException(PWL_ERR_CHATTERING, os.str());
    }
}

bool SlidingWatch::on_surface(const SlidingGroup& g, const Alg& a, const double* z, const double* viq) {
    for (const EventId& e : {g.a, g.b}) {
        const auto row = a.ev_row.find(e);
        if (row == a.ev_row.end()) return false;
        const auto [value, tol] = read_guard(a, row->second, z, viq);
        if (!(std::abs(value) <= 1.5 * UNARMED_THRESHOLD_FACTOR * tol)) return false;
    }
    return true;
}

std::string SlidingWatch::pair_names(const SlidingGroup& g) const {
    const std::string &x = name(g.a), &y = name(g.b);
    return std::min(x, y) + " and " + std::max(x, y);
}

void SlidingWatch::instant(double t, const std::vector<double>& z, const Alg& a, const double* viq) {
    std::vector<SlidingGroup> held;
    for (auto& g : groups) {
        if (!g.alt.back()->carried || g.alt.back()->t != t || !on_surface(g, a, z.data(), viq)) continue;
        auto st = std::make_shared<SlidingStep>(*g.alt.back());
        st->z = z;
        st->group = static_cast<int32_t>(held.size());
        g.count = 0;
        g.alt.assign(1, st);
        held.push_back(std::move(g));
    }
    groups = std::move(held);
    if (groups.empty()) last.reset();
}

std::vector<SlidingWatch::Surface> SlidingWatch::surfaces(const std::vector<double>& scale) const {
    std::vector<Surface> out;
    std::vector<int32_t> order{last->group};
    for (int32_t i = 0; i < static_cast<int32_t>(groups.size()); ++i)
        if (i != last->group) order.push_back(i);
    for (int32_t gi : order) {
        const SlidingGroup& g = groups[gi];
        const auto& alt = g.alt;
        if (gi != last->group && !(alt.back() == last || still(*alt.back(), *last, scale))) continue;
        const size_t run_n = static_cast<size_t>(g.count) + 1;
        const size_t r0 = alt.size() - std::min(run_n, alt.size());
        std::shared_ptr<SlidingStep> entry = alt[r0];
        if (r0 >= 1 && alt.size() - r0 >= 2) {
            const auto& s0 = alt[r0 - 1];
            if ((alt[r0]->t - s0->t) <= SLIDING_FIRST_DWELLS * std::max(alt[r0 + 1]->t - alt[r0]->t, 0.0))
                entry = s0;
        }
        out.push_back({g, alt.back(), entry});
    }
    return out;
}

std::vector<std::pair<SlidingGroup, double>> SlidingWatch::held(double t, double width) const {
    std::vector<std::pair<SlidingGroup, double>> out;
    for (const auto& g : groups)
        if (g.alt.back()->carried && t - g.alt.back()->t <= width) out.push_back({g, g.alt.back()->since});
    return out;
}

void SlidingWatch::carry(const std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>>& keep,
       const std::vector<SlidingGroup>& pairs, double t, const std::vector<double>& z,
       const std::vector<double>& rate, const ConfigKey& key, const std::vector<int32_t>& gv) {
    std::vector<SlidingGroup> others;
    for (auto& g : groups) {
        const bool own = std::any_of(pairs.begin(), pairs.end(), [&](const SlidingGroup& p) { return p.has(g.a); });
        if (!own && !g.alt.back()->carried) others.push_back(std::move(g));
    }
    reset();
    for (auto& g : others) {
        for (auto& st : g.alt) st->group = static_cast<int32_t>(groups.size());
        groups.push_back(std::move(g));
    }
    for (const auto& kv : keep) {
        auto st = std::make_shared<SlidingStep>(*kv.second);
        st->z = z;
        st->t = t;
        st->rate = rate;
        st->has_J = false;
        st->Jz = Matrix();
        st->carried = true;
        SlidingGroup g = kv.first;
        g.count = 0;
        g.alt.assign(1, st);
        st->group = static_cast<int32_t>(groups.size());
        groups.push_back(std::move(g));
    }
    auto ps = std::make_shared<SlidingStep>();
    ps->key_after = key;
    ps->gv = gv;
    ps->t = t;
    ps->rate = rate;
    last = ps;
    last_pseudo = true;
}

std::optional<EventId> one_crossing(const Alg& a, const std::vector<int32_t>& rows, const double* z,
                                           const double* viq) {
    int32_t first = -1;
    for (int32_t i : rows) {
        if (a.ev_kind[i] != EV_TRIG) return std::nullopt;
        if (first < 0 || a.ev_id[static_cast<size_t>(i)].el < a.ev_id[static_cast<size_t>(first)].el) first = i;
    }
    if (first < 0) return std::nullopt;
    if (rows.size() > 1) {
        const int32_t N = a.Cev.cols;
        const double band = UNARMED_THRESHOLD_FACTOR * read_guard(a, first, z, viq).second;
        const double* c = a.Cev.row(first);
        for (int32_t i : rows) {
            const double* o = a.Cev.row(i);
            double distance = 0.0;
            for (int32_t j = 0; j < N; ++j) {
                if (o[j] == c[j]) continue;
                if (j < a.M_top.rows)
                    for (int32_t q = 0; q < a.M_top.cols; ++q)
                        if (a.M_top(j, q) != 0.0) return std::nullopt;       // the functions differ in a state
                distance += std::abs(o[j] - c[j]) * std::abs(z[j]);
            }
            if (!(distance <= band)) return std::nullopt;
        }
    }
    return a.ev_id[static_cast<size_t>(first)];
}

// ============================================================================
// Sliding segments
// ============================================================================
// the sensitivity where a segment ends at the zero of the guard `row`, as the run goes on from it in configuration a, one
// side of the switching: the motion changes there from the mean motion (rate) to the field of a, at a time with the
// gradient (row Jz) / (row rate) = (row J') / (row M_a z).  The crossing of the guard, taken with the field of a, and
// every time gradient read from it are then those of the mean motion
static void leave_mean_motion(Run& run, const Alg& a, const std::vector<double>& rate, const double* z,
                       const std::vector<double>& row) {
    if (const auto gradient = crossing_time_gradient(row.data(), rate, run.Jz))
        apply_saltation(run.Jz, rate, flow_rate(a, z), *gradient);
    else
        run.jacobian_bad = true;
}

// the constraint rows of a configuration on the augmented state, each coordinate in its size
static std::vector<std::vector<double>> sized_constraints(const Alg& a, int32_t n, const std::vector<double>& size) {
    std::vector<std::vector<double>> rows;
    for (int32_t r = 0; r < a.cons.x.rows; ++r) {
        std::vector<double> row(size.size());
        for (size_t j = 0; j < size.size(); ++j) {
            const int32_t c = static_cast<int32_t>(j);
            row[j] = (c < n ? a.cons.x(r, c) : a.cons.u(r, c - n)) * size[j];
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

static double norm2(const std::vector<double>& v) {
    return std::sqrt(dot_n(static_cast<int32_t>(v.size()), v.data(), v.data()));
}

// v without its part in the span of the orthonormal rows (twice: to rounding)
static void remove_span(std::vector<double>& v, const std::vector<std::vector<double>>& span) {
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& q : span) {
            const double c = dot_n(static_cast<int32_t>(v.size()), v.data(), q.data());
            for (size_t j = 0; j < v.size(); ++j) v[j] -= c * q[j];
        }
}

// the states of the first constraint of a configuration that a switching of the surfaces moves off it at z, or an empty
// string.  The mean motion keeps the constraints that all configurations have; one that some of them lack is broken where
// a switching moves the state off it, beyond the rounding of the two matrices whose difference the move is and beyond
// SLIDING_ADDITIVE_RTOL of the difference's terms
static std::string broken_constraints(const SlidingMode& mode, const std::vector<std::shared_ptr<const Alg>>& configs,
                               const double* z, int32_t n) {
    const int32_t N = mode.N, k = mode.k;
    Matrix D(n, k, 0.0), size(n, k, 0.0), terms(n, k, 0.0);
    for (int32_t s = 0; s < k; ++s)
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < N; ++j) {
                D(i, s) += mode.dM[s](i, j) * z[j];
                size(i, s) += std::abs(mode.dM[s](i, j) * z[j]);
                terms(i, s) += (std::abs(mode.Ms[size_t(1) << s](i, j)) + std::abs(mode.Ms[0](i, j))) * std::abs(z[j]);
            }
    std::vector<double> size_z(static_cast<size_t>(N));
    for (int32_t j = 0; j < N; ++j) size_z[static_cast<size_t>(j)] = std::max(mode.scale[static_cast<size_t>(j)], std::abs(z[j]));
    std::vector<std::vector<std::vector<double>>> rows_of, spans;      // of the constraint rows; spans: orthonormal
    for (const auto& a : configs) {
        rows_of.push_back(sized_constraints(*a, n, size_z));
        spans.emplace_back();
        for (std::vector<double> v : rows_of.back()) {
            remove_span(v, spans.back());
            const double length = norm2(v);
            if (length == 0.0) continue;
            for (double& x : v) x /= length;
            spans.back().push_back(std::move(v));
        }
    }
    // whether the constraints of every other configuration contain constraint r of configuration b
    auto common = [&](size_t b, size_t r) {
        for (size_t o = 0; o < configs.size(); ++o) {
            if (o == b) continue;
            std::vector<double> v = rows_of[b][r];
            const double length = norm2(v);
            remove_span(v, spans[o]);
            if (!(norm2(v) <= SLIDING_ADDITIVE_RTOL * length)) return false;
        }
        return true;
    };
    for (size_t b = 0; b < configs.size(); ++b) {
        const auto& a = configs[b];
        for (int32_t r = 0; r < static_cast<int32_t>(rows_of[b].size()); ++r)
            for (int32_t s = 0; s < k; ++s) {
                double v = 0.0, sc = 0.0, tm = 0.0;
                for (int32_t i = 0; i < n; ++i) {
                    v += a->cons.x(r, i) * D(i, s);
                    sc += std::abs(a->cons.x(r, i)) * size(i, s);
                    tm += std::abs(a->cons.x(r, i)) * terms(i, s);
                }
                if (std::abs(v) <= SLIDING_ADDITIVE_RTOL * sc + 4.0 * N * MACHINE_EPSILON * tm)
                    continue;
                if (common(b, static_cast<size_t>(r))) break;
                std::string names;
                for (const auto& nm : a->cons.names[static_cast<size_t>(r)]) names += (names.empty() ? "" : ", ") + nm;
                return names;
            }
    }
    return {};
}

static bool earlier_id(const EventId& x, const EventId& y) {
    return std::make_tuple(x.kind, x.el, x.sign) < std::make_tuple(y.kind, y.el, y.sign);
}

// the sliding segment on the surfaces cand after the step last, or none and the reason why
static std::optional<SlidingSegment> sliding_segment(Run& run, const SlidingStep& last, const std::vector<SlidingWatch::Surface>& cand,
                                              std::string& why) {
    const CompiledNet& net = run.context.net;
    const int32_t n = net.n, N = net.N, k = static_cast<int32_t>(cand.size());
    SlidingSegment seg;
    std::set<int32_t> used_k, used_g;
    for (const auto& sf : cand) {
        const SlidingStep& st = *sf.step;
        bool coupled = false;
        for (const auto& e : st.flip.k) coupled = !used_k.insert(e[0]).second || coupled;
        for (const auto& e : st.flip.g) coupled = !used_g.insert(e[0]).second || coupled;
        if (coupled) {
            why = "the switchings of the chattering comparators change the same element or gate: the "
                  "surfaces are coupled and the field on their intersection is not determined by the "
                  "circuit";
            return std::nullopt;
        }
        // the surface's row: the pair's trigger of rising direction (sign +1; else the lower trigger index);
        // side A the one it fires from
        auto rank = [](const EventId& e) { return std::make_pair(e.sign, -e.el); };
        SurfaceSides s;
        s.pair = sf.pair;
        s.fid = rank(s.pair.a) > rank(s.pair.b) ? s.pair.a : s.pair.b;
        const bool fires = st.id == s.fid;
        for (const auto& e : st.flip.k) {
            (fires ? s.kA : s.kB).emplace_back(e[0], e[1]);
            (fires ? s.kB : s.kA).emplace_back(e[0], e[2]);
        }
        for (const auto& e : st.flip.g) {
            (fires ? s.gA : s.gB).emplace_back(e[0], e[1]);
            (fires ? s.gB : s.gA).emplace_back(e[0], e[2]);
        }
        s.entry = sf.entry;
        s.last = sf.step;
        seg.surf.push_back(std::move(s));
    }
    for (int32_t b = 0; b < (1 << k); ++b) {
        ConfigKey key = last.key_after;
        std::vector<int32_t> gv = last.gv;
        for (int32_t i = 0; i < k; ++i) {
            const SurfaceSides& s = seg.surf[i];
            const bool B = (b >> i) & 1;
            for (const auto& [position, value] : B ? s.kB : s.kA) key[static_cast<size_t>(position)] = value;
            for (const auto& [position, value] : B ? s.gB : s.gA) gv[static_cast<size_t>(position)] = value;
        }
        try {
            seg.configs.push_back(run.configuration(key));
        } catch (const PwlException& err) {
            if (err.info.status != PWL_ERR_SINGULAR) throw;
            why = "a combination of the chattering switchings has no solution (singular configuration)";
            return std::nullopt;
        }
        seg.keys.push_back(std::move(key));
        seg.gvs.push_back(std::move(gv));
    }
    // the surface: the middle of the pair's thresholds (they differ by a hysteresis below the unarmed band, or coincide)
    Matrix C(k, N, 0.0);
    for (int32_t i = 0; i < k; ++i) {
        const SurfaceSides& s = seg.surf[i];
        const Alg& first = *seg.configs[0];
        const auto r0 = first.ev_row.find(s.fid), rp = first.ev_row.find(s.pair.a == s.fid ? s.pair.b : s.pair.a);
        bool same = r0 != first.ev_row.end() && rp != first.ev_row.end();
        for (size_t b = 1; b < seg.configs.size() && same; ++b) {
            const auto rb = seg.configs[b]->ev_row.find(s.fid);
            same = rb != seg.configs[b]->ev_row.end() &&
                   std::equal(first.Cev.row(r0->second), first.Cev.row(r0->second) + N, seg.configs[b]->Cev.row(rb->second));
        }
        if (!same) {
            why = "the comparator input is not the same function of the state in the configurations of "
                  "the alternation (an algebraic input that jumps with the switching): no single sliding "
                  "surface";
            return std::nullopt;
        }
        for (int32_t j = 0; j < N; ++j) C(i, j) = 0.5 * (first.Cev(r0->second, j) - first.Cev(rp->second, j));
    }
    // the segment starts where the last of its surfaces was reached.  One that a segment left held was reached at
    // its 'since', and its step only records that it still holds: a new surface reached later has the state and
    // sensitivity
    const SlidingStep *entry = seg.surf[0].entry.get(), *reached = nullptr;
    for (const auto& s : seg.surf) {
        const SlidingStep& e = *s.entry;
        if (e.t > entry->t || (e.t == entry->t && entry->carried && !e.carried)) entry = &e;
        if (!e.carried && (!reached || e.t > reached->t)) reached = &e;
    }
    if (entry->carried && reached && std::all_of(seg.surf.begin(), seg.surf.end(), [&](const SurfaceSides& s) {
            return !s.entry->carried || s.entry->since <= reached->t;
        }))
        entry = reached;
    seg.t = entry->t;
    for (auto& s : seg.surf) s.since = s.entry->has_since ? s.entry->since : entry->t;
    std::vector<Matrix> Ms;
    for (const auto& a : seg.configs) {
        Matrix M(N, N, 0.0);
        std::copy_n(a->M_top.ptr(), a->M_top.size(), M.ptr());
        Ms.push_back(std::move(M));
    }
    // the state scale vector (absolute tolerance of a numerically integrated segment)
    std::vector<double> scale;
    run.context.scales.state_scale_vector(net, scale);
    for (double& s : scale) s = std::max(s, 1e-300);
    scale.resize(static_cast<size_t>(N), 1.0);
    if (!seg.mode.init(Ms, C, entry->z, scale, run.context.timing.period, why)) return std::nullopt;
    seg.z = entry->z;
    seg.mode.project(seg.z);
    const std::string left_out = broken_constraints(seg.mode, seg.configs, seg.z.data(), n);
    if (!left_out.empty()) {
        why = "the mean motion leaves the constraint on " + left_out + " that one of the alternating "
              "configurations sets: a branch (a diode) conducts in part of every switching, which is "
              "not integrated as a segment";
        return std::nullopt;
    }
    if (!seg.mode.attractive(seg.z.data())) {
        std::vector<double> l(k), gn(k);
        seg.mode.lam(seg.z.data(), l.data());
        seg.mode.gains(seg.z.data(), gn.data());
        std::ostringstream os;
        os << "the surfaces are not attractive from both sides (shares [";
        for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::g(l[i], 3);
        os << "], c_i D_i z = [";
        for (int32_t i = 0; i < k; ++i) os << (i ? " " : "") << pyfmt::e(gn[i], 3);
        os << "])";
        why = os.str();
        return std::nullopt;
    }
    if (run.jac) {
        // a retained surface has no crossing of its own: the sensitivity of the run, whose part along the
        // switchings is the side the run was left on
        const Matrix S = seg.mode.saltation(seg.z);
        const Matrix& Jin = entry->has_J ? entry->Jz : run.Jz;
        seg.Jz = Matrix(N, Jin.cols, 0.0);
        for (int32_t i = 0; i < N; ++i)
            for (int32_t q = 0; q < N; ++q) {
                const double siq = S(i, q);
                if (siq == 0.0) continue;
                for (int32_t c = 0; c < Jin.cols; ++c) seg.Jz(i, c) += siq * Jin(q, c);
            }
    }
    for (const auto& s : seg.surf) seg.pair_ids.insert(seg.pair_ids.end(), {s.pair.a, s.pair.b});
    seg.suppress = last.suppress;
    // the functions watched along the segment: every guard of the configurations other than the surfaces' pairs, with the
    // event loop's arming: a guard below its tolerance band is armed and fires at zero; one within or above it is unarmed and
    // fires above UNARMED_THRESHOLD_FACTOR times its tolerance (unless suppressed: it fired and keeps rising), until it has
    // been below the band: armed from there on, it fires at zero
    auto watch_function = [&](std::vector<double> row, double offset, const EventId& id, int32_t arm = -1) {
        seg.rows.push_back(std::move(row));
        seg.offsets.push_back(offset);
        seg.watched.push_back(id);
        seg.arms.push_back(arm);
    };
    std::set<std::pair<std::tuple<int32_t, int32_t, int32_t>, std::vector<double>>> seen;
    GuardReading& reading = run.ws.instant;
    for (const auto& a : seg.configs) {
        reading.read(*a, seg.z.data(), run.context.viq());
        for (int32_t r = 0; r < a->Cev.rows; ++r) {
            const EventId& e = a->ev_id[static_cast<size_t>(r)];
            if (std::find(seg.pair_ids.begin(), seg.pair_ids.end(), e) != seg.pair_ids.end()) continue;
            const std::vector<double> row(a->Cev.row(r), a->Cev.row(r) + N);
            if (!seen.insert({std::make_tuple(e.kind, e.el, e.sign), row}).second) continue;
            const double tolerance = reading.tolerance[static_cast<size_t>(r)];
            std::vector<double> neg(row);
            for (double& x : neg) x = -x;
            if (!reading.clear_below(r)) {
                if (!seg.suppress.count(e)) watch_function(neg, UNARMED_THRESHOLD_FACTOR * tolerance, e);
                watch_function(row, tolerance, e, static_cast<int32_t>(seg.rows.size()) + 1);
            }
            watch_function(std::move(neg), 0.0, e);
        }
    }
    return seg;
}

std::optional<SlidingSegment> enter_sliding(Run& run, const std::vector<double>& scale) {
    const auto found = run.sliding.surfaces(scale);
    const std::shared_ptr<SlidingStep> last = run.sliding.last;
    std::optional<SlidingSegment> seg = sliding_segment(run, *last, found, run.sliding.reason);
    if (!seg && found.size() > 1) seg = sliding_segment(run, *last, {found[0]}, run.sliding.reason);
    return seg;
}

std::optional<SlidingSegment> resume_sliding(Run& run, const std::vector<std::pair<SlidingGroup, double>>& held) {
    const auto& triggers = run.context.triggers;
    const auto a = run.configuration(run.key);
    SlidingStep now;
    now.key_before = now.key_after = run.key;
    now.gv_before = now.gv = run.gv;
    now.suppress = run.suppress;
    now.z = run.z;
    now.t = run.t;
    now.has_J = run.jac;
    now.Jz = run.Jz;
    std::vector<SlidingWatch::Surface> cand;
    for (const auto& [pair, since] : held) {
        std::array<EventId, 2> ids{pair.a, pair.b};
        if (earlier_id(ids[1], ids[0])) std::swap(ids[0], ids[1]);
        const auto fires = std::find_if(ids.begin(), ids.end(), [&](const EventId& e) {
            return run.gv[triggers[e.el].gate] != triggers[e.el].value;
        });
        if (fires == ids.end() || triggers[fires->el].delay > 0.0 ||
            !SlidingWatch::on_surface(pair, *a, run.z.data(), run.context.viq()))
            return std::nullopt;
        auto step = std::make_shared<SlidingStep>(now);
        step->gv[triggers[fires->el].gate] = triggers[fires->el].value;
        try {
            if (run.discrete()) {
                Schedule trial = run.schedule;
                run.discrete()->settle(run.t, run.gv, step->gv, trial, nullptr);
                if (trial.pending.size() != run.schedule.pending.size() || !run.discrete()->clocked(run.gv, step->gv).empty())
                    return std::nullopt;
            }
            step->key_after = run.resolve(run.context.scheduled_key(run.key, step->gv), {});
        } catch (const PwlException&) {
            return std::nullopt;
        }
        step->set_flip();
        if (step->flip.empty()) return std::nullopt;
        step->has_id = true;
        step->id = *fires;
        step->has_since = true;
        step->since = since;
        cand.push_back({pair, step, step});
    }
    std::string why;
    return sliding_segment(run, now, cand, why);
}

// the time gradient of the delayed actions due at t_stop, null where they have none (a fixed time); marks the
// sensitivity where actions of different gradients are due together
static const std::vector<double>* due_gradient(Run& run, double t_stop) {
    std::vector<const PendingAction*> due;
    for (const auto& p : run.schedule.pending)
        if (p.t <= t_stop + run.schedule.width) due.push_back(&p);
    if (std::none_of(due.begin(), due.end(), [](const PendingAction* p) { return p->has_dtdx && moves_time(&p->dtdx); }))
        return nullptr;
    if (run.schedule.edge_due(t_stop) || std::any_of(due.begin(), due.end(), [&](const PendingAction* p) {
            return !p->has_dtdx || p->dtdx != due[0]->dtdx;
        })) {
        run.jacobian_bad = true;
        return nullptr;
    }
    return &due[0]->dtdx;
}

void slide_segment(Run& run, SlidingSegment& seg) {
    const int32_t N = run.context.net.N;
    if (auto* log = run.border_log)
        while (!log->empty() && (log->back().t > seg.t || (log->back().kind == BorderEntry::Interval && log->back().t == seg.t)))
            log->pop_back();
    run.shift(seg.z);
    const double t_stop = run.schedule.next_stop(seg.t);
    Matrix E(static_cast<int32_t>(seg.rows.size()), N, 0.0);
    for (size_t r = 0; r < seg.rows.size(); ++r) std::copy(seg.rows[r].begin(), seg.rows[r].end(), E.row(static_cast<int32_t>(r)));
    // the sensitivity from the entry (through the saltation of the first crossing), not the chattering's
    SlidingMode::Segment exit = seg.mode.propagate(seg.z, std::max(t_stop - seg.t, 0.0), E, seg.offsets, seg.arms,
                                                   run.jac ? &seg.Jz : nullptr);
    if (exit.failed) {
        size_t far = 0;                     // the state farthest beyond its scale
        for (size_t q = 1; q < run.context.net.x_names.size(); ++q)
            if (std::abs(exit.z[q]) / seg.mode.scale[q] > std::abs(exit.z[far]) / seg.mode.scale[far]) far = q;
        throw PwlException(PWL_ERR_CHATTERING,
                           "sliding: the numerical integration of the motion fails " + pyfmt::g(exit.tau, 6) + " s after its "
                           "start at t = " + pyfmt::g(seg.t, 12) + " s: no step gives a finite state within its tolerance (the "
                           "state " + run.context.net.x_names[far] + " is " + pyfmt::g(exit.z[far], 3) + ")");
    }
    run.shift(exit.z);
    run.t = seg.t + exit.tau;
    if (run.rec) {
        std::vector<std::pair<std::string, std::string>> names;
        for (const auto& s : seg.surf) {
            const bool ordered = earlier_id(s.pair.a, s.pair.b);
            names.emplace_back(run.sliding.name(ordered ? s.pair.a : s.pair.b), run.sliding.name(ordered ? s.pair.b : s.pair.a));
        }
        run.rec->on_sliding(seg.mode, seg.configs, seg.t, run.t, seg.z.data(), run.z.data(), exit.flow, names);
    }
    const bool at_stop = exit.reason == 0, by_guard = exit.reason == 3;
    const int32_t left = exit.reason == 1 || exit.reason == 2 ? exit.which : -1;
    const EventId guard = by_guard ? seg.watched[static_cast<size_t>(exit.which)] : EventId{};
    std::vector<double> guard_row;
    size_t b = exit.reason == 2 ? size_t{1} << left : 0;
    if (by_guard) {
        guard_row = seg.rows[static_cast<size_t>(exit.which)];
        for (double& x : guard_row) x = -x;
        for (size_t side = 0; side < seg.configs.size(); ++side) {
            const Alg& c = *seg.configs[side];
            const auto found = c.ev_row.find(guard);
            if (found == c.ev_row.end() || !std::equal(guard_row.begin(), guard_row.end(), c.Cev.row(found->second))) continue;
            if (dot_n(N, guard_row.data(), flow_rate(c, exit.z.data()).data()) > 0.0) {
                b = side;
                break;
            }
        }
    }
    const Alg& a = *seg.configs[b];
    const std::vector<double> rate = seg.mode.motion(exit.z.data(), seg.z.data());
    if (run.jac) {
        run.Jz = std::move(seg.Jz);
        if (by_guard) {
            leave_mean_motion(run, a, rate, exit.z.data(), guard_row);
        } else if (at_stop) {
            if (const std::vector<double>* due = due_gradient(run, t_stop))
                apply_saltation(run.Jz, rate, flow_rate(a, exit.z.data()), *due);
        } else if (seg.mode.grip_lost(exit.z.data(), seg.z.data())) {
            run.jacobian_bad = true;   // the field jumps where the switchings no longer move the surfaces
        }
    }
    run.suppress = std::move(seg.suppress);
    for (const auto& e : seg.pair_ids) run.suppress.erase(e);
    std::vector<EventId> armed;              // the guards that have been below their band, and the one that ended the segment
    for (size_t r = 0; r < exit.armed.size(); ++r)
        if (exit.armed[r]) armed.push_back(seg.watched[r]);
    for (const auto& e : armed) run.suppress.erase(e);
    if (by_guard) armed.push_back(guard);
    release_turned(run.suppress, a, exit.z.data(), run.context.viq(), rate.data());
    // at a scheduled instant every surface sits on its threshold; armed, its trigger is judged at the instant by the field
    // after it (settle_sensed_gates: a guard on zero with its crossing due), the Filippov decision of the instant
    for (size_t i = 0; i < seg.surf.size(); ++i)
        if (at_stop || static_cast<int32_t>(i) == left) armed.insert(armed.end(), {seg.surf[i].pair.a, seg.surf[i].pair.b});
    run.carry = Carry();
    run.carry.armed.assign(static_cast<size_t>(a.Cev.rows), 0);
    for (const auto& e : armed) {
        const auto row = a.ev_row.find(e);
        if (row != a.ev_row.end()) run.carry.armed[static_cast<size_t>(row->second)] = 1;
    }
    run.key = std::move(seg.keys[b]);
    run.gv = std::move(seg.gvs[b]);
    run.context.scales.update(run.context.net, run.z.data());
    if (by_guard) run.exit_guard = guard;
    std::vector<std::pair<SlidingGroup, std::shared_ptr<SlidingStep>>> keep;
    std::vector<SlidingGroup> pairs;
    for (size_t i = 0; i < seg.surf.size(); ++i) {
        const SurfaceSides& s = seg.surf[i];
        pairs.push_back(s.pair);
        if (static_cast<int32_t>(i) == left) continue;
        auto step = std::make_shared<SlidingStep>(*s.last);
        step->has_since = true;
        step->since = s.since;
        keep.push_back({s.pair, std::move(step)});
    }
    run.sliding.carry(keep, pairs, run.t, run.z, rate, run.key, run.gv);
}

} // namespace pwlsim
