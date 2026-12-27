#include "pwlsim/result.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/small_linalg.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>

namespace pwlsim {

// ============================================================================
// PeakSearch
// ============================================================================
std::shared_ptr<const Dyn> PeakSearch::tables(const OrdinaryPiece& piece) const {
    if (auto d = piece.dyn_weak.lock()) return d;
    auto d = result_.cache->dynamics(piece.alg);
    piece.dyn_weak = d;      // not pinned: the cache's budget decides how long it lives
    return d;
}

void PeakSearch::state(const OrdinaryPiece& piece, double offset, std::vector<double>& z) {
    ++states;
    if (offset <= 0.0 || offset >= piece.duration()) {
        z = offset <= 0.0 ? piece.za : piece.zb;
        return;
    }
    const auto d = tables(piece);
    const int32_t n = piece.net->n, N = piece.net->N;
    int64_t steps = static_cast<int64_t>(offset / d->h);
    double rest = offset - static_cast<double>(steps) * d->h;
    if (rest < 0.0) { --steps; rest += d->h; }
    const int64_t width = std::max<int32_t>(1, d->get_power_width());
    Step* at = &steps_[{&piece, d}];
    if (at->z.empty()) at->z = piece.za;
    // steps by one table (token k >= 1: k base steps, -l <= -1: h 2^-l), each taken once per query
    auto step = [&](int64_t token, auto&& advance) {
        auto& next = at->after[token];
        if (!next) {
            next = std::make_unique<Step>();
            next->z = at->z;
            advance(next->z.data());
        }
        at = next.get();
    };
    auto by_table = [&](const double* table) {
        return [&, table](double* to) {
            std::vector<double> inc(static_cast<size_t>(n));
            if (n > 0) BlasLapack::instance().gemv(false, n, N, 1.0, table, at->z.data(), 0.0, inc.data());
            for (int32_t i = 0; i < n; ++i) to[i] += inc[i];
        };
    };
    if (steps > 256 * width) {
        step(steps, [&](double* to) { StepPowers(d->E_top[0]).advance(steps, to); });
        steps = 0;
    }
    if (steps > 0) {
        const auto powers = d->get_powers(static_cast<int32_t>(std::min(steps, width)));
        for (; steps > 0; steps -= std::min(steps, width)) {
            const int32_t k = static_cast<int32_t>(std::min(steps, width));
            step(k, by_table(powers->row_block(k - 1)));
        }
    }
    if (rest > 0.0)
        for (int32_t l : dyadic_bits(rest / d->h, d->L)) step(-static_cast<int64_t>(l), by_table(d->E(l).ptr()));
    z = at->z;
}

// ============================================================================
// SimResult
// ============================================================================
SimResult::SimResult(Recorder&& rec, double period, std::string kind_)
    : net(std::move(rec.net)),
      cache(std::move(rec.cache)),
      triggers(std::move(rec.triggers)),
      pieces(std::move(rec.pieces)),
      samples(std::move(rec.samples)),
      events(std::move(rec.events)),
      t0(rec.t0),
      t1(rec.t1),
      T(period),
      kind(std::move(kind_)),
      z0(std::move(rec.z0)),
      z1(std::move(rec.z1)),
      key_start(std::move(rec.key_start)),
      final_key(std::move(rec.final_key)),
      gv0(std::move(rec.gv0)),
      viq_audit(std::move(rec.viq_audit)),
      has_viq_audit(rec.has_viq_audit),
      near_ideal(rec.near_ideal) {}

int32_t SimResult::single_pure_output(const double* coef, double c0) const noexcept {
    if (c0 != 0.0 || !coef || !net) return -1;
    int32_t found = -1;
    for (int32_t j = 0; j < net->n_out; ++j) {
        if (coef[j] == 0.0) continue;
        if (coef[j] != 1.0 || found >= 0) return -1;
        found = j;
    }
    return found;
}

// sum over the pieces of what each contributes
template <class F>
static double total(const std::vector<std::shared_ptr<RecordedPiece>>& pieces, F&& contribution) {
    double sum = 0.0;
    for (const auto& p : pieces) sum += contribution(*p);
    return sum;
}

double SimResult::integral_expr(const double* coef, double c0) const {
    const int32_t single = single_pure_output(coef, c0);
    if (single >= 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_I1_) return I1_[single];
    }
    const Expression y(*net, coef, c0, extras);
    return total(pieces, [&](const RecordedPiece& p) { return p.linear(y); });
}

double SimResult::avg_expr(const double* coef, double c0) const {
    double sp = span();
    return (sp > 0.0) ? (integral_expr(coef, c0) / sp) : 0.0;
}

double SimResult::integral_sq_expr(const double* coef, double c0) const {
    const int32_t single = single_pure_output(coef, c0);
    if (single >= 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_I2_) return I2_[single];
    }
    const Expression y(*net, coef, c0, extras);
    return total(pieces, [&](const RecordedPiece& p) { return p.product(y); });
}

double SimResult::mean_square_expr(const double* coef, double c0) const {
    double sp = span();
    return (sp > 0.0) ? (integral_sq_expr(coef, c0) / sp) : 0.0;
}

double SimResult::rms_expr(const double* coef, double c0) const {
    return std::sqrt(std::max(0.0, mean_square_expr(coef, c0)));
}

double SimResult::integral_prod_expr(
    const double* coef_a, double c0_a, const double* coef_b, double c0_b) const {
    const Expression a(*net, coef_a, c0_a, extras), b(*net, coef_b, c0_b, extras);
    return total(pieces, [&](const RecordedPiece& p) { return p.product(a, &b); });
}

double SimResult::energy_element(const std::string& el_name) const {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_vi_) {
            auto it = vi_map_.find(el_name);
            if (it == vi_map_.end()) {
                throw PwlException(PWL_ERR_INPUT, "unknown element '" + el_name + "'");
            }
            return it->second;
        }
    }
    std::vector<int32_t> vr, ir;
    for (const auto& ep : net->el_vi_pairs) {
        if (ep.el_name == el_name) {
            vr.push_back(ep.v_row);
            ir.push_back(ep.i_row);
        }
    }
    if (vr.empty()) {
        throw PwlException(PWL_ERR_INPUT, "unknown element '" + el_name + "'");
    }
    std::vector<double> tmp;
    return total(pieces, [&](const RecordedPiece& p) {
        p.products(vr, &ir, extras, tmp);
        return std::accumulate(tmp.begin(), tmp.end(), 0.0);
    });
}

double SimResult::power_element(const std::string& el_name) const {
    double e = energy_element(el_name);
    double sp = span();
    return (sp > 0.0) ? (e / sp) : 0.0;
}

void SimResult::ensure_totals() const {
    timers::Scoped tm_(timers::RES_TOTALS);
    ensure_I1();
    ensure_I2();
    ensure_vi();
}

void SimResult::ensure_I1() const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_I1_) return;
    const int32_t n_out = net->n_out;
    I1_.assign(n_out, 0.0);
    std::vector<double> tmp;
    for (const auto& p : pieces) {
        p->integrals(extras, tmp);
        for (int32_t i = 0; i < n_out; ++i) I1_[i] += tmp[i];
    }
    has_I1_ = true;
}

void SimResult::ensure_I2() const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_I2_) return;
    const int32_t n_out = net->n_out;
    I2_.assign(n_out, 0.0);
    std::vector<double> tmp;
    std::vector<int32_t> all(n_out);
    std::iota(all.begin(), all.end(), 0);
    for (const auto& p : pieces) {
        p->products(all, nullptr, extras, tmp);
        for (int32_t i = 0; i < n_out; ++i) I2_[i] += tmp[i];
    }
    has_I2_ = true;
}

void SimResult::ensure_vi() const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_vi_) return;
    const int32_t npairs = static_cast<int32_t>(net->el_vi_pairs.size());
    std::vector<int32_t> vr(npairs), ir(npairs);
    for (int32_t i = 0; i < npairs; ++i) {
        vr[i] = net->el_vi_pairs[i].v_row;
        ir[i] = net->el_vi_pairs[i].i_row;
    }
    std::vector<double> vi_pair_acc(npairs, 0.0);
    std::vector<double> tmp;
    if (npairs > 0) {
        for (const auto& p : pieces) {
            p->products(vr, &ir, extras, tmp);
            for (int32_t i = 0; i < npairs; ++i) vi_pair_acc[i] += tmp[i];
        }
    }
    vi_map_.clear();
    for (const auto& de : net->diag_elements) {
        if (de.kind == 9) continue; // skip K
        vi_map_[de.name] = 0.0;
    }
    for (int32_t i = 0; i < npairs; ++i) {
        vi_map_[net->el_vi_pairs[i].el_name] += vi_pair_acc[i];
    }
    has_vi_ = true;
}

const std::vector<std::pair<std::string, double>>& SimResult::losses_list() const {
    ensure_vi();
    std::lock_guard<std::mutex> lk(mtx_);
    if (!has_losses_) {
        const double sp = span();
        losses_cache_.clear();
        for (const auto& de : net->diag_elements) {
            if (de.kind == 2 || de.kind == 6 || de.kind == 7) { // R, SW, D
                auto it = vi_map_.find(de.name);
                double val = (it != vi_map_.end() && sp > 0.0) ? (it->second / sp) : 0.0;
                losses_cache_.emplace_back(de.name, val);
            }
        }
        has_losses_ = true;
    }
    return losses_cache_;
}

BalanceResult SimResult::balance() const {
    ensure_vi();
    const double sp = span();
    double P_in = 0.0, P_sink = 0.0, P_diss = 0.0, P_store_el = 0.0, tellegen_acc = 0.0;
    for (const auto& de : net->diag_elements) {
        if (de.kind == 9) continue; // K
        auto it = vi_map_.find(de.name);
        double vi = (it != vi_map_.end()) ? it->second : 0.0;
        tellegen_acc += vi;
        double p = (sp > 0.0) ? (vi / sp) : 0.0;
        if (de.kind == 0 || de.kind == 1) { // V or I
            if (p < 0.0) P_in += -p;
            else P_sink += p;
        } else if (de.kind == 2 || de.kind == 6 || de.kind == 7) { // R, SW, D
            P_diss += p;
        } else {
            P_store_el += p;
        }
    }
    double dE = (sp > 0.0) ? ((stored_energy(z1.data()) - stored_energy(z0.data())) / sp) : 0.0;
    double res = P_in - P_sink - P_diss - dE;
    double ref = std::max({P_in, P_sink + P_diss, std::abs(dE), 1e-300});
    BalanceResult out;
    out.P_in = P_in;
    out.P_sink = P_sink;
    out.P_diss = P_diss;
    out.P_store = dE;
    out.P_store_elements = P_store_el;
    out.residual = res;
    out.rel = std::abs(res) / ref;
    out.tellegen = (sp > 0.0) ? (tellegen_acc / sp) : 0.0;
    out.storage_check = std::abs(P_store_el - dE) / ref;
    return out;
}

double SimResult::stored_energy(const double* x) const {
    const int32_t n = net->n;
    double E = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t kc = net->x_kind_code[i];
        if (kc == 0) {
            E += 0.5 * net->w_diag[i] * x[i] * x[i];
        } else if (kc == 1) {
            E += net->cq_els[net->x_cq_idx[i]].energy(x[i]);
        } else if (kc == 2 && net->x_lgroup[i] < 0) {
            E += 0.5 * net->w_diag[i] * x[i] * x[i];
        }
    }
    for (const auto& kg : net->kgroups) {
        const int32_t kl = static_cast<int32_t>(kg.x_indices.size());
        std::vector<double> iv(kl);
        for (int32_t i = 0; i < kl; ++i) iv[i] = x[kg.x_indices[i]];
        double quad = 0.0;
        for (int32_t i = 0; i < kl; ++i) {
            const double* rowp = kg.Lm.row(i);
            for (int32_t j = 0; j < kl; ++j) quad += iv[i] * rowp[j] * iv[j];
        }
        E += 0.5 * quad;
    }
    return E;
}

void SimResult::wave(const double* coef, double c0, bool include_events,
                     std::vector<double>& t_out, std::vector<double>& y_out) const {
    const Expression y(*net, coef, c0, extras);
    std::vector<double> ts_raw, ys_raw, offsets, values;
    auto add = [&](const RecordedPiece& piece, const std::vector<double>& t, const double* states) {
        values.resize(t.size());
        piece.values(y, offsets.data(), states, static_cast<int32_t>(t.size()), values.data());
        ts_raw.insert(ts_raw.end(), t.begin(), t.end());
        ys_raw.insert(ys_raw.end(), values.begin(), values.end());
    };
    for (const auto& blk : samples) {
        const RecordedPiece& piece = *pieces[blk.piece_idx];
        offsets.clear();
        for (double t : blk.t) offsets.push_back(t - piece.ta);
        add(piece, blk.t, blk.Z.ptr());
    }
    const size_t n_uniform = ts_raw.size();
    if (include_events) {
        std::vector<double> ends;
        for (const auto& piece : pieces) {
            ends = piece->za;
            ends.insert(ends.end(), piece->zb.begin(), piece->zb.end());
            offsets = {0.0, piece->duration()};
            add(*piece, {piece->ta, piece->tb}, ends.data());
        }
    }
    std::vector<size_t> ord(ts_raw.size());
    std::iota(ord.begin(), ord.end(), 0);
    // at equal times the piece boundary points (left limit, then right limit) come before a uniform sample (a right
    // limit): an output jump at a sample instant (a source step, a gate edge) stays a monotone pair.  python:
    // Result.wave
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (ts_raw[a] != ts_raw[b]) return ts_raw[a] < ts_raw[b];
        return (a >= n_uniform) && (b < n_uniform);
    });
    t_out.resize(ord.size());
    y_out.resize(ord.size());
    for (size_t i = 0; i < ord.size(); ++i) {
        t_out[i] = ts_raw[ord[i]];
        y_out[i] = ys_raw[ord[i]];
    }
}

void SimResult::integral_wave(const double* coef, double c0,
                              std::vector<double>& t_out, std::vector<double>& y_out) const {
    const Expression y(*net, coef, c0, extras);
    t_out.clear();
    y_out.clear();
    std::vector<double> before{0.0}, offsets, part;
    for (const auto& p : pieces) before.push_back(before.back() + p->linear(y));
    for (const auto& blk : samples) {
        const RecordedPiece& piece = *pieces[blk.piece_idx];
        offsets.clear();
        for (double t : blk.t) offsets.push_back(t - piece.ta);
        piece.partial(y, offsets, part);
        t_out.insert(t_out.end(), blk.t.begin(), blk.t.end());
        for (double v : part) y_out.push_back(before[blk.piece_idx] + v);
    }
}

double SimResult::value(const double* coef, double c0, bool at_end) const {
    if (pieces.empty()) throw PwlException(PWL_ERR_INPUT, "result has no pieces");
    return (at_end ? pieces.back() : pieces.front())->value(Expression(*net, coef, c0, extras), at_end);
}

std::shared_ptr<const Matrix> SimResult::mesh_step(const Alg& alg, double step) const {
    StepKey key;
    key.alg = &alg;
    std::memcpy(&key.step_bits, &step, sizeof(double));
    {
        std::lock_guard<std::mutex> lk(step_mtx_);
        auto it = step_cache_.find(key);
        if (it != step_cache_.end()) return it->second;
    }
    auto Es = expm_e_top(alg.M, net->n, step);
    auto E = std::make_shared<const Matrix>(std::move(Es[0]));
    std::lock_guard<std::mutex> lk(step_mtx_);
    return step_cache_.emplace(key, std::move(E)).first->second;
}

void SimResult::mesh_chain(const Alg& alg, double top, int32_t levels) const {
    StepKey key;
    key.alg = &alg;
    std::memcpy(&key.step_bits, &top, sizeof(double));
    {
        std::lock_guard<std::mutex> lk(step_mtx_);
        if (step_cache_.count(key)) return;
    }
    auto chain = expm_e_top(alg.M, net->n, top, levels);
    std::lock_guard<std::mutex> lk(step_mtx_);
    for (int32_t l = 0; l <= levels; ++l) {
        const double step = std::ldexp(top, -l);
        std::memcpy(&key.step_bits, &step, sizeof(double));
        step_cache_.emplace(key, std::make_shared<const Matrix>(std::move(chain[static_cast<size_t>(l)])));
    }
}

std::shared_ptr<const PeakSearch::Grid> SimResult::mesh_grid(const OrdinaryPiece& piece, PeakSearch& search) const {
    {
        std::lock_guard<std::mutex> lk(grid_mtx_);
        auto it = grid_cache_.find(&piece);
        if (it != grid_cache_.end()) return it->second;
    }
    const Alg& a = *piece.alg;
    const int32_t n = net->n;
    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    auto g = std::make_shared<PeakSearch::Grid>();
    std::vector<double> nominal{0.0};   // the step that produced each mesh point (0: not a plain step)
    g->mesh.push_back(0.0);
    for (const auto& [end, used] : extrema_mesh(a, piece.duration())) {
        g->mesh.push_back(end);
        nominal.push_back(used);
    }
    const size_t nm = g->mesh.size();
    g->states.resize(nm * static_cast<size_t>(N));
    // The doubling steps s0 2^k of the mesh share one dyadic chain (one exponential of the largest, halved down by
    // the squaring chain of expm_e_top): their propagators are taken from it, the remaining step (the cap) alone.
    double first = 0.0, top = 0.0;
    for (size_t i = 1; i < nm; ++i) {
        if (nominal[i] <= 0.0) continue;
        if (first == 0.0) first = nominal[i];
        int e = 0;
        if (std::frexp(nominal[i] / first, &e) == 0.5) top = std::max(top, nominal[i]);
    }
    if (top > first) mesh_chain(a, top, std::ilogb(top / first));
    std::memcpy(g->states.data(), piece.za.data(), static_cast<size_t>(N) * sizeof(double));
    std::memcpy(g->states.data() + (nm - 1) * N, piece.zb.data(), static_cast<size_t>(N) * sizeof(double));
    // Mesh states by stepping: z(t_i) = z(t_{i-1}) + E(s_i) z(t_{i-1}), E(s) = e^{M s} - I for the nominal step s_i
    // (cached per configuration and step).  The rates only bracket the stationary points; the roots and the extreme
    // values use states composed from the piece start.  A point not reached by a plain step (degenerate spacing) is
    // composed from the start.
    std::vector<double> zc(piece.za);
    std::vector<double> inc(static_cast<size_t>(std::max(n, 1)));
    for (size_t i = 1; i + 1 < nm; ++i) {
        if (nominal[i] > 0.0 && n > 0) {
            auto E = mesh_step(a, nominal[i]);
            bl.gemv(false, n, N, 1.0, E->ptr(), zc.data(), 0.0, inc.data());
            for (int32_t q = 0; q < n; ++q) zc[q] += inc[q];
        } else {
            search.state(piece, g->mesh[i], zc);
        }
        std::memcpy(g->states.data() + i * N, zc.data(), static_cast<size_t>(N) * sizeof(double));
    }
    const size_t bytes = (g->states.size() + nm) * sizeof(double);
    const double budget = cache ? cache->options().cache_mb * 1048576.0 : 0.0;
    std::lock_guard<std::mutex> lk(grid_mtx_);
    if (static_cast<double>(grid_bytes_ + bytes) <= budget && grid_cache_.emplace(&piece, g).second) grid_bytes_ += bytes;
    return g;
}

std::shared_ptr<const PeakSearch::Grid> PeakSearch::grid(const OrdinaryPiece& piece) { return result_.mesh_grid(piece, *this); }

PeakResult SimResult::peak(const double* coef, double c0, int32_t mode, int32_t ncand) const {
    const Expression y(*net, coef, c0, extras);
    PeakSearch search(*this);
    PeakResult out;
    auto record = [&](double t, double value) {
        if (value < out.min) { out.min = value; out.t_min = t; out.has_t_min = true; }
        if (value > out.max) { out.max = value; out.t_max = t; out.has_t_max = true; }
    };
    if (mode < 0 ? (extras & EXTRA_EXACT_PEAKS) != 0 : mode != 0) {
        std::vector<double> offsets, values;
        for (const auto& piece : pieces) {
            search.next_piece();
            offsets.clear();
            values.clear();
            piece->extrema(y, search, offsets, values);
            for (size_t i = 0; i < values.size(); ++i) record(piece->ta + offsets[i], values[i]);
        }
    } else {
        peak_sampled(y, ncand, search, record);
    }
    peak_roots_.fetch_add(search.roots, std::memory_order_relaxed);
    peak_states_.fetch_add(search.states, std::memory_order_relaxed);
    return out;
}

// The candidates are the sampled values (uniform samples, both ends of every piece); the ncand largest and smallest of
// different pieces / times are refined by bisection on the sign of the derivative between their neighbouring candidate
// times in the piece (python: Result._peak_sampled)
void SimResult::peak_sampled(const Expression& y, int32_t ncand, PeakSearch& search,
                             const std::function<void(double, double)>& record) const {
    std::vector<double> t, values, offsets;
    std::vector<int32_t> index;
    auto add = [&](size_t k, const std::vector<double>& times, const double* states) {
        const RecordedPiece& p = *pieces[k];
        offsets.clear();
        for (double at : times) offsets.push_back(std::min(at - p.ta, p.duration()));
        t.insert(t.end(), times.begin(), times.end());
        index.insert(index.end(), times.size(), static_cast<int32_t>(k));
        values.resize(t.size());
        p.values(y, offsets.data(), states, static_cast<int32_t>(times.size()), values.data() + (t.size() - times.size()));
    };
    for (const auto& blk : samples) add(static_cast<size_t>(blk.piece_idx), blk.t, blk.Z.ptr());
    for (size_t k = 0; k < pieces.size(); ++k) {
        std::vector<double> ends = pieces[k]->za;
        ends.insert(ends.end(), pieces[k]->zb.begin(), pieces[k]->zb.end());
        add(k, {pieces[k]->ta, pieces[k]->tb}, ends.data());
    }
    for (double sign : {1.0, -1.0}) {
        std::vector<size_t> order(t.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sign * values[a] > sign * values[b]; });
        std::set<std::pair<int32_t, long long>> seen;
        order.resize(std::min(order.size(), static_cast<size_t>(std::max(4 * ncand, 8))));
        for (size_t j : order) {
            const auto tag = std::make_pair(index[j], std::llrint(t[j] / std::max(span(), 1e-300) * 1e6));
            if (!seen.insert(tag).second) continue;
            if (static_cast<int32_t>(seen.size()) > ncand) break;
            record(t[j], values[j]);
            const RecordedPiece& p = *pieces[index[j]];
            double before = p.ta, after = p.tb;         // the candidate times of the piece beside this one
            for (size_t q = 0; q < t.size(); ++q) {
                if (index[q] != index[j]) continue;
                if (t[q] < t[j]) before = std::max(before, t[q]);
                if (t[q] > t[j]) after = std::min(after, t[q]);
            }
            for (const auto& [lo, hi] : {std::pair{before, t[j]}, std::pair{t[j], after}}) {
                double offset, value;
                if (hi > lo && p.sampled_extremum(y, sign, lo - p.ta, hi - p.ta, search, offset, value)) record(p.ta + offset, value);
            }
        }
    }
}

std::vector<std::complex<double>> SimResult::fourier(
    const double* coef, double c0, int32_t nmax,
    double T_override, int32_t method,
    FourierInfo* info_out) const {
    if (method < 0 || method > 2) {
        throw PwlException(PWL_ERR_INPUT, "fourier: method must be 'auto' (0), 'resolvent' (1) or 'eform' (2)");
    }
    const double sp = span();
    const double T_use = (T_override > 0.0) ? T_override : sp;
    if (nmax < 0) throw PwlException(PWL_ERR_INPUT, "fourier: nmax must be >= 0");
    if (T_use <= 0.0) {
        std::vector<std::complex<double>> zero_out(static_cast<size_t>(nmax + 1), std::complex<double>(0.0, 0.0));
        if (info_out) *info_out = FourierInfo{};
        return zero_out;
    }

    const double w = 2.0 * 3.14159265358979323846 / T_use;

    std::vector<std::complex<double>> out(static_cast<size_t>(nmax + 1), std::complex<double>(0.0, 0.0));
    const double integral_y = integral_expr(coef, c0);
    out[0] = std::complex<double>(integral_y / T_use, 0.0);

    const Expression y(*net, coef, c0, extras);
    FourierIntegrals query;
    query.method = method;
    for (int32_t k = 1; k <= nmax; ++k) query.kw.push_back(static_cast<double>(k) * w);
    query.out.assign(query.kw.size(), {0.0, 0.0});
    query.bound.assign(query.kw.size(), 0.0);
    double S = 0.0;
    int32_t evaluations = 0;
    for (const auto& p : pieces)
        if (p->duration() > 0.0) {
            S += p->magnitude(y);
            evaluations += nmax;
        }
    query.limit = FOURIER_RELATIVE_TOLERANCE * S;
    if (nmax > 0)
        for (const auto& p : pieces)
            if (p->duration() > 0.0) p->transform(y, p->ta - t0, query);
    for (int32_t k = 0; k < nmax; ++k) out[k + 1] = query.out[k] / T_use;

    if (info_out) {
        info_out->eform = query.eform;
        info_out->evaluations = evaluations;
        info_out->scale = S / T_use;
        if (nmax > 0 && S > 0.0 && method != 1) {
            info_out->has_error_bound = true;
            info_out->error_bound = *std::max_element(query.bound.begin(), query.bound.end()) / S;
        } else {
            info_out->has_error_bound = false;
            info_out->error_bound = 0.0;
        }
        info_out->has_parseval = false;
        info_out->parseval = 0.0;
        if (std::abs(T_use - sp) <= 1e-15 * std::max(1.0, sp)) {
            double ms = mean_square_expr(coef, c0);
            double dc = out[0].real();
            double ac = ms - dc * dc;
            if (ac > 0.0) {
                double sum2 = 0.0;
                for (int32_t ki = 0; ki < nmax; ++ki) sum2 += std::norm(out[ki + 1]);
                info_out->has_parseval = true;
                info_out->parseval = 2.0 * sum2 / ac;
            }
        }
    }
    return out;
}

AuditResult SimResult::audit(double rtol) const {
    timers::Scoped tm_(timers::RES_AUDIT);
    AuditResult out;
    const int32_t nsw = net->nsw;
    const int32_t nd = net->nd;
    if (nd == 0) return out;
    const int32_t N = net->N;

    const double Vs = (has_viq_audit && viq_audit.size() >= 2) ? viq_audit[0] : 1.0;
    const double Is = (has_viq_audit && viq_audit.size() >= 2) ? viq_audit[1] : 1.0;
    // zero band of a stored charge = the absolute floor of the engine's q = 0 guard (QOFF rows):
    // a conducting charge-controlled diode with q zero within it is charge-controlled (negative current
    // allowed, e.g. the first femtoseconds after a simultaneous turn-on); a test of q > 0 would decide the
    // verdict of the same record by the sign of a q of +-1e-29 C (round-off); result.py's audit uses the same band.
    const double Qs = (has_viq_audit && viq_audit.size() >= 3) ? viq_audit[2] : 1.0;
    const double tq = CIRCUIT_SCALE_FLOOR * Qs;
    const double band = 1e3 * EVENT_RELATIVE_TOLERANCE;

    // what is audited, the diodes read once: the uniform samples and the start of every piece (resolved configuration); the end
    // state of a piece that ends in a state event lies just after the crossing by construction and is not audited
    struct Audited {
        const double *times, *states;
        int32_t count;
        std::vector<RecordedPiece::Diodes> readings;
    };
    std::vector<Audited> audited;
    std::vector<double> Ij(nd, 0.0), rev(nd, 0.0), fwd(nd, 0.0), offsets;
    // the largest on-state current of every diode over the record
    auto conducted = [&](const std::vector<RecordedPiece::Diodes>& readings) {
        for (const auto& r : readings)
            for (size_t i = 0; i < r.values.size(); ++i) {
                const size_t j = i % static_cast<size_t>(nd);
                if (r.alg->key[nsw + static_cast<int32_t>(j)]) Ij[j] = std::max(Ij[j], r.values[i]);
            }
    };
    for (const auto& blk : samples) {
        const RecordedPiece& p = *pieces[blk.piece_idx];
        offsets.clear();
        for (double t : blk.t) offsets.push_back(t - p.ta);
        audited.push_back({blk.t.data(), blk.Z.ptr(), static_cast<int32_t>(blk.t.size()), {}});
        p.diode_readings(offsets.data(), blk.Z.ptr(), audited.back().count, audited.back().readings);
        conducted(audited.back().readings);
    }
    std::vector<int32_t> diodes(nd);
    std::iota(diodes.begin(), diodes.end(), 0);
    for (const auto& p : pieces) {
        std::vector<RecordedPiece::Diodes> charges, end;
        const double begin = 0.0, duration = p->duration();
        audited.push_back({&p->ta, p->za.data(), 1, {}});
        p->diode_readings(&begin, p->za.data(), 1, audited.back().readings);
        conducted(audited.back().readings);
        auto conducts = [&](const std::shared_ptr<const Alg>& a) {
            return std::any_of(diodes.begin(), diodes.end(), [&](int32_t j) { return a->key[nsw + j] != 0; });
        };
        if (std::none_of(p->algs.begin(), p->algs.end(), conducts)) continue;
        p->diode_readings(&duration, p->zb.data(), 1, end);
        conducted(end);
        p->conduction(diodes, charges);
        for (const auto& c : charges)
            for (int32_t j = 0; j < nd; ++j)
                if (c.alg->key[nsw + j] && net->d_xq[j] < 0) (c.values[j] < 0.0 ? rev : fwd)[j] += std::abs(c.values[j]);
    }

    bool any_ni = false;
    std::vector<double> ci(nd, INF);
    for (int32_t j = 0; j < nd; ++j) {
        if (near_ideal && net->d_ni[j] && Ij[j] > 0.0) {
            ci[j] = NEAR_IDEAL_CURRENT_FRACTION * Ij[j];
            any_ni = true;
        }
    }

    auto chk_state = [&](const Alg& a, double ts_val, const double* zp, const double* measured) {
        for (int32_t j = 0; j < nd; ++j) {
            bool on = (a.key[nsw + j] != 0);
            double Sv = abs_dot_n(N, a.Ydv_abs.row(j), zp);
            double Si = abs_dot_n(N, a.Ydi_abs.row(j), zp);
            double tv = std::max(rtol * Vs, band * Sv);
            double ti = any_ni
                            ? std::max(rtol * Is,
                                       1e3 * near_ideal_knee(EVENT_RELATIVE_TOLERANCE * Si, Si,
                                                             NEAR_IDEAL_NOISE_FACTOR, ci[j]))
                            : std::max(rtol * Is, band * Si);
            if (!on) {
                double V = measured[j];
                if (V > out.v_excess) {
                    out.v_excess = V;
                    out.v_diode = net->d_names[j];
                    out.v_t = ts_val;
                    out.has_v_t = true;
                }
                if (tv > 0.0) out.worst = std::max(out.worst, V / tv);
            } else {
                bool rec = (net->d_xq[j] >= 0) && (zp[net->d_xq[j]] > -tq);
                if (!rec) {
                    double neg_i = -measured[j];
                    if (neg_i > out.i_negative) {
                        out.i_negative = neg_i;
                        out.i_diode = net->d_names[j];
                        out.i_t = ts_val;
                        out.has_i_t = true;
                    }
                    if (ti > 0.0) out.worst = std::max(out.worst, neg_i / ti);
                }
            }
        }
    };

    for (const Audited& block : audited)
        for (int32_t s = 0; s < block.count; ++s)
            for (const auto& r : block.readings)
                chk_state(*r.alg, block.times[s], block.states + static_cast<size_t>(s) * N, r.values.data() + static_cast<size_t>(s) * nd);

    for (int32_t j = 0; j < nd; ++j) {
        if (rev[j] > 0.0) {
            double rr = rev[j] / std::max(fwd[j], 1e-300);
            if (rr > out.reverse_charge) {
                out.reverse_charge = rr;
                out.reverse_diode = net->d_names[j];
            }
        }
    }
    out.ok = (out.worst <= 1.0) && (out.reverse_charge <= 1e-6);
    return out;
}

SplitResult SimResult::split(const std::string& sw_or_diode_name) const {
    int32_t sw_idx = -1;
    for (int32_t j = 0; j < net->nsw + net->nd; ++j) {
        if (net->swl_names[j] == sw_or_diode_name) {
            sw_idx = j;
            break;
        }
    }
    if (sw_idx < 0) {
        throw PwlException(PWL_ERR_INPUT, sw_or_diode_name + " is not a switch or diode");
    }
    std::vector<RecordedPiece::Part> parts;
    for (const auto& p : pieces) p->parts(net->swl_vrow[sw_idx], net->swl_irow[sw_idx], extras, parts);
    SplitResult out;
    for (const auto& part : parts) {
        SplitStateStats& st = part.alg->key[sw_idx] ? out.on : out.off;
        st.t += part.time;
        st.int_i += part.i;
        st.int_i2 += part.ii;
        st.int_vi += part.vi;
    }
    return out;
}

} // namespace pwlsim
