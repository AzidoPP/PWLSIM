#include "pwlsim/result.hpp"
#include "pwlsim/timers.hpp"
#include <set>
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/events.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/precise_flow.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace pwlsim {

namespace {

inline double dot_n(int32_t len, const double* a, const double* b) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline double abs_dot_n(int32_t len, const double* aabs, const double* x) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < len; ++i) s += aabs[i] * std::abs(x[i]);
    return s;
}

inline double matrix_norm1_double(const Matrix& M) noexcept {
    if (M.rows == 0 || M.cols == 0) return 0.0;
    std::vector<double> col(M.cols, 0.0);
    for (int32_t r = 0; r < M.rows; ++r) {
        const double* rp = M.row(r);
        for (int32_t c = 0; c < M.cols; ++c) col[c] += std::abs(rp[c]);
    }
    return *std::max_element(col.begin(), col.end());
}

// Brent's root finder matching scipy.optimize.brentq on f(lo)*f(hi) < 0
template <typename Fn>
double cpp_brentq(Fn&& f, double xa, double xb, double fa, double fb, double xtol, double rtol, int maxiter = 100) {
    if (fa == 0.0) return xa;
    if (fb == 0.0) return xb;
    double xpre = xa, xcur = xb;
    double fpre = fa, fcur = fb;
    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;

    for (int iter = 0; iter < maxiter; ++iter) {
        if (fpre * fcur < 0.0) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::abs(fblk) < std::abs(fcur)) {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        const double delta = (xtol + rtol * std::abs(xcur)) * 0.5;
        const double sbis = (xblk - xcur) * 0.5;
        if (fcur == 0.0 || std::abs(sbis) < delta) return xcur;

        if (std::abs(spre) > delta && std::abs(fcur) < std::abs(fpre)) {
            double stry = 0.0;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                double dpre = (fpre - fcur) / (xpre - xcur);
                double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * std::abs(stry) < std::min(std::abs(spre), 3.0 * std::abs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (std::abs(scur) > delta) {
            xcur += scur;
        } else {
            xcur += (sbis > 0.0 ? delta : -delta);
        }
        fcur = f(xcur);
    }
    return xcur;
}

struct TrieNode {
    std::vector<double> z;
    std::unordered_map<int64_t, std::unique_ptr<TrieNode>> kids;
};

struct PeakTrie {
    struct RootKey {
        const FactoredPiece* p = nullptr;
        const Dyn* d = nullptr;
        bool operator==(const RootKey& o) const noexcept { return p == o.p && d == o.d; }
    };
    struct RootHash {
        size_t operator()(const RootKey& k) const noexcept {
            return reinterpret_cast<size_t>(k.p) ^ (reinterpret_cast<size_t>(k.d) * 1315423911ULL);
        }
    };
    std::unordered_map<RootKey, std::unique_ptr<TrieNode>, RootHash> roots;
    std::unordered_map<int32_t, std::shared_ptr<const Dyn>> canon_dyns;
};

void binary_advance_top(const BlasLapack& bl, int32_t n, int32_t N, const Matrix& E0_top,
                        int64_t K, std::vector<double>& z) {
    if (K <= 0 || n <= 0) return;
    Matrix pow_E = E0_top;
    Matrix acc = Matrix::zeros(n, N);
    Matrix tmp(n, N);
    int64_t rem = K;
    while (rem > 0) {
        if (rem & 1LL) {
            for (size_t i = 0; i < acc.size(); ++i) tmp.data[i] = acc.data[i] + pow_E.data[i];
            bl.gemm(false, false, n, N, n, 1.0, acc.ptr(), N, pow_E.ptr(), N, 1.0, tmp.ptr(), N);
            acc.data.swap(tmp.data);
        }
        rem >>= 1;
        if (rem > 0) {
            for (size_t i = 0; i < pow_E.size(); ++i) tmp.data[i] = pow_E.data[i];
            bl.gemm(false, false, n, N, n, 1.0, pow_E.ptr(), N, pow_E.ptr(), N, 2.0, tmp.ptr(), N);
            pow_E.data.swap(tmp.data);
        }
    }
    std::vector<double> inc(n);
    bl.gemv(false, n, N, 1.0, acc.ptr(), z.data(), 0.0, inc.data());
    for (int32_t i = 0; i < n; ++i) z[i] += inc[i];
}

} // namespace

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
      gv_end(std::move(rec.gv_end)),
      viq_audit(std::move(rec.viq_audit)),
      has_viq_audit(rec.has_viq_audit),
      near_ideal(rec.near_ideal),
      canonical_peaks(rec.canonical_peaks),
      store_integrals(rec.store_integrals) {}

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

void SimResult::eval_expr_row(const Alg& alg, const double* coef, double c0, std::vector<double>& r_out) const {
    const int32_t N = net->N;
    const int32_t n_out = net->n_out;
    r_out.assign(N, 0.0);
    if (coef) {
        for (int32_t j = 0; j < n_out; ++j) {
            double cj = coef[j];
            if (cj == 0.0) continue;
            const double* yr = alg.Y.row(j);
            for (int32_t c = 0; c < N; ++c) r_out[c] += cj * yr[c];
        }
    }
    r_out[net->n + net->ic] += c0;
}

void SimResult::eval_piece_row(const FactoredPiece& p, const double* coef, double c0, std::vector<double>& r_out) const {
    eval_expr_row(*p.alg, coef, c0, r_out);
    if (!p.sliding) return;
    std::vector<double> rb;
    for (size_t b = 1; b < p.algs.size(); ++b) {
        eval_expr_row(*p.algs[b], coef, c0, rb);
        r_out.insert(r_out.end(), rb.begin(), rb.end());
    }
}

const Matrix& SimResult::piece_Y(const FactoredPiece& p) const {
    if (!p.sliding) return p.alg->Y;
    std::lock_guard<std::mutex> lk(pair_mtx_);
    auto it = pair_Y_.find(&p);
    if (it != pair_Y_.end()) return it->second;
    const int32_t nc = p.alg->Y.cols;
    Matrix P(p.alg->Y.rows, static_cast<int32_t>(p.algs.size()) * nc, 0.0);
    for (size_t b = 0; b < p.algs.size(); ++b) {
        const Matrix& Yb = p.algs[b]->Y;
        for (int32_t i = 0; i < Yb.rows; ++i)
            for (int32_t j = 0; j < nc; ++j) P(i, static_cast<int32_t>(b) * nc + j) = Yb(i, j);
    }
    return pair_Y_.emplace(&p, std::move(P)).first->second;
}

double SimResult::integral_expr(const double* coef, double c0) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    int32_t single = single_pure_output(coef, c0);
    if (single >= 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_I1_) return I1_[single];
    }
    std::vector<double> r;
    double acc = 0.0;
    for (const auto& p : pieces) {
        eval_piece_row(*p,coef, c0, r);
        acc += p->precise ? p->precise_expression(coef, c0, p->duration()) : p->lin_one(r.data());
    }
    return acc;
}

double SimResult::avg_expr(const double* coef, double c0) const {
    double sp = span();
    return (sp > 0.0) ? (integral_expr(coef, c0) / sp) : 0.0;
}

double SimResult::integral_sq_expr(const double* coef, double c0) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    int32_t single = single_pure_output(coef, c0);
    if (single >= 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_I2_) return I2_[single];
    }
    std::vector<double> r;
    double acc = 0.0;
    for (const auto& p : pieces) {
        eval_piece_row(*p,coef, c0, r);
        acc += p->precise ? p->precise_expr_product(coef, c0, nullptr, 0.0) : p->quad_one(r.data(), nullptr);
    }
    return acc;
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
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    std::vector<double> ra, rb;
    double acc = 0.0;
    for (const auto& p : pieces) {
        eval_piece_row(*p,coef_a, c0_a, ra);
        eval_piece_row(*p,coef_b, c0_b, rb);
        acc += p->precise ? p->precise_expr_product(coef_a, c0_a, coef_b, c0_b) : p->quad_one(ra.data(), rb.data());
    }
    return acc;
}

double SimResult::energy_element(const std::string& el_name) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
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
    double acc = 0.0;
    std::vector<double> tmp;
    const int32_t np = static_cast<int32_t>(vr.size());
    for (const auto& p : pieces) {
        p->quad_many_indexed(piece_Y(*p),vr.data(), ir.data(), np, tmp);
        for (double v : tmp) acc += v;
    }
    return acc;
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
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_I1_) return;
    const int32_t n_out = net->n_out;
    I1_.assign(n_out, 0.0);
    std::vector<double> tmp;
    for (const auto& p : pieces) {
        p->lin_many(piece_Y(*p),tmp);
        for (int32_t i = 0; i < n_out; ++i) I1_[i] += tmp[i];
    }
    has_I1_ = true;
    has_totals_ = has_I1_ && has_I2_;
}

void SimResult::ensure_I2() const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_I2_) return;
    const int32_t n_out = net->n_out;
    I2_.assign(n_out, 0.0);
    std::vector<double> tmp;
    for (const auto& p : pieces) {
        p->quad_many(piece_Y(*p),nullptr, tmp);
        for (int32_t i = 0; i < n_out; ++i) I2_[i] += tmp[i];
    }
    has_I2_ = true;
    has_totals_ = has_I1_ && has_I2_;
}

void SimResult::ensure_vi() const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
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
            p->quad_many_indexed(piece_Y(*p),vr.data(), ir.data(), npairs, tmp);
            for (int32_t i = 0; i < npairs; ++i) vi_pair_acc[i] += tmp[i];
        }
    }
    vi_list_.clear();
    vi_map_.clear();
    for (const auto& de : net->diag_elements) {
        if (de.kind == 9) continue; // skip K
        vi_map_[de.name] = 0.0;
    }
    for (int32_t i = 0; i < npairs; ++i) {
        vi_map_[net->el_vi_pairs[i].el_name] += vi_pair_acc[i];
    }
    for (const auto& de : net->diag_elements) {
        if (de.kind == 9) continue;
        vi_list_.emplace_back(de.name, vi_map_[de.name]);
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
    double dE = (sp > 0.0) ? ((stored_energy(nullptr, true) - stored_energy(nullptr, false)) / sp) : 0.0;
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

double SimResult::stored_energy(const double* z_or_null, bool at_end) const {
    const double* x = z_or_null ? z_or_null : (at_end ? z1.data() : z0.data());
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

namespace {
// output values of a piece of a precise configuration (python: result._precise_values): from its recorded binary64
// states where the output row r does not cancel there (|terms| <= 32 |value|: the state's rounding reaches the value
// by at most 32 eps), on its pair trajectory where it does (e.g. a current read across a small resistance)
void precise_values(const FactoredPiece& piece, const double* coef, double c0, const std::vector<double>& r,
                    const double* offsets, const double* states, int32_t count, double* out) {
    const int32_t N = static_cast<int32_t>(r.size());
    std::vector<double> refine;
    std::vector<int32_t> index;
    for (int32_t i = 0; i < count; ++i) {
        const double* z = states + static_cast<size_t>(i) * N;
        double value = 0.0, magnitude = 0.0;
        for (int32_t c = 0; c < N; ++c) {
            value += r[c] * z[c];
            magnitude += std::abs(r[c] * z[c]);
        }
        out[i] = value;
        // the state's rounding reaches the value by eps |terms|: a sample is read in binary64 where that is at most 32 eps
        // of the value (5 bits, the accuracy accepted for a binary64 sample and the trigger of the record's refined
        // moments), on the pair trajectory beyond it (python: result._precise_values)
        if (magnitude > 32.0 * std::abs(value)) {
            index.push_back(i);
            refine.push_back(offsets[i]);
        }
    }
    if (index.empty()) return;
    std::vector<double> values(index.size());
    piece.precise_samples(coef, c0, refine.data(), static_cast<int32_t>(index.size()), values.data());
    for (size_t k = 0; k < index.size(); ++k) out[index[k]] = values[k];
}

// the output row of an expression on a piece of a precise configuration: the row from the exact stamps, rounded once
// (the binary64 output rows of a stiff configuration carry the condition of its solve)
void precise_row_values(const FactoredPiece& piece, const double* coef, double c0, std::vector<double>& r) {
    r = piece.precise_row(coef, c0).hi;
}

// whether an output row cancels at either end of a piece (the test of precise_values)
bool cancels(const FactoredPiece& piece, const std::vector<double>& r) {
    for (const auto* z : {piece.za.data(), piece.zb.data()}) {
        double value = 0.0, magnitude = 0.0;
        for (size_t c = 0; c < r.size(); ++c) {
            value += r[c] * z[c];
            magnitude += std::abs(r[c] * z[c]);
        }
        if (magnitude > 32.0 * std::abs(value)) return true;
    }
    return false;
}
} // namespace

void SimResult::wave(const double* coef, double c0, bool include_events,
                     std::vector<double>& t_out, std::vector<double>& y_out) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    const int32_t N = net->N;
    std::vector<double> ts_raw, ys_raw;
    std::vector<double> r;
    for (const auto& blk : samples) {
        const int32_t ns = static_cast<int32_t>(blk.t.size());
        if (ns == 0) continue;
        const auto& piece = *pieces[blk.piece_idx];
        std::vector<double> dur(ns), y_blk(ns);
        for (int32_t i = 0; i < ns; ++i) dur[i] = blk.t[i] - piece.ta;
        if (piece.precise && g_refine_samples) {
            precise_row_values(piece, coef, c0, r);
            precise_values(piece, coef, c0, r, dur.data(), blk.Z.ptr(), ns, y_blk.data());
        } else {
            eval_piece_row(piece, coef, c0, r);
            piece.output_values(r.data(), dur.data(), blk.Z.ptr(), ns, y_blk.data());
        }
        ts_raw.insert(ts_raw.end(), blk.t.begin(), blk.t.end());
        ys_raw.insert(ys_raw.end(), y_blk.begin(), y_blk.end());
    }
    const size_t n_uniform = ts_raw.size();
    if (include_events) {
        std::vector<double> st(static_cast<size_t>(2) * N);
        double durs[2];
        double vals[2];
        for (const auto& piece : pieces) {
            if (piece->precise && g_refine_samples) {
                precise_row_values(*piece, coef, c0, r);
                durs[0] = 0.0;
                durs[1] = piece->duration();
                std::memcpy(st.data(), piece->za.data(), static_cast<size_t>(N) * sizeof(double));
                std::memcpy(st.data() + N, piece->zb.data(), static_cast<size_t>(N) * sizeof(double));
                precise_values(*piece, coef, c0, r, durs, st.data(), 2, vals);
            } else {
                eval_piece_row(*piece,coef, c0, r);
                durs[0] = 0.0;
                durs[1] = piece->tb - piece->ta;
                std::memcpy(st.data(), piece->za.data(), static_cast<size_t>(N) * sizeof(double));
                std::memcpy(st.data() + N, piece->zb.data(), static_cast<size_t>(N) * sizeof(double));
                piece->output_values(r.data(), durs, st.data(), 2, vals);
            }
            ts_raw.push_back(piece->ta);
            ts_raw.push_back(piece->tb);
            ys_raw.push_back(vals[0]);
            ys_raw.push_back(vals[1]);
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

void SimResult::uniform_samples(const double* coef, double c0,
                                std::vector<double>& t_out, std::vector<double>& y_out) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    wave(coef, c0, false, t_out, y_out);
}

void SimResult::integral_wave(const double* coef, double c0,
                              std::vector<double>& t_out, std::vector<double>& y_out) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    t_out.clear();
    y_out.clear();
    const size_t np = pieces.size();
    std::vector<double> tot(np + 1, 0.0);
    std::vector<double> r;
    for (size_t k = 0; k < np; ++k) {
        eval_piece_row(*pieces[k],coef, c0, r);
        tot[k + 1] = tot[k] + (pieces[k]->precise ? pieces[k]->precise_expression(coef, c0, pieces[k]->duration())
                                               : pieces[k]->lin_one(r.data()));
    }
    for (const auto& blk : samples) {
        if (!blk.has_Ic && !store_integrals) {
            throw PwlException(PWL_ERR_PWL, "run recorded without integrals");
        }
        const auto& piece = *pieces[blk.piece_idx];
        eval_piece_row(*pieces[blk.piece_idx],coef, c0, r);
        const size_t nb = blk.t.size();
        std::vector<double> dts(nb), part(nb);
        for (size_t q = 0; q < nb; ++q) dts[q] = blk.t[q] - piece.ta;
        if (piece.precise) {
            for (size_t q = 0; q < nb; ++q) part[q] = piece.precise_expression(coef, c0, dts[q]);
        } else piece.partial_integrals(r.data(), dts.data(), static_cast<int32_t>(nb), part.data());
        for (size_t q = 0; q < nb; ++q) {
            t_out.push_back(blk.t[q]);
            y_out.push_back(tot[blk.piece_idx] + part[q]);
        }
    }
}

std::shared_ptr<const Dyn> SimResult::get_piece_dyn(const FactoredPiece& piece) const {
    if (!piece.canonical_peaks) {
        if (auto d = piece.dyn_weak.lock()) return d;
        auto d = cache->dynamics(piece.alg);
        piece.dyn_weak = d;      // not pinned: the cache's budget decides how long it lives
        return d;
    }
    auto d = piece.dyn;
    bool match = (d && d->h == piece.canon_h && d->L == piece.canon_levels &&
                  d->get_power_width() == piece.canon_chunk);
    if (match) return d;

    auto rebuilt = std::make_shared<Dyn>();
    const int32_t n = net->n;
    const int32_t N = net->N;
    rebuilt->n = n;
    rebuilt->N = N;
    rebuilt->h = piece.canon_h;
    rebuilt->L = piece.canon_levels;
    rebuilt->use_blocks = cache->options().use_blocks;
    // the same construction as ConfigurationCache::dynamics (levels 0..Lm now, the finer ones on demand)
    rebuilt->Lm = dyn_matrix_levels(piece.alg->M_top.norm1() * piece.canon_h, piece.canon_levels, n, N);
    rebuilt->proj = manifold_map(piece.alg->cons, n, net->m);
    if (piece.precise && d) {
        rebuilt->Lm = d->Lm;
        rebuilt->E_top = d->E_top;
    } else {
        rebuilt->E_top = expm_e_top(piece.alg->M, n, piece.canon_h, rebuilt->Lm,
                                    TAYLOR_NORM_LIMIT, rebuilt->use_blocks);
        for (int32_t l = 0; l <= rebuilt->Lm && l <= rebuilt->L; ++l) {
            project_top(rebuilt->E_top[static_cast<size_t>(l)], rebuilt->proj, n, 0.0, 1.0);
        }
    }
    rebuilt->E_top.resize(static_cast<size_t>(piece.canon_levels + 1));
    rebuilt->M_src = piece.alg->M;
    if (rebuilt->Lm >= rebuilt->L) rebuilt->fine_ready.store(true, std::memory_order_relaxed);
    if (n > 0 && !rebuilt->E_top.empty()) {
        rebuilt->E0_xx.resize(n, n);
        for (int32_t r = 0; r < n; ++r) {
            std::memcpy(rebuilt->E0_xx.row(r), rebuilt->E_top[0].row(r),
                        static_cast<size_t>(n) * sizeof(double));
        }
    }
    rebuilt->power_width = piece.canon_chunk;
    if (piece.canon_chunk > 0) rebuilt->get_powers(piece.canon_chunk);
    return rebuilt;
}

void SimResult::state_at_piece(const FactoredPiece& piece, double tau,
                               std::vector<double>& z_out, void* trie_memo_void) const {
    const int32_t n = net->n;
    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    if (piece.sliding) {
        // a sliding segment: its flow (python: _SlidingPiece.state)
        z_out.assign(static_cast<size_t>(N), 0.0);
        piece.flow(std::min(std::max(tau, 0.0), piece.tb - piece.ta), z_out.data());
        return;
    }
    if (tau <= 0.0) {
        z_out = piece.za;
        return;
    }
    if (tau >= piece.tb - piece.ta) {
        z_out = piece.zb;
        return;
    }
    auto d = get_piece_dyn(piece);
    const double h = d->h;
    const int32_t L = d->L;
    int64_t K = static_cast<int64_t>(tau / h);
    double rem = tau - static_cast<double>(K) * h;
    if (rem < 0.0) { --K; rem += h; }

    const int32_t nP = std::max<int32_t>(1, d->get_power_width());
    if (K > static_cast<int64_t>(nP) * 256LL || !trie_memo_void) {
        z_out = piece.za;
        if (K > nP) {
            binary_advance_top(bl, n, N, d->E_top[0], K, z_out);
            K = 0;
        } else if (K > 0) {
            auto pblk = d->get_powers(static_cast<int32_t>(K));
            std::vector<double> inc(n);
            if (n > 0) bl.gemv(false, n, N, 1.0, pblk->row_block(static_cast<int32_t>(K - 1)), z_out.data(), 0.0, inc.data());
            for (int32_t i = 0; i < n; ++i) z_out[i] += inc[i];
        }
        if (rem > 0.0 && n > 0) {
            auto bits = dyadic_bits(rem / h, L);
            std::vector<double> inc(n);
            for (int32_t l : bits) {
                bl.gemv(false, n, N, 1.0, d->E(l).ptr(), z_out.data(), 0.0, inc.data());
                for (int32_t i = 0; i < n; ++i) z_out[i] += inc[i];
            }
        }
        return;
    }

    auto* memo = static_cast<PeakTrie*>(trie_memo_void);
    PeakTrie::RootKey rk{&piece, d.get()};
    auto rit = memo->roots.find(rk);
    if (rit == memo->roots.end()) {
        auto root = std::make_unique<TrieNode>();
        root->z = piece.za;
        rit = memo->roots.emplace(rk, std::move(root)).first;
    }
    TrieNode* cur = rit->second.get();
    auto pblk = d->get_powers(static_cast<int32_t>(std::min<int64_t>(std::max<int64_t>(K, 1), nP)));
    std::vector<double> inc(n);

    while (K > 0) {
        int32_t k = static_cast<int32_t>(std::min<int64_t>(K, nP));
        int64_t token = k;
        auto it = cur->kids.find(token);
        if (it == cur->kids.end()) {
            auto nx = std::make_unique<TrieNode>();
            nx->z = cur->z;
            if (n > 0) {
                bl.gemv(false, n, N, 1.0, pblk->row_block(k - 1), cur->z.data(), 0.0, inc.data());
                for (int32_t i = 0; i < n; ++i) nx->z[i] += inc[i];
            }
            it = cur->kids.emplace(token, std::move(nx)).first;
        }
        cur = it->second.get();
        K -= k;
    }
    if (rem > 0.0) {
        auto bits = dyadic_bits(rem / h, L);
        for (int32_t l : bits) {
            int64_t token = -static_cast<int64_t>(l);
            auto it = cur->kids.find(token);
            if (it == cur->kids.end()) {
                auto nx = std::make_unique<TrieNode>();
                nx->z = cur->z;
                if (n > 0) {
                    bl.gemv(false, n, N, 1.0, d->E(l).ptr(), cur->z.data(), 0.0, inc.data());
                    for (int32_t i = 0; i < n; ++i) nx->z[i] += inc[i];
                }
                it = cur->kids.emplace(token, std::move(nx)).first;
            }
            cur = it->second.get();
        }
    }
    z_out = cur->z;
}

double SimResult::value(const double* coef, double c0, double t) const {
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    if (pieces.empty()) throw PwlException(PWL_ERR_INPUT, "result has no pieces");
    if (t < t0 || t > t1) {
        throw PwlException(PWL_ERR_INPUT, "time out of recorded span");
    }
    // Several physical intervals may share a rounded time at the end of the span.
    // a single value of a precise piece is read on its pair trajectory (the binary64 state carries the stepping's
    // rounding); waveforms and peaks read it there only where the output cancels
    if (t == t1 && t != t0 && pieces.back()->precise && g_refine_samples)
        return pieces.back()->precise_boundary(coef, c0, true);
    size_t idx = pieces.size() - 1;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (t <= pieces[i]->tb || i + 1 == pieces.size()) {
            idx = i;
            break;
        }
    }
    const auto& piece = *pieces[idx];
    double dt = t - piece.ta;
    if (piece.precise && g_refine_samples) {
        if (t == piece.ta || t == piece.tb) return piece.precise_boundary(coef, c0, t != piece.ta);
        double value;
        piece.precise_samples(coef, c0, &dt, 1, &value);
        return value;
    }
    std::vector<double> z_at, r;
    state_at_piece(piece, dt, z_at, nullptr);
    eval_piece_row(piece, coef, c0, r);
    double val = 0.0;
    piece.output_values(r.data(), &dt, z_at.data(), 1, &val);
    return val;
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
    auto Es = expm_e_top(alg.M, net->n, step, 0, TAYLOR_NORM_LIMIT, cache ? cache->options().use_blocks : true);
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
    auto chain = expm_e_top(alg.M, net->n, top, levels, TAYLOR_NORM_LIMIT, cache ? cache->options().use_blocks : true);
    std::lock_guard<std::mutex> lk(step_mtx_);
    for (int32_t l = 0; l <= levels; ++l) {
        const double step = std::ldexp(top, -l);
        std::memcpy(&key.step_bits, &step, sizeof(double));
        step_cache_.emplace(key, std::make_shared<const Matrix>(std::move(chain[static_cast<size_t>(l)])));
    }
}

PeakResult SimResult::peak_sampled(const double* coef, double c0, int32_t ncand) const {
    // sampled method: candidates are the sampled values (uniform samples, both ends of every piece); the ncand
    // largest (smallest) of different pieces / times are refined by bisection on the sign of the derivative
    // r M z between their neighbouring candidate times in the piece (states composed from the piece start).
    const int32_t n = net->n;
    const int32_t N = net->N;
    std::vector<double> tt, yy;
    std::vector<int32_t> pp;
    std::vector<double> r;
    // the value of a row at a state: the averaged output inside a sliding segment
    auto value_at = [&](const FactoredPiece& pc, const double* z) {
        if (!pc.sliding) return dot_n(N, r.data(), z);
        double v = 0.0, dummy = 0.0;
        pc.output_values(r.data(), &dummy, z, 1, &v);
        return v;
    };
    for (const auto& blk : samples) {
        eval_piece_row(*pieces[blk.piece_idx], coef, c0, r);
        for (size_t i = 0; i < blk.t.size(); ++i) {
            tt.push_back(blk.t[i]);
            yy.push_back(value_at(*pieces[blk.piece_idx], blk.Z.row(static_cast<int32_t>(i))));
            pp.push_back(blk.piece_idx);
        }
    }
    for (size_t k = 0; k < pieces.size(); ++k) {
        eval_piece_row(*pieces[k], coef, c0, r);
        tt.push_back(pieces[k]->ta); yy.push_back(value_at(*pieces[k], pieces[k]->za.data())); pp.push_back(static_cast<int32_t>(k));
        tt.push_back(pieces[k]->tb); yy.push_back(value_at(*pieces[k], pieces[k]->zb.data())); pp.push_back(static_cast<int32_t>(k));
    }
    PeakResult out;
    if (tt.empty()) return out;
    const double sp = std::max(span(), 1e-300);
    PeakTrie trie;
    std::vector<double> z0, z1, zm, rd(N);
    int64_t bisections = 0, states = 0;
    for (int sgn_i = 0; sgn_i < 2; ++sgn_i) {
        const double sgn = sgn_i == 0 ? 1.0 : -1.0;
        std::vector<size_t> order(tt.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return -sgn * yy[a] < -sgn * yy[b]; });
        double best_v = sgn * -INF, best_t = 0.0;
        bool has_t = false;
        std::set<std::pair<int32_t, long long>> seen;
        const size_t lim = std::min(order.size(), static_cast<size_t>(std::max(4 * ncand, 8)));
        for (size_t oi = 0; oi < lim; ++oi) {
            const size_t j = order[oi];
            const int32_t k = pp[j];
            auto tag = std::make_pair(k, static_cast<long long>(std::nearbyint(tt[j] / sp * 1e6)));
            if (seen.count(tag)) continue;
            seen.insert(tag);
            if (static_cast<int32_t>(seen.size()) > ncand) break;
            const auto& p = *pieces[k];
            if (p.sliding) {
                // (no derivative refinement inside a sliding segment: its sampled values)
                const double v = yy[j];
                if (sgn * v > sgn * best_v) { best_v = v; best_t = tt[j]; has_t = true; }
                continue;
            }
            const Alg& a = *p.alg;
            eval_expr_row(a, coef, c0, r);
            std::fill(rd.begin(), rd.end(), 0.0);
            for (int32_t q = 0; q < n; ++q) {
                const double rq = r[q];
                if (rq == 0.0) continue;
                const double* mr = a.M_top.row(q);
                for (int32_t c = 0; c < N; ++c) rd[c] += rq * mr[c];
            }
            std::vector<double> ts_k{p.ta, p.tb};
            for (size_t q = 0; q < tt.size(); ++q) if (pp[q] == k) ts_k.push_back(tt[q]);
            std::sort(ts_k.begin(), ts_k.end());
            ts_k.erase(std::unique(ts_k.begin(), ts_k.end()), ts_k.end());
            std::vector<double> kept;
            for (double v : ts_k) if (v >= p.ta && v <= p.tb) kept.push_back(v);
            const size_t pos = static_cast<size_t>(std::lower_bound(kept.begin(), kept.end(), tt[j]) - kept.begin());
            const double lo = kept[pos > 0 ? pos - 1 : 0];
            const double hi = kept[std::min(pos + 1, kept.size() - 1)];
            std::vector<std::pair<double, double>> cands{{yy[j], tt[j]}};
            const double brackets[2][2] = {{lo, tt[j]}, {tt[j], hi}};
            for (const auto& br : brackets) {
                const double u0 = br[0], u1 = br[1];
                if (u1 <= u0) continue;
                state_at_piece(p, u0 - p.ta, z0, &trie);
                state_at_piece(p, u1 - p.ta, z1, &trie);
                states += 2;
                const double d0 = sgn * dot_n(N, rd.data(), z0.data());
                const double d1 = sgn * dot_n(N, rd.data(), z1.data());
                if (d0 > 0.0 && d1 < 0.0) {
                    ++bisections;
                    double a_ = u0, b_ = u1;
                    for (int it = 0; it < 60; ++it) {
                        const double m_ = 0.5 * (a_ + b_);
                        if (b_ - a_ <= 1e-15 * std::max(std::abs(m_), 1e-300)) break;
                        state_at_piece(p, m_ - p.ta, zm, &trie);
                        ++states;
                        if (sgn * dot_n(N, rd.data(), zm.data()) > 0.0) a_ = m_; else b_ = m_;
                    }
                    state_at_piece(p, 0.5 * (a_ + b_) - p.ta, zm, &trie);
                    ++states;
                    cands.emplace_back(dot_n(N, r.data(), zm.data()), 0.5 * (a_ + b_));
                }
            }
            for (const auto& cv : cands) {
                if (sgn * cv.first > sgn * best_v) { best_v = cv.first; best_t = cv.second; has_t = true; }
            }
        }
        if (sgn_i == 0) { out.max = best_v; out.t_max = best_t; out.has_t_max = has_t; }
        else { out.min = best_v; out.t_min = best_t; out.has_t_min = has_t; }
    }
    peak_roots_.fetch_add(bisections, std::memory_order_relaxed);
    peak_states_.fetch_add(states, std::memory_order_relaxed);
    return out;
}

namespace {

// The first step resolves the fastest decay. The oscillation frequency
// limits the spacing after the initial layer.
template<class Visit>
void extrema_mesh(const Alg& alg, double duration, Visit visit) {
    alg.ensure_eigvals();
    const double omega = alg.eig_omega_max, decay = alg.eig_decay_max;
    const double width = omega == 0.0 ? duration : std::min(duration, 3.14159265358979323846 / (4.0 * omega));
    double step = decay == 0.0 ? width : std::min(width, 0.25 / decay);
    double cur = 0.0;
    while (cur < duration) {
        double end = std::min(duration, cur + step);
        double used = end == cur + step ? step : 0.0;
        if (end <= cur) {
            end = std::min(duration, std::nextafter(cur, INF));
            used = 0.0;
        }
        visit(end, used);
        cur = end;
        step = std::min(width, 2.0 * step);
    }
}

void precise_extrema(const FactoredPiece& piece, const double* coef, double c0, PeakResult& out) {
    // python: result._precise_extrema with _FactoredPiece.precise_observer: the output and its time derivative (the
    // row times the generator, in pair arithmetic) read on the pair trajectory at the mesh points, a sign change of the
    // derivative bisected in local time to adjacent offsets; an output whose second derivative row is zero is read at
    // the ends only
    FactoredPiece::PreciseSampler sampler(piece);
    const int32_t n = piece.net->n;
    const auto& M = piece.precise->pair_M->rows;
    const PairState row = piece.precise_row(coef, c0);
    PairMatrix head(1, n);
    std::copy_n(row.hi.begin(), n, head.hi.row(0));
    std::copy_n(row.lo.begin(), n, head.lo.row(0));
    const PairMatrix slope = pair_matmul(head, M, 1, n);
    std::copy_n(slope.hi.row(0), n, head.hi.row(0));
    std::copy_n(slope.lo.row(0), n, head.lo.row(0));
    const PairMatrix second = pair_matmul(head, M, 1, n);
    bool curved = false;
    for (int32_t j = 0; j < second.cols(); ++j) curved = curved || second.hi(0, j) != 0.0 || second.lo(0, j) != 0.0;
    PairState rate(slope.cols());
    std::copy_n(slope.hi.row(0), slope.cols(), rate.hi.begin());
    std::copy_n(slope.lo.row(0), slope.cols(), rate.lo.begin());
    auto observe = [&](double offset, double& value, double& derivative) {
        const auto& state = sampler.state(offset);
        double low;
        pair_dot(row.hi.data(), row.lo.data(), state.hi.data(), state.lo.data(), row.size(), value, low);
        pair_dot(rate.hi.data(), rate.lo.data(), state.hi.data(), state.lo.data(), rate.size(), derivative, low);
    };
    auto record = [&](double offset, double y) {
        if (y < out.min) { out.min = y; out.t_min = piece.ta + offset; out.has_t_min = true; }
        if (y > out.max) { out.max = y; out.t_max = piece.ta + offset; out.has_t_max = true; }
    };
    const double duration = piece.duration();
    double left = 0.0, value, before;
    observe(left, value, before);
    record(left, value);
    if (!curved || duration <= 0.0) {
        double derivative;
        observe(duration, value, derivative);
        record(duration, value);
        return;
    }
    extrema_mesh(*piece.alg, duration, [&](double right, double) {
        double at_right, after;
        observe(right, at_right, after);
        if ((before < 0 && 0 < after) || (before > 0 && 0 > after)) {
            // An early extremum can be much closer to the opening than one
            // ulp of the entire interval. Bisect in local time until adjacent.
            double lo = left, hi = right, mid, candidate, derivative;
            for (;;) {
                mid = lo + (hi - lo) * 0.5;
                observe(mid, candidate, derivative);
                if (mid == lo || mid == hi || derivative == 0) break;
                if ((derivative > 0) == (before > 0)) lo = mid;
                else hi = mid;
            }
            record(mid, candidate);
        }
        record(right, at_right);
        left = right;
        before = after;
    });
}
} // namespace

std::shared_ptr<const SimResult::MeshGrid> SimResult::mesh_grid(const FactoredPiece& piece, int64_t& states) const {
    {
        std::lock_guard<std::mutex> lk(grid_mtx_);
        auto it = grid_cache_.find(&piece);
        if (it != grid_cache_.end()) return it->second;
    }
    const Alg& a = *piece.alg;
    const int32_t n = net->n;
    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    auto g = std::make_shared<MeshGrid>();
    std::vector<double> nominal{0.0};   // the step that produced each mesh point (0: not a plain step)
    g->mesh.push_back(0.0);
    extrema_mesh(a, piece.duration(), [&](double end, double used) {
        g->mesh.push_back(end);
        nominal.push_back(used);
    });
    const size_t nm = g->mesh.size();
    g->grid.resize(nm * static_cast<size_t>(N));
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
    std::memcpy(g->grid.data(), piece.za.data(), static_cast<size_t>(N) * sizeof(double));
    std::memcpy(g->grid.data() + (nm - 1) * N, piece.zb.data(), static_cast<size_t>(N) * sizeof(double));
    // Mesh states by stepping: z(t_i) = z(t_{i-1}) + E(s_i) z(t_{i-1}), E(s) = e^{M s} - I for the nominal step s_i
    // (cached per configuration and step).  The rates only bracket the stationary points; the roots and the extreme
    // values use states composed from the piece start.  A point not reached by a plain step (degenerate spacing) is
    // composed from the start.
    PeakTrie trie;
    std::vector<double> zc(piece.za);
    std::vector<double> inc(static_cast<size_t>(std::max(n, 1)));
    for (size_t i = 1; i + 1 < nm; ++i) {
        if (nominal[i] > 0.0 && n > 0) {
            auto E = mesh_step(a, nominal[i]);
            bl.gemv(false, n, N, 1.0, E->ptr(), zc.data(), 0.0, inc.data());
            for (int32_t q = 0; q < n; ++q) zc[q] += inc[q];
        } else {
            state_at_piece(piece, g->mesh[i], zc, &trie);
            ++states;
        }
        std::memcpy(g->grid.data() + i * N, zc.data(), static_cast<size_t>(N) * sizeof(double));
    }
    const size_t bytes = (g->grid.size() + nm) * sizeof(double);
    const double budget = cache ? cache->options().cache_mb * 1048576.0 : 0.0;
    std::lock_guard<std::mutex> lk(grid_mtx_);
    if (static_cast<double>(grid_bytes_ + bytes) <= budget && grid_cache_.emplace(&piece, g).second) grid_bytes_ += bytes;
    return g;
}
PeakResult SimResult::peak(const double* coef, double c0, int32_t mode, int32_t ncand) const {
    const bool exact = mode < 0 ? ((extras & EXTRA_EXACT_PEAKS) != 0) : (mode != 0);
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
    if (!exact) return peak_sampled(coef, c0, ncand);
    PeakResult out;
    const int32_t n = net->n;
    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    std::vector<double> r_precise;
    struct Rows {
        std::vector<double> r, rd, curvature;
        bool curved = false;
    };
    std::unordered_map<const Alg*, Rows> rows_of;
    int64_t roots_solved = 0, states = 0;
    struct Count {
        std::atomic<int64_t>& to;
        int64_t& value;
        ~Count() { to.fetch_add(value, std::memory_order_relaxed); }
    } count_roots{peak_roots_, roots_solved}, count_states{peak_states_, states};

    for (const auto& piece : pieces) {
        if (piece->precise && g_refine_samples) [[unlikely]] {
            // an output that cancels at an end of the piece: its extrema on the pair trajectory
            precise_row_values(*piece, coef, c0, r_precise);
            if (cancels(*piece, r_precise)) {
                precise_extrema(*piece, coef, c0, out);
                continue;
            }
        }
        if (piece->sliding) {
            // the averaged output at the ends and at its stationary points along the segment's flow (python:
            // Result._peak_exact, _SlidingPiece.extrema)
            std::vector<double> r2;
            eval_piece_row(*piece, coef, c0, r2);
            double ex[4];
            piece->sliding_extrema(r2.data(), ex);
            if (ex[3] > out.max) { out.max = ex[3]; out.t_max = piece->ta + ex[2]; }
            if (ex[1] < out.min) { out.min = ex[1]; out.t_min = piece->ta + ex[0]; }
            continue;
        }
        const auto& a = *piece->alg;
        // the output row r, its derivative row rd = r M = r[:n] M_top and curvature row rd M, once per configuration
        auto found = rows_of.find(&a);
        if (found == rows_of.end()) {
            Rows rw;
            eval_expr_row(a, coef, c0, rw.r);
            rw.rd.assign(N, 0.0);
            if (n > 0) bl.gemv(true, n, N, 1.0, a.M_top.ptr(), rw.r.data(), 0.0, rw.rd.data());
            rw.curvature.assign(N, 0.0);
            for (int32_t c = 0; c < N; ++c) {
                double acc = 0.0;
                for (int32_t k = 0; k < n; ++k) acc += rw.rd[k] * a.M_top(k, c);
                rw.curvature[c] = acc;
                if (acc != 0.0) rw.curved = true;
            }
            found = rows_of.emplace(&a, std::move(rw)).first;
        }
        const std::vector<double>& r = found->second.r;
        const std::vector<double>& rd = found->second.rd;
        const std::vector<double>& curvature = found->second.curvature;
        const bool any_rdM = found->second.curved;

        double duration = piece->duration();
        std::vector<double> times;
        std::vector<double> states_flat;
        if (duration <= 0.0 || !any_rdM) {
            times = {0.0, duration};
            states_flat.resize(static_cast<size_t>(2) * N);
            std::memcpy(states_flat.data(), piece->za.data(), static_cast<size_t>(N) * sizeof(double));
            std::memcpy(states_flat.data() + N, piece->zb.data(), static_cast<size_t>(N) * sizeof(double));
        } else {
            std::shared_ptr<const MeshGrid> mg;
            {
                timers::Scoped tm_mesh(timers::PEAK_MESH);
                mg = mesh_grid(*piece, states);
            }
            const std::vector<double>& mesh = mg->mesh;
            const std::vector<double>& grid = mg->grid;
            PeakTrie trie;
            const size_t nm = mesh.size();
            std::vector<double> rates(nm), second(nm);
            std::vector<double> z_tmp;
            for (size_t i = 0; i < nm; ++i) {
                rates[i] = dot_n(N, rd.data(), grid.data() + i * N);
                second[i] = dot_n(N, curvature.data(), grid.data() + i * N);
            }
            timers::Scoped tm_roots(timers::PEAK_ROOTS);
            std::vector<double> roots;
            for (size_t i = 1; i + 1 < nm; ++i) {
                if (rates[i] == 0.0) roots.push_back(mesh[i]);
            }
            const double xtol = std::max(std::nextafter(duration, INF) - duration,
                                         std::numeric_limits<double>::min());
            const double rtol = 4.0 * MACHINE_EPSILON;
            auto opposite = [](double a, double b) {
                return (a < 0. && b > 0.) || (a > 0. && b < 0.);
            };
            auto solve = [&](const double* row, double lo, double hi, double left, double right) {
                auto evaluate = [&](double t) -> double {
                    if (t == lo) return left;
                    if (t == hi) return right;
                    state_at_piece(*piece, t, z_tmp, &trie);
                    ++states;
                    return dot_n(N, row, z_tmp.data());
                };
                ++roots_solved;
                return cpp_brentq(evaluate, lo, hi, left, right, xtol, rtol);
            };
            // The turning point of the derivative in the cell i (python: _turning_point): from the cell's left mesh
            // state, steps of the propagator tables (h 2^-l, l = 0 .. L: the base step repeated, then each finer level
            // once) are taken while the curvature row keeps the sign it has at the left end and the step stays inside
            // the cell: the last grid point of level L before its sign change, one table product per step.  mid: its
            // time, slope: the derivative there.
            auto turning_point = [&](size_t i, double& mid, double& slope) {
                auto d = get_piece_dyn(*piece);
                const double cap = mesh[i + 1] - mesh[i];
                const bool negative = second[i] < 0.0;
                std::vector<double> za(grid.begin() + static_cast<std::ptrdiff_t>(i * N),
                                       grid.begin() + static_cast<std::ptrdiff_t>((i + 1) * N));
                std::vector<double> zm(za.size()), inc(static_cast<size_t>(n));
                double off = 0.0;
                for (int32_t l = 0; l <= d->L; ++l) {
                    const double step = std::ldexp(d->h, -l);
                    const Matrix& E = d->E(l);
                    while (off + step < cap) {
                        bl.gemv(false, n, N, 1.0, E.ptr(), za.data(), 0.0, inc.data());
                        zm = za;
                        for (int32_t q = 0; q < n; ++q) zm[q] += inc[q];
                        ++states;
                        const double c = dot_n(N, curvature.data(), zm.data());
                        if (!(negative ? c < 0.0 : c > 0.0)) break;
                        za.swap(zm);
                        off += step;
                        if (l > 0) break;            // a finer level is taken at most once
                    }
                }
                mid = mesh[i] + off;
                slope = dot_n(N, rd.data(), za.data());
            };
            for (size_t i = 0; i + 1 < nm; ++i) {
                const double lo = mesh[i], hi = mesh[i+1], left = rates[i], right = rates[i+1];
                if (opposite(left, right)) {
                    roots.push_back(solve(rd.data(), lo, hi, left, right));
                } else if ((second[i] < 0. && second[i+1] > 0. && left >= 0. && right >= 0.) ||
                           (second[i] > 0. && second[i+1] < 0. && left <= 0. && right <= 0.)) {
                    // A derivative extremum can separate two stationary points: the derivative there, at the turning
                    // point (the sign change of the curvature row) located on the cell's own dyadic grid
                    double mid, slope;
                    turning_point(i, mid, slope);
                    if (mid <= lo || mid >= hi) continue;
                    if (slope == 0.) roots.push_back(mid);
                    if (opposite(left, slope)) roots.push_back(solve(rd.data(), lo, mid, left, slope));
                    if (opposite(slope, right)) roots.push_back(solve(rd.data(), mid, hi, slope, right));
                }
            }
            std::sort(roots.begin(), roots.end());
            times.reserve(roots.size() + 2);
            times.push_back(0.0);
            times.insert(times.end(), roots.begin(), roots.end());
            times.push_back(duration);

            const size_t nt = times.size();
            states_flat.resize(nt * N);
            std::memcpy(states_flat.data(), piece->za.data(), static_cast<size_t>(N) * sizeof(double));
            for (size_t i = 1; i + 1 < nt; ++i) {
                state_at_piece(*piece, times[i], z_tmp, &trie);
                ++states;
                std::memcpy(states_flat.data() + i * N, z_tmp.data(), static_cast<size_t>(N) * sizeof(double));
            }
            std::memcpy(states_flat.data() + (nt - 1) * N, piece->zb.data(), static_cast<size_t>(N) * sizeof(double));
        }

        const int32_t nt = static_cast<int32_t>(times.size());
        std::vector<double> vals(nt);
        timers::Scoped tm_vals(timers::PEAK_VALUES);
        piece->output_values(r.data(), times.data(), states_flat.data(), nt, vals.data());
        for (int32_t i = 0; i < nt; ++i) {
            if (vals[i] < out.min) {
                out.min = vals[i];
                out.t_min = piece->ta + times[i];
                out.has_t_min = true;
            }
            if (vals[i] > out.max) {
                out.max = vals[i];
                out.t_max = piece->ta + times[i];
                out.has_t_max = true;
            }
        }
    }
    return out;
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

    const int32_t N = net->N;
    const auto& bl = BlasLapack::instance();
    const double w = 2.0 * 3.14159265358979323846 / T_use;
    const double g = static_cast<double>(N + 2) * MACHINE_EPSILON;

    std::vector<std::complex<double>> out(static_cast<size_t>(nmax + 1), std::complex<double>(0.0, 0.0));
    const double integral_y = integral_expr(coef, c0);
    out[0] = std::complex<double>(integral_y / T_use, 0.0);

    const int32_t nk = nmax;
    std::vector<double> kw(nk);
    for (int32_t i = 0; i < nk; ++i) kw[i] = static_cast<double>(i + 1) * w;

    const size_t np = pieces.size();
    std::vector<std::vector<double>> rows(np);
    std::vector<double> Sp(np, 0.0);
    double S = 0.0;
    for (size_t pi = 0; pi < np; ++pi) {
        const auto& p = *pieces[pi];
        eval_piece_row(p, coef, c0, rows[pi]);
        double tau = p.duration();
        if (tau > 0.0) {
            double dot_abs = 0.0;
            for (int32_t c = 0; c < N; ++c) {
                dot_abs += std::abs(rows[pi][c]) * (std::abs(p.za[c]) + std::abs(p.zb[c]));
            }
            Sp[pi] = tau * 0.5 * dot_abs;
            S += Sp[pi];
        }
    }

    const double lim = FOURIER_RELATIVE_TOLERANCE * S;
    int32_t n_eform = 0;
    int32_t n_eval = 0;
    std::vector<double> bound(nk, 0.0);

    // Cache complex LU factorizations across pieces by (alg_id, harmonic_idx)
    struct AlgComplexLU {
        bool valid = false;
        std::vector<std::complex<double>> colLU;
        std::vector<int64_t> ipiv;
    };
    struct LUKey {
        int32_t aid;
        int32_t kidx;
        bool operator==(const LUKey& o) const noexcept { return aid == o.aid && kidx == o.kidx; }
    };
    struct LUHash {
        size_t operator()(const LUKey& k) const noexcept {
            return (static_cast<size_t>(k.aid) << 32) ^ static_cast<size_t>(k.kidx);
        }
    };
    std::unordered_map<LUKey, AlgComplexLU, LUHash> lu_cache;
    std::unordered_map<int32_t, double> normM_cache;

    std::vector<std::complex<double>> rhs_buf(N), X_buf(N), Wa_buf(N), rc_buf(N), colA_buf;
    CMatrix aug_M;

    for (size_t pi = 0; pi < np; ++pi) {
        const auto& p = *pieces[pi];
        const double tau = p.duration();
        if (tau <= 0.0 || nk == 0) continue;
        if (p.sliding) {
            // quadrature of the averaged output over the segment (python: _SlidingPiece.fourier_terms)
            n_eval += nk;
            const auto& r2 = rows[pi];
            std::vector<double> yq(p.Zq.rows, 0.0);
            const int32_t nm = static_cast<int32_t>(p.algs.size());
            for (int32_t k = 0; k < p.Zq.rows; ++k) {
                double y = 0.0;
                for (int32_t b = 0; b < nm; ++b) {
                    double yb = 0.0;
                    for (int32_t c = 0; c < N; ++c) yb += r2[static_cast<size_t>(b) * N + c] * p.Zq(k, c);
                    y += p.Wq(k, b) * yb;
                }
                yq[k] = y;
            }
            const auto terms = p.sliding_fourier(yq, kw);
            for (int32_t ki = 0; ki < nk; ++ki)
                out[ki + 1] += std::polar(1., -kw[ki] * (p.ta - t0)) * terms[ki];
            continue;
        }
        const auto& a = *p.alg;
        const int32_t aid = a.id;
        n_eval += nk;

        auto nit = normM_cache.find(aid);
        double normM = (nit != normM_cache.end())
                           ? nit->second
                           : (normM_cache[aid] = matrix_norm1_double(a.M));
        const double e_E = 0.1 * MACHINE_EPSILON * normM * tau * Sp[pi];
        const auto& r = rows[pi];
        for (int32_t c = 0; c < N; ++c) rc_buf[c] = std::complex<double>(r[c], 0.0);

        for (int32_t ki = 0; ki < nk; ++ki) {
            const double w_k = kw[ki];
            bool ok = false;
            double e_R = 0.0;
            std::complex<double> yk(0.0, 0.0);

            if (method != 2) {
                LUKey lk{aid, ki};
                auto lit = lu_cache.find(lk);
                if (lit == lu_cache.end()) {
                    AlgComplexLU fac;
                    colA_buf.resize(static_cast<size_t>(N) * N);
                    // Build col-major M - j * w_k * I
                    for (int32_t col = 0; col < N; ++col) {
                        for (int32_t row = 0; row < N; ++row) {
                            double re = a.M(row, col);
                            double im = (row == col) ? -w_k : 0.0;
                            colA_buf[static_cast<size_t>(col) * N + row] = std::complex<double>(re, im);
                        }
                    }
                    fac.colLU = std::move(colA_buf);
                    fac.valid = (bl.zgetrf_col(N, N, fac.colLU.data(), N, fac.ipiv) == 0);
                    lit = lu_cache.emplace(lk, std::move(fac)).first;
                }
                const AlgComplexLU& fac = lit->second;
                if (fac.valid) {
                    const double ang = -w_k * tau;
                    const std::complex<double> e_mjkwt(std::cos(ang), std::sin(ang));
                    for (int32_t i = 0; i < N; ++i) {
                        rhs_buf[i] = e_mjkwt * p.zb[i] - p.za[i];
                    }
                    X_buf = rhs_buf;
                    Wa_buf = rc_buf;
                    bool s1 = (bl.zgetrs_col('N', N, 1, fac.colLU.data(), N, fac.ipiv, X_buf.data(), N) == 0);
                    // Adjoint is ordinary transpose 'T' (NOT 'C'!)
                    bool s2 = (bl.zgetrs_col('T', N, 1, fac.colLU.data(), N, fac.ipiv, Wa_buf.data(), N) == 0);
                    if (s1 && s2) {
                        bool fin = true;
                        for (int32_t i = 0; i < N; ++i) {
                            if (!std::isfinite(X_buf[i].real()) || !std::isfinite(X_buf[i].imag()) ||
                                !std::isfinite(Wa_buf[i].real()) || !std::isfinite(Wa_buf[i].imag())) {
                                fin = false;
                                break;
                            }
                        }
                        if (fin) {
                            yk = std::complex<double>(0.0, 0.0);
                            for (int32_t i = 0; i < N; ++i) yk += X_buf[i] * r[i];
                            ok = std::isfinite(yk.real()) && std::isfinite(yk.imag());
                            if (ok && method == 0) {
                                e_R = 0.0;
                                for (int32_t row = 0; row < N; ++row) {
                                    std::complex<double> ax(0.0, 0.0);
                                    double abs_ax = 0.0;
                                    const double* mrow = a.M.row(row);
                                    for (int32_t col = 0; col < N; ++col) {
                                        std::complex<double> mij(mrow[col], (row == col) ? -w_k : 0.0);
                                        ax += mij * X_buf[col];
                                        abs_ax += std::abs(mij) * std::abs(X_buf[col]);
                                    }
                                    std::complex<double> res = rhs_buf[row] - ax;
                                    double noise = std::abs(res) +
                                                   g * (abs_ax + std::abs(rhs_buf[row]) +
                                                        std::abs(p.za[row]) + std::abs(p.zb[row]));
                                    e_R += std::abs(Wa_buf[row]) * noise;
                                }
                                ok = (e_R <= lim) || (e_R <= e_E);
                            }
                        }
                    }
                }
            }

            if (ok) {
                bound[ki] += e_R;
            } else {
                // Fallback to complex E-form on augmented [[M - jkw I, za/sz], [0, 0]]
                double max_za = 0.0;
                for (int32_t i = 0; i < N; ++i) max_za = std::max(max_za, std::abs(p.za[i]));
                double sz = (max_za > 0.0) ? std::exp2(std::round(std::log2(max_za))) : 1.0;
                aug_M.resize(N + 1, N + 1);
                std::fill(aug_M.data.begin(), aug_M.data.end(), std::complex<double>(0.0, 0.0));
                for (int32_t row = 0; row < N; ++row) {
                    const double* mrow = a.M.row(row);
                    for (int32_t col = 0; col < N; ++col) {
                        aug_M(row, col) = std::complex<double>(mrow[col], (row == col) ? -w_k : 0.0);
                    }
                    aug_M(row, N) = std::complex<double>(p.za[row] / sz, 0.0);
                }
                CMatrix E_c = expm_e_complex(aug_M, tau);
                yk = std::complex<double>(0.0, 0.0);
                for (int32_t i = 0; i < N; ++i) {
                    yk += (E_c(i, N) * sz) * r[i];
                }
                if (method != 2) ++n_eform;
                else ++n_eform;
                bound[ki] += e_E;
            }

            const double ang0 = -w_k * (p.ta - t0);
            const std::complex<double> ph0(std::cos(ang0), std::sin(ang0));
            out[ki + 1] += ph0 * yk;
        }
    }

    for (int32_t ki = 0; ki < nk; ++ki) out[ki + 1] /= T_use;

    if (info_out) {
        info_out->eform = n_eform;
        info_out->evaluations = n_eval;
        info_out->scale = S / T_use;
        if (nk > 0 && S > 0.0 && method != 1) {
            info_out->has_error_bound = true;
            info_out->error_bound = *std::max_element(bound.begin(), bound.end()) / S;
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
                for (int32_t ki = 0; ki < nk; ++ki) sum2 += std::norm(out[ki + 1]);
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

    std::vector<double> Ij(nd, 0.0), rev(nd, 0.0), fwd(nd, 0.0), q_lin;
    // Each diode contributes its conducting current or its blocking voltage
    // relative to the forward drop. The two audit passes share these readings.
    std::vector<double> openings, sampled;
    // Pieces of the precise flow read the diode currents and voltages on their pair trajectory; binary64
    // stepping (also on tables from the exact stamps) reads them from its binary64 states, whose current readout
    // its configuration's criterion holds within the event tolerance (config.cpp dynamics)
    auto unrounded = [](const FactoredPiece& p) { return p.precise && p.precise->extended; };
    // the pair row of diode j from the exact stamps: its current (on) or its voltage minus the forward drop (off;
    // python: PreciseFlow.Ydi / Ydv), read by pair_dot
    auto diode_value = [&](const FactoredPiece& p, int32_t j, bool on, const PairState& z) {
        const auto& Y = *p.precise->Y;
        const int32_t r = (on ? net->swl_irow : net->swl_vrow)[nsw + j];
        PairState row(N);
        std::copy_n(Y.hi.row(r), N, row.hi.begin());
        std::copy_n(Y.lo.row(r), N, row.lo.begin());
        if (!on) pair_accumulate(row.hi[net->n + net->ic], row.lo[net->n + net->ic], -net->d_vf[j], 0.0);
        double value, low;
        pair_dot(row.hi.data(), row.lo.data(), z.hi.data(), z.lo.data(), N, value, low);
        return value;
    };
    auto measure = [&](const FactoredPiece& p, const PairState& z, std::vector<double>& values) {
        for (int32_t j = 0; j < nd; ++j) {
            const bool on = p.alg->key[nsw + j] != 0;
            const double value = diode_value(p, j, on, z);
            if (on) Ij[j] = std::max(Ij[j], value);
            values.push_back(value);
        }
    };
    for (const auto& p : pieces) {
        if (p->sliding) {
            // a sliding segment: each of its configurations over its share of the time
            for (int which = 0; which < static_cast<int>(p->algs.size()); ++which) {
                const Alg& a = *p->algs[static_cast<size_t>(which)];
                for (int32_t j = 0; j < nd; ++j) {
                    if (!a.key[nsw + j]) continue;
                    double q = 0.0;
                    for (int32_t k = 0; k < p->Zq.rows; ++k) {
                        const double w = p->wq[k] * p->Wq(k, which);
                        q += w * dot_n(N, a.Ydi.row(j), p->Zq.row(k));
                    }
                    if (net->d_xq[j] < 0) {
                        if (q < 0.0) rev[j] += -q;
                        else fwd[j] += q;
                    }
                    Ij[j] = std::max(Ij[j], std::max(dot_n(N, a.Ydi.row(j), p->za.data()),
                                                     dot_n(N, a.Ydi.row(j), p->zb.data())));
                }
            }
            continue;
        }
        const auto& a = *p->alg;
        if (unrounded(*p)) {
            FactoredPiece::PreciseSampler sampler(*p);
            measure(*p, sampler.state(0), openings);
        }
        bool any_on = false;
        for (int32_t j = 0; j < nd; ++j) if (a.key[nsw + j]) { any_on = true; break; }
        if (!any_on) continue;
        p->lin_many(a.Ydi, q_lin);
        // the pair end of the piece: the precise flow's, or read on the trajectory from a binary64 start
        std::unique_ptr<FactoredPiece::PreciseSampler> at_end;
        const PairState* end = nullptr;
        if (unrounded(*p)) {
            if (p->precise->end_pair.empty()) {
                at_end = std::make_unique<FactoredPiece::PreciseSampler>(*p);
                end = &at_end->state(p->precise->duration);
            } else {
                end = &p->precise->end_pair;
            }
        }
        for (int32_t j = 0; j < nd; ++j) {
            if (!a.key[nsw + j]) continue;
            if (net->d_xq[j] < 0) {
                if (q_lin[j] < 0.0) rev[j] += -q_lin[j];
                else fwd[j] += q_lin[j];
            }
            if (unrounded(*p)) {
                Ij[j] = std::max(Ij[j], diode_value(*p, j, true, *end));
            } else {
                double ia = dot_n(N, a.Ydi.row(j), p->za.data());
                double ib = dot_n(N, a.Ydi.row(j), p->zb.data());
                Ij[j] = std::max(Ij[j], std::max(ia, ib));
            }
        }
    }

    for (const auto& blk : samples) {
        const auto& a = *blk.alg;
        const int32_t ns = static_cast<int32_t>(blk.t.size());
        if (ns == 0) continue;
        const auto& pc = *pieces[blk.piece_idx];
        if (unrounded(pc)) {
            FactoredPiece::PreciseSampler sampler(pc);
            for (double t : blk.t) measure(pc, sampler.state(t - pc.ta), sampled);
            continue;
        }
        for (int32_t j = 0; j < nd; ++j) {
            if (!a.key[nsw + j]) continue;
            const double* yr = a.Ydi.row(j);
            for (int32_t s = 0; s < ns; ++s) {
                Ij[j] = std::max(Ij[j], dot_n(N, yr, blk.Z.row(s)));
            }
        }
    }

    bool any_ni = false;
    std::vector<double> ci(nd, INF);
    for (int32_t j = 0; j < nd; ++j) {
        if (near_ideal && net->d_ni[j] && Ij[j] > 0.0) {
            ci[j] = NEAR_IDEAL_CURRENT_FRACTION * Ij[j];
            any_ni = true;
        }
    }

    auto chk_state = [&](const Alg& a, double ts_val, const double* zp, const double* measured = nullptr) {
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
                double V = measured ? measured[j] : dot_n(N, a.Ydv.row(j), zp);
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
                    double neg_i = -(measured ? measured[j] : dot_n(N, a.Ydi.row(j), zp));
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

    size_t sample_index = 0, opening_index = 0;
    for (const auto& blk : samples) {
        const auto& pc = *pieces[blk.piece_idx];
        for (size_t s = 0; s < blk.t.size(); ++s) {
            const auto* measured = unrounded(pc) ? sampled.data() + nd * sample_index++ : nullptr;
            chk_state(*pc.alg, blk.t[s], blk.Z.row(static_cast<int32_t>(s)), measured);
            if (pc.sliding)
                for (size_t b = 1; b < pc.algs.size(); ++b) chk_state(*pc.algs[b], blk.t[s], blk.Z.row(static_cast<int32_t>(s)));
        }
    }
    for (const auto& p : pieces) {
        const auto* measured = unrounded(*p) ? openings.data() + nd * opening_index++ : nullptr;
        chk_state(*p->alg, p->ta, p->za.data(), measured);
        if (p->sliding)
            for (size_t b = 1; b < p->algs.size(); ++b) chk_state(*p->algs[b], p->ta, p->za.data());
    }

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
    ExtrasScope extras_scope_(refine_moments(), refine_samples());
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
    int32_t vr = net->swl_vrow[sw_idx];
    int32_t ir = net->swl_irow[sw_idx];
    SplitResult out;
    for (const auto& p : pieces) {
        if (p->sliding) {
            // a sliding segment: each of its configurations over its share of the time
            const int32_t Nn = static_cast<int32_t>(p->za.size());
            for (int which = 0; which < static_cast<int>(p->algs.size()); ++which) {
                const Alg& a = *p->algs[static_cast<size_t>(which)];
                SplitStateStats& st = a.key[sw_idx] ? out.on : out.off;
                for (int32_t k = 0; k < p->Zq.rows; ++k) {
                    const double w = p->wq[k] * p->Wq(k, which);
                    double iv = 0.0, vv = 0.0;
                    for (int32_t j = 0; j < Nn; ++j) {
                        iv += a.Y(ir, j) * p->Zq(k, j);
                        vv += a.Y(vr, j) * p->Zq(k, j);
                    }
                    st.t += w;
                    st.int_i += w * iv;
                    st.int_i2 += w * iv * iv;
                    st.int_vi += w * vv * iv;
                }
            }
            continue;
        }
        const auto& a = *p->alg;
        SplitStateStats& st = a.key[sw_idx] ? out.on : out.off;
        st.t += p->duration();
        st.int_i += p->precise ? p->precise_output(ir) : p->lin_one(a.Y.row(ir));
        st.int_i2 += p->precise ? p->precise_output_product(ir, ir) : p->quad_one(a.Y.row(ir), nullptr);
        st.int_vi += p->precise ? p->precise_output_product(vr, ir) : p->quad_one(a.Y.row(vr), a.Y.row(ir));
    }
    return out;
}

} // namespace pwlsim
