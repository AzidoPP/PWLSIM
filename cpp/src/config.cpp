#include "pwlsim/config.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/segments.hpp"
#include "pwlsim/timers.hpp"
#include "pwlsim/blas_lapack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pwlsim {

namespace {

void build_guard_rows(const CompiledNet& net, Alg& a, const std::vector<TriggerDef>& triggers) {
    const int32_t nsw = net.nsw;
    const int32_t nd = net.nd;
    const int32_t ncq = net.ncq;
    const int32_t n = net.n;
    const int32_t N = net.N;
    const int32_t ic_col = n + net.ic;

    std::vector<double> rows_flat;
    a.ev_kind.clear();
    a.ev_el.clear();
    std::vector<int32_t> sgn;

    auto push_row = [&](const double* r, int32_t kind, int32_t el, int32_t sg) {
        size_t old_sz = rows_flat.size();
        rows_flat.resize(old_sz + static_cast<size_t>(N), 0.0);
        if (r) std::memcpy(rows_flat.data() + old_sz, r, static_cast<size_t>(N) * sizeof(double));
        a.ev_kind.push_back(kind);
        a.ev_el.push_back(el);
        sgn.push_back(sg);
    };

    std::vector<double> tmp(static_cast<size_t>(N), 0.0);
    for (int32_t j = 0; j < nd; ++j) {
        if (a.key[nsw + j]) {
            if (net.d_xq[j] >= 0) {
                std::fill(tmp.begin(), tmp.end(), 0.0);
                tmp[net.d_xq[j]] = -1.0;
                push_row(tmp.data(), EV_QOFF, j, 0);
                const double* ydi = a.Ydi.row(j);
                for (int32_t c = 0; c < N; ++c) tmp[c] = -ydi[c];
                push_row(tmp.data(), EV_IRR, j, 0);
            } else {
                const double* ydi = a.Ydi.row(j);
                for (int32_t c = 0; c < N; ++c) tmp[c] = -ydi[c];
                push_row(tmp.data(), EV_DOFF, j, 0);
            }
        } else {
            push_row(a.Ydv.row(j), EV_DON, j, 0);
        }
    }

    for (int32_t c = 0; c < ncq; ++c) {
        int32_t s = a.key[nsw + nd + c];
        int32_t K = static_cast<int32_t>(net.cq_els[c].q.size());
        int32_t x_idx = net.cq_els[c].x_idx;
        if (s < K - 2) {
            std::fill(tmp.begin(), tmp.end(), 0.0);
            tmp[x_idx] = 1.0;
            tmp[ic_col] = -net.cq_els[c].q[s + 1];
            push_row(tmp.data(), EV_CQUP, c, 0);
        }
        if (s > 0) {
            std::fill(tmp.begin(), tmp.end(), 0.0);
            tmp[x_idx] = -1.0;
            tmp[ic_col] = net.cq_els[c].q[s];
            push_row(tmp.data(), EV_CQDN, c, 0);
        }
    }

    if (!net.seg.empty()) {
        std::vector<ModeGuard> guards;
        mode_guard_rows(net, a.key, a.M_top, a.seg_u, guards);
        for (const auto& g : guards) push_row(g.row.data(), g.kind, g.el, g.sign);
    }

    const auto& bl = BlasLapack::instance();
    for (int32_t t = 0; t < static_cast<int32_t>(triggers.size()); ++t) {
        const auto& trg = triggers[t];
        std::fill(tmp.begin(), tmp.end(), 0.0);
        if (net.n_out > 0 && !trg.coef.empty()) {
            bl.gemv(true, net.n_out, N, 1.0, a.Y.ptr(), trg.coef.data(), 0.0, tmp.data());
        }
        tmp[ic_col] += trg.cnst;
        if (trg.direction >= 0) {
            push_row(tmp.data(), EV_TRIG, t, 1);
        }
        if (trg.direction <= 0) {
            std::vector<double> neg(static_cast<size_t>(N));
            for (int32_t c = 0; c < N; ++c) neg[c] = -tmp[c];
            push_row(neg.data(), EV_TRIG, t, -1);
        }
    }

    const int32_t n_ev = static_cast<int32_t>(a.ev_kind.size());
    a.ev_id.resize(n_ev);
    a.ev_sk.resize(n_ev);
    a.ev_row.clear();
    for (int32_t i = 0; i < n_ev; ++i) {
        EventId eid{a.ev_kind[i], a.ev_el[i], sgn[i]};
        a.ev_id[i] = eid;
        a.ev_sk[i] = event_scale_kind(a.ev_kind[i]);
        a.ev_row[eid] = i;
    }

    a.Cev.resize(n_ev, N);
    if (!rows_flat.empty()) {
        std::memcpy(a.Cev.ptr(), rows_flat.data(), rows_flat.size() * sizeof(double));
    }
    a.Cabs.resize(n_ev, N);
    for (size_t i = 0; i < a.Cev.size(); ++i) a.Cabs.data[i] = std::abs(a.Cev.data[i]);

    // CevM = Cev @ M = Cev[:, :n] @ M_top  (since bottom N-n rows of M are zero!)
    a.CevM.assign_zeros(n_ev, N);
    if (n_ev > 0 && n > 0 && N > 0) {
        // Note Cev has row stride N; pass lda = N for Cev's left (n_ev x n) subblock!
        bl.gemm(false, false, n_ev, N, n, 1.0, a.Cev.ptr(), N, a.M_top.ptr(), N, 0.0, a.CevM.ptr(), N);
    }

    a.ev_irows.clear();
    a.ev_iel.clear();
    a.ev_vrows.clear();
    a.ev_vel.clear();
    for (int32_t i = 0; i < n_ev; ++i) {
        int32_t k = a.ev_kind[i];
        int32_t el = a.ev_el[i];
        if ((k == EV_DOFF || k == EV_IRR) && net.d_ni[el]) {
            a.ev_irows.push_back(i);
            a.ev_iel.push_back(el);
        } else if (k == EV_DON && net.d_ni[el]) {
            a.ev_vrows.push_back(i);
            a.ev_vel.push_back(el);
        }
    }
}

} // namespace

// ============================================================================
// Alg Lazy Properties
// ============================================================================
void Alg::ensure_eigvals() const {
    std::lock_guard<std::mutex> lk(eig_mtx);
    if (has_eig) return;
    const int32_t n = A.rows;
    eig_rho = 0.0;
    eig_omega_max = 0.0;
    eig_decay_max = 0.0;
    if (n > 0) {
        if (BlasLapack::instance().eigvals(A, eig_A)) {
            for (const auto& lm : eig_A) {
                double a = std::abs(lm);
                double w = std::abs(lm.imag());
                double dec = -lm.real();
                if (a > eig_rho) eig_rho = a;
                if (w > eig_omega_max) eig_omega_max = w;
                if (dec > eig_decay_max) eig_decay_max = dec;
            }
        }
    }
    has_eig = true;
}

const BalancedFlow& Alg::get_balanced_flow() const {
    std::lock_guard<std::mutex> lk(bf_mtx);
    if (!has_bf) {
        bf = balanced_flow(M);
        has_bf = true;
    }
    return bf;
}

std::vector<double> flow_rate(const Alg& a, const double* z) {
    std::vector<double> f(static_cast<size_t>(a.M_top.cols), 0.0);
    if (a.M_top.rows > 0)
        BlasLapack::instance().gemv(false, a.M_top.rows, a.M_top.cols, 1.0, a.M_top.ptr(), z, 0.0, f.data());
    return f;
}

// ============================================================================
// Building a configuration
// ============================================================================
const LUFactor& FactorStore::lu(const ConfigKey& states, const Matrix& G) {
    std::lock_guard<std::mutex> lk(mtx_);
    Entry& entry = entries_[states];
    if (!entry.lu) {
        entry.lu = factorize_lu(G);
        usage_.lu_bytes += entry.lu->nbytes();
        usage_.factors += entry.lu->valid;
    }
    return *entry.lu;
}

const ReduceStruct& FactorStore::structure(const CompiledNet& net, const ConfigKey& states, const Matrix& G) {
    std::lock_guard<std::mutex> lk(mtx_);
    Entry& entry = entries_.at(states);
    if (!entry.structure) {
        entry.structure = compute_reduce_struct(net, G, entry.lu->matrix, states);
        usage_.structure_bytes += entry.structure->nbytes();
        ++usage_.structures;
    }
    return *entry.structure;
}

FactorStore::Usage FactorStore::usage() const {
    std::lock_guard<std::mutex> lk(mtx_);
    Usage out = usage_;
    out.entries = entries_.size();
    return out;
}

// The equations G w = rhs [z; e] of configuration key: the network's with the branch rows of the switches and diodes in their states
// and the CQ rows of the segments; rhs = [Sx Su E], column N + j the threshold of diode j alone
static void assemble(const CompiledNet& net, const ConfigKey& key, Matrix& G, Matrix& rhs) {
    const int32_t n = net.n, N = net.N, dim = net.dim, ic = net.n + net.ic;
    G = net.G0;
    rhs.assign_zeros(dim, N + net.nd);
    for (int32_t i = 0; i < dim; ++i) {
        std::copy_n(net.Sx0.row(i), n, rhs.row(i));
        std::copy_n(net.Su0.row(i), net.m, rhs.row(i) + n);
    }
    for (int32_t j = 0; j < net.nsw + net.nd; ++j) {
        const int32_t state = 2 * j + key[j], r = net.sw_rows[j];
        std::copy_n(net.sw_tpl.row(state), dim, G.row(r));
        rhs(r, ic) = net.sw_rhs[state];
        if (j >= net.nsw) rhs(r, N + j - net.nsw) = net.sw_def[state];
    }
    for (int32_t c = 0; c < net.ncq; ++c) {
        const CQElement& cq = net.cq_els[c];
        const int32_t s = key[net.nsw + net.nd + c];
        rhs(cq.row, cq.x_idx) = 1.0 / cq.C[s];
        rhs(cq.row, ic) = cq.v[s] - cq.q[s] / cq.C[s];
    }
}

void diode_rows(const CompiledNet& net, const Matrix& Y, Alg& a) {
    const int32_t N = net.N;
    for (Matrix* m : {&a.Ydi, &a.Ydv, &a.Ydi_abs, &a.Ydv_abs}) m->resize(net.nd, N);
    for (int32_t j = 0; j < net.nd; ++j) {
        std::copy_n(Y.row(net.swl_irow[net.nsw + j]), N, a.Ydi.row(j));
        std::copy_n(Y.row(net.swl_vrow[net.nsw + j]), N, a.Ydv.row(j));
        a.Ydv(j, net.n + net.ic) -= net.d_vf[j];
        for (int32_t c = 0; c < N; ++c) {
            a.Ydi_abs(j, c) = std::abs(a.Ydi(j, c));
            a.Ydv_abs(j, c) = std::abs(a.Ydv(j, c));
        }
    }
}

// the rows M, Y, Ydi, Ydv, seg_u of configuration a and the sensitivities of its diodes from the solution W of its equations
static void state_space_rows(const CompiledNet& net, const Matrix& W, Alg& a) {
    const auto& bl = BlasLapack::instance();
    const int32_t n = net.n, N = net.N;
    FlowRows flow = flow_rows(net, a.key);
    Matrix& rate = flow.direct;                       // x' = selector w + direct z
    if (n > 0 && net.dim > 0)
        bl.gemm(false, false, n, N, net.dim, 1.0, flow.selector.ptr(), net.dim, W.ptr(), W.cols, 1.0, rate.ptr(), N);
    if (a.cons.any() && n > 0) {
        const Matrix off = bl.matmul(a.cons.x, rate);
        bl.gemm(false, false, n, N, off.rows, -1.0, a.cons.P.ptr(), off.rows, off.ptr(), N, 1.0, rate.ptr(), N);
    }
    a.Y = net.Ydir;
    if (net.n_out > 0 && net.dim > 0)
        bl.gemm(false, false, net.n_out, N, net.dim, 1.0, net.Ysel.ptr(), net.dim, W.ptr(), W.cols, 1.0, a.Y.ptr(), N);
    // the mode blocks' inputs and the tracking rate limiters' rows (segments.hpp)
    mode_input_rows(net, a.Y, a.seg_u);
    tracking_rows(net, a.key, rate, a.seg_u);
    a.M.assign_zeros(N, N);
    for (int32_t i = 0; i < n; ++i) std::copy_n(rate.row(i), N, a.M.row(i));
    diode_rows(net, a.Y, a);
    a.d_sens.resize(net.nd);
    a.d_self.resize(net.nd);
    for (int32_t j = 0; j < net.nd; ++j) {
        // signed self-sensitivity: -1 / (R + R_th) for a passive port, > 0 for a negative resistance, 0 for r = inf
        a.d_self[j] = W(net.nn + net.d_br[j], N + j);
        a.d_sens[j] = std::abs(a.d_self[j]);
    }
}

// what follows from the rows M, Y, Ydi, Ydv and seg_u of a configuration: the state part of M, the guard rows, the size
static void complete(const CompiledNet& net, Alg& a, const std::vector<TriggerDef>& triggers) {
    const int32_t n = net.n, N = net.N;
    a.M_top.resize(n, N);
    a.A.resize(n, n);
    for (int32_t i = 0; i < n; ++i) {
        std::copy_n(a.M.row(i), N, a.M_top.row(i));
        std::copy_n(a.M.row(i), n, a.A.row(i));
    }
    {
        timers::Scoped tm_gr(timers::ALG_GUARD);
        build_guard_rows(net, a, triggers);
    }
    a.norm = a.M_top.norm1();
    a.nbytes = a.M.nbytes() + a.A.nbytes() + a.Y.nbytes() + a.Ydi.nbytes() + a.Ydv.nbytes() + a.Ydi_abs.nbytes() +
               a.Ydv_abs.nbytes() + a.Cev.nbytes() + a.Cabs.nbytes() + a.CevM.nbytes() + a.cons.nbytes() + a.onto.nbytes() + a.free.nbytes() +
               a.d_sens.size() * sizeof(double) + a.d_self.size() * sizeof(double) + a.seg_u.nbytes();
}

std::shared_ptr<const Alg> on_exact_rows(const CompiledNet& net, const std::shared_ptr<const Alg>& solved, const Matrix& generator,
                                         const Matrix& output, const std::vector<TriggerDef>& triggers) {
    auto a = std::make_shared<Alg>();
    a->solved = solved;
    a->key = solved->key;
    a->id = solved->id;
    a->rcond = solved->rcond;
    a->cons = solved->cons;
    a->onto = solved->onto;
    a->d_sens = solved->d_sens;
    a->d_self = solved->d_self;
    a->M = generator;
    a->Y = output;
    diode_rows(net, a->Y, *a);
    mode_input_rows(net, a->Y, a->seg_u);
    complete(net, *a, triggers);
    a->eig_A = solved->eig_A;
    a->eig_rho = solved->eig_rho;
    a->eig_omega_max = solved->eig_omega_max;
    a->eig_decay_max = solved->eig_decay_max;
    a->has_eig = true;
    return a;
}

std::shared_ptr<const Alg> build_configuration(const CompiledNet& net, const ConfigKey& key, int32_t id, bool reduce,
                                               const std::vector<TriggerDef>& triggers, FactorStore& factors) {
    timers::Scoped tm_(timers::ALG_BUILD);
    Matrix G, rhs, W;
    assemble(net, key, G, rhs);
    ConfigKey states;
    states.vals.assign(key.vals.begin(), key.vals.begin() + net.nsw + net.nd);

    auto a = std::make_shared<Alg>();
    a->key = key;
    a->id = id;
    const LUFactor* lu = nullptr;
    {
        timers::Scoped tm_lu(timers::ALG_LU);
        lu = &factors.lu(states, G);
    }
    bool solved = false;
    if (lu->valid) {
        timers::Scoped tm_so(timers::ALG_SOLVE);
        solved = solve_lu(*lu, rhs, W, a->rcond);
    }
    if (!solved && !certified_solve(net, key, G, lu->matrix, rhs, W, a->rcond)) {
        timers::Scoped tm_rd(timers::ALG_REDUCE);
        if (!reduce) diagnose_singular(net, G, key);
        const ReduceStruct& structure = factors.structure(net, states, G);
        const PairMatrix K = constraint_rows(net, structure, rhs);
        Matrix reduced = G;
        reduce_configuration(net, key, structure, K.hi, G, reduced, rhs);
        if (!try_solve(reduced, rhs, W, a->rcond)) diagnose_singular(net, reduced, key);
        a->cons = normalize_constraints(net, key, structure, K.hi);
        a->onto = exact_manifold(K, a->cons.P);
        a->free.resize(net.dim, K.rows());
        int32_t at = 0;
        for (const ReduceBlock& block : structure.blocks) {
            for (int32_t i = 0; i < net.dim; ++i) std::copy_n(block.free.row(i), block.free.cols, a->free.row(i) + at);
            at += block.free.cols;
        }
    }
    timers::Scoped tm_ss(timers::ALG_SSR);
    state_space_rows(net, W, *a);
    complete(net, *a, triggers);
    return a;
}

PreciseRows exact_rows(const CompiledNet& net, const Alg& a) {
    Matrix G, rhs;
    assemble(net, a.key, G, rhs);
    return physical_rows(net, a, G, rhs);
}

} // namespace pwlsim
