#include "pwlsim/propagator.hpp"
#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/config.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/timers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace pwlsim {

// ============================================================================
// The arithmetic and the step
// ============================================================================
bool stiff(const Alg& a, double h) { return MACHINE_EPSILON * a.norm * h > EVENT_RELATIVE_TOLERANCE; }

StepArithmetic choose_arithmetic(const CompiledNet& net, const Alg& a, double h, int32_t doublings, int32_t precision,
                                        const std::function<const Matrix&()>& table) {
    const double rate = a.norm * h;
    const StepArithmetic exact{StepArithmetic::ExactTables, PAIR_UNIT * rate};
    const StepArithmetic flow{StepArithmetic::PreciseFlow, PAIR_UNIT * (rate + 1.0)};
    if (precision == PRECISION_FULL) return stiff(a, h) ? flow : exact;
    if (!stiff(a, h)) return {StepArithmetic::Binary64, MACHINE_EPSILON * rate};
    const double readout = MACHINE_EPSILON * guard_rate(net, a.Cev, a.ev_kind, a.ev_el) * h;
    if (precision == PRECISION_FAST) return {StepArithmetic::Binary64, std::max(MACHINE_EPSILON * rate, readout)};
    if (readout > EVENT_RELATIVE_TOLERANCE) return flow;
    const Matrix& base = table();
    timers::Scoped tm(timers::DYN_STRUCTURE);
    const double structural = structural_error(net, a.M, h, base, doublings, a.slow_bounds);
    return structural <= EVENT_RELATIVE_TOLERANCE ? StepArithmetic{StepArithmetic::Binary64, structural} : exact;
}


double mode_step(std::complex<double> lambda, double n_osc) {
    const double w = std::abs(lambda.imag());
    if (w <= 0.0) return INF;
    const double h = 3.14159265358979323846 / (n_osc * w);
    return -lambda.real() * h < MODE_SURVIVES ? h : INF;
}

double base_step(const Alg& a, const CacheOptions& settings) {
    a.ensure_eigvals();
    double h = settings.h_base;
    for (const auto& lambda : a.eig_A) h = std::min(h, mode_step(lambda, settings.n_osc));
    return h;
}

// ============================================================================
// Building a propagator
// ============================================================================
// the map onto the constraint manifold of configuration a (invalid without constraints) that its propagators take: its
// corrections in the directions of kernels.hpp quiet_correction with the time h
static ManifoldMap manifold_map(const CompiledNet& net, const Alg& a, double h) {
    ManifoldMap mp;
    const NormCons& cons = a.cons;
    if (!cons.any()) return mp;
    Matrix Wi, Wih, Wh;
    net.metric(a.key, Wi, Wih, Wh);
    PairManifold exact = exact_manifold(a.onto.K, quiet_correction(a.A, cons.x, Wih, Wh, h));
    mp.K = std::move(exact.K.hi);
    mp.P = std::move(exact.P.hi);
    mp.valid = true;
    return mp;
}

std::shared_ptr<Dyn> build_propagator(const CompiledNet& net, const std::shared_ptr<const Alg>& a, const CacheOptions& settings,
                                      const std::vector<TriggerDef>& triggers, const std::function<PreciseRows()>& exact_rows) {
    auto d = std::make_shared<Dyn>();
    {
        timers::Scoped timer(timers::DYN_EIG);
        d->h = base_step(*a, settings);
    }
    const int32_t n = d->n = net.n, N = d->N = net.N;
    const double h = d->h;
    const int32_t s = squarings(a->norm * h);
    d->L = std::max(settings.levels, s + 2);
    d->Lm = static_cast<int64_t>(n) * N < JET_MIN_NN ? d->L : std::min(d->L, s + 2);
    d->normM = a->norm;
    d->rho = a->eig_rho;
    d->power_width = settings.chunk;
    d->proj = std::make_shared<const ManifoldMap>(manifold_map(net, *a, settings.h_base));
    // the levels lowest .. Lm of the minimal coordinates, Pi Phi Pi - I
    auto build_levels = [&](const Matrix& generator, int32_t lowest) {
        timers::Scoped timer(timers::DYN_LEVELS);
        d->E_top = expm_e_top(generator, n, h, d->Lm, lowest, d->proj.get());
    };
    const StepArithmetic arithmetic = choose_arithmetic(net, *a, h, d->L, settings.precision, [&]() -> const Matrix& {
        build_levels(a->M, 0);
        return d->E_top[0];
    });
    d->error = MACHINE_EPSILON + arithmetic.error;
    d->extended = arithmetic.kind == StepArithmetic::PreciseFlow;
    if (d->extended) {
        timers::count(timers::DYN_EXTENDED);
        // the precise flow locates a crossing on the grid of level s + 53: the state at its points is a sum of
        // table steps and one Taylor series below the Taylor level (2^-53 of its tile)
        d->L = std::max(d->L, s + std::numeric_limits<double>::digits);
        d->Lm = std::max(d->Lm, std::min(d->L, s + 2));
    }
    if (arithmetic.kind == StepArithmetic::Binary64) {
        if (d->E_top.empty()) build_levels(a->M, 0);
        d->M_src = a->M;
    } else {
        timers::Scoped timer(timers::DYN_PHYSICAL);
        const PreciseRows rows = exact_rows();
        d->precise_proj = std::make_shared<const PairManifold>(exact_manifold(a->onto.K, d->proj->P));
        d->precise_M = rows.first;
        d->precise_Y = rows.second;
        d->M_src = rows.first->rows.hi;
        d->stepped = on_exact_rows(net, a, d->M_src, rows.second->hi, triggers);
        // the pair tables: levels 0 .. s + 2 (the Taylor level, |M|_1 h 2^-(s+2) <= TAYLOR_NORM_LIMIT / 4) in pair
        // arithmetic, rounded once per level for binary64 stepping; at a finer level l the rounding of the same
        // generator contributes eps |M| h 2^-l <= eps TAYLOR_NORM_LIMIT / 4 per use, so binary64 levels of it serve there
        // (those of a->M do not: its entries carry the condition of the configuration's solve)
        d->precise_top = std::min(d->L, s + 2);
        d->precise_E = physical_levels(rows.first->rows, n, h, d->precise_top);
        d->projected_E.resize(d->precise_E.size());
        d->E_top.clear();
        if (d->Lm > d->precise_top) build_levels(d->M_src, d->precise_top + 1);
        d->E_top.resize(static_cast<size_t>(d->L + 1));
        // binary64 stepping: the pair levels rounded once and projected; the pair stepping projects them on first use
        // (Dyn::precise_table)
        for (int32_t l = 0; l <= d->precise_top && l <= d->Lm; ++l) {
            d->E_top[static_cast<size_t>(l)] = d->precise_E[static_cast<size_t>(l)].hi;
            project_top(d->E_top[static_cast<size_t>(l)], *d->proj, n);
        }
    }
    d->E_top.resize(static_cast<size_t>(d->L + 1));
    if (d->Lm >= d->L) d->fine_ready.store(true, std::memory_order_relaxed);
    d->E0_xx.resize(n, n);
    for (int32_t i = 0; i < n; ++i) std::copy_n(d->E_top[0].row(i), n, d->E0_xx.row(i));

    d->static_nbytes = d->E0_xx.nbytes() + d->M_src.nbytes() + d->proj->K.nbytes() + d->proj->P.nbytes();
    for (const auto& e : d->E_top) d->static_nbytes += e.nbytes();
    // the pair rows are the configuration's (charged with it), the pair levels the propagator's
    for (const auto& e : d->precise_E) d->static_nbytes += 2 * e.hi.nbytes();
    if (d->precise_proj) d->static_nbytes += d->precise_proj->nbytes();
    if (d->stepped) d->static_nbytes += d->stepped->nbytes;
    return d;
}

// ============================================================================
// Tables built on first use
// ============================================================================
void Dyn::ensure_fine() const {
    if (fine_ready.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(fine_mtx);
    if (fine_ready.load(std::memory_order_relaxed)) return;
    timers::Scoped tm_f(timers::DYN_FINE);
    if (L > Lm) {
        // the dyadic chain of the full grid from its Taylor level L, doubled down to level Lm + 1 (the levels finer
        // than the eager ones), in the minimal coordinates
        auto full = expm_e_top(M_src, n, h, L, Lm + 1, proj.get());
        size_t nb = 0;
        for (int32_t l = Lm + 1; l <= L; ++l) {
            E_top[static_cast<size_t>(l)] = std::move(full[static_cast<size_t>(l)]);
            nb += E_top[static_cast<size_t>(l)].nbytes();
        }
        fine_bytes = nb;
        charge(static_cast<int64_t>(nb));
    }
    fine_ready.store(true, std::memory_order_release);
}

// chunk powers k = start .. end - 1 (PowerBlock), P_k = E0 + P_{k-1} + E0_xx P_{k-1}, after those before them
static void fill_chunk_powers_top(const BlasLapack& bl, int32_t n_top, int32_t N,
                           const Matrix& E0_xx, const double* E0_top,
                           std::vector<double>& data, int32_t start, int32_t end) {
    const size_t blk_sz = static_cast<size_t>(n_top) * static_cast<size_t>(N);
    for (int32_t k = start; k < end; ++k) {
        const double* prev = data.data() + static_cast<size_t>(k - 1) * blk_sz;
        double* cur = data.data() + static_cast<size_t>(k) * blk_sz;
        for (size_t i = 0; i < blk_sz; ++i) {
            cur[i] = prev[i] + E0_top[i];
        }
        if (n_top > 0 && N > 0) {
            bl.gemm(false, false, n_top, N, n_top, 1.0, E0_xx.ptr(), n_top, prev, N, 1.0, cur, N);
        }
    }
}

std::shared_ptr<const PowerBlock> Dyn::get_powers(int32_t kc) const {
    std::lock_guard<std::mutex> lk(p_mtx);
    if (kc > power_width) {
        power_width = std::max(kc, 2 * power_width);
    }
    int32_t target = std::min(kc, power_width);
    if (p_blk && p_blk->used >= target) {
        return p_blk;
    }
    timers::Scoped tm_p(timers::DYN_POWERS);
    int32_t old_used = p_blk ? p_blk->used : 0;
    int32_t cap = std::min(power_width, std::max(target, (p_blk ? 2 * p_blk->used : 1)));
    auto next = std::make_shared<PowerBlock>();
    next->used = target;
    next->n_top = n;
    next->N = N;
    const size_t blk_sz = static_cast<size_t>(n) * static_cast<size_t>(N);
    next->data.resize(static_cast<size_t>(cap) * blk_sz);
    if (old_used > 0 && blk_sz > 0) {
        std::memcpy(next->data.data(), p_blk->data.data(), static_cast<size_t>(old_used) * blk_sz * sizeof(double));
    } else if (blk_sz > 0) {
        std::memcpy(next->data.data(), E_top[0].ptr(), blk_sz * sizeof(double));
        old_used = 1;
    }
    if (target > old_used) {
        fill_chunk_powers_top(BlasLapack::instance(), n, N, E0_xx, E_top[0].ptr(),
                              next->data, old_used, target);
    }
    const int64_t grew = static_cast<int64_t>(next->data.size()) - (p_blk ? static_cast<int64_t>(p_blk->data.size()) : 0);
    p_blk = next;
    if (grew != 0) charge(grew * static_cast<int64_t>(sizeof(double)));
    return p_blk;
}

const Matrix& Dyn::doubled(int32_t i) const {
    std::lock_guard<std::mutex> lk(doubled_mtx);
    if (doubled_levels.empty()) doubled_levels.push_back(E_top[0]);
    const auto& bl = BlasLapack::instance();
    while (static_cast<int32_t>(doubled_levels.size()) <= i) {
        // e^{2X} - I = 2 (e^X - I) + (e^X - I)^2 on the top rows: E_2 = 2 E + E_xx E
        const Matrix& f = doubled_levels.back();
        Matrix e(n, N);
        for (size_t q = 0; q < e.size(); ++q) e.data[q] = 2.0 * f.data[q];
        if (n > 0 && N > 0) bl.gemm(false, false, n, N, n, 1.0, f.ptr(), N, f.ptr(), N, 1.0, e.ptr(), N);
        project_top(e, *proj, n);
        charge(static_cast<int64_t>(e.nbytes()));
        doubled_levels.push_back(std::move(e));
    }
    return doubled_levels[static_cast<size_t>(i)];
}

std::shared_ptr<const Dyn> Dyn::stride(int32_t j, double table_error) const {
    std::lock_guard<std::mutex> lk(stride_mtx);
    if (static_cast<int32_t>(strides.size()) > j && strides[static_cast<size_t>(j)])
        return strides[static_cast<size_t>(j)];
    timers::Scoped tm_s(timers::DYN_STRIDE);
    auto s = std::make_shared<Dyn>();
    s->n = n;
    s->N = N;
    s->h = std::ldexp(h, j);
    s->L = L + j;
    s->Lm = Lm + j;
    s->normM = normM;
    s->rho = rho;
    s->error = MACHINE_EPSILON + table_error;
    s->M_src = M_src;
    s->proj = proj;
    // levels j .. L + j are this propagator's levels 0 .. L (the same steps, read through parent); the coarser ones
    // its doubled tables
    s->parent = this;
    s->shift = j;
    s->E_top.resize(static_cast<size_t>(j));
    for (int32_t l = j - 1; l >= 0; --l) s->E_top[static_cast<size_t>(l)] = doubled(j - l);
    s->fine_ready.store(true, std::memory_order_relaxed);
    s->E0_xx.resize(n, n);
    for (int32_t i = 0; i < n; ++i)
        std::memcpy(s->E0_xx.row(i), s->E_top[0].row(i), static_cast<size_t>(n) * sizeof(double));
    {
        std::lock_guard<std::mutex> lp(p_mtx);
        s->power_width = power_width;
    }
    size_t nb = s->E0_xx.nbytes() + s->M_src.nbytes() + s->proj->K.nbytes() + s->proj->P.nbytes();
    for (const auto& em : s->E_top) nb += em.nbytes();
    s->static_nbytes = nb;
    {
        std::lock_guard<std::mutex> ls(sink_mtx);
        s->sink = sink;
    }
    charge(static_cast<int64_t>(nb));
    if (static_cast<int32_t>(strides.size()) <= j) strides.resize(static_cast<size_t>(j) + 1);
    strides[static_cast<size_t>(j)] = s;
    return s;
}

int32_t Dyn::get_power_width() const {
    std::lock_guard<std::mutex> lk(p_mtx);
    return power_width;
}

int32_t Dyn::bisection_levels(double tol_t) const noexcept {
    double ratio = (tol_t > 0.0) ? std::max(h / tol_t, 1.0) : 1.0;
    int32_t req = static_cast<int32_t>(std::ceil(std::log2(ratio)));
    return std::min(L, std::max(1, req));
}

size_t Dyn::resident_bytes() const {
    size_t nb = static_nbytes;
    {
        std::lock_guard<std::mutex> lk(p_mtx);
        if (p_blk) nb += p_blk->data.size() * sizeof(double);
    }
    {
        std::lock_guard<std::mutex> lk(fine_mtx);
        nb += fine_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(stride_mtx);
        for (const auto& s : strides)
            if (s) nb += s->resident_bytes();
    }
    {
        std::lock_guard<std::mutex> lk(doubled_mtx);
        for (const auto& m : doubled_levels) nb += m.nbytes();
    }
    return nb;
}

const PairOperator& Dyn::precise_table(int32_t level) const {
    std::lock_guard<std::mutex> lk(precise_mtx);
    auto& table = projected_E[static_cast<size_t>(level)];
    if (!table) {
        table = std::make_shared<PairOperator>(pair_projected_table(precise_E[static_cast<size_t>(level)], *precise_proj));
        charge(static_cast<int64_t>(table->nbytes()));
    }
    return *table;
}

std::shared_ptr<const PairOperator> Dyn::pair_power(int32_t b) const {
    const PairOperator& base = precise_table(0);
    std::lock_guard<std::mutex> lk(precise_mtx);
    if (pair_powers.empty()) pair_powers.push_back(std::make_shared<PairOperator>(base));
    while (static_cast<int32_t>(pair_powers.size()) <= b) {
        auto next = std::make_shared<PairOperator>(pair_doubled(pair_powers.back()->rows));
        charge(static_cast<int64_t>(next->nbytes()));
        pair_powers.push_back(std::move(next));
    }
    return pair_powers[static_cast<size_t>(b)];
}

} // namespace pwlsim
