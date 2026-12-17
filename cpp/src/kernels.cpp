#include "pwlsim/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace pwlsim {

namespace {

// 8-point Gauss-Legendre quadrature nodes and weights mapped to [0, 1]
constexpr int GAUSS_N = 8;
constexpr int INCREMENT_MAX_DEGREE = 16;

struct GaussTables {
    double nodes[GAUSS_N];
    double weights[GAUSS_N];
    double sqrt_weights[GAUSS_N];
    double powers[GAUSS_N][INCREMENT_MAX_DEGREE];
    double radii[INCREMENT_MAX_DEGREE - 1];

    GaussTables() {
        // Exact IEEE binary64 literals matching numpy.polynomial.legendre.leggauss(8)
        constexpr double x8[GAUSS_N] = {
            -0.9602898564975362, -0.7966664774136267,
            -0.525532409916329,  -0.18343464249564978,
             0.18343464249564978, 0.525532409916329,
             0.7966664774136267,  0.9602898564975362
        };
        constexpr double w8[GAUSS_N] = {
            0.10122853629037669, 0.22238103445337434,
            0.31370664587788705, 0.36268378337836177,
            0.36268378337836177, 0.31370664587788705,
            0.22238103445337434, 0.10122853629037669
        };
        for (int i = 0; i < GAUSS_N; ++i) {
            nodes[i] = 0.5 * (x8[i] + 1.0);
            weights[i] = 0.5 * w8[i];
            sqrt_weights[i] = std::sqrt(weights[i]);
            double p = nodes[i];
            for (int k = 0; k < INCREMENT_MAX_DEGREE; ++k) {
                powers[i][k] = p;
                p *= nodes[i];
            }
        }
        double fact = 1.0;
        const double exp_theta = std::exp(TAYLOR_NORM_LIMIT);
        const double eps15 = std::pow(MACHINE_EPSILON, 1.5);
        for (int k = 1; k < INCREMENT_MAX_DEGREE; ++k) {
            fact *= static_cast<double>(k + 1);
            radii[k - 1] = std::pow(eps15 * fact / exp_theta, 1.0 / static_cast<double>(k));
        }
    }
};

const GaussTables& gauss_tables() {
    static const GaussTables tbl;
    return tbl;
}

// Multiply top `n_top` rows: C_top = A_xx * B_top where A_xx is (n_top x n_top), B_top is (n_top x N).
// Also supports C_top = alpha * A_xx * B_top + beta * C_top.
void mul_top_xx(const BlasLapack& bl, int32_t n_top, int32_t N,
                double alpha, const double* A_top, int32_t lda,
                const double* B_top, int32_t ldb,
                double beta, double* C_top, int32_t ldc) {
    bl.gemm(false, false, n_top, N, n_top, alpha, A_top, lda, B_top, ldb, beta, C_top, ldc);
}

// Taylor expansion E = exp(X) - I on compact (n_top x N), where bottom rows of X are 0.
Matrix taylor_e_top(const BlasLapack& bl, const Matrix& X_top, int32_t n_top, int32_t N, double tol = 1e-18) {
    Matrix E = X_top;
    if (n_top == 0 || N == 0) return E;
    Matrix term = X_top;
    Matrix next(n_top, N, 0.0);
    double nx = std::max(X_top.norm1(), 1e-300);
    double nx_pow = nx;
    double fact = 1.0;
    for (int k = 2; k < 40; ++k) {
        nx_pow *= nx;
        fact *= static_cast<double>(k);
        mul_top_xx(bl, n_top, N, 1.0, term.ptr(), N, X_top.ptr(), N, 0.0, next.ptr(), N);
        {
            const double dk = static_cast<double>(k);
            double* np = next.ptr();
            const size_t nsz = next.size();
            for (size_t i = 0; i < nsz; ++i) np[i] /= dk;
        }
        term.data.swap(next.data);
        double* ep = E.ptr();
        const double* tp = term.ptr();
        const size_t sz = E.size();
        double tmax = 0.0, emax = 0.0;
        for (size_t i = 0; i < sz; ++i) {
            double e_val = ep[i] + tp[i];
            ep[i] = e_val;
            double at = std::abs(tp[i]);
            double ae = std::abs(e_val);
            if (at > tmax) tmax = at;
            if (ae > emax) emax = ae;
        }
        if (tmax <= tol * emax || (nx_pow / fact) < tol * 1e-3) {
            break;
        }
    }
    return E;
}

// E_new = 2 * E + E_xx * E_top (compact n_top x N)
void double_e_top(const BlasLapack& bl, int32_t n_top, int32_t N, const Matrix& E_in, Matrix& E_out) {
    E_out.resize(n_top, N);
    std::memcpy(E_out.ptr(), E_in.ptr(), E_in.nbytes());
    mul_top_xx(bl, n_top, N, 1.0, E_in.ptr(), N, E_in.ptr(), N, 2.0, E_out.ptr(), N);
}

// Dense top exponential (no block partitioning)
std::vector<Matrix> expm_e_top_dense(const Matrix& M_top, int32_t n_top, int32_t N,
                                     double tau, int32_t levels, double theta, int32_t lowest = 0,
                                     const ManifoldMap* map = nullptr) {
    const auto& bl = BlasLapack::instance();
    if (n_top == 0 || N == 0) {
        int32_t cnt = (levels == 0) ? 1 : (levels + 1);
        return std::vector<Matrix>(static_cast<size_t>(cnt), Matrix(n_top, N, 0.0));
    }
    double nrm = M_top.norm1() * tau;
    int32_t s = (nrm <= theta) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrm / theta)));
    int32_t L = std::max(s, levels);
    double scale = tau * std::ldexp(1.0, -L);
    Matrix X_top(n_top, N);
    for (size_t i = 0; i < M_top.size(); ++i) {
        X_top.data[i] = M_top.data[i] * scale;
    }
    Matrix E = taylor_e_top(bl, X_top, n_top, N);
    if (levels == 0) {
        Matrix En(n_top, N);
        for (int32_t j = 0; j < L; ++j) {
            double_e_top(bl, n_top, N, E, En);
            E.data.swap(En.data);
        }
        if (map) project_top(E, *map, n_top, 0.0, 1.0);
        return {std::move(E)};
    }
    std::vector<Matrix> out(static_cast<size_t>(L + 1));
    out[L] = std::move(E);
    for (int32_t j = L - 1; j >= lowest; --j) {
        double_e_top(bl, n_top, N, out[j + 1], out[j]);
    }
    if (map)
        for (int32_t j = lowest; j <= L; ++j) project_top(out[static_cast<size_t>(j)], *map, n_top, 0.0, 1.0);
    return out;
}

// Tarjan SCC & topological order for block_partition
void tarjan_scc(int32_t n, const std::vector<std::vector<int32_t>>& adj,
                std::vector<int32_t>& comp_id, int32_t& num_comp) {
    comp_id.assign(static_cast<size_t>(n), -1);
    std::vector<int32_t> dfn(n, -1), low(n, -1), st;
    std::vector<bool> on_st(n, false);
    int32_t timer = 0;
    num_comp = 0;

    auto dfs = [&](auto& self, int32_t u) -> void {
        dfn[u] = low[u] = timer++;
        st.push_back(u);
        on_st[u] = true;
        for (int32_t v : adj[u]) {
            if (dfn[v] < 0) {
                self(self, v);
                if (low[v] < low[u]) low[u] = low[v];
            } else if (on_st[v]) {
                if (dfn[v] < low[u]) low[u] = dfn[v];
            }
        }
        if (low[u] == dfn[u]) {
            while (true) {
                int32_t w = st.back();
                st.pop_back();
                on_st[w] = false;
                comp_id[w] = num_comp;
                if (w == u) break;
            }
            ++num_comp;
        }
    };
    for (int32_t i = 0; i < n; ++i) {
        if (dfn[i] < 0) dfs(dfs, i);
    }
}

std::vector<Matrix> block_triangular_levels(const Matrix& M_loc, double tau, int32_t L, int32_t k, int32_t lowest) {
    const auto& bl = BlasLapack::instance();
    int32_t n = M_loc.rows;
    double scale = tau * std::ldexp(1.0, -L);
    Matrix X(n, n);
    for (size_t i = 0; i < M_loc.size(); ++i) X.data[i] = M_loc.data[i] * scale;
    Matrix seed = taylor_e_top(bl, X, n, n);

    std::vector<Matrix> out(static_cast<size_t>(L + 1), Matrix(n, n, 0.0));
    out[L] = seed;

    int32_t m = n - k;
    Matrix A(k, k), B(m, m), C(m, k);
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t j = 0; j < k; ++j) A(i, j) = seed(i, j);
    }
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < m; ++j) B(i, j) = seed(k + i, k + j);
        for (int32_t j = 0; j < k; ++j) C(i, j) = seed(k + i, j);
    }

    Matrix An(k, k), Bn(m, m), Cn(m, k);
    for (int32_t level = L - 1; level >= lowest; --level) {
        // C = 2*C + C*A + B*C
        std::memcpy(Cn.ptr(), C.ptr(), C.nbytes());
        bl.gemm(false, false, m, k, k, 1.0, C.ptr(), k, A.ptr(), k, 2.0, Cn.ptr(), k);
        bl.gemm(false, false, m, k, m, 1.0, B.ptr(), m, C.ptr(), k, 1.0, Cn.ptr(), k);

        // A = 2*A + A*A
        std::memcpy(An.ptr(), A.ptr(), A.nbytes());
        bl.gemm(false, false, k, k, k, 1.0, A.ptr(), k, A.ptr(), k, 2.0, An.ptr(), k);

        // B = 2*B + B*B
        std::memcpy(Bn.ptr(), B.ptr(), B.nbytes());
        bl.gemm(false, false, m, m, m, 1.0, B.ptr(), m, B.ptr(), m, 2.0, Bn.ptr(), m);

        A.data.swap(An.data);
        B.data.swap(Bn.data);
        C.data.swap(Cn.data);

        Matrix& blk = out[level];
        for (int32_t i = 0; i < k; ++i) {
            for (int32_t j = 0; j < k; ++j) blk(i, j) = A(i, j);
        }
        for (int32_t i = 0; i < m; ++i) {
            for (int32_t j = 0; j < m; ++j) blk(k + i, k + j) = B(i, j);
            for (int32_t j = 0; j < k; ++j) blk(k + i, j) = C(i, j);
        }
    }
    return out;
}

} // namespace

// ============================================================================
// Block Partition & Exponentials
// ============================================================================
bool block_partition(const Matrix& M, std::vector<BlockGroup>& groups_out) {
    groups_out.clear();
    const int32_t N = M.rows;
    if (N == 0) return true;

    std::vector<int32_t> evolving, fixed;
    std::vector<bool> is_evolving(N, false);
    for (int32_t i = 0; i < N; ++i) {
        const double* rp = M.row(i);
        bool nz = false;
        for (int32_t j = 0; j < N; ++j) {
            if (rp[j] != 0.0) { nz = true; break; }
        }
        if (nz) {
            evolving.push_back(i);
            is_evolving[i] = true;
        } else {
            fixed.push_back(i);
        }
    }
    if (evolving.empty()) return true;

    const int32_t ne = static_cast<int32_t>(evolving.size());
    std::vector<int32_t> ev_pos(N, -1);
    for (int32_t idx = 0; idx < ne; ++idx) ev_pos[evolving[idx]] = idx;

    // Undirected connected components on M[evolving, evolving] != 0
    std::vector<std::vector<int32_t>> uadj(ne);
    for (int32_t i = 0; i < ne; ++i) {
        int32_t r = evolving[i];
        const double* rp = M.row(r);
        for (int32_t j = 0; j < ne; ++j) {
            if (i != j && rp[evolving[j]] != 0.0) {
                uadj[i].push_back(j);
                uadj[j].push_back(i);
            }
        }
    }
    std::vector<int32_t> label(ne, -1);
    int32_t ncomp = 0;
    std::vector<int32_t> q;
    for (int32_t i = 0; i < ne; ++i) {
        if (label[i] >= 0) continue;
        label[i] = ncomp;
        q.assign(1, i);
        for (size_t head = 0; head < q.size(); ++head) {
            int32_t u = q[head];
            for (int32_t v : uadj[u]) {
                if (label[v] < 0) {
                    label[v] = ncomp;
                    q.push_back(v);
                }
            }
        }
        ++ncomp;
    }

    for (int32_t lb = 0; lb < ncomp; ++lb) {
        BlockGroup grp;
        for (int32_t i = 0; i < ne; ++i) {
            if (label[i] == lb) grp.rows.push_back(evolving[i]);
        }
        std::vector<int32_t> inputs;
        for (int32_t c : fixed) {
            bool used = false;
            for (int32_t r : grp.rows) {
                if (M(r, c) != 0.0) { used = true; break; }
            }
            if (used) inputs.push_back(c);
        }
        grp.cols = grp.rows;
        grp.cols.insert(grp.cols.end(), inputs.begin(), inputs.end());

        const int32_t nc_cols = static_cast<int32_t>(grp.cols.size());
        grp.cut = 0;
        if (nc_cols >= 8) {
            // Directed edges in submatrix M[cols, cols] != 0
            // Note: Tarjan returns components in reverse topological order!
            std::vector<std::vector<int32_t>> dadj(nc_cols);
            for (int32_t i = 0; i < nc_cols; ++i) {
                int32_t gi = grp.cols[i];
                const double* rp = M.row(gi);
                for (int32_t j = 0; j < nc_cols; ++j) {
                    if (rp[grp.cols[j]] != 0.0) dadj[i].push_back(j);
                }
            }
            std::vector<int32_t> scc_id;
            int32_t nscc = 0;
            tarjan_scc(nc_cols, dadj, scc_id, nscc);
            if (nscc > 1) {
                // Tarjan's order: if edge dst -> src (meaning row `dst` reads col `src`),
                // then `src` has lower scc_id (Wait: dfs(dst) explores src and finishes src first,
                // so src gets scc_id = 0, dst gets scc_id = 1).
                // Wait: verify! If A depends on B (edge A -> B), A is in bottom block (row A, col B nonzero),
                // so B must come BEFORE A in `order` so M_perm is lower block triangular [[B, 0], [C, A]]!
                // Since dfs(A) visits B, B finishes first -> B gets smaller scc_id!
                // Let's also explicitly topo-sort the DAG of SCCs where deps[dst] = {src} so order is 100% guaranteed.
                std::vector<std::vector<int32_t>> scc_nodes(nscc);
                for (int32_t i = 0; i < nc_cols; ++i) scc_nodes[scc_id[i]].push_back(i);
                std::vector<std::vector<int32_t>> dag_children(nscc);
                std::vector<int32_t> indeg(nscc, 0);
                for (int32_t dst = 0; dst < nc_cols; ++dst) {
                    for (int32_t src : dadj[dst]) {
                        int32_t sd = scc_id[dst], ss = scc_id[src];
                        if (sd != ss) {
                            dag_children[ss].push_back(sd);
                        }
                    }
                }
                for (int32_t s = 0; s < nscc; ++s) {
                    auto& ch = dag_children[s];
                    std::sort(ch.begin(), ch.end());
                    ch.erase(std::unique(ch.begin(), ch.end()), ch.end());
                    for (int32_t c : ch) indeg[c]++;
                }
                std::vector<int32_t> ready;
                for (int32_t s = 0; s < nscc; ++s) {
                    if (indeg[s] == 0) ready.push_back(s);
                }
                std::vector<int32_t> topo_sccs;
                while (!ready.empty()) {
                    int32_t s = ready.back();
                    ready.pop_back();
                    topo_sccs.push_back(s);
                    for (int32_t c : dag_children[s]) {
                        if (--indeg[c] == 0) ready.push_back(c);
                    }
                }
                if (static_cast<int32_t>(topo_sccs.size()) == nscc) {
                    std::vector<int32_t> order;
                    std::vector<int32_t> prefix_sizes;
                    order.reserve(nc_cols);
                    int32_t cum = 0;
                    for (int32_t s : topo_sccs) {
                        for (int32_t loc : scc_nodes[s]) order.push_back(grp.cols[loc]);
                        cum += static_cast<int32_t>(scc_nodes[s].size());
                        if (cum < nc_cols) prefix_sizes.push_back(cum);
                    }
                    if (!prefix_sizes.empty()) {
                        int32_t best = prefix_sizes[0];
                        double target = 0.5 * nc_cols;
                        double best_d = std::abs(best - target);
                        for (int32_t sz : prefix_sizes) {
                            double d = std::abs(sz - target);
                            if (d < best_d) { best_d = d; best = sz; }
                        }
                        if (best >= 0.15 * nc_cols && best <= 0.85 * nc_cols) {
                            grp.cols = std::move(order);
                            grp.cut = best;
                        }
                    }
                }
            }
        }
        groups_out.push_back(std::move(grp));
    }
    if (groups_out.size() == 1 && groups_out[0].cut == 0 &&
        static_cast<double>(groups_out[0].cols.size()) >= 0.93 * static_cast<double>(N)) {
        return false;
    }
    return true;
}

std::vector<Matrix> expm_e_top(const Matrix& M, int32_t n_top, double tau, int32_t levels,
                               double theta, bool use_blocks, int32_t lowest, const ManifoldMap* map) {
    if (map && !map->valid) map = nullptr;
    const int32_t N = M.rows;
    if (levels == 0) lowest = 0;
    if (n_top == 0 || N == 0) {
        int32_t cnt = (levels == 0) ? 1 : (levels + 1);
        std::vector<Matrix> out(static_cast<size_t>(cnt));
        for (int32_t lv = lowest; lv < cnt; ++lv) out[static_cast<size_t>(lv)] = Matrix(n_top, N, 0.0);
        return out;
    }

    // Try block partition for medium/large systems (N >= 8)
    std::vector<BlockGroup> groups;
    if (use_blocks && N >= 8 && block_partition(M, groups)) {
        double nrm = M.norm1() * tau;
        int32_t s = (nrm <= theta) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrm / theta)));
        int32_t L = std::max(s, levels);
        int32_t cnt = (levels == 0) ? 1 : (L + 1);
        lowest = std::min(lowest, L);
        std::vector<Matrix> out(static_cast<size_t>(cnt));
        for (int32_t lv = lowest; lv < cnt; ++lv) out[static_cast<size_t>(lv)] = Matrix(n_top, N, 0.0);

        // Memoize identical local blocks (common for repeated stages in multipliers)
        struct LocalKey {
            int32_t dim, cut;
            std::vector<double> vals;
            bool operator==(const LocalKey& o) const {
                return dim == o.dim && cut == o.cut && vals == o.vals;
            }
        };
        struct LocalKeyHash {
            size_t operator()(const LocalKey& k) const noexcept {
                uint64_t h = static_cast<uint64_t>(k.dim) * 1315423911ULL ^ static_cast<uint64_t>(k.cut);
                for (double d : k.vals) {
                    uint64_t u;
                    std::memcpy(&u, &d, sizeof(u));
                    h ^= u + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                }
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<LocalKey, std::vector<Matrix>, LocalKeyHash> memo;

        for (const auto& grp : groups) {
            const int32_t nc = static_cast<int32_t>(grp.cols.size());
            Matrix local(nc, nc, 0.0);
            for (int32_t i = 0; i < nc; ++i) {
                int32_t gi = grp.cols[i];
                const double* rp = M.row(gi);
                double* lp = local.row(i);
                for (int32_t j = 0; j < nc; ++j) lp[j] = rp[grp.cols[j]];
            }
            LocalKey lk{nc, grp.cut, local.data};
            auto it = memo.find(lk);
            if (it == memo.end()) {
                std::vector<Matrix> loc_levels;
                if (grp.cut > 0) {
                    double nrm_loc = local.norm1() * tau;
                    int32_t s_loc = (nrm_loc <= theta) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrm_loc / theta)));
                    int32_t L_loc = std::max(s_loc, L);
                    auto full_loc = block_triangular_levels(local, tau, L_loc, grp.cut, levels == 0 ? 0 : lowest);
                    if (levels == 0) {
                        loc_levels = {std::move(full_loc[0])};
                    } else {
                        loc_levels.assign(full_loc.begin(), full_loc.begin() + L + 1);
                    }
                } else {
                    if (levels == 0) {
                        loc_levels = expm_e_top_dense(local, nc, nc, tau, 0, theta);
                    } else {
                        // Use exact common L for levels > 0 so level indices align cleanly
                        double scale = tau * std::ldexp(1.0, -L);
                        const auto& bl = BlasLapack::instance();
                        Matrix X(nc, nc);
                        for (size_t idx = 0; idx < local.size(); ++idx) X.data[idx] = local.data[idx] * scale;
                        loc_levels.resize(static_cast<size_t>(L + 1));
                        if (local.norm1() * tau * std::ldexp(1.0, -L) <= theta) {
                            loc_levels[L] = taylor_e_top(bl, X, nc, nc);
                            for (int32_t j = L - 1; j >= lowest; --j) {
                                double_e_top(bl, nc, nc, loc_levels[j + 1], loc_levels[j]);
                            }
                        } else {
                            auto full_loc = expm_e_top_dense(local, nc, nc, tau, L, theta, lowest);
                            loc_levels.assign(full_loc.begin(), full_loc.begin() + L + 1);
                        }
                    }
                }
                it = memo.emplace(std::move(lk), std::move(loc_levels)).first;
            }
            const auto& loc_mats = it->second;
            // Scatter evolving rows < n_top back into `out`
            for (int32_t li = 0; li < nc; ++li) {
                int32_t gi = grp.cols[li];
                if (gi >= n_top) continue;
                for (int32_t lv = lowest; lv < cnt; ++lv) {
                    const double* src_r = loc_mats[lv].row(li);
                    double* dst_r = out[lv].row(gi);
                    for (int32_t lj = 0; lj < nc; ++lj) {
                        dst_r[grp.cols[lj]] = src_r[lj];
                    }
                }
            }
        }
        if (map)
            for (int32_t lv = lowest; lv < cnt; ++lv) project_top(out[static_cast<size_t>(lv)], *map, n_top, 0.0, 1.0);
        return out;
    }

    Matrix M_top(n_top, N);
    std::memcpy(M_top.ptr(), M.ptr(), static_cast<size_t>(n_top) * N * sizeof(double));
    return expm_e_top_dense(M_top, n_top, N, tau, levels, theta, lowest, map);
}

std::vector<Matrix> expm_e_real(const Matrix& M, double tau, int32_t levels,
                                double theta, bool use_blocks) {
    const int32_t N = M.rows;
    auto top = expm_e_top(M, N, tau, levels, theta, use_blocks);
    return top;
}

CMatrix expm_e_complex(const CMatrix& M, double tau, double theta) {
    const int32_t n = M.rows;
    if (n == 0) return CMatrix(0, 0);
    double nrm = M.norm1() * tau;
    int32_t s = (nrm <= theta) ? 0 : static_cast<int32_t>(std::ceil(std::log2(nrm / theta)));
    double scale = tau * std::ldexp(1.0, -s);

    CMatrix X(n, n);
    for (size_t i = 0; i < M.data.size(); ++i) X.data[i] = M.data[i] * scale;

    auto cmul = [&](const CMatrix& A, const CMatrix& B, CMatrix& C) {
        C.resize(n, n);
        for (int32_t i = 0; i < n; ++i) {
            std::complex<double>* cp = C.row(i);
            std::fill_n(cp, n, std::complex<double>(0.0, 0.0));
            const std::complex<double>* ap = A.row(i);
            for (int32_t p = 0; p < n; ++p) {
                std::complex<double> av = ap[p];
                if (av == std::complex<double>(0.0, 0.0)) continue;
                const std::complex<double>* bp = B.row(p);
                for (int32_t j = 0; j < n; ++j) cp[j] += av * bp[j];
            }
        }
    };

    // Taylor base E = sum_{k>=1} X^k / k!
    CMatrix E = X;
    CMatrix term = X;
    CMatrix next(n, n);
    double nx = std::max(X.norm1(), 1e-300);
    double nx_pow = nx;
    double fact = 1.0;
    constexpr double tol = 1e-18;
    for (int k = 2; k < 40; ++k) {
        nx_pow *= nx;
        fact *= static_cast<double>(k);
        cmul(term, X, next);
        const double inv_k = 1.0 / static_cast<double>(k);
        double tmax = 0.0, emax = 0.0;
        for (size_t i = 0; i < E.data.size(); ++i) {
            term.data[i] = next.data[i] * inv_k;
            E.data[i] += term.data[i];
            tmax = std::max(tmax, std::abs(term.data[i]));
            emax = std::max(emax, std::abs(E.data[i]));
        }
        if (tmax <= tol * emax || (nx_pow / fact) < tol * 1e-3) break;
    }

    // Doubling s times: E <- 2 E + E^2
    CMatrix sq(n, n);
    for (int32_t step = 0; step < s; ++step) {
        cmul(E, E, sq);
        for (size_t i = 0; i < E.data.size(); ++i) {
            E.data[i] = 2.0 * E.data[i] + sq.data[i];
        }
    }
    return E;
}

Matrix psi1_taylor_top(const Matrix& M, int32_t n_top, double tau, double tol) {
    const auto& bl = BlasLapack::instance();
    const int32_t N = M.rows;
    Matrix P(n_top, N, 0.0);
    Matrix term(n_top, N, 0.0);
    for (int32_t i = 0; i < n_top; ++i) {
        P(i, i) = tau;
        term(i, i) = tau;
    }
    if (n_top == 0 || N == 0) return P;

    Matrix M_top(n_top, N);
    std::memcpy(M_top.ptr(), M.ptr(), static_cast<size_t>(n_top) * N * sizeof(double));
    Matrix next(n_top, N, 0.0);

    for (int k = 1; k < 60; ++k) {
        // term_next = term[:, :n_top] @ M_top * (tau / (k + 1))
        // Because bottom rows of M are 0, only term[:, :n_top] multiplies M_top!
        const double sc = tau / static_cast<double>(k + 1);
        mul_top_xx(bl, n_top, N, sc, term.ptr(), N, M_top.ptr(), N, 0.0, next.ptr(), N);
        term.data.swap(next.data);
        double tmax = 0.0;
        for (size_t i = 0; i < P.size(); ++i) {
            P.data[i] += term.data[i];
            double at = std::abs(term.data[i]);
            if (at > tmax) tmax = at;
        }
        if (tmax <= tol * tau) break;
    }
    return P;
}

Matrix pt_taylor_top(const Matrix& M, int32_t n_top, double tau, double tol) {
    const auto& bl = BlasLapack::instance();
    const int32_t N = M.rows;
    Matrix acc(n_top, N, 0.0);
    if (n_top == 0 || N == 0) return acc;

    Matrix M_top(n_top, N);
    std::memcpy(M_top.ptr(), M.ptr(), static_cast<size_t>(n_top) * N * sizeof(double));
    Matrix term(n_top, N, 0.0);
    for (int32_t i = 0; i < n_top; ++i) term(i, i) = tau;
    Matrix next(n_top, N, 0.0);

    for (int k = 1; k < 60; ++k) {
        const double sc = tau / static_cast<double>(k + 1);
        mul_top_xx(bl, n_top, N, sc, term.ptr(), N, M_top.ptr(), N, 0.0, next.ptr(), N);
        term.data.swap(next.data);
        double tmax = 0.0, amax = 0.0;
        for (size_t i = 0; i < acc.size(); ++i) {
            acc.data[i] += term.data[i];
            tmax = std::max(tmax, std::abs(term.data[i]));
            amax = std::max(amax, std::abs(acc.data[i]));
        }
        if (tmax <= tol * std::max(amax, 1e-300)) break;
    }
    return acc;
}

void project_top(Matrix& X, const ManifoldMap& map, int32_t n_top, double beta, double gamma) {
    if (!map.valid) return;
    const int32_t k = map.K.rows;
    const int32_t N = map.K.cols;
    if (k == 0 || n_top == 0 || N == 0) return;
    const auto& bl = BlasLapack::instance();
    // KX = K [X; 0 beta I] = K_x X + beta [0 | K_u]     (k x N)
    Matrix KX(k, N, 0.0);
    bl.gemm(false, false, k, N, n_top, 1.0, map.K.ptr(), N, X.ptr(), N, 0.0, KX.ptr(), N);
    if (beta != 0.0) {
        for (int32_t i = 0; i < k; ++i) {
            const double* kr = map.K.row(i);
            double* o = KX.row(i);
            for (int32_t c = n_top; c < N; ++c) o[c] += beta * kr[c];
        }
    }
    // Y = X - P KX (top rows of Pi X)
    bl.gemm(false, false, n_top, N, k, -1.0, map.P.ptr(), k, KX.ptr(), N, 1.0, X.ptr(), N);
    // W = Y_xx P + gamma P   (n x k);   X <- Y - W K
    Matrix W(n_top, k, 0.0);
    bl.gemm(false, false, n_top, k, n_top, 1.0, X.ptr(), N, map.P.ptr(), k, 0.0, W.ptr(), k);
    if (gamma != 0.0) {
        for (size_t i = 0; i < W.data.size(); ++i) W.data[i] += gamma * map.P.data[i];
    }
    bl.gemm(false, false, n_top, N, k, -1.0, W.ptr(), k, map.K.ptr(), N, 1.0, X.ptr(), N);
}

std::vector<Matrix> build_first_integrals_top(const Matrix& M, int32_t n_top, double h,
                                              const std::vector<Matrix>& E_top, const ManifoldMap* map) {
    const auto& bl = BlasLapack::instance();
    const int32_t L = static_cast<int32_t>(E_top.size()) - 1;
    const int32_t N = M.rows;
    std::vector<Matrix> ps(static_cast<size_t>(L + 1), Matrix(n_top, N, 0.0));
    if (n_top == 0 || N == 0) return ps;
    ps[L] = psi1_taylor_top(M, n_top, std::ldexp(h, -L));
    if (map) project_top(ps[L], *map, n_top, std::ldexp(h, -L), 0.0);
    for (int32_t j = L - 1; j >= 0; --j)
        ps[j] = first_integral_doubled(E_top[j + 1], ps[j + 1], n_top, std::ldexp(h, -(j + 1)));
    return ps;
}

Matrix first_integral_doubled(const Matrix& E_half, const Matrix& psi_half, int32_t n_top, double tau_half) {
    const auto& bl = BlasLapack::instance();
    const int32_t N = psi_half.cols;
    Matrix out = psi_half;
    if (n_top == 0 || N == 0) return out;
    // out = 2 psi + E_xx psi, plus E_xu (tau I_m) on the input columns [n_top .. N-1]
    mul_top_xx(bl, n_top, N, 1.0, E_half.ptr(), N, psi_half.ptr(), N, 2.0, out.ptr(), N);
    for (int32_t r = 0; r < n_top; ++r) {
        double* op = out.row(r);
        const double* ep = E_half.row(r);
        for (int32_t c = n_top; c < N; ++c) op[c] += tau_half * ep[c];
    }
    return out;
}

std::vector<int32_t> dyadic_bits(double frac, int32_t L) {
    std::vector<int32_t> out;
    double f = frac;
    for (int32_t j = 1; j <= L; ++j) {
        f *= 2.0;
        if (f >= 1.0) {
            out.push_back(j);
            f -= 1.0;
            if (f == 0.0) break;
        }
    }
    return out;
}

// ============================================================================
// Equilibration, LU & Null Spaces
// ============================================================================
bool equilibrate(const Matrix& G, Matrix& G_scaled, std::vector<double>& dr, std::vector<double>& dc) {
    const int32_t m = G.rows, n = G.cols;
    dr.resize(m);
    dc.resize(n);
    for (int32_t i = 0; i < m; ++i) {
        const double* rp = G.row(i);
        double mx = 0.0;
        for (int32_t j = 0; j < n; ++j) mx = std::max(mx, std::abs(rp[j]));
        if (mx == 0.0) return false;
        dr[i] = std::exp2(-std::rint(std::log2(mx)));
    }
    Matrix G1(m, n);
    std::vector<double> cmax(n, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        const double* sp = G.row(i);
        double* dp = G1.row(i);
        double s = dr[i];
        for (int32_t j = 0; j < n; ++j) {
            double v = sp[j] * s;
            dp[j] = v;
            cmax[j] = std::max(cmax[j], std::abs(v));
        }
    }
    for (int32_t j = 0; j < n; ++j) {
        if (cmax[j] == 0.0) return false;
        dc[j] = std::exp2(-std::rint(std::log2(cmax[j])));
    }
    G_scaled.resize(m, n);
    for (int32_t i = 0; i < m; ++i) {
        const double* sp = G1.row(i);
        double* dp = G_scaled.row(i);
        for (int32_t j = 0; j < n; ++j) dp[j] = sp[j] * dc[j];
    }
    return true;
}

void equilibrate_safe(const Matrix& G, Matrix& G_scaled, std::vector<double>& dr, std::vector<double>& dc) {
    const int32_t m = G.rows, n = G.cols;
    dr.resize(m);
    dc.resize(n);
    for (int32_t i = 0; i < m; ++i) {
        const double* rp = G.row(i);
        double mx = 0.0;
        for (int32_t j = 0; j < n; ++j) mx = std::max(mx, std::abs(rp[j]));
        if (mx == 0.0) mx = 1.0;
        dr[i] = std::exp2(-std::rint(std::log2(mx)));
    }
    Matrix G1(m, n);
    std::vector<double> cmax(n, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        const double* sp = G.row(i);
        double* dp = G1.row(i);
        double s = dr[i];
        for (int32_t j = 0; j < n; ++j) {
            double v = sp[j] * s;
            dp[j] = v;
            cmax[j] = std::max(cmax[j], std::abs(v));
        }
    }
    for (int32_t j = 0; j < n; ++j) {
        if (cmax[j] == 0.0) cmax[j] = 1.0;
        dc[j] = std::exp2(-std::rint(std::log2(cmax[j])));
    }
    G_scaled.resize(m, n);
    for (int32_t i = 0; i < m; ++i) {
        const double* sp = G1.row(i);
        double* dp = G_scaled.row(i);
        for (int32_t j = 0; j < n; ++j) dp[j] = sp[j] * dc[j];
    }
}

LUFactor factorize_lu(const Matrix& G) {
    LUFactor fac;
    const int32_t n = G.rows;
    fac.n = n;
    if (n == 0) {
        fac.valid = true;
        fac.rcond = 1.0;
        return fac;
    }
    equilibrate_safe(G, fac.G2, fac.dr, fac.dc);
    fac.colLU.resize(static_cast<size_t>(n) * n);
    row_to_col_major(n, n, fac.G2.ptr(), fac.colLU.data());
    const auto& bl = BlasLapack::instance();
    int32_t info = bl.dgetrf_col(n, n, fac.colLU.data(), n, fac.ipiv);
    if (info != 0) return fac;
    double anorm = fac.G2.norm1();
    double rcond = bl.dgecon_col('1', n, fac.colLU.data(), n, anorm);
    // capped by the bound of the factors, rcond <= n min|u_ii| / |A|_1: the estimator can miss the direction of a
    // vanishing pivot (python kernels._lu_rcond)
    double umin = std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n; ++i) umin = std::min(umin, std::abs(fac.colLU[static_cast<size_t>(i) * n + i]));
    const double bound = anorm > 0.0 ? static_cast<double>(n) * umin / anorm : 0.0;
    rcond = std::min(rcond, bound);
    if (!(rcond >= 1e-15)) {
        fac.rcond = rcond;
        return fac;
    }
    fac.rcond = rcond;
    fac.valid = true;
    return fac;
}

bool solve_lu(const LUFactor& fac, const Matrix& rhs, Matrix& X_out, double& rcond_out) {
    rcond_out = fac.rcond;
    if (!fac.valid) return false;
    const int32_t n = fac.n;
    const int32_t nrhs = rhs.cols;
    if (n == 0 || nrhs == 0) {
        X_out.assign_zeros(n, nrhs);
        return true;
    }
    // b = rhs * dr[:, None] in col-major
    std::vector<double> colB(static_cast<size_t>(n) * nrhs);
    for (int32_t j = 0; j < nrhs; ++j) {
        for (int32_t i = 0; i < n; ++i) {
            colB[static_cast<size_t>(j) * n + i] = rhs(i, j) * fac.dr[i];
        }
    }
    std::vector<double> colX = colB;
    const auto& bl = BlasLapack::instance();
    if (bl.dgetrs_col('N', n, nrhs, fac.colLU.data(), n, fac.ipiv, colX.data(), n) != 0) {
        return false;
    }
    // Iterative refinement: R = b - G2 @ X
    Matrix X_row(n, nrhs);
    col_to_row_major(n, nrhs, colX.data(), X_row.ptr());
    Matrix R(n, nrhs);
    for (int32_t i = 0; i < n; ++i) {
        const double dr_i = fac.dr[i];
        const double* rp = rhs.row(i);
        double* Rp = R.row(i);
        for (int32_t j = 0; j < nrhs; ++j) Rp[j] = rp[j] * dr_i;
    }
    bl.gemm(false, false, n, nrhs, n, -1.0, fac.G2.ptr(), n, X_row.ptr(), nrhs, 1.0, R.ptr(), nrhs);

    std::vector<double> colR(static_cast<size_t>(n) * nrhs);
    row_to_col_major(n, nrhs, R.ptr(), colR.data());
    if (bl.dgetrs_col('N', n, nrhs, fac.colLU.data(), n, fac.ipiv, colR.data(), n) != 0) {
        return false;
    }
    X_out.resize(n, nrhs);
    for (int32_t i = 0; i < n; ++i) {
        const double dc_i = fac.dc[i];
        const double* xrp = X_row.row(i);
        double* op = X_out.row(i);
        for (int32_t j = 0; j < nrhs; ++j) {
            op[j] = (xrp[j] + colR[static_cast<size_t>(j) * n + i]) * dc_i;
        }
    }
    return true;
}

bool try_solve(const Matrix& G, const Matrix& rhs, Matrix& X_out, double& rcond_out) {
    LUFactor fac = factorize_lu(G);
    if (!fac.valid) {
        rcond_out = fac.rcond;
        return false;
    }
    return solve_lu(fac, rhs, X_out, rcond_out);
}

Matrix null_left(const Matrix& A, double rtol) {
    double rounding = 0.0;
    return null_left_rounding(A, rounding, rtol);
}

Matrix null_left_rounding(const Matrix& A, double& rounding, double rtol) {
    const int32_t r = A.rows;
    rounding = 0.0;
    if (r == 0) return Matrix(0, 0);
    Matrix A2;
    std::vector<double> dr, dc;
    equilibrate_safe(A, A2, dr, dc);
    Matrix U;
    std::vector<double> s;
    if (!BlasLapack::instance().svd(A2, true, true, &U, &s, nullptr)) {
        throw PwlException(PWL_ERR_INTERNAL, "SVD failed in null_left");
    }
    std::vector<double> sr(static_cast<size_t>(r), 0.0);
    for (size_t i = 0; i < s.size() && i < sr.size(); ++i) sr[i] = s[i];
    double smax = (!s.empty() && s[0] > 0.0) ? s[0] : 1.0;
    double thresh = smax * rtol * static_cast<double>(std::max(A.rows, A.cols));
    std::vector<int32_t> nul;
    for (int32_t i = 0; i < r; ++i) {
        if (sr[i] <= thresh) nul.push_back(i);
    }
    double gap = smax;
    bool any_above = false;
    for (double sv : s) {
        if (sv > thresh && (!any_above || sv < gap)) { gap = sv; any_above = true; }
    }
    rounding = static_cast<double>(std::max(A.rows, A.cols)) * MACHINE_EPSILON * smax / gap;
    Matrix out(r, static_cast<int32_t>(nul.size()));
    for (int32_t i = 0; i < r; ++i) {
        for (size_t k = 0; k < nul.size(); ++k) {
            out(i, static_cast<int32_t>(k)) = U(i, nul[k]) * dr[i];
        }
    }
    return out;
}

Matrix null_right(const Matrix& A, double rtol) {
    const int32_t c = A.cols;
    if (c == 0) return Matrix(0, 0);
    Matrix A2;
    std::vector<double> dr, dc;
    equilibrate_safe(A, A2, dr, dc);
    Matrix Vt;
    std::vector<double> s;
    if (!BlasLapack::instance().svd(A2, true, true, nullptr, &s, &Vt)) {
        throw PwlException(PWL_ERR_INTERNAL, "SVD failed in null_right");
    }
    std::vector<double> sc(static_cast<size_t>(c), 0.0);
    for (size_t i = 0; i < s.size() && i < sc.size(); ++i) sc[i] = s[i];
    double smax = (!s.empty() && s[0] > 0.0) ? s[0] : 1.0;
    double thresh = smax * rtol * static_cast<double>(std::max(A.rows, A.cols));
    std::vector<int32_t> nul;
    for (int32_t i = 0; i < c; ++i) {
        if (sc[i] <= thresh) nul.push_back(i);
    }
    const int32_t k = static_cast<int32_t>(nul.size());
    Matrix V(c, k);
    for (int32_t col = 0; col < k; ++col) {
        int32_t ridx = nul[col];
        double maxabs = 0.0;
        for (int32_t i = 0; i < c; ++i) {
            double v = Vt(ridx, i) * dc[i];
            V(i, col) = v;
            maxabs = std::max(maxabs, std::abs(v));
        }
        if (maxabs > 0.0) {
            for (int32_t i = 0; i < c; ++i) V(i, col) /= maxabs;
        }
    }
    return V;
}

std::vector<int32_t> pivots_tiesafe(const Matrix& B, double rtol) {
    Matrix R = B;
    const int32_t k = R.rows, m = R.cols;
    std::vector<bool> avail(m, true);
    std::vector<int32_t> piv;
    piv.reserve(m);
    std::vector<double> nrm(m), q(k), qR(m);

    const int32_t lim = std::min(k, m);
    for (int32_t step = 0; step < lim; ++step) {
        double mx = -1.0;
        for (int32_t j = 0; j < m; ++j) {
            if (!avail[j]) { nrm[j] = -1.0; continue; }
            double s = 0.0;
            for (int32_t i = 0; i < k; ++i) {
                double v = R(i, j);
                s += v * v;
            }
            nrm[j] = std::sqrt(s);
            if (nrm[j] > mx) mx = nrm[j];
        }
        if (!(mx > 0.0)) break;
        const double cutoff = mx * (1.0 - rtol);
        int32_t chosen = -1;
        for (int32_t j = 0; j < m; ++j) {
            if (avail[j] && nrm[j] >= cutoff) {
                chosen = j;
                break;
            }
        }
        if (chosen < 0) break;
        piv.push_back(chosen);
        avail[chosen] = false;
        const double inv_n = 1.0 / nrm[chosen];
        for (int32_t i = 0; i < k; ++i) q[i] = R(i, chosen) * inv_n;

        // Twice: Gram-Schmidt reorthogonalisation
        for (int pass = 0; pass < 2; ++pass) {
            std::fill(qR.begin(), qR.end(), 0.0);
            for (int32_t i = 0; i < k; ++i) {
                double qi = q[i];
                const double* rp = R.row(i);
                for (int32_t j = 0; j < m; ++j) qR[j] += qi * rp[j];
            }
            for (int32_t i = 0; i < k; ++i) {
                double qi = q[i];
                double* rp = R.row(i);
                for (int32_t j = 0; j < m; ++j) rp[j] -= qi * qR[j];
            }
        }
    }
    for (int32_t j = 0; j < m; ++j) {
        if (avail[j]) piv.push_back(j);
    }
    return piv;
}

// ============================================================================
// Factored Moments
// ============================================================================
BalancedFlow balanced_flow(const Matrix& M) {
    BalancedFlow bf;
    const int32_t N = M.rows;
    for (int32_t i = 0; i < N; ++i) {
        const double* rp = M.row(i);
        bool nz = false;
        for (int32_t j = 0; j < N; ++j) {
            if (rp[j] != 0.0) { nz = true; break; }
        }
        if (nz) bf.active.push_back(i);
    }
    const int32_t na = static_cast<int32_t>(bf.active.size());
    if (na == 0) {
        bf.linear.assign_zeros(0, 0);
        return bf;
    }
    Matrix sub(na, na);
    for (int32_t i = 0; i < na; ++i) {
        const double* rp = M.row(bf.active[i]);
        double* sp = sub.row(i);
        for (int32_t j = 0; j < na; ++j) sp[j] = rp[bf.active[j]];
    }
    if (!BlasLapack::instance().balance_scale(sub, bf.linear, bf.scale)) {
        bf.linear = std::move(sub);
        bf.scale.assign(na, 1.0);
    }
    return bf;
}

void forcing_words(const Matrix& M, const std::vector<int32_t>& active,
                   const double* initial, std::vector<double>& high_out, std::vector<double>& low_out) {
    const int32_t count = static_cast<int32_t>(active.size());
    const int32_t N = M.cols;
    high_out.resize(count);
    low_out.resize(count);
    ExactSum esum;
    for (int32_t i = 0; i < count; ++i) {
        esum.clear();
        const double* rp = M.row(active[i]);
        for (int32_t j = 0; j < N; ++j) {
            DD prod = two_prod(rp[j], initial[j]);
            esum.add(prod.hi);
            esum.add(prod.lo);
        }
        auto [hi, lo] = esum.sum_pair();
        high_out[i] = hi;
        low_out[i] = lo;
    }
}

Matrix increment_flow(const Matrix& M, const double* initial, const BalancedFlow& bal) {
    const int32_t count = static_cast<int32_t>(bal.active.size());
    Matrix flow = Matrix::zeros(count + 2, count + 2);
    if (count == 0) return flow;
    for (int32_t i = 0; i < count; ++i) {
        const double* lr = bal.linear.row(i);
        double* fr = flow.row(i);
        std::memcpy(fr, lr, static_cast<size_t>(count) * sizeof(double));
    }
    std::vector<double> high, low;
    forcing_words(M, bal.active, initial, high, low);
    for (int32_t i = 0; i < count; ++i) {
        const double inv_s = 1.0 / bal.scale[i];
        flow(i, count)     = high[i] * inv_s;
        flow(i, count + 1) = low[i] * inv_s;
    }
    return flow;
}

IncrementMoments increment_moments(const Matrix& flow, double duration, bool square_root) {
    const auto& bl = BlasLapack::instance();
    const auto& gt = gauss_tables();
    const int32_t n = flow.rows;
    IncrementMoments out;
    out.mean.assign(n, 0.0);
    if (n == 0) {
        if (square_root) out.factor.assign_zeros(0, 0);
        return out;
    }

    // Bottom 2 rows of flow are 0 (two constant coordinates).
    const int32_t n_dyn = std::max(0, n - 2);
    Matrix gen(n, n, 0.0);
    double norm = 0.0;
    std::vector<double> col_sums(n, 0.0);
    for (int32_t i = 0; i < n_dyn; ++i) {
        const double* fp = flow.row(i);
        double* gp = gen.row(i);
        for (int32_t j = 0; j < n; ++j) {
            double v = fp[j] * duration;
            gp[j] = v;
            col_sums[j] += std::abs(v);
        }
    }
    // In [A F; 0 0]^k the forcing occurs only as A^(k-1) F. Scale
    // the forcing columns together to keep them inside the Taylor bound.
    double forcing = 0.0;
    for (int32_t j = 0; j < n_dyn; ++j) norm = std::max(norm, col_sums[j]);
    for (int32_t j = n_dyn; j < n; ++j) forcing = std::max(forcing, col_sums[j]);
    int exponent = 0;
    std::frexp(forcing, &exponent);
    exponent -= std::ilogb(TAYLOR_NORM_LIMIT);
    for (int32_t i = 0; i < n_dyn; ++i)
        for (int32_t j = n_dyn; j < n; ++j)
            gen(i, j) = std::ldexp(gen(i, j), -exponent);

    int32_t depth = 0;
    if (norm > TAYLOR_NORM_LIMIT) {
        depth = static_cast<int32_t>(std::ceil(std::log2(norm) - std::log2(TAYLOR_NORM_LIMIT)));
        if (depth < 0) depth = 0;
    }
    const double micro = std::ldexp(1.0, -depth);
    const double mnorm = norm * micro;

    int degree = 1;
    while (degree < INCREMENT_MAX_DEGREE && gt.radii[degree - 1] < mnorm) {
        ++degree;
    }

    // Compute samples (GAUSS_N x n) on forcing columns (the last 2 columns of scaled = gen * micro)
    std::vector<double> scaled_top(static_cast<size_t>(n_dyn) * n);
    for (int32_t i = 0; i < n_dyn; ++i) {
        const double* gp = gen.row(i);
        double* sp = scaled_top.data() + static_cast<size_t>(i) * n;
        for (int32_t j = 0; j < n; ++j) sp[j] = gp[j] * micro;
    }

    // terms[k] is (n_dyn x 2)
    std::vector<double> terms(static_cast<size_t>(degree) * n_dyn * 2, 0.0);
    for (int32_t i = 0; i < n_dyn; ++i) {
        terms[2 * i]     = scaled_top[static_cast<size_t>(i) * n + (n - 2)];
        terms[2 * i + 1] = scaled_top[static_cast<size_t>(i) * n + (n - 1)];
    }
    for (int k = 1; k < degree; ++k) {
        const double kp1 = static_cast<double>(k + 1);
        const double* prev = terms.data() + static_cast<size_t>(k - 1) * n_dyn * 2;
        double* cur = terms.data() + static_cast<size_t>(k) * n_dyn * 2;
        // cur = (scaled_top[:, :n_dyn] @ prev) / (k + 1)
        bl.gemm(false, false, n_dyn, 2, n_dyn, 1.0, scaled_top.data(), n, prev, 2, 0.0, cur, 2);
        for (int32_t i = 0; i < 2 * n_dyn; ++i) cur[i] /= kp1;
    }

    // samples (GAUSS_N x n): samples[node, i] = sum_k powers[node][k] * (terms[k][i,0] + terms[k][i,1])
    Matrix samples(GAUSS_N, n, 1.0);
    for (int node = 0; node < GAUSS_N; ++node) {
        double* sr = samples.row(node);
        for (int32_t i = 0; i < n_dyn; ++i) {
            double acc = 0.0;
            for (int k = 0; k < degree; ++k) {
                const double* tk = terms.data() + static_cast<size_t>(k) * n_dyn * 2 + 2 * i;
                acc += gt.powers[node][k] * (tk[0] + tk[1]);
            }
            sr[i] = acc;
        }
        // sr[n-2] and sr[n-1] are already 1.0
    }

    // mean = weights @ samples
    bl.gemv(true, GAUSS_N, n, 1.0, samples.ptr(), gt.weights, 0.0, out.mean.data());

    if (square_root) {
        // factor is (n x GAUSS_N) initially, then compressed to (n x n) after doubling
        out.factor.resize(n, GAUSS_N);
        for (int32_t i = 0; i < n; ++i) {
            double* fp = out.factor.row(i);
            for (int node = 0; node < GAUSS_N; ++node) {
                fp[node] = samples(node, i) * gt.sqrt_weights[node];
            }
        }
    }

    if (depth > 0) {
        // Exponentials on compact n_dyn x n (bottom 2 rows of gen are 0)
        auto levels = expm_e_top(gen, n_dyn, 1.0, depth, TAYLOR_NORM_LIMIT, false);
        std::vector<double> delta_mean(n_dyn);
        Matrix joined;
        BlasLapack::QRWorkspace scratch;
        constexpr double inv_sqrt2 = 0.7071067811865475244;

        for (int32_t lv = depth; lv >= 1; --lv) {
            const Matrix& off = levels[lv]; // n_dyn x n
            // mean[:n_dyn] += 0.5 * (off @ mean)
            if (n_dyn > 0) {
                bl.gemv(false, n_dyn, n, 0.5, off.ptr(), out.mean.data(), 0.0, delta_mean.data());
                for (int32_t i = 0; i < n_dyn; ++i) out.mean[i] += delta_mean[i];
            }
            if (square_root) {
                const int32_t mcols = out.factor.cols;
                // Row-major [F, F + off F] is already column-major [F, F + off F]^T.
                const int32_t width = 2 * mcols;
                if (joined.cols != width) joined.resize(n, width);
                for (int32_t i = 0; i < n; ++i) {
                    std::copy_n(out.factor.row(i), mcols, joined.row(i));
                    std::copy_n(out.factor.row(i), mcols, joined.row(i) + mcols);
                }
                if (n_dyn > 0)
                    bl.gemm(false, false, n_dyn, mcols, n, 1.0, off.ptr(), n,
                            out.factor.ptr(), mcols, 1.0, joined.ptr() + mcols, width);
                if (!bl.qr_col(width, n, joined.ptr(), scratch))
                    throw PwlException(PWL_ERR_INTERNAL, "QR failed in increment_moments");
                const int32_t rank_bound = std::min(width, n);
                if (out.factor.cols != rank_bound) out.factor.resize(n, rank_bound);
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t count = std::min(i + 1, rank_bound);
                    for (int32_t j = 0; j < count; ++j)
                        out.factor(i, j) = joined(i, j) * inv_sqrt2;
                    std::fill(out.factor.row(i) + count, out.factor.row(i) + rank_bound, 0.);
                }
            }
        }
    }
    for (int32_t i = 0; i < n_dyn; ++i) {
        out.mean[i] = std::ldexp(out.mean[i], exponent);
        if (square_root)
            for (int32_t j = 0; j < out.factor.cols; ++j)
                out.factor(i, j) = std::ldexp(out.factor(i, j), exponent);
    }
    return out;
}

std::vector<qreal> refined_increment_mean_quad(const QMatrix& generator, double duration) {
    const int32_t n = generator.rows;
    const int32_t n_dyn = std::max(0, n - 2);
    // Compute 1-norm in double to match Python's depth choice
    double norm1 = 0.0;
    for (int32_t j = 0; j < n; ++j) {
        double cs = 0.0;
        for (int32_t i = 0; i < n_dyn; ++i) cs += std::abs(static_cast<double>(generator(i, j)));
        norm1 = std::max(norm1, cs);
    }
    int32_t depth = 0;
    double arg = std::max(1.0, 4.0 * norm1 * duration);
    if (arg > 1.0) depth = std::max<int32_t>(0, static_cast<int32_t>(std::ceil(std::log2(arg))));

    // scale = duration * 2^-depth in qreal
    qreal qdur = static_cast<qreal>(duration);
    qreal qscale = qdur;
    for (int32_t d = 0; d < depth; ++d) qscale *= qreal(0.5);

    QMatrix x(n_dyn, n, qreal(0));
    for (int32_t i = 0; i < n_dyn; ++i) {
        for (int32_t j = 0; j < n; ++j) x(i, j) = generator(i, j) * qscale;
    }

    QMatrix step = x;
    QMatrix term = x;
    QMatrix next(n_dyn, n, qreal(0));
    std::vector<qreal> mean(n, qreal(0));
    for (int32_t i = 0; i < n_dyn; ++i) {
        mean[i] = qreal(0.5) * (x(i, n - 2) + x(i, n - 1));
    }
    if (n >= 2) {
        mean[n - 2] = qreal(1);
        mean[n - 1] = qreal(1);
    }

    auto qmul_top = [&](const QMatrix& A, const QMatrix& B, QMatrix& C) {
        for (int32_t i = 0; i < n_dyn; ++i) {
            qreal* cp = C.row(i);
            std::fill_n(cp, n, qreal(0));
            const qreal* ap = A.row(i);
            // Bottom 2 rows of B are 0
            for (int32_t p = 0; p < n_dyn; ++p) {
                qreal av = ap[p];
                if (av == qreal(0)) continue;
                const qreal* bp = B.row(p);
                for (int32_t j = 0; j < n; ++j) cp[j] += av * bp[j];
            }
        }
    };

    for (int k = 2; k < 25; ++k) {
        qmul_top(term, x, next);
        const qreal inv_k = qreal(1) / static_cast<qreal>(k);
        const qreal inv_kp1 = qreal(1) / static_cast<qreal>(k + 1);
        for (int32_t i = 0; i < n_dyn; ++i) {
            qreal* tp = term.row(i);
            qreal* sp = step.row(i);
            const qreal* np = next.row(i);
            for (int32_t j = 0; j < n; ++j) {
                qreal tv = np[j] * inv_k;
                tp[j] = tv;
                sp[j] += tv;
            }
            mean[i] += (tp[n - 2] + tp[n - 1]) * inv_kp1;
        }
    }

    std::vector<qreal> dm(n_dyn);
    for (int32_t d = 0; d < depth; ++d) {
        for (int32_t i = 0; i < n_dyn; ++i) {
            const qreal* sp = step.row(i);
            qreal acc = qreal(0);
            for (int32_t j = 0; j < n; ++j) acc += sp[j] * mean[j];
            dm[i] = qreal(0.5) * acc;
        }
        for (int32_t i = 0; i < n_dyn; ++i) mean[i] += dm[i];

        qmul_top(step, step, next);
        for (int32_t i = 0; i < n_dyn; ++i) {
            qreal* sp = step.row(i);
            const qreal* np = next.row(i);
            for (int32_t j = 0; j < n; ++j) sp[j] = qreal(2) * sp[j] + np[j];
        }
    }
    return mean;
}

namespace {
inline DD dd_of(qreal q) noexcept {
    const double hi = static_cast<double>(q);
    const double lo = static_cast<double>(q - static_cast<qreal>(hi));
    return quick_two_sum(hi, lo);
}
inline qreal q_of(DD d) noexcept { return static_cast<qreal>(d.hi) + static_cast<qreal>(d.lo); }
// 1 / k to ~2^-104 relative (k a small integer)
inline DD dd_recip(double k) noexcept {
    const double q1 = 1.0 / k;
    const double r = std::fma(-q1, k, 1.0);
    return quick_two_sum(q1, r / k);
}
// c += a * b in double-double
inline void dd_fma_acc(DD& c, DD a, DD b) noexcept { c = dd_add(c, dd_mul(a, b)); }
}  // namespace

// Same algorithm as refined_increment_mean_quad (Taylor series of the scaled generator, depth doublings), carried
// in double-double (106-bit significand, hardware FMA) instead of software __float128 (113 bits): ~10x faster.
// The result feeds a double; its error stays at the 1e-31 level relative to the terms (the quad version 1e-34),
// far below what reaches the rounded value.
std::vector<qreal> refined_increment_mean(const QMatrix& generator, double duration) {
    const int32_t n = generator.rows;
    const int32_t n_dyn = std::max(0, n - 2);
    double norm1 = 0.0;
    for (int32_t j = 0; j < n; ++j) {
        double cs = 0.0;
        for (int32_t i = 0; i < n_dyn; ++i) cs += std::abs(static_cast<double>(generator(i, j)));
        norm1 = std::max(norm1, cs);
    }
    int32_t depth = 0;
    double arg = std::max(1.0, 4.0 * norm1 * duration);
    if (arg > 1.0) depth = std::max<int32_t>(0, static_cast<int32_t>(std::ceil(std::log2(arg))));

    qreal qscale = static_cast<qreal>(duration);
    for (int32_t d = 0; d < depth; ++d) qscale *= qreal(0.5);

    const size_t sz = static_cast<size_t>(n_dyn) * static_cast<size_t>(n);
    std::vector<DD> x(sz), step(sz), term(sz), next(sz);
    for (int32_t i = 0; i < n_dyn; ++i)
        for (int32_t j = 0; j < n; ++j) x[static_cast<size_t>(i) * n + j] = dd_of(generator(i, j) * qscale);
    step = x;
    term = x;
    std::vector<DD> mean(static_cast<size_t>(n), DD{0.0, 0.0});
    for (int32_t i = 0; i < n_dyn; ++i) {
        mean[i] = dd_scale(dd_add(x[static_cast<size_t>(i) * n + n - 2], x[static_cast<size_t>(i) * n + n - 1]), 0.5);
    }
    if (n >= 2) {
        mean[n - 2] = DD{1.0, 0.0};
        mean[n - 1] = DD{1.0, 0.0};
    }
    auto mul_top = [&](const std::vector<DD>& A, const std::vector<DD>& B, std::vector<DD>& C) {
        for (int32_t i = 0; i < n_dyn; ++i) {
            DD* cp = C.data() + static_cast<size_t>(i) * n;
            std::fill_n(cp, n, DD{0.0, 0.0});
            const DD* ap = A.data() + static_cast<size_t>(i) * n;
            for (int32_t p = 0; p < n_dyn; ++p) {
                const DD av = ap[p];
                if (av.hi == 0.0 && av.lo == 0.0) continue;
                const DD* bp = B.data() + static_cast<size_t>(p) * n;
                for (int32_t j = 0; j < n; ++j) dd_fma_acc(cp[j], av, bp[j]);
            }
        }
    };
    for (int k = 2; k < 25; ++k) {
        mul_top(term, x, next);
        const DD inv_k = dd_recip(static_cast<double>(k));
        const DD inv_kp1 = dd_recip(static_cast<double>(k + 1));
        for (int32_t i = 0; i < n_dyn; ++i) {
            DD* tp = term.data() + static_cast<size_t>(i) * n;
            DD* sp = step.data() + static_cast<size_t>(i) * n;
            const DD* np = next.data() + static_cast<size_t>(i) * n;
            for (int32_t j = 0; j < n; ++j) {
                const DD tv = dd_mul(np[j], inv_k);
                tp[j] = tv;
                sp[j] = dd_add(sp[j], tv);
            }
            mean[i] = dd_add(mean[i], dd_mul(dd_add(tp[n - 2], tp[n - 1]), inv_kp1));
        }
    }
    std::vector<DD> dm(static_cast<size_t>(n_dyn));
    for (int32_t d = 0; d < depth; ++d) {
        for (int32_t i = 0; i < n_dyn; ++i) {
            const DD* sp = step.data() + static_cast<size_t>(i) * n;
            DD acc{0.0, 0.0};
            for (int32_t j = 0; j < n; ++j) dd_fma_acc(acc, sp[j], mean[j]);
            dm[i] = dd_scale(acc, 0.5);
        }
        for (int32_t i = 0; i < n_dyn; ++i) mean[i] = dd_add(mean[i], dm[i]);
        mul_top(step, step, next);
        for (int32_t i = 0; i < n_dyn; ++i) {
            DD* sp = step.data() + static_cast<size_t>(i) * n;
            const DD* np = next.data() + static_cast<size_t>(i) * n;
            for (int32_t j = 0; j < n; ++j) sp[j] = dd_add(dd_scale(sp[j], 2.0), np[j]);
        }
    }
    std::vector<qreal> out(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) out[i] = q_of(mean[i]);
    return out;
}

void observable_coordinates(Matrix& flow, const double* output, int32_t len,
                            std::vector<CoordTransform>& transforms_out) {
    transforms_out.clear();
    if (len <= 2) return;
    std::vector<bool> free_mask(len, true);
    free_mask[len - 2] = false;
    free_mask[len - 1] = false;
    std::vector<double> row(output, output + len);
    std::vector<double> change(len);

    while (true) {
        int32_t pivot = -1;
        double maxabs = 0.0;
        for (int32_t i = 0; i < len; ++i) {
            if (!free_mask[i]) { row[i] = 0.0; continue; }
            double a = std::abs(row[i]);
            if (a > maxabs || pivot < 0) {
                maxabs = a;
                pivot = i;
            }
        }
        if (pivot < 0 || row[pivot] == 0.0) break;
        free_mask[pivot] = false;
        const double inv_p = 1.0 / row[pivot];
        int32_t nnz = 0;
        for (int32_t j = 0; j < len; ++j) {
            change[j] = row[j] * inv_p;
            if (change[j] != 0.0) ++nnz;
        }
        if (nnz > 1) {
            // flow[pivot] = change @ flow
            std::vector<double> new_piv_row(len, 0.0);
            for (int32_t k = 0; k < len; ++k) {
                double ck = change[k];
                if (ck == 0.0) continue;
                const double* fk = flow.row(k);
                for (int32_t j = 0; j < len; ++j) new_piv_row[j] += ck * fk[j];
            }
            std::memcpy(flow.row(pivot), new_piv_row.data(), static_cast<size_t>(len) * sizeof(double));
            change[pivot] = 0.0;
            for (int32_t i = 0; i < len; ++i) {
                double f_ip = flow(i, pivot);
                if (f_ip == 0.0) continue;
                double* fi = flow.row(i);
                for (int32_t j = 0; j < len; ++j) fi[j] -= f_ip * change[j];
            }
            transforms_out.push_back({pivot, change});
        }
        std::memcpy(row.data(), flow.row(pivot), static_cast<size_t>(len) * sizeof(double));
    }
}

void observable_coordinates_quad(QMatrix& flow, const qreal* output, int32_t len,
                                 std::vector<CoordTransform>& transforms_out) {
    transforms_out.clear();
    if (len <= 2) return;
    std::vector<bool> free_mask(len, true);
    free_mask[len - 2] = false;
    free_mask[len - 1] = false;
    std::vector<qreal> row(output, output + len);
    std::vector<qreal> change(len);

    while (true) {
        int32_t pivot = -1;
        qreal maxabs = qreal(0);
        for (int32_t i = 0; i < len; ++i) {
            if (!free_mask[i]) { row[i] = qreal(0); continue; }
            qreal a = qabs(row[i]);
            if (a > maxabs || pivot < 0) {
                maxabs = a;
                pivot = i;
            }
        }
        if (pivot < 0 || row[pivot] == qreal(0)) break;
        free_mask[pivot] = false;
        const qreal inv_p = qreal(1) / row[pivot];
        int32_t nnz = 0;
        for (int32_t j = 0; j < len; ++j) {
            change[j] = row[j] * inv_p;
            if (change[j] != qreal(0)) ++nnz;
        }
        if (nnz > 1) {
            std::vector<qreal> new_piv_row(len, qreal(0));
            for (int32_t k = 0; k < len; ++k) {
                qreal ck = change[k];
                if (ck == qreal(0)) continue;
                const qreal* fk = flow.row(k);
                for (int32_t j = 0; j < len; ++j) new_piv_row[j] += ck * fk[j];
            }
            std::memcpy(flow.row(pivot), new_piv_row.data(), static_cast<size_t>(len) * sizeof(qreal));
            change[pivot] = qreal(0);
            for (int32_t i = 0; i < len; ++i) {
                qreal f_ip = flow(i, pivot);
                if (f_ip == qreal(0)) continue;
                qreal* fi = flow.row(i);
                for (int32_t j = 0; j < len; ++j) fi[j] -= f_ip * change[j];
            }
            std::vector<double> ch_d(len);
            for (int32_t j = 0; j < len; ++j) ch_d[j] = static_cast<double>(change[j]);
            transforms_out.push_back({pivot, std::move(ch_d)});
        }
        std::memcpy(row.data(), flow.row(pivot), static_cast<size_t>(len) * sizeof(qreal));
    }
}

} // namespace pwlsim
