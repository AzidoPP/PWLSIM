#include "pwlsim/conserved.hpp"

#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/pyfmt.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>

namespace pwlsim {

namespace {

struct UnionFind {
    std::vector<int32_t> p;
    explicit UnionFind(int32_t n) : p(static_cast<size_t>(n)) { std::iota(p.begin(), p.end(), 0); }
    int32_t find(int32_t i) {
        while (p[i] != i) {
            p[i] = p[p[i]];
            i = p[i];
        }
        return i;
    }
    bool join(int32_t i, int32_t j) {
        int32_t ri = find(i), rj = find(j);
        if (ri == rj) return false;
        if (rj < ri) std::swap(ri, rj);
        p[rj] = ri;                     // the root is the lowest index of the set
        return true;
    }
};

// states (0 / 1) that switching element j takes in the configurations
std::pair<bool, bool> visited_states(const std::vector<ConfigKey>& configs, int32_t j) {
    bool s0 = false, s1 = false;
    for (const auto& k : configs) {
        if (k[j]) s1 = true; else s0 = true;
    }
    return {s0, s1};
}

// the quantities that the configurations of a pattern conserve; null: those that every configuration does, each switching
// element in both states
std::vector<Conserved> conserved_quantities(const ConservationGraph& g, const std::vector<ConfigKey>* pattern, int32_t n) {
    std::vector<Conserved> out;
    if (!g.valid) return out;
    const int32_t ground = g.ground;
    auto states = [&](int32_t j) {
        return pattern ? visited_states(*pattern, j) : std::pair<bool, bool>{true, true};
    };
    auto any_state = [&](int32_t j, int32_t mask) {
        auto [s0, s1] = states(j);
        return (s0 && (mask & 1)) || (s1 && (mask & 2));
    };
    auto all_states = [&](int32_t j, int32_t mask) {
        auto [s0, s1] = states(j);
        return (!s0 || (mask & 1)) && (!s1 || (mask & 2));
    };
    // ---- charges of isolated node groups
    UnionFind u(ground + 1);
    for (size_t e = 0; e < g.ce_a.size(); ++e) {
        if (g.ce_sw[e] < 0 || any_state(g.ce_sw[e], g.ce_mask[e])) u.join(g.ce_a[e], g.ce_b[e]);
    }
    const int32_t groot = u.find(ground);
    std::set<int32_t> root_set;
    for (int32_t i = 0; i < ground; ++i) root_set.insert(u.find(i));
    root_set.erase(groot);
    std::vector<int32_t> roots(root_set.begin(), root_set.end());
    std::unordered_map<int32_t, std::vector<double>> vec;
    for (int32_t r : roots) vec[r].assign(static_cast<size_t>(n), 0.0);
    UnionFind isl(ground + 1);
    for (size_t e = 0; e < g.cap_a.size(); ++e) {
        int32_t ra = u.find(g.cap_a[e]), rb = u.find(g.cap_b[e]);
        if (ra == rb) continue;
        if (ra != groot) vec[ra][g.cap_x[e]] += g.cap_coef[e];
        if (rb != groot) vec[rb][g.cap_x[e]] -= g.cap_coef[e];
        isl.join(ra, rb);
    }
    std::unordered_map<int32_t, int32_t> first;
    for (int32_t r : roots) first.emplace(isl.find(r), r);
    const int32_t gisl = isl.find(groot);
    for (int32_t r : roots) {
        const int32_t island = isl.find(r);
        if (island != gisl && first[island] == r) continue;
        const auto& c = vec[r];
        if (std::none_of(c.begin(), c.end(), [](double v) { return v != 0.0; })) continue;
        std::string lab = "charge of node group [";
        bool fst = true;
        for (int32_t i = 0; i < ground; ++i) {
            if (u.find(i) != r) continue;
            if (!fst) lab += ", ";
            lab += g.nodes[i];
            fst = false;
        }
        out.push_back({lab + "]", c});
    }
    // ---- fluxes of loops of inductors and shorts
    UnionFind t(ground + 1);
    std::unordered_map<int32_t, std::vector<std::tuple<int32_t, int32_t, int32_t>>> adj;
    auto add_row = [&](std::vector<double>& c, int32_t k, double sgn) {
        for (int32_t q = g.fe_ofs[k]; q < g.fe_ofs[k + 1]; ++q) c[g.fe_lx[q]] += sgn * g.fe_lc[q];
    };
    for (int32_t k = 0; k < static_cast<int32_t>(g.fe_a.size()); ++k) {
        if (g.fe_sw[k] >= 0 && !all_states(g.fe_sw[k], g.fe_mask[k])) continue;
        const int32_t a = g.fe_a[k], b = g.fe_b[k];
        if (t.join(a, b)) {
            adj[a].emplace_back(b, k, 1);
            adj[b].emplace_back(a, k, -1);
            continue;
        }
        // loop: edge k from a to b, then the forest path from b back to a (breadth first, adjacency order)
        std::unordered_map<int32_t, std::tuple<int32_t, int32_t, int32_t>> prev;   // node -> (from, edge, sign)
        std::set<int32_t> seen{b};
        std::vector<int32_t> queue{b};
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            int32_t v = queue[qi];
            if (v == a) break;
            auto it = adj.find(v);
            if (it == adj.end()) continue;
            for (const auto& [w, k2, sg] : it->second) {
                if (seen.insert(w).second) {
                    prev[w] = {v, k2, sg};
                    queue.push_back(w);
                }
            }
        }
        std::vector<std::pair<int32_t, int32_t>> path;
        for (int32_t v = a; v != b;) {
            auto [pv, k2, sg] = prev.at(v);
            path.emplace_back(k2, sg);
            v = pv;
        }
        std::reverse(path.begin(), path.end());
        std::vector<double> c(static_cast<size_t>(n), 0.0);
        add_row(c, k, 1.0);
        std::string lab = "flux of loop [" + g.fe_name[k];
        for (const auto& [k2, sg] : path) {
            add_row(c, k2, static_cast<double>(sg));
            lab += ", " + g.fe_name[k2];
        }
        if (std::any_of(c.begin(), c.end(), [](double v) { return v != 0.0; })) out.push_back({lab + "]", c});
    }
    // circulating registers: kept by every configuration
    for (size_t k = 0; k < g.reg_x.size(); ++k) {
        std::vector<double> c(static_cast<size_t>(n), 0.0);
        c[g.reg_x[k]] = 1.0;
        out.push_back({"register " + g.reg_name[k], c});
    }
    return out;
}

double times(const std::vector<double>& c, const std::vector<double>& x) {
    double v = 0.0;
    for (size_t i = 0; i < c.size(); ++i) v += c[i] * x[i];
    return v;
}

} // namespace

HeldQuantities::HeldQuantities(const CompiledNet& net, std::vector<double> user, const Matrix* mirror)
    : graph_(net.cgraph), user_(std::move(user)), mirror_(mirror),
      structural_(kept(conserved_quantities(net.cgraph, nullptr, net.n))) {}

// those that the half-wave map keeps (c S = c, exact: S is a signed permutation)
std::vector<Conserved> HeldQuantities::kept(std::vector<Conserved> all) const {
    if (!mirror_) return all;
    std::erase_if(all, [&](const Conserved& q) {
        for (size_t j = 0; j < q.c.size(); ++j) {
            double v = 0.0;
            for (size_t i = 0; i < q.c.size(); ++i) v += q.c[i] * (*mirror_)(static_cast<int32_t>(i), static_cast<int32_t>(j));
            if (v != q.c[j]) return true;
        }
        return false;
    });
    return all;
}

const std::vector<Conserved>& HeldQuantities::along(const std::vector<ConfigKey>& pattern) {
    std::vector<std::vector<int32_t>> visited;
    for (const ConfigKey& key : pattern) visited.push_back(key.vals);
    std::sort(visited.begin(), visited.end());
    visited.erase(std::unique(visited.begin(), visited.end()), visited.end());
    auto [it, first] = along_.try_emplace(std::move(visited));
    if (first) it->second = kept(conserved_quantities(graph_, &pattern, static_cast<int32_t>(user_.size())));
    return it->second;
}

// The quantities along a pattern span the structural ones: one of the same label is held at the user's value, the others at the
// iterate's; a structural quantity split into parts along the pattern is reported and held through them
HeldRows HeldQuantities::rows(const std::vector<double>& x, const std::vector<ConfigKey>* pattern) {
    HeldRows out;
    const std::vector<Conserved>& held = pattern ? along(*pattern) : structural_;
    const int32_t p = static_cast<int32_t>(held.size()), n = static_cast<int32_t>(user_.size());
    for (const Conserved& q : structural_) out.values[q.label] = times(q.c, user_);
    if (p == 0) return out;
    out.C.resize(p, n);
    out.g.assign(static_cast<size_t>(p), 0.0);
    for (int32_t k = 0; k < p; ++k) {
        const Conserved& q = held[k];
        std::copy(q.c.begin(), q.c.end(), out.C.row(k));
        const auto structural = out.values.find(q.label);
        if (structural != out.values.end()) out.g[k] = structural->second - times(q.c, x);
        else out.values[q.label + " (along the orbit)"] = times(q.c, x);
    }
    return out;
}

// a held row below this remainder removes no direction from r
constexpr double HELD_DIRECTION_FLOOR = 1e-6;

HeldProjection held_projection(ConfigurationCache& cache, const ConfigKey& start, const std::vector<double>& F,
                               const std::vector<double>& sc, const HeldRows& held) {
    const int32_t N_ = static_cast<int32_t>(F.size());
    std::vector<double> Fs(static_cast<size_t>(N_), 0.0);
    for (int32_t i = 0; i < N_; ++i) {
        if (sc[i] > 0.0) Fs[i] = F[i] / sc[i];
    }
    HeldProjection out;
    if (held.C.rows == 0 || N_ == 0) {
        out.rest = std::move(Fs);
        return out;
    }
    const int32_t n = held.C.cols, p = held.C.rows;
    // orthonormal basis of the scaled constraint normals of the start configuration
    Matrix Qn;
    int32_t r = 0;
    auto a = cache.lookup(start);
    if (a->cons.any()) {
        r = a->cons.x.rows;
        Matrix Cs_T(N_, r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            const double* cx = a->cons.x.row(i);
            for (int32_t j = 0; j < n; ++j) Cs_T(j, i) = cx[j] * sc[j];
        }
        Matrix R;
        if (!BlasLapack::instance().qr_full(Cs_T, Qn, R)) {
            throw PwlException(PWL_ERR_CONVERGENCE, "held residual: QR of the constraint normals failed");
        }
    }
    std::vector<std::vector<double>> basis;
    for (int32_t k = 0; k < p; ++k) {
        const double* cr = held.C.row(k);
        std::vector<double> w(static_cast<size_t>(N_), 0.0);
        double nw2 = 0.0;
        for (int32_t j = 0; j < n; ++j) {
            w[j] = cr[j] * sc[j];
            nw2 += w[j] * w[j];
        }
        const double nw = std::sqrt(nw2);
        if (nw == 0.0) continue;
        out.distance = std::max(out.distance, std::abs(held.g[k]) / nw);
        for (auto& v : w) v /= nw;
        if (r > 0) {
            std::vector<double> c(static_cast<size_t>(r), 0.0);
            for (int32_t m = 0; m < r; ++m) {
                double s_ = 0.0;
                for (int32_t i = 0; i < N_; ++i) s_ += Qn(i, m) * w[i];
                c[m] = s_;
            }
            for (int32_t i = 0; i < N_; ++i) {
                double s_ = 0.0;
                for (int32_t m = 0; m < r; ++m) s_ += Qn(i, m) * c[m];
                w[i] -= s_;
            }
        }
        for (const auto& q : basis) {           // modified Gram-Schmidt over the held directions
            double d = 0.0;
            for (int32_t i = 0; i < N_; ++i) d += q[i] * w[i];
            for (int32_t i = 0; i < N_; ++i) w[i] -= d * q[i];
        }
        double nq2 = 0.0;
        for (double v : w) nq2 += v * v;
        const double nq = std::sqrt(nq2);
        // a row in the span of the normals / earlier rows (to rounding) adds no direction
        if (nq > HELD_DIRECTION_FLOOR) {
            for (auto& v : w) v /= nq;
            basis.push_back(std::move(w));
        }
    }
    out.along.assign(static_cast<size_t>(N_), 0.0);
    for (const auto& q : basis) {
        double d = 0.0;
        for (int32_t i = 0; i < N_; ++i) d += q[i] * Fs[i];
        for (int32_t i = 0; i < N_; ++i) out.along[i] += d * q[i];
    }
    out.rest.resize(static_cast<size_t>(N_));
    for (int32_t i = 0; i < N_; ++i) out.rest[i] = Fs[i] - out.along[i];
    return out;
}

std::pair<double, double> held_residual(ConfigurationCache& cache, const ConfigKey& start, const std::vector<double>& F,
                                        const std::vector<double>& sc, const HeldRows& held) {
    const HeldProjection parts = held_projection(cache, start, F, sc, held);
    double r = parts.distance, r_held = 0.0;
    for (double v : parts.rest) r = std::max(r, std::abs(v));
    for (double v : parts.along) r_held = std::max(r_held, std::abs(v));
    return {r, r_held};
}

void check_conserved_residual(double r_held, double span, double tol, const HeldRows& held, const char* what) {
    if (held.values.empty() || !(r_held > tol)) return;
    const double bound = std::max(tol, HELD_ROUNDING_FACTOR * span);
    if (r_held <= bound) return;
    std::string names;
    for (const auto& item : held.values) names += (names.empty() ? "" : ", ") + item.first;
    throw PwlException(
        PWL_ERR_CONVERGENCE,
        std::string(what) + ": the residual along the held conserved quantities (" + names + ") is " +
            pyfmt::e(r_held, 2) + ", above rounding (bound " + pyfmt::e(bound, 2) + " = max(tol, " +
            pyfmt::g(HELD_ROUNDING_FACTOR) + " x eps |lambda|max T = " + pyfmt::e(span, 2) +
            ")): a held quantity is not conserved by this orbit (a conduction path the conservation graph does not "
            "contain, or an orbit outside the configurations it was found for) -- the converged state would not be "
            "periodic");
}

Matrix deflate_held(const Matrix& Js, const Matrix& C, const std::vector<double>& s, Matrix& Q) {
    const int32_t N_ = Js.rows, p = C.rows;
    Matrix Cs(p, N_, 0.0);
    for (int32_t k = 0; k < p; ++k) {
        for (int32_t j = 0; j < C.cols && j < N_; ++j) Cs(k, j) = C(k, j) * s[j];
    }
    Matrix U, Vt;
    std::vector<double> sv;
    if (!BlasLapack::instance().svd(Cs, true, true, &U, &sv, &Vt)) {
        throw PwlException(PWL_ERR_CONVERGENCE, "steady state: SVD of the held quantities failed");
    }
    const int32_t m = N_ - p;
    Q.resize(N_, m);
    for (int32_t i = 0; i < N_; ++i) {
        for (int32_t c = 0; c < m; ++c) Q(i, c) = Vt(p + c, i);
    }
    Matrix JQ(N_, m, 0.0), B(m, m, 0.0);
    const auto& bl = BlasLapack::instance();
    if (m > 0) {
        bl.gemm(false, false, N_, m, N_, 1.0, Js.ptr(), N_, Q.ptr(), m, 0.0, JQ.ptr(), m);
        bl.gemm(true, false, m, m, N_, 1.0, Q.ptr(), m, JQ.ptr(), m, 0.0, B.ptr(), m);
    }
    return B;
}

} // namespace pwlsim
