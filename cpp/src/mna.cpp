#include "pwlsim/mna.hpp"
#include "pwlsim/precise_flow.hpp"
#include "pwlsim/pyfmt.hpp"
#include "pwlsim/segments.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <sstream>

namespace pwlsim {

namespace {

inline uint64_t fnv1a_bytes(uint64_t h, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename T>
inline uint64_t fnv1a_vec(uint64_t h, const std::vector<T>& v) noexcept {
    uint64_t sz = v.size();
    h = fnv1a_bytes(h, &sz, sizeof(sz));
    if (!v.empty()) {
        h = fnv1a_bytes(h, v.data(), v.size() * sizeof(T));
    }
    return h;
}

Matrix sub_rows(const Matrix& M, const std::vector<int32_t>& rows) {
    Matrix out(static_cast<int32_t>(rows.size()), M.cols);
    for (size_t i = 0; i < rows.size(); ++i) {
        std::memcpy(out.row(static_cast<int32_t>(i)), M.row(rows[i]),
                    static_cast<size_t>(M.cols) * sizeof(double));
    }
    return out;
}

} // namespace

// ============================================================================
// CQElement
// ============================================================================
int32_t CQElement::segment(double qq, int32_t prev, double tol) const {
    const int32_t K = static_cast<int32_t>(q.size());
    if (K < 2) return 0;
    if (prev >= 0 && prev <= K - 2) {
        double lo = (prev > 0) ? q[prev] : -INF;
        double hi = (prev < K - 2) ? q[prev + 1] : INF;
        if (lo - tol <= qq && qq <= hi + tol) {
            return prev;
        }
    }
    auto it = std::upper_bound(q.begin(), q.end(), qq);
    int32_t s = static_cast<int32_t>(it - q.begin()) - 1;
    return std::min(std::max(s, 0), K - 2);
}

double CQElement::energy(double qq) const {
    const int32_t K = static_cast<int32_t>(q.size());
    if (K < 2) return 0.0;
    double lo = std::min(0.0, qq);
    double hi = std::max(0.0, qq);
    std::vector<double> pts;
    pts.reserve(static_cast<size_t>(K) + 2);
    pts.push_back(0.0);
    for (int32_t i = 1; i < K - 1; ++i) {
        if (lo < q[i] && q[i] < hi) pts.push_back(q[i]);
    }
    pts.push_back(qq);
    if (qq >= 0.0) {
        std::sort(pts.begin(), pts.end());
    } else {
        std::sort(pts.begin(), pts.end(), std::greater<double>());
    }
    double E = 0.0;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        double a = pts[i], b = pts[i + 1];
        double mid = 0.5 * (a + b);
        int32_t s = segment(mid);
        double va = v[s] + (a - q[s]) / C[s];
        double vb = v[s] + (b - q[s]) / C[s];
        E += 0.5 * (va + vb) * (b - a);
    }
    return E;
}

// ============================================================================
// CompiledNet
// ============================================================================
void CompiledNet::finalize_derived() {
    const auto& bl = BlasLapack::instance();
    for (auto& kg : kgroups) {
        if (kg.Lm.rows > 0) {
            Matrix inverse;
            if (!bl.linear_solve(kg.Lm, Matrix::eye(kg.Lm.rows), inverse)) {
                throw PwlException(PWL_ERR_INPUT, "Coupled inductor matrix is singular: " + kg.name);
            }
            if (!bl.sym_eigh(kg.Lm, kg.lam, kg.Q)) {
                throw PwlException(PWL_ERR_INTERNAL, "sym_eigh failed on K group: " + kg.name);
            }
        }
    }
    for (auto& cq : cq_els) {
        const size_t K = cq.v.size();
        if (K >= 2 && cq.C.size() != K - 1) {
            cq.C.resize(K - 1);
            for (size_t i = 0; i + 1 < K; ++i) {
                cq.C[i] = (cq.q[i + 1] - cq.q[i]) / (cq.v[i + 1] - cq.v[i]);
            }
        }
    }
    out_index.clear();
    for (int32_t i = 0; i < static_cast<int32_t>(out_names.size()); ++i) {
        out_index[out_names[i]] = i;
    }

    el_vi_pairs.clear();
    for (int32_t i = 0; i < static_cast<int32_t>(diag_elements.size()); ++i) {
        const auto& de = diag_elements[i];
        if (de.kind == 9) continue; // skip K
        if (de.kind == 8) {
            for (size_t j = 0; j < de.xf_br.size(); ++j) {
                std::string pfx = de.name + ".w" + std::to_string(j);
                auto itv = out_index.find(pfx + ".v");
                auto iti = out_index.find(pfx + ".i");
                if (itv != out_index.end() && iti != out_index.end()) {
                    el_vi_pairs.push_back({de.name, itv->second, iti->second});
                }
            }
        } else {
            auto itv = out_index.find(de.name + ".v");
            auto iti = out_index.find(de.name + ".i");
            if (itv != out_index.end() && iti != out_index.end()) {
                el_vi_pairs.push_back({de.name, itv->second, iti->second});
            }
        }
    }

    n_phys = n;
    for (int32_t i = 0; i < n && i < static_cast<int32_t>(x_kind_code.size()); ++i) {
        if (x_kind_code[i] >= 4) { n_phys = i; break; }   // first block or generator state
    }

    storage_out_row.assign(static_cast<size_t>(n), -1);
    storage_mass.assign(static_cast<size_t>(n), 1.0);
    for (int32_t i = 0; i < n; ++i) {
        if (i >= static_cast<int32_t>(x_kind_code.size()) || i >= static_cast<int32_t>(x_el_names.size())) break;
        if (x_kind_code[i] == 0) {
            auto it = out_index.find(x_el_names[i] + ".i");
            if (it != out_index.end()) {
                storage_out_row[i] = it->second;
                storage_mass[i] = w_diag[i];
            }
        } else if (x_kind_code[i] == 2 && (i < static_cast<int32_t>(x_lgroup.size()) ? x_lgroup[i] < 0 : true)) {
            auto it = out_index.find(x_el_names[i] + ".v");
            if (it != out_index.end()) {
                storage_out_row[i] = it->second;
                storage_mass[i] = w_diag[i];
            }
        }
    }

    swl_names.clear();
    swl_names.reserve(static_cast<size_t>(nsw + nd));
    for (const auto& s : sw_names) swl_names.push_back(s);
    for (const auto& d : d_names) swl_names.push_back(d);

    d_roff.assign(static_cast<size_t>(nd), INF);
    for (const auto& element : diag_elements)
        if (element.kind == 7) d_roff[static_cast<size_t>(element.swl_idx - nsw)] = element.roff;

    d_q_out_row.assign(static_cast<size_t>(nd), -1);
    for (int32_t j = 0; j < nd; ++j) {
        if (j < static_cast<int32_t>(d_xq.size()) && d_xq[j] >= 0 && j < static_cast<int32_t>(d_names.size())) {
            auto it = out_index.find(d_names[j] + ".q");
            if (it != out_index.end()) d_q_out_row[j] = it->second;
        }
    }

    compute_g_fingerprint();
}

void CompiledNet::compute_g_fingerprint() {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &nn, sizeof(nn));
    h = fnv1a_bytes(h, &nb, sizeof(nb));
    h = fnv1a_bytes(h, &dim, sizeof(dim));
    h = fnv1a_bytes(h, &nsw, sizeof(nsw));
    h = fnv1a_bytes(h, &nd, sizeof(nd));
    h = fnv1a_vec(h, G0.data);
    h = fnv1a_vec(h, G0_tail.data);
    h = fnv1a_vec(h, rowV0);
    h = fnv1a_vec(h, colV);
    h = fnv1a_vec(h, sw_rows);
    h = fnv1a_vec(h, sw_tpl.data);
    h = fnv1a_vec(h, sw_rowV);
    g_fingerprint = h;
}

std::vector<uint8_t> CompiledNet::row_types(const ConfigKey& key) const {
    std::vector<uint8_t> rv = rowV0;
    const int32_t ns = nsw + nd;
    for (int32_t j = 0; j < ns; ++j) {
        int32_t st = key[j];
        rv[sw_rows[j]] = sw_rowV[j * 2 + st];
    }
    return rv;
}

std::string CompiledNet::describe_key(const ConfigKey& key) const {
    // 'switches on: %s; diodes on: %s', each a list of names in Python's form, '-' for none
    std::ostringstream os;
    std::vector<std::string> on_sw, on_d;
    for (int32_t i = 0; i < nsw; ++i) if (key[i]) on_sw.push_back(sw_names[i]);
    for (int32_t i = 0; i < nd; ++i) if (key[nsw + i]) on_d.push_back(d_names[i]);
    os << "switches on: " << (on_sw.empty() ? std::string("-") : pyfmt::str_list(on_sw));
    os << "; diodes on: " << (on_d.empty() ? std::string("-") : pyfmt::str_list(on_d));
    if (ncq > 0) {
        os << "; CQ segments: ";
        for (int32_t c = 0; c < ncq; ++c) {
            if (c > 0) os << ", ";
            os << cq_els[c].name << ":" << key[nsw + nd + c];
        }
    }
    if (!seg.empty()) os << "; modes: " << mode_names(*this, key);
    return os.str();
}

void CompiledNet::metric(const ConfigKey& key, Matrix& Wi, Matrix& Wih, Matrix& Wh) const {
    Wi = Matrix::eye(n);
    for (int32_t i = 0; i < n; ++i) {
        int32_t k = x_kind_code[i];
        if (k == 0) { // C
            Wi(i, i) = 1.0 / x_param[i];
        } else if (k == 1) { // CQ
            int32_t c = x_cq_idx[i];
            Wi(i, i) = cq_els[c].C[key[nsw + nd + c]];
        } else if (k == 2 && x_lgroup[i] < 0) { // uncoupled L
            Wi(i, i) = 1.0 / x_param[i];
        } else if (k == 4 || k == 5 || k == 6) { // block / register / generator state: never moved by a projection
            Wi(i, i) = 0.0;
        }
    }
    Wih = Matrix::eye(n);
    Wh = Matrix::eye(n);
    for (int32_t i = 0; i < n; ++i) {
        double s = std::sqrt(Wi(i, i));
        Wih(i, i) = s;
        Wh(i, i) = (s > 0.0) ? (1.0 / s) : 1.0;
    }
    for (const auto& kg : kgroups) {
        const int32_t kl = static_cast<int32_t>(kg.x_indices.size());
        for (int32_t a = 0; a < kl; ++a) {
            int32_t ia = kg.x_indices[a];
            for (int32_t b = 0; b < kl; ++b) {
                int32_t ib = kg.x_indices[b];
                double s_wi = 0.0, s_wih = 0.0, s_wh = 0.0;
                for (int32_t r = 0; r < kl; ++r) {
                    double qa = kg.Q(a, r);
                    double qb = kg.Q(b, r);
                    double lam = kg.lam[r];
                    double sl = std::sqrt(lam);
                    double prod = qa * qb;
                    s_wi  += prod / lam;
                    s_wih += prod / sl;
                    s_wh  += prod * sl;
                }
                Wi(ia, ib)  = s_wi;
                Wih(ia, ib) = s_wih;
                Wh(ia, ib)  = s_wh;
            }
        }
    }
}

size_t ReduceStruct::nbytes() const {
    size_t b = 0;
    for (const auto& blk : blocks)
        b += (blk.rows.size() + blk.replaced.size()) * sizeof(int32_t) + 2 * blk.left.hi.nbytes() + blk.free.nbytes();
    return b;
}

size_t NormCons::nbytes() const {
    return x.nbytes() + u.nbytes() + P.nbytes();
}

// ============================================================================
// Singularity Diagnostics & Index Reduction
// ============================================================================
static bool branch_open_diag(const CompiledNet& net, const DiagElement& e, const ConfigKey& key) {
    if (e.swl_idx < 0) return false;
    double R = key[e.swl_idx] ? e.ron : e.roff;
    return !std::isfinite(R);
}

void diagnose_singular(const CompiledNet& net, const Matrix& G, const ConfigKey& key, bool scaled) {
    const int32_t dim = G.rows;
    std::vector<int32_t> zero_rows, zero_cols;
    for (int32_t r = 0; r < dim; ++r) {
        double mx = 0.0;
        const double* rp = G.row(r);
        for (int32_t c = 0; c < dim; ++c) mx = std::max(mx, std::abs(rp[c]));
        if (mx == 0.0) zero_rows.push_back(r);
    }
    for (int32_t c = 0; c < dim; ++c) {
        double mx = 0.0;
        for (int32_t r = 0; r < dim; ++r) mx = std::max(mx, std::abs(G(r, c)));
        if (mx == 0.0) zero_cols.push_back(c);
    }
    Matrix Gs = G;
    if (zero_rows.empty() && zero_cols.empty() && !scaled) {
        std::vector<double> dr, dc;
        equilibrate(G, Gs, dr, dc);
    }
    Matrix U, Vt;
    std::vector<double> s;
    BlasLapack::instance().svd(Gs, true, true, &U, &s, &Vt);
    double smax = (!s.empty() && s[0] > 0.0) ? s[0] : 1.0;
    double thresh = smax * 1e-13 * static_cast<double>(dim);
    std::vector<int32_t> nul;
    for (int32_t i = 0; i < static_cast<int32_t>(s.size()); ++i) {
        if (s[i] <= thresh) nul.push_back(i);
    }
    if (nul.empty() && !s.empty()) nul.push_back(static_cast<int32_t>(s.size()) - 1);

    std::vector<std::string> msgs;
    auto push_unique = [&](const std::string& m) {
        if (std::find(msgs.begin(), msgs.end(), m) == msgs.end()) msgs.push_back(m);
    };

    auto join_vec = [](const std::vector<std::string>& v) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) os << ", ";
            os << "'" << v[i] << "'";
        }
        os << "]";
        return os.str();
    };

    for (int32_t k : nul) {
        double vmax = 0.0;
        for (int32_t i = 0; i < dim; ++i) vmax = std::max(vmax, std::abs(Vt(k, i)));
        std::vector<std::string> nodes, brs, sigs;
        for (int32_t i = 0; i < dim; ++i) {
            if (std::abs(Vt(k, i)) > 1e-6 * vmax) {
                if (i < net.nn) nodes.push_back(net.col_owner_name[i]);
                else if (i < static_cast<int32_t>(net.col_owner_name.size()) && !net.col_owner_name[i].empty()) {
                    brs.push_back(net.col_owner_name[i]);
                    if (i < static_cast<int32_t>(net.col_owner_kind.size()) && net.col_owner_kind[i] == "sig")
                        sigs.push_back(net.col_owner_name[i]);
                }
            }
        }
        if (!sigs.empty() && sigs.size() == brs.size() && nodes.empty()) {
            push_unique("algebraic loop of block outputs " + join_vec(sigs) +
                        " with a singular direct feedthrough (I - D around the loop is singular)");
        } else if (!nodes.empty()) {
            push_unique("floating node group " + join_vec(nodes) +
                        " (no DC path to ground: node potentials undetermined, add a resistor to ground)");
        } else if (!brs.empty()) {
            push_unique("loop of voltage-defined branches without resistance (capacitors / voltage "
                        "sources / zero-resistance switches or diodes / ideal-transformer windings): " +
                        join_vec(brs) + " -- add series resistance");
        }

        double umax = 0.0;
        for (int32_t i = 0; i < dim; ++i) umax = std::max(umax, std::abs(U(i, k)));
        std::set<std::string> kcl_set;
        std::vector<std::string> bre;
        for (int32_t i = 0; i < dim; ++i) {
            if (std::abs(U(i, k)) > 1e-6 * umax) {
                if (i < net.nn) kcl_set.insert(net.row_owner_name[i]);
                else if (i < static_cast<int32_t>(net.row_owner_name.size()) && !net.row_owner_name[i].empty())
                    bre.push_back(net.row_owner_name[i]);
            }
        }
        if (!kcl_set.empty()) {
            std::vector<std::string> cut;
            for (const auto& el : net.diag_elements) {
                bool is_cur = (el.kind == 5 || el.kind == 1) || // L or I
                              ((el.kind == 6 || el.kind == 7) && branch_open_diag(net, el, key));
                if (is_cur) {
                    bool in1 = kcl_set.count(el.n1) > 0;
                    bool in2 = kcl_set.count(el.n2) > 0;
                    if (in1 != in2) cut.push_back(el.name);
                }
            }
            if (!cut.empty() || nodes.empty()) {
                std::vector<std::string> sorted_S(kcl_set.begin(), kcl_set.end());
                push_unique("cut-set of current-defined elements: KCL of node group " +
                            join_vec(sorted_S) + " contains only inductor / current-source / open-switch currents " +
                            join_vec(cut));
            }
        } else if (!bre.empty() && brs.empty()) {
            push_unique("linearly dependent branch constraints of " + join_vec(bre) +
                        " (voltage-defined loop, possibly through an ideal transformer)");
        }
    }
    for (int32_t r : zero_rows) {
        std::string kind = (r < static_cast<int32_t>(net.row_owner_kind.size())) ? net.row_owner_kind[r] : "";
        std::string name = (r < static_cast<int32_t>(net.row_owner_name.size())) ? net.row_owner_name[r] : "";
        push_unique("equation of ('" + kind + "', '" + name + "') is empty");
    }

    std::ostringstream err;
    err << "singular configuration [" << net.describe_key(key) << "]: ";
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i > 0) err << "; ";
        err << msgs[i];
    }
    throw PwlException(PWL_ERR_SINGULAR, err.str());
}

// bound of the error of every entry of G as the pair exact_stamps against the network it stands for
static Matrix stamp_uncertainty(const CompiledNet& net, const Matrix& G) {
    Matrix bound(G.rows, G.cols, 0.0);
    std::vector<bool> exact(G.rows, false);
    for (int32_t r : net.sw_rows) exact[r] = true;
    for (int32_t i = 0; i < G.rows; ++i) {
        if (exact[i]) continue;
        for (int32_t j = 0; j < G.cols; ++j) {
            const double size = std::abs(G(i, j));
            if (i < net.nn) bound(i, j) = j < net.nn ? size * (MACHINE_EPSILON * MACHINE_EPSILON) : 0.0;
            else bound(i, j) = size == 1.0 ? 0.0 : size * MACHINE_EPSILON;
        }
    }
    return bound;
}

static constexpr double EXCHANGE_GAIN = 0.5;     // a redundant row is exchanged where that at least halves what cancels

// the largest sum of terms of an unknown of a solution but its largest one: what can cancel in it.  term(i, k): of unknown i,
// of state k
template <typename Term>
static double left_to_cancel(int32_t unknowns, int32_t states, const Term& term) {
    double worst = 0.0;
    for (int32_t i = 0; i < unknowns; ++i) {
        double sum = 0.0, largest = 0.0;
        for (int32_t k = 0; k < states; ++k) {
            const double size = std::abs(term(i, k));
            sum += size;
            largest = std::max(largest, size);
        }
        worst = std::max(worst, sum - largest);
    }
    return worst;
}

// exchange the redundant rows `dropped` for those with which the solution is read from the states with the least
// cancellation, one row at a time, as long as that brings it below EXCHANGE_GAIN of what it was; returns the null basis
// with the identity on them.  The current of a dropped equation is the sum of the others of its cut-set: where it flows
// through a large resistance, as that of a winding which only 1e10 ohm ties to ground, the voltage behind it would be
// 1e10 ohm times load currents that cancel; dropped at the port of a low impedance, it is read from the winding's own
// current (left_to_cancel).
static PairMatrix least_cancelling(const PairMatrix& basis, const Matrix& states, const Matrix& inverse,
                               std::vector<int32_t>& dropped) {
    const auto& bl = BlasLapack::instance();
    const int32_t m = basis.rows(), k = basis.cols(), n = states.cols, u = inverse.rows;
    PairMatrix found = echelon(basis, dropped);
    const Matrix through = bl.matmul(inverse, states);
    std::vector<double> moved(u);
    PairMatrix kept;
    std::vector<int32_t> kept_rows;
    double reached = INF;
    while (true) {
        const Matrix& block = found.hi;
        Matrix left(k, n, 0.0), driven = through;
        for (int32_t d = 0; d < k; ++d)
            for (int32_t i = 0; i < m; ++i)
                if (block(i, d) != 0.0)
                    for (int32_t s = 0; s < n; ++s) left(d, s) += block(i, d) * states(i, s);
        for (int32_t i = 0; i < u; ++i)
            for (int32_t d = 0; d < k; ++d)
                for (int32_t s = 0; s < n; ++s) driven(i, s) -= inverse(i, dropped[d]) * left(d, s);
        // evaluated again with the row exchanged: what is left at last is rounding, and no exchange lowers that
        const double cancels = left_to_cancel(u, n, [&](int32_t i, int32_t s) { return driven(i, s); });
        if (!(cancels <= EXCHANGE_GAIN * reached)) {
            dropped = kept_rows;
            return kept;
        }
        kept_rows = dropped;
        reached = cancels;
        double least = EXCHANGE_GAIN * cancels;
        int32_t constraint = -1, row = -1;
        for (int32_t d = 0; d < k; ++d) {
            double largest = 0.0, lowest = std::numeric_limits<double>::infinity();
            for (int32_t i = 0; i < m; ++i) largest = std::max(largest, std::abs(block(i, d)));
            std::vector<std::pair<double, int32_t>> tried;
            for (int32_t r = 0; r < m; ++r) {
                if (r == dropped[d] || std::abs(block(r, d)) <= PIVOT_TIE_TOLERANCE * largest) continue;
                for (int32_t i = 0; i < u; ++i) {
                    double at = inverse(i, r);
                    for (int32_t o = 0; o < k; ++o)
                        if (o != d) at -= inverse(i, dropped[o]) * block(r, o);
                    moved[i] = inverse(i, dropped[d]) - at / block(r, d);
                }
                tried.emplace_back(left_to_cancel(u, n, [&](int32_t i, int32_t s) {
                    return driven(i, s) + moved[i] * left(d, s); }), r);
                lowest = std::min(lowest, tried.back().first);
            }
            if (!(lowest < least)) continue;
            least = lowest;
            constraint = d;
            for (const auto& [value, r] : tried)
                if (value <= (1.0 + PIVOT_TIE_TOLERANCE) * lowest) { row = r; break; }
        }
        if (constraint < 0) return found;
        dropped[constraint] = row;
        kept = std::move(found);
        found = echelon(basis, dropped);
    }
}

// The structural part of the index reduction (it depends on the MNA matrix G, so on the switch and diode states, not on
// the CQ segments), per block (loop / cut-set / mixed): the rows, the left null basis, the free directions and the
// redundant rows.  The left null vectors are the combinations of equations that a loop (on voltage rows; free: the loop
// current) or a cut-set (on current rows; free: node potentials) makes redundant, from an elimination on the exact
// stamps; one mixed block holds all where a null vector mixes both row types.  The rows to drop are those with the
// largest shares in the constraints, then exchanged for others with which less cancels in the solution
// (least_cancelling; mixed rows have no common unit).
ReduceStruct compute_reduce_struct(const CompiledNet& net, const Matrix& G, const ConfigKey& key) {
    const int32_t dim = G.rows;
    const auto rowV = net.row_types(key);
    PairMatrix Y, V;
    Matrix inverse;
    null_spaces(exact_stamps(net, G), stamp_uncertainty(net, G), Y, V, inverse);
    const int32_t k = Y.cols();

    // the type of every vector of a basis by its support: 1 the marked rows only, 0 the others only, -1 both
    auto types = [&](const Matrix& basis, const std::vector<uint8_t>& marked) {
        std::vector<int32_t> out(k, -1);
        for (int32_t j = 0; j < k; ++j) {
            bool in[2] = {false, false};
            for (int32_t i = 0; i < dim; ++i)
                if (basis(i, j) != 0.0) in[marked[i] != 0] = true;
            if (in[0] != in[1]) out[j] = in[1];
        }
        return out;
    };
    const auto left = types(Y.hi, rowV), right = types(V.hi, net.colV);          // 1: a loop; 1: node potentials
    const bool separate = std::count(left.begin(), left.end(), -1) == 0 && std::count(right.begin(), right.end(), -1) == 0 &&
                          std::count(left.begin(), left.end(), 1) == std::count(right.begin(), right.end(), 0);
    ReduceStruct rs;
    for (int32_t kind = separate ? 0 : 2; kind < (separate ? 2 : 3); ++kind) {
        std::vector<int32_t> vectors, free;
        for (int32_t j = 0; j < k; ++j) {
            if (kind == 2 || left[j] == (kind == 0 ? 1 : 0)) vectors.push_back(j);
            if (kind == 2 || right[j] == (kind == 0 ? 0 : 1)) free.push_back(j);
        }
        if (vectors.empty()) continue;
        ReduceBlock blk;
        blk.kind = kind;
        for (int32_t i = 0; i < dim; ++i)
            if (kind == 2 || (rowV[i] != 0) == (kind == 0)) blk.rows.push_back(i);
        const int32_t rows = static_cast<int32_t>(blk.rows.size()), count = static_cast<int32_t>(vectors.size());
        PairMatrix basis(rows, count);
        for (int32_t i = 0; i < rows; ++i)
            for (int32_t j = 0; j < count; ++j) {
                basis.hi(i, j) = Y.hi(blk.rows[i], vectors[j]);
                basis.lo(i, j) = Y.lo(blk.rows[i], vectors[j]);
            }
        Matrix scaled, Q, R;
        std::vector<double> dr, dc;
        std::vector<int32_t> order;
        equilibrate_safe(sub_rows(G, blk.rows), scaled, dr, dc);
        Matrix weighted = basis.hi;
        for (int32_t i = 0; i < rows; ++i)
            for (int32_t j = 0; j < count; ++j) weighted(i, j) /= dr[i];
        BlasLapack::instance().qr_pivoted_econ(weighted, Q, R, order);
        Matrix orthonormal(count, rows);
        for (int32_t i = 0; i < rows; ++i)
            for (int32_t j = 0; j < count; ++j) orthonormal(j, i) = Q(i, j) * dr[i];
        std::vector<int32_t> dropped = pivots_tiesafe(orthonormal);               // ties by row index, not by round-off
        dropped.resize(count);
        if (kind == 2) {
            blk.left = echelon(basis, dropped);                                   // mixed rows have no common unit
        } else {
            // the states that the constraints hold, each to a largest entry of 1, and the solution per unit in each row, in the
            // node voltages for a cut-set and in the branch currents for a loop
            Matrix columns(rows, net.n, 0.0), read(static_cast<int32_t>(std::count(net.colV.begin(), net.colV.end(), uint8_t(kind))), rows);
            int32_t held = 0;
            for (int32_t s = 0; s < net.n; ++s) {
                auto entry = [&](int32_t i) {
                    for (const auto& cq : net.cq_els)
                        if (cq.row == i && cq.x_idx == s) return 1.0;
                    return net.Sx0(i, s);
                };
                double largest = 0.0;
                for (int32_t i = 0; i < dim; ++i) largest = std::max(largest, std::abs(entry(i)));
                bool in = false;
                for (int32_t j = 0; j < count && largest > 0.0; ++j) {
                    double sum = 0.0;
                    for (int32_t i = 0; i < rows; ++i) sum += basis.hi(i, j) * (entry(blk.rows[i]) / largest);
                    in = in || sum != 0.0;
                }
                if (!in) continue;
                for (int32_t i = 0; i < rows; ++i) columns(i, held) = entry(blk.rows[i]) / largest;
                ++held;
            }
            Matrix states(rows, held);
            for (int32_t i = 0; i < rows; ++i) std::copy_n(columns.row(i), held, states.row(i));
            int32_t at = 0;
            for (int32_t c = 0; c < dim; ++c) {
                if (net.colV[c] != kind) continue;
                for (int32_t i = 0; i < rows; ++i) read(at, i) = inverse(c, blk.rows[i]);
                ++at;
            }
            blk.left = least_cancelling(basis, states, read, dropped);
        }
        for (int32_t row : dropped) blk.replaced.push_back(blk.rows[row]);
        blk.free.assign_zeros(dim, static_cast<int32_t>(free.size()));
        for (size_t j = 0; j < free.size(); ++j) {
            double largest = 0.0;
            for (int32_t i = 0; i < dim; ++i) largest = std::max(largest, std::abs(V.hi(i, free[j])));
            for (int32_t i = 0; i < dim; ++i) blk.free(i, static_cast<int32_t>(j)) = V.hi(i, free[j]) / largest;
        }
        rs.blocks.push_back(std::move(blk));
    }
    return rs;
}

PairMatrix constraint_rows(const CompiledNet& net, const ReduceStruct& structure, const Matrix& rhs) {
    int32_t count = 0;
    for (const auto& blk : structure.blocks) count += blk.left.cols();
    PairMatrix out(count, net.N);
    int32_t at = 0;
    for (const auto& blk : structure.blocks) {
        const int32_t rows = blk.left.rows(), k = blk.left.cols();
        PairMatrix left(k, rows), sides(rows, net.N);
        for (int32_t i = 0; i < rows; ++i) {
            for (int32_t j = 0; j < k; ++j) {
                left.hi(j, i) = blk.left.hi(i, j);
                left.lo(j, i) = blk.left.lo(i, j);
            }
            std::copy_n(rhs.row(blk.rows[i]), net.N, sides.hi.row(i));
        }
        const PairMatrix part = pair_matmul(left, sides, k, rows);
        for (int32_t j = 0; j < k; ++j, ++at) {
            std::copy_n(part.hi.row(j), net.N, out.hi.row(at));
            std::copy_n(part.lo.row(j), net.N, out.lo.row(at));
        }
    }
    return out;
}

void reduce_configuration(const CompiledNet& net, const ConfigKey& key, const ReduceStruct& structure, const Matrix& K, const Matrix& G,
                          Matrix& reduced, Matrix& rhs) {
    const auto& bl = BlasLapack::instance();
    const int32_t n = net.n, N = net.N, dim = G.rows;
    const FlowRows flow = flow_rows(net, key);
    const std::vector<int32_t> tracking = tracking_states(net, key);
    int32_t at = 0;
    for (const auto& blk : structure.blocks) {
        const int32_t k = blk.free.cols;
        Matrix C(k, n);                                     // the constraints on the states
        for (int32_t j = 0; j < k; ++j, ++at) std::copy_n(K.row(at), n, C.row(j));
        // a tracking rate limiter's derivative is not a row of the reduced network
        std::vector<std::string> hit;
        for (int32_t x : tracking) {
            bool in = false;
            for (int32_t j = 0; j < k && !in; ++j) {
                double big = 0.0;
                for (int32_t c = 0; c < n; ++c) big = std::max(big, std::abs(C(j, c)));
                in = std::abs(C(j, x)) > 1e-9 * big;
            }
            if (in) hit.push_back(net.x_names[x]);
        }
        if (!hit.empty())
            throw PwlException(PWL_ERR_SINGULAR,
                               "singular configuration [" + net.describe_key(key) + "]: a loop or cut-set "
                               "constraint of the network contains the tracking rate limiter state(s) " +
                                   pyfmt::str_list(hit) +
                                   " (an E source on a rate limiter output across a capacitor or a voltage "
                                   "source): put a resistance in series");
        // C x' = C (selector w + direct z) = 0, each row to a largest coefficient of 1: the direct part, on the right side, is
        // exactly zero for physical circuits (direct terms only in diode stored-charge columns, which no constraint contains),
        // nonzero when a constraint contains block states
        Matrix rate(k, dim, 0.0), direct(k, N, 0.0);
        if (n > 0) {
            bl.gemm(false, false, k, dim, n, 1.0, C.ptr(), n, flow.selector.ptr(), dim, 0.0, rate.ptr(), dim);
            bl.gemm(false, false, k, N, n, 1.0, C.ptr(), n, flow.direct.ptr(), N, 0.0, direct.ptr(), N);
        }
        for (int32_t j = 0; j < k; ++j) {
            double* row = rate.row(j);
            double largest = 0.0;
            for (int32_t c = 0; c < dim; ++c) largest = std::max(largest, std::abs(row[c]));
            if (largest == 0.0) diagnose_singular(net, G, key);
            const double scale = 1.0 / largest;
            for (int32_t c = 0; c < dim; ++c) row[c] *= scale;
            const int32_t r = blk.replaced[j];
            std::copy_n(row, dim, reduced.row(r));
            std::fill_n(rhs.row(r), rhs.cols, 0.0);
            for (int32_t c = 0; c < N; ++c)
                if (direct(j, c) != 0.0) rhs(r, c) = -direct(j, c) / largest;
        }
        std::vector<double> sv;
        bl.svd(bl.matmul(rate, blk.free), false, false, nullptr, &sv, nullptr);
        if (sv.empty() || sv.back() <= 1e-12 * std::max(sv.front(), 1e-300)) diagnose_singular(net, G, key);
    }
}

NormCons normalize_constraints(const CompiledNet& net, const ConfigKey& key, const ReduceStruct& structure, const Matrix& K) {
    NormCons nc;
    const auto& bl = BlasLapack::instance();
    const int32_t k = K.rows;
    const int32_t n = net.n;
    const int32_t m = net.m;

    if (net.n_phys < n) {
        // a constraint without a physical state cannot be met by moving physical states: an
        // inconsistent source / block configuration (same relative bound as the rank test below)
        for (int32_t i = 0; i < k; ++i) {
            const double* rp = K.row(i);
            double mx = 0.0, mp = 0.0;
            for (int32_t j = 0; j < n; ++j) {
                mx = std::max(mx, std::abs(rp[j]));
                if (j < net.n_phys) mp = std::max(mp, std::abs(rp[j]));
            }
            if (mp <= 1e-13 * mx) {
                std::vector<std::string> names;
                for (int32_t j = 0; j < n; ++j) {
                    if (std::abs(rp[j]) > 1e-9 * mx) names.push_back(net.x_names[j]);
                }
                throw PwlException(PWL_ERR_SINGULAR, "singular configuration [" + net.describe_key(key) +
                                   "]: an algebraic constraint between block states " + pyfmt::str_list(names) +
                                   " and sources only (no capacitor voltage / inductor current in it): a "
                                   "controlled source or block output fixes a quantity another source fixes");
            }
        }
    }

    Matrix Wi, Wih, Wh;
    net.metric(key, Wi, Wih, Wh);
    Matrix Cx(k, n);
    for (int32_t i = 0; i < k; ++i) std::copy_n(K.row(i), n, Cx.row(i));
    Matrix A = bl.matmul(Cx, Wih); // k x n
    // A.T is n x k
    Matrix AT(n, k);
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t j = 0; j < n; ++j) AT(j, i) = A(i, j);
    }
    Matrix Q, R;
    std::vector<int32_t> piv;
    bl.qr_pivoted_econ(AT, Q, R, piv);

    int32_t diag_n = std::min(R.rows, R.cols);
    double dmax = 0.0;
    for (int32_t i = 0; i < diag_n; ++i) dmax = std::max(dmax, std::abs(R(i, i)));
    double thresh = 1e-13 * std::max(dmax, 1e-300);
    int32_t r = 0;
    for (int32_t i = 0; i < diag_n; ++i) {
        if (std::abs(R(i, i)) > thresh) ++r;
    }
    std::vector<int32_t> kinds;
    for (const auto& blk : structure.blocks) {
        kinds.insert(kinds.end(), blk.replaced.size(), blk.kind);
        nc.replaced.insert(nc.replaced.end(), blk.replaced.begin(), blk.replaced.end());
    }
    Matrix kept(r, net.N);
    for (int32_t i = 0; i < r; ++i) {
        std::copy_n(K.row(piv[i]), net.N, kept.row(i));
        nc.kinds.push_back(kinds[piv[i]]);
    }
    // Solve R[:r,:r]^T * [nc.x, nc.u] = kept
    Matrix Rt(r, r, 0.0);
    for (int32_t i = 0; i < r; ++i) {
        for (int32_t j = i; j < r; ++j) Rt(j, i) = R(i, j);
    }
    Matrix sol_keep;
    bl.linear_solve(Rt, kept, sol_keep);
    nc.x.resize(r, n);
    nc.u.resize(r, m);
    for (int32_t i = 0; i < r; ++i) {
        if (n > 0) std::memcpy(nc.x.row(i), sol_keep.row(i), static_cast<size_t>(n) * sizeof(double));
        if (m > 0) std::memcpy(nc.u.row(i), sol_keep.row(i) + n, static_cast<size_t>(m) * sizeof(double));
    }
    Matrix Qr(n, r);
    for (int32_t i = 0; i < n; ++i) {
        std::memcpy(Qr.row(i), Q.row(i), static_cast<size_t>(r) * sizeof(double));
    }
    nc.P = bl.matmul(Wih, Qr); // n x r

    nc.names.resize(r);
    for (int32_t i = 0; i < r; ++i) {
        double rmax = 0.0;
        const double* rp = nc.x.row(i);
        for (int32_t j = 0; j < n; ++j) rmax = std::max(rmax, std::abs(rp[j]));
        for (int32_t j = 0; j < n; ++j) {
            if (std::abs(rp[j]) > 1e-9 * rmax) nc.names[i].push_back(net.x_names[j]);
        }
    }
    return nc;
}

void impulse_charges(const CompiledNet& net, const ConfigKey& key, const double* x_before, const double* x_after,
                     std::vector<std::pair<int32_t, double>>& out) {
    // impulsive branch charges of a jump x_before -> x_after in configuration key (KCL in charge form on the
    // branches that can carry an impulse: C / CQ known, V / E, R = 0, SW / D at zero resistance, XF windings with their
    // ampere-turn balance; minimum-norm split); out = (diode index, forward charge) of the conducting r_on = 0 diodes.
    out.clear();
    if (net.nd == 0) return;
    std::vector<int32_t> on_ideal;
    for (const auto& el : net.diag_elements) {
        if (el.kind == 7 && key[el.swl_idx] && el.ron == 0.0) on_ideal.push_back(el.swl_idx - net.nsw);
    }
    if (on_ideal.empty()) return;

    std::unordered_map<std::string, double> dq;
    for (int32_t i = 0; i < net.n; ++i) {
        int32_t kc = net.x_kind_code[i];
        double dx = x_after[i] - x_before[i];
        if (kc == 0) { // C
            std::string en;
            if (i < static_cast<int32_t>(net.x_el_names.size()) && !net.x_el_names[i].empty()) {
                en = net.x_el_names[i];
            } else {
                en = net.x_names[i];
                if (en.size() > 2 && en.substr(en.size() - 2) == ".v") en.resize(en.size() - 2);
            }
            dq[en] = net.x_param[i] * dx;
        } else if (kc == 1) { // CQ
            int32_t c = net.x_cq_idx[i];
            dq[net.cq_els[c].name] = dx;
        }
    }

    struct UnkCol { int32_t br; std::string name; };
    std::vector<UnkCol> unk;
    for (const auto& el : net.diag_elements) {
        if (el.kind == 0 || (el.kind == 2 && el.val == 0.0)) {
            unk.push_back({el.br_idx, el.name});
        } else if (el.kind == 6 || el.kind == 7) {
            double R = key[el.swl_idx] ? el.ron : el.roff;
            if (R == 0.0) unk.push_back({el.br_idx, el.name});
        } else if (el.kind == 8) {
            for (int32_t c : el.xf_br) unk.push_back({c, ""});
        }
    }
    if (unk.empty()) return;

    std::vector<int32_t> cols;
    cols.reserve(unk.size());
    for (const auto& u : unk) cols.push_back(u.br);

    int32_t n_xf = 0;
    for (const auto& el : net.diag_elements) {
        if (el.kind == 8) ++n_xf;
    }

    const int32_t nn = net.nn;
    const int32_t ncols = static_cast<int32_t>(cols.size());
    Matrix A_sys(nn + n_xf, ncols, 0.0);
    Matrix rhs(nn + n_xf, 1, 0.0);

    for (const auto& el : net.diag_elements) {
        auto it = dq.find(el.name);
        if (it != dq.end() && el.br_idx >= 0) {
            double q = it->second;
            for (int32_t r = 0; r < nn; ++r) {
                rhs(r, 0) -= net.G0(r, nn + el.br_idx) * q;
            }
        }
    }
    for (int32_t r = 0; r < nn; ++r) {
        for (int32_t k = 0; k < ncols; ++k) {
            A_sys(r, k) = net.G0(r, nn + cols[k]);
        }
    }
    int32_t xf_r = nn;
    for (const auto& el : net.diag_elements) {
        if (el.kind != 8 || el.xf_br.empty()) continue;
        int32_t c0 = nn + el.xf_br[0];
        for (int32_t k = 0; k < ncols; ++k) {
            if (std::find(el.xf_br.begin(), el.xf_br.end(), cols[k]) != el.xf_br.end()) {
                A_sys(xf_r, k) = net.G0(c0, nn + cols[k]);
            }
        }
        ++xf_r;
    }

    Matrix Q;
    BlasLapack::instance().lstsq(A_sys, rhs, Q);
    std::unordered_map<std::string, double> qd;
    for (int32_t k = 0; k < ncols; ++k) {
        if (!unk[k].name.empty()) qd[unk[k].name] = Q(k, 0);
    }
    for (int32_t j : on_ideal) {
        auto it = qd.find(net.d_names[j]);
        out.emplace_back(j, it != qd.end() ? it->second : 0.0);
    }
}

void impulse_fluxes(const CompiledNet& net, const ConfigKey& key, const double* x_before, const double* x_after,
                    std::vector<std::pair<int32_t, double>>& out) {
    // impulsive node fluxes of a jump x_before -> x_after (KVL in flux form: inductor branches carry L di (the
    // inductance matrix of a coupled group), finite-voltage branches none, current-defined branches any; minimum-norm
    // node fluxes); out = (diode index, forward flux) of the blocking diodes with r_off = inf.
    out.clear();
    if (net.nd == 0) return;
    const int32_t nn = net.nn;
    std::vector<int32_t> off_open;
    std::vector<const DiagElement*> d_el(net.nd, nullptr);
    for (const auto& el : net.diag_elements) {
        if (el.kind == 7) {
            const int32_t j = el.swl_idx - net.nsw;
            d_el[j] = &el;
            if (!key[el.swl_idx] && !std::isfinite(el.roff)) off_open.push_back(j);
        }
    }
    if (off_open.empty()) return;
    std::unordered_map<std::string, int32_t> nid;
    for (int32_t i = 0; i < nn; ++i) nid[net.nodes[i]] = i;
    auto node = [&](const std::string& nm) -> int32_t {
        auto it = nid.find(nm);
        return it == nid.end() ? -1 : it->second;
    };
    // flux change of every inductor state
    std::vector<double> dpsi(net.n, 0.0);
    bool any = false;
    for (int32_t i = 0; i < net.n; ++i) {
        if (net.x_kind_code[i] != 2) continue;
        const double d = x_after[i] - x_before[i];
        if (d != 0.0) any = true;
        const int32_t g = net.x_lgroup[i];
        if (g < 0) {
            dpsi[i] = net.x_param[i] * d;
        }
    }
    if (!any) return;
    for (const auto& kg : net.kgroups) {
        const int32_t m = static_cast<int32_t>(kg.x_indices.size());
        for (int32_t a = 0; a < m; ++a) {
            double s = 0.0;
            for (int32_t b = 0; b < m; ++b) {
                s += kg.Lm(a, b) * (x_after[kg.x_indices[b]] - x_before[kg.x_indices[b]]);
            }
            dpsi[kg.x_indices[a]] = s;
        }
    }
    std::unordered_map<std::string, int32_t> lx;
    for (int32_t i = 0; i < net.n; ++i) {
        if (net.x_kind_code[i] == 2 && i < static_cast<int32_t>(net.x_el_names.size())) lx[net.x_el_names[i]] = i;
    }
    std::vector<std::vector<double>> rows;
    std::vector<double> rhs;
    auto branch = [&](int32_t a, int32_t b, double value) {
        if (a < 0 && b < 0) return;
        std::vector<double> r(nn, 0.0);
        if (a >= 0) r[a] += 1.0;
        if (b >= 0) r[b] -= 1.0;
        rows.push_back(std::move(r));
        rhs.push_back(value);
    };
    for (const auto& el : net.diag_elements) {
        const int32_t k = el.kind;
        if (k == 9 || k == 1) continue;                  // K, current-defined (I, G)
        if (k == 8) {
            for (size_t w = 1; w < el.xf_br.size(); ++w) {
                const int32_t c = nn + el.xf_br[w];
                std::vector<double> r(nn);
                for (int32_t q = 0; q < nn; ++q) r[q] = net.G0(c, q);
                rows.push_back(std::move(r));
                rhs.push_back(0.0);
            }
            continue;
        }
        const int32_t a = node(el.n1), b = node(el.n2);
        if (k == 5) {
            auto it = lx.find(el.name);
            branch(a, b, it != lx.end() ? dpsi[it->second] : 0.0);
        } else if (k == 6 || k == 7) {
            const double R = key[el.swl_idx] ? el.ron : el.roff;
            if (std::isfinite(R)) branch(a, b, 0.0);
        } else if (k == 2 && !std::isfinite(el.val)) {
            continue;
        } else {
            branch(a, b, 0.0);
        }
    }
    if (rows.empty()) return;
    const int32_t nr = static_cast<int32_t>(rows.size());
    Matrix A(nr, nn, 0.0), B(nr, 1, 0.0), X;
    for (int32_t r = 0; r < nr; ++r) {
        for (int32_t q = 0; q < nn; ++q) A(r, q) = rows[r][q];
        B(r, 0) = rhs[r];
    }
    BlasLapack::instance().lstsq(A, B, X);
    for (int32_t j : off_open) {
        const int32_t a = node(d_el[j]->n1), b = node(d_el[j]->n2);
        out.emplace_back(j, (a >= 0 ? X(a, 0) : 0.0) - (b >= 0 ? X(b, 0) : 0.0));
    }
}

double threshold_jump_loss(const CompiledNet& net, const ConfigKey& key,
                           const double* x_before, const double* x_after,
                           std::vector<std::pair<std::string, double>>* dq_out) {
    if (dq_out) dq_out->clear();
    if (net.nd == 0) return 0.0;
    bool any = false;
    for (int32_t j = 0; j < net.nd; ++j) {
        if (key[net.nsw + j] && net.d_ron[j] == 0.0 && net.d_vf[j] != 0.0) { any = true; break; }
    }
    if (!any) return 0.0;
    std::vector<std::pair<int32_t, double>> q_all;
    impulse_charges(net, key, x_before, x_after, q_all);
    if (q_all.empty()) return 0.0;
    double loss = 0.0;
    for (const auto& [j, q] : q_all) {
        if (net.d_vf[j] == 0.0) continue;
        if (dq_out) dq_out->push_back({net.d_names[j], q});
        loss += net.d_vf[j] * q;
    }
    return loss;
}

} // namespace pwlsim
