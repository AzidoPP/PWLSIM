// generator states of time-varying sources: closed-form anchors and the merged event stream.
// python: src/pwlsim/waveforms.py (GenSpec.anchor / next_event, local_time_period / local_time_freq, SourceGroup,
// _SourceCursor) -- the same operations in the same order.

#include "pwlsim/generators.hpp"

#include <algorithm>
#include <cmath>

namespace pwlsim {

namespace {

inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

inline void split(double a, double& hi, double& lo) {
    double c = 134217729.0 * a;
    hi = c - (c - a);
    lo = a - hi;
}

inline void two_prod(double a, double b, double& p, double& e) {
    p = a * b;
    double ah, al, bh, bl;
    split(a, ah, al);
    split(b, bh, bl);
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

const double kInf = std::numeric_limits<double>::infinity();

} // namespace

void SourceGenerator::propagate(const double* v, double h, double* w) const {
    int32_t o = 0;
    for (const auto& b : blocks) {
        if (b.type == 0) {
            const double lam = b.p1;
            const int32_t L = b.len;
            const double e = (lam != 0.0) ? std::exp(lam * h) : 1.0;
            for (int32_t i = 0; i < L; ++i) {
                double acc = 0.0;
                double fac = 1.0;
                for (int32_t jj = 0; jj < L - i; ++jj) {
                    if (jj) fac *= h / static_cast<double>(jj);
                    acc += v[o + i + jj] * fac;
                }
                w[o + i] = e * acc;
            }
            o += L;
        } else {
            const double al = b.p1, om = b.p2;
            const double e = (al != 0.0) ? std::exp(-al * h) : 1.0;
            const double cs = std::cos(om * h), sn = std::sin(om * h);
            const double s0 = v[o], c0 = v[o + 1];
            w[o] = e * (cs * s0 + sn * c0);
            w[o + 1] = e * (-sn * s0 + cs * c0);
            o += 2;
        }
    }
}

void SourceGenerator::local(double t, int64_t& j, double& r) const {
    double dh, dl;
    two_sum(t, -td, dh, dl);
    if (mode == 2) {
        double ch, cl;
        two_prod(f, dh, ch, cl);
        cl += f * dl;
        double jf = std::floor(ch);
        double c = 0.0;
        for (int it = 0; it < 3; ++it) {
            c = (ch - jf) + cl;
            if (-1.0 <= c && c < 0.0) {
                j = static_cast<int64_t>(jf) - 1;
                r = (1.0 + c) / f;
                return;
            }
            if (c < 0.0) jf -= 1.0;
            else if (c >= 1.0) jf += 1.0;
            else { j = static_cast<int64_t>(jf); r = c / f; return; }
        }
        j = static_cast<int64_t>(jf);
        r = std::min(std::max((ch - jf) + cl, 0.0), 1.0) / f;
        return;
    }
    double jf = std::floor(dh / P);
    double rr = 0.0;
    for (int it = 0; it < 3; ++it) {
        double ph, pl;
        two_prod(jf, P, ph, pl);
        rr = (dh - ph) + (dl - pl);
        if (-P <= rr && rr < 0.0) {
            j = static_cast<int64_t>(jf) - 1;
            r = P + rr;
            return;
        }
        if (rr < 0.0) jf -= 1.0;
        else if (rr >= P) jf += 1.0;
        else { j = static_cast<int64_t>(jf); r = rr; return; }
    }
    j = static_cast<int64_t>(jf);
    double ph, pl;
    two_prod(jf, P, ph, pl);
    r = (dh - ph) + (dl - pl);
}

void SourceGenerator::anchor(double t, double tol, double* w) const {
    const int32_t K = static_cast<int32_t>(knots.size());
    if (K == 0 || held) {
        for (int32_t i = 0; i < dim; ++i) w[i] = held ? 0.0 : before[i];
        return;
    }
    if (!periodic()) {
        int32_t k = static_cast<int32_t>(std::upper_bound(knots.begin(), knots.end(), t + tol) - knots.begin()) - 1;
        if (k < 0) {
            for (int32_t i = 0; i < dim; ++i) w[i] = before[i];
            return;
        }
        propagate(vecs.data() + static_cast<size_t>(k) * dim, t - knots[k], w);
        return;
    }
    if (t + tol < td) {
        for (int32_t i = 0; i < dim; ++i) w[i] = before[i];
        return;
    }
    int64_t j = 0;
    double r = 0.0;
    local(t, j, r);
    int32_t k = 0;
    if (r + tol >= P) {
        r -= P;
        k = 0;
    } else {
        k = static_cast<int32_t>(std::upper_bound(knots.begin(), knots.end(), r + tol) - knots.begin()) - 1;
        k = std::max(k, 0);
    }
    propagate(vecs.data() + static_cast<size_t>(k) * dim, r - knots[k], w);
}

void SourceGenerator::left(double t, double tol, double width, double* w) const {
    const int32_t K = static_cast<int32_t>(knots.size());
    if (K == 0 || held) {
        for (int32_t i = 0; i < dim; ++i) w[i] = held ? 0.0 : before[i];
        return;
    }
    if (!periodic()) {
        const int32_t k = static_cast<int32_t>(std::lower_bound(knots.begin(), knots.end(), t - width) - knots.begin()) - 1;
        if (k < 0) {
            for (int32_t i = 0; i < dim; ++i) w[i] = before[i];
            return;
        }
        propagate(vecs.data() + static_cast<size_t>(k) * dim, t - knots[k], w);
        return;
    }
    if (td > 0.0 && t - width <= td) {
        // before a positive delay the law holds its value (python: GenSpec.left)
        for (int32_t i = 0; i < dim; ++i) w[i] = before[i];
        return;
    }
    if (mode == 2 || t + tol < td) {
        anchor(t, tol, w);
        return;
    }
    int64_t j = 0;
    double r = 0.0;
    local(t, j, r);
    int32_t k = static_cast<int32_t>(std::lower_bound(knots.begin(), knots.end(), r - tol) - knots.begin()) - 1;
    while (k + 1 < K && knots[k + 1] <= r && td + static_cast<double>(j) * P + knots[k + 1] < t - width) ++k;
    if (k < 0) {
        propagate(vecs.data() + static_cast<size_t>(K - 1) * dim, P - knots[K - 1] + r, w);
        return;
    }
    propagate(vecs.data() + static_cast<size_t>(k) * dim, r - knots[k], w);
}

double SourceGenerator::next_event(double t, double tol, bool& jump_out) const {
    const int32_t K = static_cast<int32_t>(knots.size());
    jump_out = false;
    if (K == 0 || held) return kInf;
    if (!periodic()) {
        int32_t k = static_cast<int32_t>(std::upper_bound(knots.begin(), knots.end(), t + tol) - knots.begin());
        if (k >= K) return kInf;
        jump_out = jump[k] != 0;
        return knots[k];
    }
    if (t + tol < td) {
        jump_out = act_jump;
        return td;
    }
    int64_t j = 0;
    double r = 0.0;
    local(t, j, r);
    int32_t k = static_cast<int32_t>(std::upper_bound(knots.begin(), knots.end(), r + tol) - knots.begin());
    double te = kInf;
    for (int it = 0; it < 4; ++it) {
        if (k >= K) {
            j += 1;
            k = 0;
        }
        te = (mode == 1) ? (td + static_cast<double>(j) * P + knots[k]) : (td + static_cast<double>(j) / f);
        if (te > t + tol) {
            jump_out = (j > 0 || k > 0) ? (jump[k] != 0) : act_jump;
            return te;
        }
        k += 1;
    }
    jump_out = jump[k % K] != 0;
    return te;
}

void SourceSet::anchor_into(double* z, double t, double tol) const {
    for (const auto& g : gens) g.anchor(t, tol, z + g.offset);
}

void SourceSet::left_into(double* z, double t, double tol, double width) const {
    for (const auto& g : gens) g.left(t, tol, width, z + g.offset);
}

void SourceCursor::start(const SourceSet& s, double t0, double tol_t) {
    set = &s;
    tol = tol_t;
    next_t.assign(s.gens.size(), kInf);
    next_jump.assign(s.gens.size(), 0);
    for (size_t k = 0; k < s.gens.size(); ++k) {
        if (s.gens[k].held) continue;
        bool jp = false;
        next_t[k] = s.gens[k].next_event(t0, tol, jp);
        next_jump[k] = jp ? 1 : 0;
    }
}

void SourceCursor::reopen(double t, double width, const double* left, const double* right) {
    for (size_t k = 0; k < next_t.size(); ++k) {
        const auto& g = set->gens[k];
        if (g.held || std::equal(left + g.offset, left + g.offset + g.dim, right + g.offset)) continue;
        bool jp = false;
        next_t[k] = std::min(g.next_event(t - width - tol, tol, jp), t + tol);
        next_jump[k] = 1;
    }
}

double SourceCursor::next_time() const noexcept {
    double m = kInf;
    for (double v : next_t) m = std::min(m, v);
    return m;
}

bool SourceCursor::jump_due(double t, double since) const noexcept {
    for (size_t k = 0; k < next_t.size(); ++k) {
        if (next_t[k] >= since && next_t[k] <= t + tol && next_jump[k]) return true;
    }
    return false;
}

bool SourceCursor::apply(double t, double* z) {
    bool jump = false;
    for (size_t k = 0; k < next_t.size(); ++k) {
        if (next_t[k] <= t + tol) {
            const auto& g = set->gens[k];
            g.anchor(t, tol, z + g.offset);
            jump = jump || (next_jump[k] != 0);
            bool jp = false;
            next_t[k] = g.next_event(t, tol, jp);
            next_jump[k] = jp ? 1 : 0;
        }
    }
    return jump;
}

} // namespace pwlsim
