// clocks, sampled blocks with held registers and the logic network.  python: src/pwlsim/discrete.py
// (DiscreteNet.settle / comparator_levels / fresh_start / write, block_step, quantize, pid_step, clock_level,
// clock_edges; the same rules, the same uploaded layout)

#include "pwlsim/discrete.hpp"

#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pwlsim {

namespace {

constexpr int32_t OP_DFF = 20, OP_JK = 21, OP_T = 22, OP_SRFF = 23, OP_LATCH = 30, OP_COUNTER = 40,
                  OP_ONESHOT = 50;

int32_t comb_value(int32_t op, const std::vector<int32_t>& ins, const std::vector<int32_t>& gv,
                   const std::vector<int32_t>& table) {
    switch (op) {
        case 0: return gv[ins[0]] ? 1 : 0;
        case 1: return gv[ins[0]] ? 0 : 1;
        case 2: case 4: {
            int32_t v = 1;
            for (int32_t b : ins) if (!gv[b]) { v = 0; break; }
            return op == 2 ? v : 1 - v;
        }
        case 3: case 5: {
            int32_t v = 0;
            for (int32_t b : ins) if (gv[b]) { v = 1; break; }
            return op == 3 ? v : 1 - v;
        }
        case 6: case 7: {
            int32_t v = 0;
            for (int32_t b : ins) v ^= (gv[b] ? 1 : 0);
            return op == 6 ? v : 1 - v;
        }
        case 8: return gv[ins[1 + (gv[ins[0]] ? 1 : 0)]] ? 1 : 0;
        default: {
            int32_t idx = 0;
            for (size_t k = 0; k < ins.size(); ++k) idx |= (gv[ins[k]] ? 1 : 0) << k;
            return table[idx] ? 1 : 0;
        }
    }
}

int32_t future_value(const std::vector<PendingAction>& pending, const std::vector<int32_t>& gv, int32_t bit) {
    for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
        if (it->gate == bit) return it->value;
    }
    return gv[bit] ? 1 : 0;
}

void cancel_bit(std::vector<PendingAction>& pending, int32_t bit) {
    pending.erase(std::remove_if(pending.begin(), pending.end(), [bit](const PendingAction& p) { return p.gate == bit; }),
                  pending.end());
}

// cancel the pending actions of bit, kept in withdrawn with the instant t (entries of earlier instants are dropped)
void withdraw(std::vector<PendingAction>& pending, std::vector<std::pair<double, PendingAction>>& withdrawn, double t,
              int32_t bit) {
    withdrawn.erase(std::remove_if(withdrawn.begin(), withdrawn.end(),
                                   [t](const std::pair<double, PendingAction>& w) { return w.first != t; }),
                    withdrawn.end());
    for (const auto& p : pending) if (p.gate == bit) withdrawn.emplace_back(t, p);
    cancel_bit(pending, bit);
}

// put back an action of bit writing value that was withdrawn at this instant t; whether one was found
bool reinstate(std::vector<PendingAction>& pending, std::vector<std::pair<double, PendingAction>>& withdrawn, double t,
               int32_t bit, int32_t value) {
    for (auto it = withdrawn.begin(); it != withdrawn.end(); ++it) {
        if (it->first == t && it->second.gate == bit && it->second.value == value) {
            pending.push_back(std::move(it->second));
            withdrawn.erase(it);
            return true;
        }
    }
    return false;
}

void schedule(std::vector<PendingAction>& pending, std::vector<std::pair<double, double>>& dlog, double t,
              double delay, int32_t bit, int32_t value, const std::vector<double>* grad) {
    PendingAction pa;
    pa.t = t + delay;
    pa.gate = bit;
    pa.value = value;
    pa.has_dtdx = grad != nullptr;
    if (grad) pa.dtdx = *grad;
    pending.push_back(std::move(pa));
    dlog.emplace_back(t, t + delay);
}

// output write of a sequential node: at once, or after its delay when the value changes; true if scheduled
bool write_out(const LogicNode& nd, std::vector<PendingAction>& pending, std::vector<std::pair<double, double>>& dlog,
               std::vector<int32_t>& gv, double t, int32_t out, int32_t qn, int32_t q, const std::vector<double>* grad) {
    if (nd.delay == 0.0) {
        gv[out] = qn;
        return false;
    }
    if (qn == q) return false;
    schedule(pending, dlog, t, nd.delay, out, qn, grad);
    return true;
}

// (y) of a quantizer, p = (step, offset, kmin, kmax, floor, code)
double quantize(const std::vector<double>& p, double u) {
    const double step = p[0], off = p[1];
    const double x = (u - off) / step;
    double k = (p[4] != 0.0) ? std::floor(x) : std::floor(x + 0.5);
    k = std::min(std::max(k, p[2]), p[3]);
    return (p[5] != 0.0) ? k : off + step * k;
}

// discrete PID: registers r = [I, e_prev, y], error e; Fr (3 x 3 row-major), Fu (3)
void pid_step(const std::vector<double>& p, const double* r, double e, double* rn, double* Fr, double* Fu) {
    const double kp = p[0], ki = p[1], kd = p[2], ts = p[3], lo = p[4], hi = p[5];
    const int32_t aw = static_cast<int32_t>(p[6]);
    const double kt = p[7];
    const int32_t form = static_cast<int32_t>(p[8]);
    const double I = r[0], ep = r[1];
    double inc, inc_e, inc_ep;
    if (form == 0) { inc = ki * ts * e; inc_e = ki * ts; inc_ep = 0.0; }
    else if (form == 1) { inc = ki * ts * ep; inc_e = 0.0; inc_ep = ki * ts; }
    else { inc = 0.5 * ki * ts * (e + ep); inc_e = 0.5 * ki * ts; inc_ep = 0.5 * ki * ts; }
    const double D = kd * (e - ep) / ts;
    const double v = kp * e + I + inc + D;
    const double v_r[3] = {1.0, inc_ep - kd / ts, 0.0};
    const double v_e = kp + inc_e + kd / ts;
    double y, y_r[3], y_e;
    int32_t sat;
    if (v > hi) { y = hi; y_r[0] = y_r[1] = y_r[2] = 0.0; y_e = 0.0; sat = 1; }
    else if (v < lo) { y = lo; y_r[0] = y_r[1] = y_r[2] = 0.0; y_e = 0.0; sat = -1; }
    else { y = v; y_r[0] = v_r[0]; y_r[1] = v_r[1]; y_r[2] = v_r[2]; y_e = v_e; sat = 0; }
    double In, I_r[3], I_e;
    if (aw == 1 && sat != 0 && static_cast<double>(sat) * inc > 0.0) {
        In = I; I_r[0] = 1.0; I_r[1] = 0.0; I_r[2] = 0.0; I_e = 0.0;
    } else if (aw == 2 && sat != 0) {
        const double g = kt * ts;
        In = I + inc + g * (y - v);
        const double base[3] = {1.0, inc_ep, 0.0};
        for (int i = 0; i < 3; ++i) I_r[i] = base[i] + g * (y_r[i] - v_r[i]);
        I_e = inc_e + g * (y_e - v_e);
    } else {
        In = I + inc; I_r[0] = 1.0; I_r[1] = inc_ep; I_r[2] = 0.0; I_e = inc_e;
    }
    rn[0] = In; rn[1] = e; rn[2] = y;
    for (int i = 0; i < 3; ++i) { Fr[i] = I_r[i]; Fr[3 + i] = 0.0; Fr[6 + i] = y_r[i]; }
    Fu[0] = I_e; Fu[1] = 1.0; Fu[2] = y_e;
}

}  // namespace

bool edge_active(int32_t code, int32_t old_v, int32_t new_v) {
    const bool o = old_v != 0, n = new_v != 0;
    if (o == n) return false;
    return ((code & 1) && n) || ((code & 2) && !n);
}

int32_t clock_level(const ClockStream& c, double t, double eps) {
    double ph = (t - c.offset) - std::floor((t - c.offset) / c.period) * c.period;
    if (ph >= c.period - eps) ph = 0.0;
    return ph < c.high - eps ? 1 : 0;
}

void clock_edges(const ClockStream& c, double t0, double t1, double eps, bool inclusive,
                 std::vector<GateTiming::RawEdge>& out) {
    double k = std::floor((t0 - c.offset) / c.period) - 1.0;
    while (true) {
        const double base = c.offset + k * c.period;
        if (base >= t1 + eps) break;
        const double te[2] = {base, base + c.high};
        const int32_t v[2] = {1, 0};
        for (int i = 0; i < 2; ++i) {
            const bool lo_ok = inclusive ? (te[i] >= t0 - eps) : (te[i] > t0 + eps);
            if (lo_ok && te[i] < t1 - eps) out.push_back(GateTiming::RawEdge{te[i], c.bit, v[i]});
        }
        k += 1.0;
    }
}

std::shared_ptr<DiscreteNet> DiscreteNet::unpack(const int32_t* I, int32_t nI, const double* R, int32_t nR,
                                                 const std::vector<int32_t>& x_kind_code) {
    auto d = std::make_shared<DiscreteNet>();
    int32_t pi = 0, pr = 0;
    auto gi = [&]() -> int32_t {
        if (pi >= nI) throw std::runtime_error("pwl_engine_set_discrete: integer layout too short");
        return I[pi++];
    };
    auto gr = [&]() -> double {
        if (pr >= nR) throw std::runtime_error("pwl_engine_set_discrete: real layout too short");
        return R[pr++];
    };
    const int32_t nclk = gi(), nnodes = gi(), nblocks = gi();
    d->ic_col = gi();
    for (int32_t k = 0; k < nclk; ++k) {
        ClockStream c;
        c.bit = gi();
        c.period = gr();
        c.offset = gr();
        c.high = gr();
        d->clocks.push_back(c);
    }
    for (int32_t k = 0; k < nnodes; ++k) {
        LogicNode nd;
        nd.op = gi();
        const int32_t nins = gi(), nouts = gi();
        nd.edge = gi();
        nd.set = gi();
        nd.reset = gi();
        nd.inertial = gi() != 0;
        nd.modulus = gi();
        nd.down = gi() != 0;
        nd.retrigger = gi() != 0;
        nd.dominant = gi();
        const int32_t ntab = gi();
        for (int32_t j = 0; j < nins; ++j) nd.ins.push_back(gi());
        for (int32_t j = 0; j < nouts; ++j) nd.outs.push_back(gi());
        for (int32_t j = 0; j < ntab; ++j) nd.table.push_back(gi());
        nd.delay = gr();
        nd.width = gr();
        d->nodes.push_back(std::move(nd));
    }
    for (int32_t k = 0; k < nblocks; ++k) {
        SampledBlock b;
        b.type = gi();
        b.clock = gi();
        b.edge = gi();
        b.off = gi();
        b.nreg = gi();
        b.nin = gi();
        const int32_t nout = gi(), npar = gi();
        b.coef.resize(b.nin, nout);
        for (auto& v : b.coef.data) v = gr();
        b.cnst.resize(b.nin);
        for (auto& v : b.cnst) v = gr();
        b.F.resize(b.nreg, b.nreg + b.nin);
        for (auto& v : b.F.data) v = gr();
        b.f0.resize(b.nreg);
        for (auto& v : b.f0) v = gr();
        b.params.resize(npar);
        for (auto& v : b.params) v = gr();
        if (b.off < 0 || b.off + b.nreg > static_cast<int32_t>(x_kind_code.size())) {
            throw std::runtime_error("pwl_engine_set_discrete: register offset outside the state vector");
        }
        for (int32_t i = b.off; i < b.off + b.nreg; ++i) {
            // a held register (kind 5) or, for a reset, a continuous block state (kind 4)
            if (x_kind_code[i] != 5 && x_kind_code[i] != 4) {
                throw std::runtime_error("pwl_engine_set_discrete: written state is neither a register nor a block state");
            }
        }
        d->blocks.push_back(std::move(b));
    }
    const int32_t ncmp = gi();
    for (int32_t k = 0; k < ncmp; ++k) d->comparators.push_back(gi());
    const int32_t ninit = gi();
    for (int32_t k = 0; k < ninit; ++k) {
        const int32_t bit = gi();
        const int32_t v = gi();
        d->init.emplace_back(bit, v);
    }
    if (pi != nI || pr != nR) throw std::runtime_error("pwl_engine_set_discrete: layout length mismatch");
    // every state a block writes (its registers; a reset: the block state it sets)
    std::vector<uint8_t> written(x_kind_code.size(), 0);
    for (int32_t i = 0; i < static_cast<int32_t>(x_kind_code.size()); ++i) written[i] = x_kind_code[i] == 5;
    for (const auto& b : d->blocks) {
        for (int32_t i = b.off; i < b.off + b.nreg; ++i) written[i] = 1;
    }
    for (int32_t i = 0; i < static_cast<int32_t>(x_kind_code.size()); ++i) {
        if (written[i]) d->reg_index.push_back(i);
    }
    return d;
}

void DiscreteNet::settle(double t, const std::vector<int32_t>& prev, std::vector<int32_t>& gv,
                         std::vector<PendingAction>& pending, std::vector<std::pair<double, double>>& dlog,
                         const std::vector<double>* grad, std::vector<int32_t>& clocked,
                         std::vector<std::pair<double, PendingAction>>& withdrawn) const {
    bool changed = false;
    for (const auto& nd : nodes) {
        const int32_t op = nd.op;
        if (op < 20) {
            const int32_t vn = comb_value(op, nd.ins, gv, nd.table);
            const int32_t out = nd.outs[0];
            if (nd.delay == 0.0) {
                gv[out] = vn;
                continue;
            }
            if (nd.inertial) {
                if (vn == comb_value(op, nd.ins, prev, nd.table)) continue;
                if (reinstate(pending, withdrawn, t, out, vn)) {
                    changed = true;
                    continue;
                }
                withdraw(pending, withdrawn, t, out);
                if (vn != gv[out]) {
                    schedule(pending, dlog, t, nd.delay, out, vn, grad);
                    changed = true;
                }
            } else if (vn != future_value(pending, gv, out)) {
                // transport: a change is scheduled when the function differs from the value the line's pending
                // writes leave (also at a start whose left limit is not a fixed point of the node)
                schedule(pending, dlog, t, nd.delay, out, vn, grad);
                changed = true;
            }
            continue;
        }
        if (op == OP_DFF || op == OP_JK || op == OP_T || op == OP_SRFF) {
            const int32_t out = nd.outs[0];
            const int32_t q = future_value(pending, gv, out);
            const int32_t clk = nd.ins[0];
            int32_t qn;
            if (nd.reset >= 0 && gv[nd.reset]) {
                qn = 0;
            } else if (nd.set >= 0 && gv[nd.set]) {
                qn = 1;
            } else if (edge_active(nd.edge, prev[clk], gv[clk])) {
                const int32_t a = prev[nd.ins[1]] ? 1 : 0;
                if (op == OP_DFF) {
                    qn = a;
                } else if (op == OP_JK) {
                    const int32_t b = prev[nd.ins[2]] ? 1 : 0;
                    qn = ((a && !q) || (!b && q)) ? 1 : 0;
                } else if (op == OP_T) {
                    qn = q ^ a;
                } else {
                    const int32_t b = prev[nd.ins[2]] ? 1 : 0;
                    qn = (a && !b) ? 1 : ((b && !a) ? 0 : q);
                }
            } else {
                continue;
            }
            changed = write_out(nd, pending, dlog, gv, t, out, qn, q, grad) || changed;
            continue;
        }
        if (op == OP_LATCH) {
            const int32_t out = nd.outs[0];
            const int32_t q = future_value(pending, gv, out);
            const bool s = gv[nd.ins[0]] != 0, r = gv[nd.ins[1]] != 0;
            const int32_t qn = (s && r) ? nd.dominant : (s ? 1 : (r ? 0 : q));
            changed = write_out(nd, pending, dlog, gv, t, out, qn, q, grad) || changed;
            continue;
        }
        if (op == OP_COUNTER) {
            int64_t c = 0;
            for (size_t k = 0; k < nd.outs.size(); ++k) c |= static_cast<int64_t>(gv[nd.outs[k]] ? 1 : 0) << k;
            int64_t cn = c;
            if (nd.reset >= 0 && gv[nd.reset]) {
                cn = 0;
            } else if (edge_active(nd.edge, prev[nd.ins[0]], gv[nd.ins[0]])) {
                const int64_t M = nd.modulus;
                cn = nd.down ? (((c - 1) % M) + M) % M : (c + 1) % M;
            }
            for (size_t k = 0; k < nd.outs.size(); ++k) gv[nd.outs[k]] = static_cast<int32_t>((cn >> k) & 1);
            continue;
        }
        if (op == OP_ONESHOT) {
            const int32_t out = nd.outs[0];
            if (!edge_active(nd.edge, prev[nd.ins[0]], gv[nd.ins[0]])) continue;
            bool active = gv[out] == 1;
            for (const auto& p : pending) if (p.gate == out) { active = true; break; }
            if (active && !nd.retrigger) continue;
            cancel_bit(pending, out);
            gv[out] = 1;
            schedule(pending, dlog, t, nd.width, out, 0, grad);
            changed = true;
        }
    }
    if (changed) {
        std::stable_sort(pending.begin(), pending.end(),
                         [](const PendingAction& a, const PendingAction& b) { return a.t < b.t; });
    }
    clocked_blocks(prev, gv, clocked);
}

void DiscreteNet::clocked_blocks(const std::vector<int32_t>& prev, const std::vector<int32_t>& gv,
                                 std::vector<int32_t>& out) const {
    for (int32_t bi = 0; bi < static_cast<int32_t>(blocks.size()); ++bi) {
        const auto& b = blocks[bi];
        if (edge_active(b.edge, prev[b.clock], gv[b.clock])) out.push_back(bi);
    }
}

void DiscreteNet::fresh_start(std::vector<int32_t>& gv) const {
    for (const auto& nd : nodes) {
        if (nd.op < 20) gv[nd.outs[0]] = comb_value(nd.op, nd.ins, gv, nd.table);
    }
}

bool DiscreteNet::comparator_levels(const std::vector<TriggerDef>& triggers, const Alg& a, const double* z,
                                    std::vector<int32_t>& gv, const std::vector<double>* margin) const {
    if (comparators.empty()) return false;
    const int32_t n_out = a.Y.rows, N = a.Y.cols;
    std::vector<double> Yz(n_out, 0.0);
    for (int32_t i = 0; i < n_out; ++i) {
        const double* row = a.Y.row(i);
        double s = 0.0;
        for (int32_t j = 0; j < N; ++j) s += row[j] * z[j];
        Yz[i] = s;
    }
    bool changed = false;
    for (size_t k = 0; k < comparators.size(); ++k) {
        const int32_t bit = comparators[k];
        const auto& on = triggers[2 * k];
        const auto& off = triggers[2 * k + 1];
        double gon = on.cnst, goff = off.cnst;
        for (int32_t i = 0; i < n_out; ++i) {
            gon += on.coef[i] * Yz[i];
            goff += off.coef[i] * Yz[i];
        }
        const double m_on = margin ? (*margin)[2 * k] : 0.0, m_off = margin ? (*margin)[2 * k + 1] : 0.0;
        const int32_t v = gon > m_on ? 1 : (goff < -m_off ? 0 : gv[bit]);
        if (v != gv[bit]) {
            gv[bit] = v;
            changed = true;
        }
    }
    return changed;
}

void DiscreteNet::write(const std::vector<int32_t>& clocked, const Alg& a, std::vector<double>& z, Matrix* Jz,
                        std::vector<std::vector<double>>& vecs, std::vector<double>* rounding) const {
    std::vector<int32_t> seen;
    for (int32_t bi : clocked) {
        if (std::find(seen.begin(), seen.end(), bi) == seen.end()) seen.push_back(bi);
    }
    const int32_t N = a.Y.cols;
    struct Update {
        const SampledBlock* b;
        std::vector<double> rn, Fr, Fu, C;   // Fr nreg x nreg, Fu nreg x nin, C nin x N (row-major)
    };
    std::vector<Update> ups;
    for (int32_t bi : seen) {
        const auto& b = blocks[bi];
        Update u;
        u.b = &b;
        // input rows c = coef Y (+ const on the constant input)
        u.C.assign(static_cast<size_t>(b.nin) * N, 0.0);
        for (int32_t j = 0; j < b.nin; ++j) {
            double* cr = u.C.data() + static_cast<size_t>(j) * N;
            const double* co = b.coef.row(j);
            for (int32_t o = 0; o < b.coef.cols; ++o) {
                const double c = co[o];
                if (c == 0.0) continue;
                const double* yr = a.Y.row(o);
                for (int32_t q = 0; q < N; ++q) cr[q] += c * yr[q];
            }
            cr[ic_col] += b.cnst[j];
        }
        std::vector<double> uin(b.nin, 0.0);
        for (int32_t j = 0; j < b.nin; ++j) {
            const double* cr = u.C.data() + static_cast<size_t>(j) * N;
            double s = 0.0;
            for (int32_t q = 0; q < N; ++q) s += cr[q] * z[q];
            uin[j] = s;
        }
        const double* r = z.data() + b.off;
        u.rn.assign(b.nreg, 0.0);
        u.Fr.assign(static_cast<size_t>(b.nreg) * b.nreg, 0.0);
        u.Fu.assign(static_cast<size_t>(b.nreg) * b.nin, 0.0);
        if (b.type == 0) {
            const int32_t w = b.nreg + b.nin;
            for (int32_t i = 0; i < b.nreg; ++i) {
                const double* Fi = b.F.row(i);
                double s = b.f0[i];
                for (int32_t j = 0; j < b.nreg; ++j) s += Fi[j] * r[j];
                for (int32_t j = 0; j < b.nin; ++j) s += Fi[b.nreg + j] * uin[j];
                u.rn[i] = s;
                for (int32_t j = 0; j < b.nreg; ++j) u.Fr[static_cast<size_t>(i) * b.nreg + j] = Fi[j];
                for (int32_t j = 0; j < b.nin; ++j) u.Fu[static_cast<size_t>(i) * b.nin + j] = Fi[b.nreg + j];
                (void)w;
            }
        } else if (b.type == 1) {
            u.rn[0] = quantize(b.params, uin[0]);
        } else {
            pid_step(b.params, r, uin[0], u.rn.data(), u.Fr.data(), u.Fu.data());
        }
        if (rounding && b.nreg > 0) {
            std::vector<double> cabs(b.nin, 0.0);
            for (int32_t j = 0; j < b.nin; ++j) {
                const double* cr = u.C.data() + static_cast<size_t>(j) * N;
                for (int32_t q = 0; q < N; ++q) cabs[j] += std::abs(cr[q]) * std::abs(z[q]);
            }
            const double k = static_cast<double>(b.nreg + b.nin + 2) * MACHINE_EPSILON;
            for (int32_t i = 0; i < b.nreg; ++i) {
                double s = b.type == 0 ? std::abs(b.f0[i]) : 0.0;
                for (int32_t j = 0; j < b.nreg; ++j) s += std::abs(u.Fr[static_cast<size_t>(i) * b.nreg + j]) * std::abs(r[j]);
                for (int32_t j = 0; j < b.nin; ++j) s += std::abs(u.Fu[static_cast<size_t>(i) * b.nin + j]) * cabs[j];
                double& slot = (*rounding)[b.off + i];
                slot = std::max(slot, k * s);
            }
        }
        ups.push_back(std::move(u));
    }
    auto map_rows = [&](const Update& u, const double* src, int32_t stride, int32_t cols, double* dst) {
        // dst (nreg x cols) = Fr src[regs] + Fu (C src), src / dst with row stride 'stride'
        const auto& b = *u.b;
        std::vector<double> Cs(static_cast<size_t>(b.nin) * cols, 0.0);
        for (int32_t j = 0; j < b.nin; ++j) {
            const double* cr = u.C.data() + static_cast<size_t>(j) * N;
            double* out = Cs.data() + static_cast<size_t>(j) * cols;
            for (int32_t q = 0; q < N; ++q) {
                const double c = cr[q];
                if (c == 0.0) continue;
                const double* sr = src + static_cast<size_t>(q) * stride;
                for (int32_t k = 0; k < cols; ++k) out[k] += c * sr[k];
            }
        }
        for (int32_t i = 0; i < b.nreg; ++i) {
            double* out = dst + static_cast<size_t>(i) * cols;
            for (int32_t k = 0; k < cols; ++k) out[k] = 0.0;
            for (int32_t j = 0; j < b.nreg; ++j) {
                const double f = u.Fr[static_cast<size_t>(i) * b.nreg + j];
                if (f == 0.0) continue;
                const double* sr = src + static_cast<size_t>(b.off + j) * stride;
                for (int32_t k = 0; k < cols; ++k) out[k] += f * sr[k];
            }
            for (int32_t j = 0; j < b.nin; ++j) {
                const double f = u.Fu[static_cast<size_t>(i) * b.nin + j];
                if (f == 0.0) continue;
                const double* cs = Cs.data() + static_cast<size_t>(j) * cols;
                for (int32_t k = 0; k < cols; ++k) out[k] += f * cs[k];
            }
        }
    };
    if (Jz) {
        const int32_t cols = Jz->cols;
        std::vector<std::vector<double>> newrows;
        for (const auto& u : ups) {
            std::vector<double> dst(static_cast<size_t>(u.b->nreg) * cols, 0.0);
            map_rows(u, Jz->data.data(), cols, cols, dst.data());
            newrows.push_back(std::move(dst));
        }
        for (size_t k = 0; k < ups.size(); ++k) {
            const auto& b = *ups[k].b;
            for (int32_t i = 0; i < b.nreg; ++i) {
                double* jr = Jz->row(b.off + i);
                for (int32_t c = 0; c < cols; ++c) jr[c] = newrows[k][static_cast<size_t>(i) * cols + c];
            }
        }
    }
    for (auto& v : vecs) {
        std::vector<std::vector<double>> newv;
        for (const auto& u : ups) {
            std::vector<double> dst(u.b->nreg, 0.0);
            map_rows(u, v.data(), 1, 1, dst.data());
            newv.push_back(std::move(dst));
        }
        for (size_t k = 0; k < ups.size(); ++k) {
            for (int32_t i = 0; i < ups[k].b->nreg; ++i) v[ups[k].b->off + i] = newv[k][i];
        }
    }
    for (const auto& u : ups) {
        for (int32_t i = 0; i < u.b->nreg; ++i) z[u.b->off + i] = u.rn[i];
    }
}

}  // namespace pwlsim
