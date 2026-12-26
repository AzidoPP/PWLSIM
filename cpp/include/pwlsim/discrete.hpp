#pragma once

// Clocks, sampled blocks with held registers (state kind 5) and the logic network.  Bits are entries of the gate
// vector; logic nodes are evaluated at every instant where a bit changes (topological order, zero-delay loops are
// refused when the network is compiled); sampled blocks write their registers at the active edges of their clock
// bit from the left limit of the instant.  python: src/pwlsim/discrete.py (same semantics, same uploaded layout:
// DiscreteNet.pack).

#include "pwlsim/integrate.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace pwlsim {

struct Alg;

struct LogicNode {
    int32_t op = 0;          // 0..9 combinational, 20 D, 21 JK, 22 T, 23 SR flip-flop, 30 latch, 40 counter, 50 one-shot
    int32_t edge = 0;        // 1 rise, 2 fall, 3 both
    int32_t set = -1;
    int32_t reset = -1;
    bool inertial = false;
    int32_t modulus = 0;
    bool down = false;
    bool retrigger = false;
    int32_t dominant = 0;
    double delay = 0.0;
    double width = 0.0;
    std::vector<int32_t> ins;
    std::vector<int32_t> outs;
    std::vector<int32_t> table;
};

struct SampledBlock {
    int32_t type = 0;        // 0 linear, 1 quantizer, 2 PID
    int32_t clock = 0;
    int32_t edge = 1;
    int32_t off = 0;         // first register state
    int32_t nreg = 0;
    int32_t nin = 0;
    Matrix coef;             // nin x n_out (input expressions over the outputs)
    std::vector<double> cnst;
    Matrix F;                // nreg x (nreg + nin) (linear)
    std::vector<double> f0;
    std::vector<double> params;
};

struct DiscreteNet {
    int32_t ic_col = 0;      // column of the constant input in z
    std::vector<ClockStream> clocks;
    std::vector<LogicNode> nodes;   // evaluation order
    std::vector<SampledBlock> blocks;
    std::vector<int32_t> comparators;   // comparator bits: comparator k owns the triggers 2k (on), 2k + 1 (off)
    std::vector<std::pair<int32_t, int32_t>> init;   // (bit, value) at a fresh start
    std::vector<int32_t> reg_index;     // all register states

    // parse the layout of pwl_engine_set_discrete (python: DiscreteNet.pack)
    static std::shared_ptr<DiscreteNet> unpack(const int32_t* I, int32_t nI, const double* R, int32_t nR,
                                               const std::vector<int32_t>& x_kind_code);

    // the logic network at an instant: bits prev (left limit) -> gv (written in place); delayed outputs are added to the
    // schedule with the time gradient grad (null: unknown), an input that reverts within the same instant restores the
    // action an inertial node cancelled
    void settle(double t, const std::vector<int32_t>& prev, std::vector<int32_t>& gv, Schedule& schedule,
                const std::vector<double>* grad) const;
    // the sampled blocks with an active edge of their clock bit from prev to gv
    std::vector<int32_t> clocked(const std::vector<int32_t>& prev, const std::vector<int32_t>& gv) const;
    // the same appended to out, with the configuration a that they read the state in
    void clocked(const std::vector<int32_t>& prev, const std::vector<int32_t>& gv, const std::shared_ptr<const Alg>& a,
                 ClockedBlocks& out) const {
        for (int32_t block : clocked(prev, gv)) out.emplace_back(block, a);
    }
    // every combinational output without delay from its inputs; delayed: those with a delay too, as at a fresh start
    void combine(std::vector<int32_t>& gv, bool delayed = false) const;
    // a fresh start: comparator bits from the sign of their inputs at z in configuration a; true if a bit changed.
    // margin (per trigger): a continued run changes only a bit its input contradicts by more than the margin
    bool comparator_levels(const std::vector<TriggerDef>& triggers, const Alg& a, const double* z,
                           std::vector<int32_t>& gv, const std::vector<double>* margin = nullptr) const;
    // register writes of the clocked blocks from the left limit z (all read before any write); Jz rows of the
    // registers Fr J[r] + Fu c J; each vector of vecs mapped the same way
    // rounding (a vector over the states, or null): raised to the arithmetic rounding bound of each register written,
    // (terms + 2) eps (|Fr| |r| + |Fu| |c| |z| + |f0|) (python: DiscreteNet.write)
    void write(const ClockedBlocks& clocked, std::vector<double>& z, Matrix* Jz,
               std::vector<std::vector<double>>& vecs, std::vector<double>* rounding = nullptr) const;
};

bool edge_active(int32_t code, int32_t old_v, int32_t new_v);
// level of a clock right after t (edges within eps of t reached); edges (t, bit, value) inside (t0, t1)
// (inclusive: [t0, t1))
int32_t clock_level(const ClockStream& c, double t, double eps);
void clock_edges(const ClockStream& c, double t0, double t1, double eps, bool inclusive,
                 std::vector<GateTiming::RawEdge>& out);

} // namespace pwlsim
