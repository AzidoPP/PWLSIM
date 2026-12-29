#pragma once

#include "pwlsim/blas_lapack.hpp"
#include "pwlsim/kernels.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pwlsim {

struct TriggerDef {
    std::string name;
    std::vector<double> coef; // length n_out
    double cnst = 0.0;
    int32_t direction = 0;    // 0: both, +1: positive, -1: negative
    int32_t gate = 0;
    int32_t value = 0;
    double delay = 0.0;

    bool operator==(const TriggerDef&) const = default;
};

struct KGroup {
    std::string name;
    std::vector<int32_t> x_indices;
    Matrix Lm;
    std::vector<double> lam; // ascending eigenvalues of Lm
    Matrix Q;                // eigenvectors (Lm = Q * diag(lam) * Q^T)
};

struct CQElement {
    std::string name;
    int32_t x_idx = -1;
    int32_t row = -1;
    std::vector<double> v; // breakpoints, len K
    std::vector<double> q; // breakpoints, len K
    std::vector<double> C; // slopes d q / d v, len K - 1

    int32_t segment(double qq, int32_t prev = -1, double tol = 0.0) const;
    double energy(double qq) const;
};

// circuit graph for the structural conserved quantities of an orbit (built by src/pwlsim/conserved.py,
// conservation_graph; set by pwl_engine_set_conservation_graph).  Nodes 0..ground-1 are net.nodes, ground = their count.
struct ConservationGraph {
    bool valid = false;
    int32_t ground = 0;
    std::vector<std::string> nodes;
    // charge rule: elements that carry current; sw = switching index (key position) or -1 (always), mask bit s:
    // conductive in state s
    std::vector<int32_t> ce_a, ce_b, ce_sw, ce_mask;
    // capacitor plate charges: +coef x[state] on a, -coef x[state] on b
    std::vector<int32_t> cap_a, cap_b, cap_x;
    std::vector<double> cap_coef;
    // flux rule: inductors (always) and shorts (mask bit s: zero resistance in state s); flux row of an inductor:
    // (state, coef) pairs fe_lx / fe_lc [fe_ofs[k], fe_ofs[k + 1])
    std::vector<int32_t> fe_a, fe_b, fe_sw, fe_mask, fe_ofs, fe_lx;
    std::vector<double> fe_lc;
    std::vector<std::string> fe_name;
    // circulating registers (DiscreteNet.circulating, src/pwlsim/discrete.py): held as conserved quantities
    std::vector<int32_t> reg_x;
    std::vector<std::string> reg_name;
};

// a mode block of the compiled network (segments.SegmentBlock in Python; set by pwl_engine_set_mode_blocks): its mode is
// the key position moff() + its index
struct ModeBlock {
    std::string name;
    int32_t kind = 0;          // 0 clamped integrator, 1 rate limiter
    int32_t x = -1;            // its state (kind 4)
    double p[3] = {0.0, 0.0, 0.0};   // clamp: gain, lower, upper; rate: rise, fall, 0
    std::vector<double> coef;  // its input over the outputs (n_out)
    double cnst = 0.0;         // the input's constant
};

struct DiagElement {
    // kind: 0=V, 1=I, 2=R, 3=C, 4=CQ, 5=L, 6=SW, 7=D, 8=XF, 9=K
    std::string name;
    int32_t kind = 0;
    std::string n1;
    std::string n2;
    double val = 0.0;
    double ron = 0.0;
    double roff = 0.0;
    double vf = 0.0;
    int32_t swl_idx = -1;
    int32_t br_idx = -1;
    std::vector<int32_t> xf_br;
};

struct ElementVIPair {
    std::string el_name;
    int32_t v_row = -1;
    int32_t i_row = -1;
};

struct CompiledNet {
    int32_t version = 0;
    int32_t nn = 0;
    int32_t nb = 0;
    int32_t dim = 0;
    int32_t n = 0;
    int32_t m = 0;
    int32_t ic = 0;
    int32_t N = 0;
    int32_t nsw = 0;
    int32_t nd = 0;
    int32_t ncq = 0;
    int32_t n_out = 0;

    // Post-hook MNA matrices
    Matrix G0;   // dim x dim
    Matrix G0_tail;  // resistor stamp residuals, empty when all entries are exact
    Matrix Sx0;  // dim x n
    Matrix Su0;  // dim x m
    std::vector<uint8_t> rowV0; // dim
    std::vector<uint8_t> colV;  // dim

    // Switching elements (SW then D), count ns = nsw + nd
    std::vector<int32_t> sw_rows; // ns
    Matrix sw_tpl;                // (ns * 2) x dim (idx = (el * 2 + st) * dim)
    std::vector<double> sw_rhs;   // ns * 2
    std::vector<uint8_t> sw_rowV; // ns * 2
    std::vector<double> sw_def;   // ns * 2
    std::vector<int32_t> sw_gate; // nsw
    std::vector<int32_t> swl_vrow;// ns
    std::vector<int32_t> swl_irow;// ns
    std::vector<std::string> sw_names;
    std::vector<std::string> d_names;
    std::vector<std::string> gate_names;

    // Diode metadata (nd)
    std::vector<double> d_tau;
    std::vector<double> d_vf;
    std::vector<double> d_ron;
    std::vector<double> d_roff;
    std::vector<int32_t> d_xq; // -1 if no tau
    std::vector<uint8_t> d_ni; // near-ideal (0 < ron < inf)
    std::vector<int32_t> d_br;

    // CQ metadata
    std::vector<CQElement> cq_els;

    // mode blocks: key positions moff() .. key_len() - 1
    std::vector<ModeBlock> seg;
    int32_t nmode() const noexcept { return static_cast<int32_t>(seg.size()); }
    int32_t moff() const noexcept { return nsw + nd + ncq; }
    int32_t key_len() const noexcept { return nsw + nd + ncq + nmode(); }

    // Derivatives & Outputs
    Matrix Dsel; // n x dim
    Matrix Ddir; // n x N
    Matrix Ysel; // n_out x dim
    Matrix Ydir; // n_out x N

    // Storage metadata (n)
    // x_kind_code: 0=C, 1=CQ, 2=L, 3=Dq, 4=B (block state, appended after the physical states), 5=H (held register of
    // a sampled block, after the block states), 6=G (generator state of a time-varying source, after the register
    // states; x_param = scale class 0 V / 1 I / 2 signal)
    std::vector<int32_t> x_kind_code;
    bool active_elements = false;  // core controlled sources or blocks: the instantaneous solver checks non-uniqueness
    int32_t n_phys = 0;            // number of physical states (kinds 0..3) = index of the first block / generator state
    std::vector<double> x_param;   // C val, L val, or D tau
    std::vector<int32_t> x_cq_idx; // index in cq_els or -1
    std::vector<int32_t> x_lgroup; // index in kgroups or -1
    std::vector<KGroup> kgroups;
    std::vector<double> w_diag;    // n
    double L_min = 0.0;
    double C_max = 0.0;
    std::vector<double> x0_default;

    // Names & diagnostics
    std::vector<std::string> x_names;
    std::vector<std::string> x_el_names;
    std::vector<double> u0;         // default source vector (m), u0[ic] = 1.0
    std::vector<uint8_t> u_is_V;    // length m
    std::vector<uint8_t> u_is_I;    // length m
    std::vector<std::string> out_names;
    std::unordered_map<std::string, int32_t> out_index;
    std::vector<std::string> nodes;
    std::vector<std::string> row_owner_kind;
    std::vector<std::string> row_owner_name;
    std::vector<std::string> col_owner_kind;
    std::vector<std::string> col_owner_name;
    std::vector<DiagElement> diag_elements;
    ConservationGraph cgraph;     // structural conserved quantities

    // Layer 4 derived tables (populated by finalize_derived)
    std::vector<ElementVIPair> el_vi_pairs;
    std::vector<int32_t> storage_out_row;
    std::vector<double> storage_mass;
    std::vector<std::string> swl_names;
    std::vector<int32_t> d_q_out_row;

    uint64_t g_fingerprint = 0;

    void finalize_derived();
    std::vector<uint8_t> row_types(const ConfigKey& key) const;
    std::string describe_key(const ConfigKey& key) const;

    void metric(const ConfigKey& key, Matrix& Wi, Matrix& Wih, Matrix& Wh) const;
    void compute_g_fingerprint();
};

// whether the configurations of the one are those of the other: the same elements and stamps (result_io.cpp)
bool same_network(const CompiledNet& one, const CompiledNet& other);

struct ReduceBlock {
    int32_t kind = 0; // 0=loop, 1=cut, 2=mixed
    std::vector<int32_t> ri;
    Matrix Yb, low;  // the left null basis on the rows ri and its low words
    Matrix Y;  // dim x k
    Matrix Vn; // dim x k
    std::vector<int32_t> dropped;   // positions in ri of the redundant rows
};

struct ReduceStruct {
    std::vector<ReduceBlock> blocks;
    size_t nbytes() const;
};

struct FactorEntry {
    LUFactor lu;
    ReduceStruct red;
    bool has_lu = false;
    bool has_red = false;
    size_t lu_bytes = 0;
    size_t struct_bytes = 0;
};

struct RawCons {
    bool valid = false;
    Matrix Cx; // k x n
    Matrix Cu; // k x m
    std::vector<int32_t> kinds; // 0=loop, 1=cut, 2=mixed
    std::vector<int32_t> replaced;
};

struct NormCons {
    bool valid = false;
    Matrix x; // r x n
    Matrix u; // r x m
    Matrix P; // n x r: the correction of the least energy, that of a real jump
    std::vector<int32_t> kinds;
    std::vector<std::vector<std::string>> names;
    bool any() const noexcept { return valid && x.rows > 0; }
    size_t nbytes() const;
};

[[noreturn]] void diagnose_singular(const CompiledNet& net, const Matrix& G,
                                    const ConfigKey& key, bool scaled = false);

ReduceStruct compute_reduce_struct(const CompiledNet& net, const Matrix& G, const ConfigKey& key);

void reduce_configuration(const CompiledNet& net, const Matrix& G, const Matrix& rhs,
                          const ConfigKey& key, const ReduceStruct& rstruct,
                          Matrix& G_out, Matrix& rhs_out, RawCons& cons_out);

NormCons normalize_constraints(const CompiledNet& net, const ConfigKey& key, const RawCons& cons);

// the currents and the voltages less the forward voltages of the diodes, from the output rows Y, with their absolute values
void diode_rows(const CompiledNet& net, const Matrix& Y, Matrix& Ydi, Matrix& Ydv, Matrix& Ydi_abs, Matrix& Ydv_abs);

void state_space_rows(const CompiledNet& net, const ConfigKey& key,
                      const Matrix& W, const Matrix& Wvf,
                      const NormCons& cons,
                      Matrix& M_out, Matrix& Y_out,
                      Matrix& Ydi_out, Matrix& Ydv_out,
                      Matrix& Ydi_abs_out, Matrix& Ydv_abs_out,
                      std::vector<double>& d_sens_out, std::vector<double>* d_self_out = nullptr,
                      Matrix* seg_u_out = nullptr);

void impulse_charges(const CompiledNet& net, const ConfigKey& key, const double* x_before, const double* x_after,
                     std::vector<std::pair<int32_t, double>>& out);

void impulse_fluxes(const CompiledNet& net, const ConfigKey& key, const double* x_before, const double* x_after,
                    std::vector<std::pair<int32_t, double>>& out);

double threshold_jump_loss(const CompiledNet& net, const ConfigKey& key,
                           const double* x_before, const double* x_after,
                           std::vector<std::pair<std::string, double>>* dq_out = nullptr);

} // namespace pwlsim
