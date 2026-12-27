#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/pair.hpp"

#include <map>
#include <memory>
#include <mutex>

namespace pwlsim {

struct Alg;
struct Dyn;

bool certified_solve(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                     Matrix& output, double& rcond);
// The matrix G of a configuration with the low words of its stamp sums (net.G0_tail; zero in the rows of the switches,
// which hold no sum).  python: pwlsim.precise.exact_stamps
PairMatrix exact_stamps(const CompiledNet& net, const Matrix& G);
// Bases (one vector per column) of the left null space Y^T A = 0 and the right one A V = 0 of a singular square pair
// matrix, and a generalized inverse X (w = X b solves A w = b wherever that has a solution, the free unknowns zero), by
// Gauss-Jordan elimination with complete pivoting on [A | I] and a running error bound from `uncertainty`, the bound of the
// error of every entry of A: an entry within its bound is zero.  The last pivot is not taken.  python:
// pwlsim.precise.null_spaces, the same operations in the same order
void null_spaces(const PairMatrix& a, const Matrix& uncertainty, PairMatrix& Y, PairMatrix& V, Matrix& X);
// The basis of the same space that is the identity on the given rows, as many as it has vectors (python:
// pwlsim.precise.echelon)
PairMatrix echelon(const PairMatrix& basis, const std::vector<int32_t>& rows);
// z[:n] += E z for a pair table E (n x N) and a pair state
void pair_step(const PairOperator& e, PairState& z);
// (I + E)^2 - I = 2 E + E[:, :n] E of a pair table (the table of twice its step)
PairMatrix pair_doubled(const PairMatrix& e);
// Componentwise bound of the pair arithmetic's spread over a state z (N values): every energy-weighted state carries a
// few units of PAIR_UNIT of the largest energy-coordinate component sqrt(w_k) |z_k| over its own sqrt(w_i) (the step
// tables mix the components; unit and scale invariant), inputs and states without an energy weight their own |z_i|
// (python: precise.PreciseFlow.envelope)
void pair_envelope(const CompiledNet& net, const double* z, double* out);
// the same with the roots of the energy weights given (energy_roots: sqrt(w_k), 0 for a state without a weight)
void pair_envelope(const std::vector<double>& roots, int32_t n, int32_t N, const double* z, double* out);
std::vector<double> energy_roots(const CompiledNet& net);
// The map x -> x - P (K z) onto the constraints K z = 0 of a configuration, K P = I, as pairs (no constraints: empty).  Rows
// rounded to binary64 leave eps of the other currents of a cut-set in a blocked winding, and that times 1e9 ohm is a voltage
struct PairManifold {
    PairMatrix P, K;                                    // n x k, k x N
    bool valid() const noexcept { return K.rows() > 0; }
    size_t nbytes() const { return 2 * (P.hi.nbytes() + K.hi.nbytes()); }
};
// K of the constraints: y^T (Sx x + Su u) with the null vectors y as pairs (python: precise.constraint_rows)
PairMatrix constraint_rows(const ReduceStruct& reduction, const Matrix& rhs);
// the map along the directions (n x k), which P spans (python: precise.exact_manifold)
PairManifold exact_manifold(const PairMatrix& rows, const Matrix& directions);
// z[:n] -= P (K z): a pair state onto the constraints of a map (no change without one)
void pair_project(const PairManifold& map, PairState& z);
// the table of a step between projections, Pi (I + E) Pi - I, of a pair table (no change without a map)
PairMatrix pair_projected_table(const PairMatrix& e, const PairManifold& map);
// The pair state after `steps` base steps and the dyadic path from a binary64 state z on the pair tables of d (the
// state at a crossing of binary64 stepping on them, the fast modes the binary64 rounding excited decayed on the pair
// trajectory; python: PreciseFlow.replay)
PairState pair_replay(const Dyn& d, const double* z, int64_t steps, const std::vector<int32_t>& path);
// Taylor terms T_k = (M w)^k z / k!, k = 0 .. count, of a pair generator (state rows n of M), so that the state at
// u w is sum_k T_k u^k
std::vector<PairState> pair_series(const PairOperator& M, int32_t n, double width, const PairState& z, int32_t count);
// sum_k T_k u^k for a binary64 u
PairState pair_combine(const std::vector<PairState>& terms, double u);
// The pair kernels on given inputs (c_api pwl_test_pair_kernel: matmul, solve, levels, rows times a vector, series
// and combine, step, null spaces), for the comparison of the two backends' pair operations
void pair_kernel_test(int32_t op, const int32_t* dims, const double* in, double* out);
// a[:rows, :inner] @ b in pair arithmetic: every entry pair_dot of a row of a and a column of b (python:
// precise.pair_matmul, the same operations in the same order); _into reuses the storage of r (not a or b)
PairMatrix pair_matmul(const PairMatrix& a, const PairMatrix& b, int32_t rows, int32_t inner);
void pair_matmul_into(const PairMatrix& a, const PairMatrix& b, int32_t rows, int32_t inner, PairMatrix& r);
// The record's moments of a piece on the pair trajectory z' = M z, z(0) = start (M the N x N generator from the exact
// stamps): the mean of z over [0, duration] and the mean of z z^T (python: precise.pair_mean / precise.pair_gramian,
// the same operations in the same order)
PairState pair_mean(const PairMatrix& M, const PairState& start, double duration);
PairMatrix pair_gramian(const PairMatrix& M, const PairState& start, double duration);
// The mean of e^{-j w s} z(s) at K angular frequencies w: N x 2 K, the real parts and then the imaginary parts (python:
// precise.pair_transform)
PairMatrix pair_transform(const PairMatrix& M, const PairState& start, double duration, const std::vector<double>& frequencies);
// State rows of the generator (N x N, rows n.. zero) and the output rows from the exact resistor stamps (G and the
// network's two-sum low words G0_tail), solved in pair arithmetic; false for a configuration singular in that
// arithmetic.  reduction: the blocks of the index reduction (null: a regular configuration), whose redundant equations are
// replaced by the rates of the constraints as pairs (python: precise.physical_equations).  python:
// pwlsim.precise.physical_rows
bool physical_rows(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                   const ReduceStruct* reduction, PairMatrix& generator, PairMatrix& output);
// event-time tolerances over which a transient passes, and the states it is extrapolated back from (python: precise.PASSAGE,
// PASSAGE_ORDER)
constexpr double PASSAGE = 8.0;
constexpr int32_t PASSAGE_ORDER = 4;
// A configuration behind its transients that are over within the time resolution, at the same time (python: precise.Passage)
struct Passage {
    PairOperator held;                                  // n x N: what the transients hold of a state
    std::shared_ptr<const PairOperator> generator;      // of the slow motion (N x N), and its output rows
    std::shared_ptr<const PairMatrix> output;
    std::shared_ptr<const Alg> slow;                    // its generator and diode rows in binary64 (those that pair_verdicts reads)
    size_t nbytes() const;
    // the pair state z with this share of its transients passed
    PairState behind(const PairState& z, double share) const;
};
std::shared_ptr<const Passage> make_passage(const CompiledNet& net, const Alg& a, const PairMatrix& generator,
                                            const PairMatrix& output, double tolerance);
// E-form exponentials e^{M h 2^-l} - I, l = 0..top, of a pair generator in pair arithmetic (Taylor terms at level
// top, then doublings), state rows n x N, unprojected.  python: pwlsim.precise.physical_levels
std::vector<PairMatrix> physical_levels(const PairMatrix& generator, int32_t n, double h, int32_t top);
// First-order relative error per base step of the binary64 tables (table: the projected base step, n x N) seen by
// the modes that survive a base step: sqrt(doublings + 2) eps h |P| |M| |P| in the state measure, P the slow spectral
// projector.  python: pwlsim.precise.structural_error
// The slow subspaces of one configuration's generator met so far (one ordered real Schur form per selection): the
// eigenvalue moduli of the first Schur form, and per number k of eigenvalues within the slow limit the bound
// |P| |M| |P| (state rows) of that selection.  The selections are nested in the step (the limit falls as the step
// grows), so the count of moduli within a limit names the selection; a step whose count is stored takes its bound.
struct SlowBounds {
    std::mutex mtx;
    std::vector<double> moduli;              // empty until the first Schur form
    std::map<int32_t, Matrix> bound;         // k -> n x N
    std::map<int32_t, bool> failed;          // k -> the ordered Schur form or the Sylvester solve failed
    size_t nbytes() const;
};
double structural_error(const CompiledNet& net, const Matrix& M, double h, const Matrix& table, int32_t doublings,
                        SlowBounds* cache = nullptr);
// Largest rate (1/s) at which a diode's guard reads the states of the other kind: the current of a conducting diode, and the
// current an off diode of finite on-resistance carries at its turn-on, capacitive states; the voltage of an off diode
// inductive states.  python: pwlsim.precise.guard_rate
double guard_rate(const CompiledNet& net, const Matrix& Cev, const std::vector<int32_t>& ev_kind,
                          const std::vector<int32_t>& ev_el);
// Largest column of an error of a base-step table in energy coordinates.  python: pwlsim.precise.state_measure
double state_measure(const CompiledNet& net, const Matrix& error, const Matrix& table);

} // namespace pwlsim
