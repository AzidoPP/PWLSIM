#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"

namespace pwlsim {

// Unit of the pair arithmetic (hi, lo) of binary64 words: every pair operation is accurate to 8 u^2, u = 2^-53
// (Joldes, Muller, Popescu 2017: pair sum 3 u^2, pair product 5 u^2).  python: pwlsim.constants.PAIR_UNIT
inline constexpr double PAIR_UNIT = 0x1p-103;
// Unit of the extended arithmetic of the extended flow: the 113-bit significand of __float128; the Python backend's
// 40-digit decimals are finer, so one unit bounds the rounding of both.  python: pwlsim.constants.EXTENDED_UNIT
inline constexpr double EXTENDED_UNIT = 0x1p-112;

bool certified_solve(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                     Matrix& output, double& rcond);
void precise_step(const QMatrix& increment, QMatrix& states);
QMatrix precise_doubled(const QMatrix& increment);
QMatrix precise_gramian(const QMatrix& generator, const std::vector<qreal>& start, double duration);

// State rows of the generator (N x N, rows n.. zero) and the output rows from the exact resistor stamps (G and the
// network's two-sum low words G0_tail), solved in pair arithmetic, as hi + lo in qreal (exact); false for a
// configuration singular in that arithmetic.  python: pwlsim.precise.physical_rows
bool physical_rows(const CompiledNet& net, const ConfigKey& key, const NormCons& cons, const Matrix& G,
                   const Matrix& rhs, const std::vector<int32_t>& replaced, QMatrix& generator, QMatrix& output);
// E-form exponentials e^{M h 2^-l} - I, l = 0..L, of a generator in pair arithmetic (Taylor terms at level L, then
// doublings), rounded to binary64 (rows :n, unprojected); retained: the same in qreal, projected on the manifold.
// python: pwlsim.precise.physical_levels
std::vector<Matrix> physical_levels(const QMatrix& generator, int32_t n, double h, int32_t L, const ManifoldMap& map,
                                    std::vector<QMatrix>* retained);
// First-order relative error per base step of the binary64 tables (table: the projected base step, n x N) seen by
// the modes that survive a base step: sqrt(doublings + 2) eps h |P| |M| |P| in the state measure, P the slow spectral
// projector.  python: pwlsim.precise.structural_error
double structural_error(const CompiledNet& net, const Matrix& M, double h, const Matrix& table, int32_t doublings);
// Largest rate (1/s) at which a diode current reads capacitive states: the current guard of a conducting diode and
// the current an off diode of finite on-resistance carries at its turn-on.  python: pwlsim.precise.current_guard_rate
double current_guard_rate(const CompiledNet& net, const Matrix& Cev, const std::vector<int32_t>& ev_kind,
                          const std::vector<int32_t>& ev_el);
// Largest column of an error of a base-step table in energy coordinates.  python: pwlsim.precise.state_measure
double state_measure(const CompiledNet& net, const Matrix& error, const Matrix& table);

std::vector<Matrix> precise_levels(const QMatrix& generator, int32_t n, double h, int32_t L,
                                   const ManifoldMap& map, std::vector<QMatrix>* retained);

} // namespace pwlsim
