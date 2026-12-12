#pragma once

#include "pwlsim/kernels.hpp"
#include "pwlsim/mna.hpp"

namespace pwlsim {

bool certified_solve(const CompiledNet& net, const ConfigKey& key, const Matrix& G, const Matrix& rhs,
                     Matrix& output, double& rcond);
void precise_step(const QMatrix& increment, QMatrix& states);
QMatrix precise_doubled(const QMatrix& increment);
QMatrix precise_gramian(const QMatrix& generator, const std::vector<qreal>& start, double duration);

QMatrix precise_generator(const CompiledNet& net, const ConfigKey& key, const NormCons& cons,
                          const Matrix& G, const Matrix& rhs, const std::vector<int32_t>& replaced,
                          QMatrix& output);
// Largest rate (1/s) at which the current guard of a conducting diode reads capacitive states.
double current_guard_rate(const CompiledNet& net, const Matrix& Cev, const std::vector<int32_t>& ev_kind);
// Error of the binary64 base-step table (E = e^{M h} - I, projected) against a reference from the exact resistor
// stamps and split products, in energy coordinates (pwlsim.precise.double_table_error).
double reference_table_error(const CompiledNet& net, const ConfigKey& key, const NormCons& cons, const Matrix& G,
                             const Matrix& rhs, const std::vector<int32_t>& replaced, double h, const Matrix& table,
                             const ManifoldMap& map);
// Unit of the extended arithmetic of the precise flow (bounds both backends' arithmetic).
inline constexpr double EXTENDED_UNIT = 0x1p-112;

std::vector<Matrix> precise_levels(const QMatrix& generator, int32_t n, double h, int32_t L,
                                   const ManifoldMap& map, std::vector<QMatrix>* retained);

} // namespace pwlsim
