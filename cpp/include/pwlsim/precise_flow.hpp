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
std::vector<Matrix> precise_levels(const QMatrix& generator, int32_t n, double h, int32_t L,
                                   const ManifoldMap& map, std::vector<QMatrix>* retained);

} // namespace pwlsim
