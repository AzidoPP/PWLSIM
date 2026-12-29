#pragma once

// Mode blocks (clamped integrator, rate limiter): the rows of a configuration's modes, their guards, the departures of
// the instantaneous solver and the anchors of a run.  The module docstring of src/pwlsim/segments.py, which builds the
// network of the elements, states the rules, their order and their constants.

#include "pwlsim/config.hpp"
#include "pwlsim/mna.hpp"
#include "pwlsim/types.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

constexpr int32_t MODE_CLAMP = 0;
constexpr int32_t MODE_RATE = 1;
constexpr double SEGMENT_POSITION_RTOL = 1e-12;   // (tol) at a limit of a clamped integrator or a breakpoint of a CQ within this
                                                  // distance, relative to the largest of the state and the limits
constexpr double TRACKING_LOOP_RCOND = 1e-13;   // (tol) the tracking set's input equations are singular below this

// the mode of a clamped integrator from its state (held at a limit, else free)
int32_t clamp_mode(const ModeBlock& sb, double x);

// The state equation x' = selector w + direct z of configuration key over the unknowns w of the network: the network's rows with
// those of the held integrators zero, the constant rates of the slewing rate limiters and the current of every conducting diode in
// the row of its stored charge.  The row of a tracking rate limiter is not used (tracking_rows)
struct FlowRows {
    Matrix selector;   // n x dim
    Matrix direct;     // n x N
};
FlowRows flow_rows(const CompiledNet& net, const ConfigKey& key);

// state indices of the rate limiters tracking in configuration key
std::vector<int32_t> tracking_states(const CompiledNet& net, const ConfigKey& key);

// the mode blocks' inputs u = U z of a configuration with output rows Y (nmode x N)
void mode_input_rows(const CompiledNet& net, const Matrix& Y, Matrix& U);

// the rows x_T' = u_T' of the tracking rate limiters, in place in AB (n x N)
void tracking_rows(const CompiledNet& net, const ConfigKey& key, Matrix& AB, const Matrix& U);

struct ModeGuard {
    std::vector<double> row;
    int32_t kind = 0;
    int32_t el = 0;
    int32_t sign = 0;
};

// the guard rows of the mode blocks in configuration key (M_top: n x N)
void mode_guard_rows(const CompiledNet& net, const ConfigKey& key, const Matrix& M_top, const Matrix& U,
                     std::vector<ModeGuard>& out);

// the mode an event id of a mode guard names
int32_t mode_target(const EventId& e) noexcept;

// the sign of the first derivative of the guard `row` along the flow of configuration a at z that stands above its rounding
// (4 N eps sum |c||z|); 0: none does
int32_t resolved_slope(const Alg& a, const double* row, const double* z);

// (block index, mode) of the mode blocks that leave their mode in configuration a at z
void mode_departures(const CompiledNet& net, const Alg& a, const double* z, double time_tol,
                     std::vector<std::pair<int32_t, int32_t>>& out);

// the held values of configuration a's modes on z (and the Jacobian rows, Jz may be null); whether a state moved
bool anchor_modes(const CompiledNet& net, const Alg& a, std::vector<double>& z, Matrix* Jz);

// 'name:mode' of the mode blocks of a key, comma separated (describe_key)
std::string mode_names(const CompiledNet& net, const ConfigKey& key);

} // namespace pwlsim
