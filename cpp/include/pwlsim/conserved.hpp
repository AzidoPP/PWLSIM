#pragma once
// The quantities that a periodic orbit conserves (charges of isolated node groups, fluxes of loops of inductors, circulating
// registers), what the Newton steps of a solve hold of them, and the residual that is left beside them
#include "pwlsim/config.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

// the quantity c x of the n states
struct Conserved {
    std::string label;
    std::vector<double> c;
};

// What the Newton step from a state x holds: C (x + dx) = C x + g
struct HeldRows {
    Matrix C{};                                    // p x n
    std::vector<double> g{};                       // p: the distance to the value held
    std::map<std::string, double> values{};        // the quantities conserved and their values
};

// The conserved quantities of one solve: those of every configuration, at their value in the user's state, and those of the
// configurations of a settled switching pattern, at the value of the iterate
class HeldQuantities {
public:
    // mirror: the half-wave map S, of which only the quantities that it keeps are held (null: none)
    HeldQuantities(const CompiledNet& net, std::vector<double> user, const Matrix* mirror = nullptr);

    // held at the state x; pattern: the configurations of the settled pattern (null: only what every configuration conserves)
    HeldRows rows(const std::vector<double>& x, const std::vector<ConfigKey>* pattern);

private:
    std::vector<Conserved> kept(std::vector<Conserved> all) const;
    const std::vector<Conserved>& along(const std::vector<ConfigKey>& pattern);

    const ConservationGraph& graph_;
    const std::vector<double> user_;
    const Matrix* mirror_;
    const std::vector<Conserved> structural_;
    std::map<std::vector<std::vector<int32_t>>, std::vector<Conserved>> along_;   // by the configurations, sorted, each once
};

// F / sc in two parts: along the directions that no Newton step can change (each held row C_k sc, normalised, without its part
// in the span of the scaled constraint normals of the start configuration, orthonormalised) and the rest; distance: the largest
// |g_k| / |C_k sc|.  An unknown with sc_i = 0 enters with 0
struct HeldProjection {
    std::vector<double> rest, along;               // along: empty without held quantities
    double distance = 0.0;
};
HeldProjection held_projection(ConfigurationCache& cache, const ConfigKey& start, const std::vector<double>& F,
                               const std::vector<double>& sc, const HeldRows& held);

// (r, r_held): the largest entry of the rest or, if larger, the distance; the largest entry along the held directions
std::pair<double, double> held_residual(ConfigurationCache& cache, const ConfigKey& start, const std::vector<double>& F,
                                        const std::vector<double>& sc, const HeldRows& held);

// the factor of the rounding scale above which a held quantity counts as not conserved, and a drift as one
inline constexpr double HELD_ROUNDING_FACTOR = 30.0;

// The part of the residual that r leaves out must be rounding, r_held <= max(tol, HELD_ROUNDING_FACTOR x eps |lambda|max T of the
// solution's period map, span); else a held quantity is not conserved by the orbit and the converged state would not be periodic:
// ConvergenceError
void check_conserved_residual(double r_held, double span, double tol, const HeldRows& held, const char* what);

// Js, scaled by s, restricted to the invariant subspace C v = 0 of the held quantities: Q (N x (N - p)) an orthonormal basis of
// the null space of C diag(s), returns Q^T Js Q
Matrix deflate_held(const Matrix& Js, const Matrix& C, const std::vector<double>& s, Matrix& Q);

} // namespace pwlsim
