#pragma once

// The decay tiers of a configuration and the coarser grid of base steps they let an interval step on (docs/reference.md,
// "Interval grid").
#include "pwlsim/types.hpp"

#include <cstdint>
#include <vector>

namespace pwlsim {

struct Alg;
struct CacheOptions;
struct CompiledNet;
struct Dyn;

// A cluster of m eigenvalues: its part of the state's deviation from the constant-input equilibrium w = l z (l the left map
// refined once from its compensated residual), its part in guard i at time t bounded by gain_i |w|_2 e^{-rate t}
// sum_{q<m} (nu t)^q / q!
struct DecayTier {
    double rate = 0.0;               // sigma = -max Re lambda over the cluster > 0
    double nu = 0.0;                 // ||N||_F of the cluster's triangular block (0 for m = 1)
    double wx = 0.0, wu = 0.0;       // the refined left map's error dW over D^-1 x, and through Tr^-1 over D^-1 B u:
                                     // the error of l z is at most rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 + uerr |u|
    Matrix re, im;                   // m x N: real and imaginary part of l
    std::vector<double> labs;        // N: the column 2-norms of l
    std::vector<double> uerr;        // N - n: the input coefficients' error per input column (|u| weights)
    std::vector<double> gain;        // n_ev: 2 (|Q1^T D c_i|_2 + accuracy |D c_i|_2)
    int32_t stride = 0;              // the grid of 2^stride base steps once this tier and those before it have decayed (0: none)
    double stride_error = 0.0;       // the table error per step of that grid (Dyn::error less the rounding)
};

// The clusters of the oscillatory modes that limit a configuration's base step (invariant subspaces of the complex Schur form
// of the balanced state matrix, separated from the rest of the spectrum), fastest first.  Empty for a configuration that is not
// stepped in binary64 or whose fastest cluster does not decay or is not separated
struct StepTiers {
    std::vector<DecayTier> tiers;
    double rounding = 0.0;           // the rounding of the products l z (componentwise)
    std::vector<double> dinv;        // n: D^-1 of the balancing
};

// the tiers of configuration a on its propagator base
StepTiers build_step_tiers(const CompiledNet& net, const Alg& a, const Dyn& base, const CacheOptions& settings);

// The cost of a configuration's decay tiers in base steps of its interval (n states, N columns, nev guards).  An interval no
// longer than that does not consider a coarser grid: even a coarse grid from its start saves fewer steps
double tier_cost_steps(int32_t n, int32_t N, int32_t nev);

// The grid of an interval: the base grid up to the time `start`, then the grid of 2^level base steps (Dyn::stride, with the table
// error `error`); level 0: the base grid throughout
struct GridChoice {
    double start = 0.0;
    int32_t level = 0;
    double error = 0.0;
};
// ... of length D from state z in configuration a (tolerance: the guards' event tolerances at z, GuardReading).  The tiers count
// as decayed from the time each one's part in every guard is below its share of MODE_CONTENT_MARGIN times that guard's event
// tolerance at z.  The grid that needs the fewest steps is taken (a later start costs one dyadic start scan, L levels)
GridChoice choose_stride(const StepTiers& t, const Alg& a, const Dyn& base, const double* z, const double* tolerance, double D);

} // namespace pwlsim
