#pragma once
// The stability of a periodic orbit: the multipliers of its monodromy, and the border test.  On one side of a border of the
// return map a start near the orbit takes another switching pattern than on the other; the map of an orbit on a border has a
// one-sided monodromy per side
#include "pwlsim/conserved.hpp"
#include "pwlsim/integrate.hpp"

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pwlsim {

// info['floquet']
struct Floquet {
    struct Side {
        int32_t side = 0;             // +1 or -1
        std::string stability;        // of its monodromy; 'inadmissible': no run starts there, 'undetermined': no derivative
        double mu_max = 0.0;
        std::vector<double> mu_top;
        bool singular = false;        // the derivative grows without bound towards the border
    };
    double mu_max = 0.0;              // the largest modulus of a multiplier
    std::string stability;            // 'stable' / 'neutral' / 'unstable', 'grazing': on a border whose sides do not agree
    std::vector<double> mu_top;       // the four largest moduli
    double bound = 0.0;               // of the rounding of the monodromy
    int32_t held = 0;                 // multipliers of held conserved quantities left out (1 by construction)
    std::vector<Side> sides;          // of an orbit on a border
    double probe = 0.0;               // its probe distance
    std::optional<Matrix> growing;    // ... and the monodromy of the side with the largest multiplier
};

// whether an orbit of this class is a result of a solve that asks for a stable one
bool orbit_acceptable(const Floquet& f);

// the discrete outcome of a map: the configurations in the order visited, configuration, gates and pending actions at its end
struct MapSignature {
    std::vector<ConfigKey> pattern;
    ConfigKey key;
    std::vector<int32_t> gates;
    std::vector<std::pair<int32_t, int32_t>> pending;
    bool operator==(const MapSignature&) const = default;
};

// the map of a start beside the orbit
struct MapProbe {
    bool ok = false;                              // its run raised no engine error
    MapSignature signature{};
    std::optional<Matrix> J{};                    // where asked for and defined
    std::optional<std::vector<double>> image{};   // where defined
};

// A converged orbit as the border test reads it.  The unknowns x are the states and the pending times
struct ConvergedOrbit {
    ConfigurationCache& cache;
    const ConfigKey& key;                         // the configuration it starts in
    const std::vector<double>& x;
    const std::vector<double>& z;                 // a state [x; u] of its run
    const std::vector<double>& sc;                // the scales of the unknowns
    const Matrix& J;                              // the monodromy ...
    bool exact;                                   // ... of the run, not from differences
    bool nonsmooth;                               // simultaneous transitions whose orders disagree
    MapSignature signature;
    const HeldRows* held;                         // null: none
    bool half_wave;                               // the map is that of half a period
    int32_t products;                             // step matrices in a period
    double tol;                                   // of the solve
    double time_tolerance;                        // of the runs
    std::vector<EventId> surface;                 // the guards of the section that the map starts on
    const std::vector<BorderEntry>* record;       // of the run (null: none)
    std::function<MapProbe(const std::vector<double>&, bool)> probe;      // of a start, with the sensitivity
};

// The class of the orbit.  Probed are the borders that its record shows within reach, without a record a fixed direction.
// candidates, screened: the borders of the record and those that no probe can reach are added to them
Floquet orbit_stability(const ConvergedOrbit& orbit, int64_t& candidates, int64_t& screened);

} // namespace pwlsim
