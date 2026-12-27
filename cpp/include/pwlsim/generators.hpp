#pragma once

// Time-varying independent sources as exact generator states (state kind 6, appended after the block
// states).  A generator is a group of states w with w' = S w, S block diagonal: Jordan chains ('J', lambda, L) and
// damped rotations ('R', alpha, omega).  Its schedule re-anchors w from the closed form at the knots; the event
// stream of a run is the merged knot instants of all generators.  python: src/pwlsim/waveforms.py (same algorithm,
// same uploaded data: GenSpec.anchor / next_event, SourceGroup, _SourceCursor).

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace pwlsim {

struct GenBlock {
    int32_t type = 0;     // 0 = Jordan chain (p1 = lambda, len), 1 = rotation (p1 = alpha, p2 = omega, len 2)
    int32_t len = 1;
    double p1 = 0.0;
    double p2 = 0.0;
};

struct SourceGenerator {
    int32_t offset = 0;                // first state index in x
    int32_t dim = 0;
    int32_t mode = 0;                  // 0 one-shot (absolute knots), 1 periodic by period P, 2 periodic by frequency f
    double td = 0.0;
    double P = 0.0;
    double f = 0.0;
    bool held = false;                 // a held generator: states 0, no events (its value is in the source's u column)
    bool act_jump = false;             // periodic: the first knot after the delay is a jump
    std::vector<GenBlock> blocks;
    std::vector<double> knots;         // K
    std::vector<uint8_t> jump;         // K
    std::vector<double> vecs;          // K * dim
    std::vector<double> before;        // dim

    bool periodic() const noexcept { return mode != 0; }
    // e^{S h} v (closed form) into w
    void propagate(const double* v, double h, double* w) const;
    // right limit of the closed form at t (a knot within tol after t counts as reached)
    void anchor(double t, double tol, double* w) const;
    // left limit of the closed form at t: the piece before a knot in [t - width, t + tol] (a knot before t - width belongs
    // to the run that ended at t); before a positive delay a periodic law holds its value, one that starts at t = 0 or
    // earlier continues periodically
    void left(double t, double tol, double width, double* w) const;
    // the first knot instant > t + tol (inf if none) and its jump flag
    double next_event(double t, double tol, bool& jump_out) const;

private:
    void local(double t, int64_t& j, double& r) const;
};

struct SourceSet {
    std::vector<SourceGenerator> gens;
    // (scale classes of the generator states travel in CompiledNet::x_param: 0 V, 1 I, 2 signal)
    bool any_active() const noexcept {
        for (const auto& g : gens) if (!g.held) return true;
        return false;
    }
    void anchor_into(double* z, double t, double tol) const;
    void left_into(double* z, double t, double tol, double width) const;
};

// per-run cursor over the merged event stream
struct SourceCursor {
    const SourceSet* set = nullptr;
    double tol = 0.0;
    std::vector<double> next_t;        // per generator (inf for held / exhausted)
    std::vector<uint8_t> next_jump;

    void start(const SourceSet& s, double t0, double tol_t);
    // the knots at the start t of the run, up to width before it (SourceGenerator::left), are ahead too: those of the generators
    // whose states differ between the left and the right limit there
    void reopen(double t, double width, const double* left, const double* right);
    double next_time() const noexcept;
    // anchor every generator whose event is due at t (within tol) into z; returns whether any is a jump
    bool apply(double t, double* z);
    // whether an event due at t (within tol), not before `since`, is a jump (a value step or a corner), not a pure re-anchor
    bool jump_due(double t, double since = -std::numeric_limits<double>::infinity()) const noexcept;
};

} // namespace pwlsim
