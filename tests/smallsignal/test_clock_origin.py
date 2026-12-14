"""Clock phase, shifted time origins, and detached operating-point data."""

from tests.support.numeric import finite_max, finite_min
from ._support import np, run
from pwlx.smallsignal import Edge, Source, floquet, linearize
from pwlx.smallsignal.examples.buck_loop import buck_loop
import pwlsim as P


def switched(duty, period):
    c = P.Circuit()
    c.V("Vs", "g", "0", 3.)
    c.SW("S", "g", "o", 0., np.inf, "s")
    c.R("Load", "o", "0", 7.)
    return P.Simulator(c, period, {"s": [(0., duty*period)]})


def test_phase_port_and_update_side():
    """Equal displacements of both boundaries of a rectangular pulse give
    V/T*(exp(-j2pikD)-1) for a continuous phase command in seconds. For a
    command updated just after the clock, the rising edge belongs to the
    preceding held sample and contributes a factor exp(-sT)."""
    duty, period = .32, 10e-6
    sim = switched(duty, period)
    model = linearize(sim.steady_state(), {"phase": (Edge(0., 1.), Edge(duty, 1.))}, {"v": "Load.v"})
    f = np.array([.14, .5, .87, 1.27])/period
    s = 2j*np.pi*f
    worst = 0.
    for k in (-1, 0, 2):
        analog = model.transfer("phase", "v", f, sideband=k)*period/3
        held = model.transfer("phase", "v", f, sideband=k, hold=True)*period/3
        sk = s+2j*np.pi*k/period
        worst = finite_max(worst, finite_max(abs(analog-(np.exp(-2j*np.pi*k*duty)-1))),
                    finite_max(abs(held-(np.exp(-sk*duty*period)-np.exp(-s*period)))))
    return worst, 1e-10


def test_closed_loop_phase_origin():
    """Translating all clocks by phi conjugates the monodromy and multiplies H_k by
    exp(-jkW phi). The sideband order k fixes the phase of this transformation."""
    original, outputs = buck_loop("III")
    period = original.T
    base = original.steady_state()
    line = {"line": Source("Vg")}
    f = np.array([.013, .38, .5, 1.17])/period
    ref = linearize(base, line, {"v": outputs["output"]}).sidebands(f, [-2, 0, 1])
    spectrum = floquet(base).multipliers
    worst = 0.
    for offset in (.137, .643):
        sim, _ = buck_loop("III")
        shifted = {g: [(a+offset*period, b+offset*period) for a, b in intervals]
                   for g, intervals in sim.gates.items()}
        sim.set_timing(period, shifted)
        orbit = sim.steady_state(tol=1e-10)
        probe = linearize(orbit, line, {"v": outputs["output"]})
        for k, h in probe.sidebands(f, ref).items():
            worst = finite_max(worst, np.max(abs(h/ref[k]-np.exp(-2j*np.pi*k*offset))))
        worst = finite_max(worst, finite_max(finite_min(abs(floquet(orbit).multipliers-mu)) for mu in spectrum))
    return worst, 1e-9


def test_stale_timing_and_cache_eviction():
    """A stateless switch has no endpoint state to reveal a changed gate schedule.
    Its analytic line gain is exactly D. A detached model preserves D.
    Replay detects an altered active gate, and equivalent timing/cache
    settings yield the original transfer again."""
    d, period = .32, 1e-5
    sim = switched(d, period)
    orbit = sim.steady_state()
    def new():
        return linearize(orbit, {"line": Source("Vs")}, {"v": "Load.v"})
    model = new()
    sim.set_timing(period, {"s": [(0., .62*period)]})
    for build in (new, lambda: floquet(orbit)):
        try:
            build()
        except ValueError as err:
            assert "timing" in str(err)
        else:
            raise AssertionError("the current schedule has a different active edge")
    detached = model.transfer("line", "v", 200.)
    sim.set_timing(period, {"s": [(0., d*period)]})
    sim.clear_cache()
    recovered = new().transfer("line", "v", 200.)
    sim.add_trigger("extra", "Load.v", "s", 0, const=-.5)
    try:
        new()
    except ValueError as err:
        assert "trigger inventory" in str(err)
    else:
        raise AssertionError("the current trigger inventory differs from the stored guard rows")
    return finite_max(abs(detached-d), abs(recovered-d)), 1e-12


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
