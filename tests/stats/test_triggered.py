"""Current-mode buck with an event-triggered action and an exact augmented return map."""
import sys
from ._check import check, run
import numpy as np
import pwlsim as P
from pwlx.stats import (Parameter, Parameters, PeriodicModel, continue_periodic, sensitivities,
                        state_at_phase, warm_start)


def current_mode(pending=False):
    T, td, vf = .001, 20e-6, .1
    # The clock is fixed for all parameter probes, including changes in comparator delay.
    phi = T*(1 - (5+vf)/(12+vf)) + td/2 if pending else 0.
    params = Parameters(Parameter("U", 12., "V"), Parameter("V", 5., "V"),
                        Parameter("L", .0025, "H"), Parameter("Ipk", 4., "A"),
                        Parameter("delay", td, "s"))
    def build(p):
        c = P.Circuit()
        c.V("in", "in", "0", p["U"])
        c.SW("Q", "in", "a", 0, 1e6, "g")
        c.D("D", "0", "a", vf, 0, 1e6)
        c.L("L", "a", "o", p["L"])
        c.V("sink", "o", "0", p["V"])
        sim = P.Simulator(c, T, {"g": [(phi, phi+.95*T)]}, steps=30, tol_event=T*2e-14)
        sim.add_trigger("peak", "L.i", "g", 0, const=-p["Ipk"], delay=p["delay"])
        return sim
    return PeriodicModel(params, build, {"avg": lambda r: r.avg("L.i"),
                                         "phase": lambda r: state_at_phase(r, .3)[0]}), phi


def formulas(p):
    U, V, L, Ipk, delay = p
    T, vf = .001, .1
    a, b = (U-V)/L, (V+vf)/L
    da = np.array([1/L, -1/L, -a/L, 0., 0.])
    db = np.array([0., 1/L, -b/L, 0., 0.])
    D = (V+vf)/(U+vf)
    dD = np.array([-D/(U+vf), 1/(U+vf), 0., 0., 0.])
    peak = Ipk+a*delay
    dp = np.array([0., 0., 0., 1., a]) + delay*da
    dv = dp-T*(D*da+a*dD)
    mean = peak - .5*T*a*D
    dm = (dp+dv)/2
    return a, b, da, db, D, dD, peak, dp, dv, mean, dm


def test_clocked_trigger():
    """A current-mode buck rises at a=(U-V)/L, falls at -b=-(V+vf)/L,
    turns off at peak Ipk+a*delay, and has D=b/(a+b) by volt-second balance.
    For clock-origin shooting F_i=-b/a. i0=peak-aDT, avg=peak-aDT/2.
    """
    model, _ = current_mode(False)
    s = sensitivities(model)
    U, V, L, Ipk, delay = s.point
    a, b, da, db, D, dD, peak, dp, dv, mean, dm = formulas(s.point)
    scale = model.parameters.scales
    if s.jacobian_method != "engine":
        raise AssertionError("the unaugmented trigger map admits engine saltation")
    return max(check(s.monodromy, [[-b/a]], 1e-10), check(s.dstate[0], dv, 1e-7),
               check(s.value[0], mean, 1e-10), check(s.dvalue[0], dm, 1e-7),
               check(s.dvalue[1], dv+.0003*da, 1e-7, abs(s.value[1])/scale))


def test_pending_action():
    """At the origin one turn-off is pending in q=phi+DT-T seconds. The next clock
    turns on at phi. i0=peak-aq. The current after one cycle equals i0+(a+b)q+const;
    the next due time has derivatives -1/a and -(a+b)/a. These two rows form M.
    The trigger delay and re-arm state are carried across both ends of the period.
    """
    model, phi = current_mode(True)
    s = sensitivities(model)
    a, b, da, db, D, dD, peak, dp, dv, mean, dm = formulas(s.point)
    T = .001
    q = phi+D*T-T
    dq = dD*T
    i0 = peak-a*q
    di = dp-da*q-a*dq
    at_phase = peak-b*(.3*T-q)
    phase_d = dp-db*(.3*T-q)+b*dq
    scales = model.parameters.scales
    if s.jacobian_method != "augmented map differences" or len(s.states) != 2:
        raise AssertionError("the pending clock is a continuous shooting coordinate")
    ref = np.vstack((di, dq))
    return max(check(s.state, [i0, q], 1e-9),
               check(s.monodromy, [[1, a+b], [-1/a, -(a+b)/a]], 1e-7),
               check(s.dstate, ref, 1e-7, np.where(ref != 0, abs(ref), T/scales)),
               check(s.value, [mean, at_phase], 1e-10), check(s.dvalue[0], dm, 1e-7),
               check(s.dvalue[1], phase_d, 1e-7))


def test_current_mode_flip():
    """The physical period-1 multiplier -b/a crosses -1 at V=(U-vf)/2.
    The continuing branch includes unstable period-1 states above this crossing.
    """
    model, _ = current_mode(False)
    b = continue_periodic(model, "V", state_scale=[4.], ds=.048, steps=9, event_tol=1e-9)
    if b.status != "complete" or [e.kind for e in b.events] != ["period-doubling candidate"]:
        raise AssertionError(f"unexpected current-mode branch: {b.status}, {b.events}")
    ratio = -(b.parameter+.1)/(12-b.parameter)
    return max(check(b.events[0].parameter, 5.95, 1e-8), check(b.multipliers[:,0], ratio, 1e-8))


def test_clocked_logic():
    """No trigger, a bit that remembers: a switch of 1 ohm driven by a flip-flop that halves the clock charges C beside R.
    The orbit of two clock periods exists with the bit set and with it reset at t = 0.  With vf = V R/(1+R), on and off
    for T each, the voltage ends the on time at vf(1-e1)/(1-e0 e1), e1 = exp(-T (1+R)/(R C)), e0 = exp(-T/(R C)).  A
    solve warm started from one orbit, and a state at a phase of it, stay on that orbit.
    """
    V, C, T = 10., 1e-6, 1e-5

    def simulator(R):
        c = P.Circuit()
        c.V("V", "in", "0", V)
        c.Clock("ck", T, offset=T/4)
        c.Logic("n", "not", ["q"])
        c.FlipFlop("q", "d", "ck", d="n")
        c.SW("S", "in", "a", 1., np.inf, "q")
        c.C("C", "a", "0", C)
        c.R("R", "a", "0", R)
        return P.Simulator(c, T, {})

    def voltages(R, bit):
        """at t = 0 and at 0.3 of the orbit, 0.35 T behind the edge at T/4"""
        on, off, vf = R*C/(1+R), R*C, V*R/(1+R)
        peak = vf*(1-np.exp(-T/on))/(1-np.exp(-T/on-T/off))
        def rising(t):
            return vf+(peak*np.exp(-T/off)-vf)*np.exp(-t/on)
        def falling(t):
            return peak*np.exp(-t/off)
        return (rising(.75*T), falling(.35*T)) if bit else (falling(.75*T), rising(.35*T))

    worst = 0.
    for bit in (0, 1):
        orbit = simulator(10.).steady_state(nper=2, gv0={"ck": 0, "q": bit, "n": 1-bit}, tol=1e-12)
        near = simulator(10.5).steady_state(nper=2, tol=1e-12, **warm_start(orbit))
        for r, R in ((orbit, 10.), (near, 10.5)):
            worst = max(worst, check([r.x0[0], state_at_phase(r, .3)[0]], voltages(R, bit), 1e-9))
    return worst


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
