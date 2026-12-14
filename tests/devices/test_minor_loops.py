"""Rate-independent magnetic memory, loss-area calibration and an unbiased inrush current."""

from tests.support.numeric import finite_max
from .checks import error, run
import numpy as np
import pwlsim as P
from pwlx.devices import (FluxCurve, StopCell, StopLoop, add_stop_loop, add_transformer,
                          fit_loop_loss, fit_major_loop)


def test_minor_loop_memory():
    """On each monotone flux leg, j'=clip(j+Δλ/L,−Ic,+Ic). The unabsorbed
    elastic excursion is slip. Its work is Ic*|slip|, and remaining work
    equals the change of Li²/2. A zero-voltage dwell holds the memory.
    """
    cells = (StopCell(0., .08), StopCell(12e-6, .4), StopCell(30e-6, .25))
    start = np.array([0., -.4, .11])
    loop = StopLoop(cells)
    c = P.Circuit()
    c.V("drive", "a", 0, 1.)
    handle = add_stop_loop(c, "h", "a", 0, loop, currents=start)
    dt = 10e-6
    sim = P.Simulator(c, dt, handle.controls.initial, steps=50, tol_event=1e-20)
    handle.controls.attach(sim)
    flux = np.array([10, 35, 22, 29, 22, 35, -45, -45, -33, -8, 35])*1e-6
    state = start.copy()
    carry = {}
    worst = 0.
    for k, delta in enumerate(np.diff(flux)):
        c.set("drive", delta/dt)
        r = sim.transient((k+1)*dt, t0=k*dt, **carry)
        assert not r.info["start_jumps"]
        carry = dict(x0=r.x1, key0=r.final_key, gv0=r.final_gv, pending0=r.final_pending,
                     suppress0=r.final_suppress)
        heat, reversible = cells[0].current_limit*abs(delta), 0.
        for j in (1, 2):
            l, limit, old = cells[j].inductance, cells[j].current_limit, state[j]
            state[j] = finite_max(-limit, min(limit, old+delta/l))
            heat += limit*finite_max(0., abs(delta)-l*abs(state[j]-old))
            reversible += l*(state[j]-old)*(state[j]+old)/2
            worst = finite_max(worst, error(r.value(f"h.cell{j+1}.i", "end"), state[j], limit))
        worst = finite_max(worst, error(handle.joules(r), heat, 40e-6),
                    error(-r.energy("drive"), heat+reversible, 40e-6))
    return finite_max(worst, error(loop.state_after(flux, start), state)), 1e-10


def test_amplitude_dependent_core_loss():
    """In a settled cycle between ±a, each of two half cycles has 2(a−LIc)
    slip when positive. Three amplitude knees identify the current limits.
    """
    a = np.geomspace(2e-6, 100e-6, 35)
    limits = np.array([.12, .4, .25])
    u = np.array([0., 8e-6, 32e-6])
    loss = np.array([sum(4*limit*max(0., f-knee) for knee, limit in zip(u, limits)) for f in a])
    fit = fit_loop_loss(a, loss, elastic_linkages=u)
    worst = finite_max(error([cell.current_limit for cell in fit.loop.cells], limits, limits), fit.max_relative)
    # A full closed excursion starts with both memory elements saturated negative.
    amplitude, dt = 60e-6, 20e-6
    c = P.Circuit()
    c.V("v", "p", 0, 2*amplitude/dt)
    h = add_stop_loop(c, "core", "p", 0, fit.loop, currents=[0., *[-x.current_limit for x in fit.loop.cells[1:]]])
    s = P.Simulator(c, dt, h.controls.initial, tol_event=1e-20)
    h.controls.attach(s)
    up = s.transient(dt)
    c.set("v", -2*amplitude/dt)
    dn = s.transient(2*dt, t0=dt, x0=up.x1, key0=up.final_key, gv0=up.final_gv,
                     pending0=up.final_pending, suppress0=up.final_suppress)
    want = 4*sum(l*(amplitude-k) for l, k in zip(limits, u))
    return finite_max(worst, error(h.joules(up)+h.joules(dn), want),
               error(-up.energy("v")-dn.energy("v"), want)), 1e-10


def test_remanence_after_reversal():
    """After positive saturation, descend to λr=20 µWb.turn. The reversible
    current is +0.25 A and the memory branch carries −0.25 A, so the winding
    starts at zero terminal current. Applying 4 V for 20 µs gives λ=100 µWb.turn.
    """
    curve = FluxCurve([0., 1., 5.], [0., 80e-6, 112e-6])
    loop = StopLoop((StopCell(4e-6, .25),))
    history = loop.state_after([0., 110e-6, 20e-6])
    c = P.Circuit()
    c.V("v", "p", 0, 4.)
    xf = add_transformer(c, "T", [("p", 0, 20), ("s", 0, 12)], magnetizing=curve,
                         leakage=[0, 0], remanence=20e-6, hysteresis=loop, hysteresis_currents=history)
    sim = P.Simulator(c, 20e-6, xf.controls.initial, steps=100, tol_event=1e-20)
    xf.controls.attach(sim)
    r = sim.transient(20e-6)
    assert not r.info["start_jumps"]
    # The first 8 µWb.turn reverse the memory current elastically; 72 µWb.turn slip.
    return finite_max(error(r.value("v.i", "start"), 0., 3.75), error(-r.value("v.i", "end"), 3.75),
               error(xf.loss.joules(r), .25*72e-6), error(r.avg("v(s)"), 2.4)), 1e-10


def test_measured_major_loop():
    """Use Hrev=k*(B−Bshift) and width Hc=H0+mB. The gap shifts the zero-current
    B. Constant coercivity equals Hc at mean B; maximum width error is proportional
    to half the B span and RMS error to span/sqrt(12). Gap work cancels over a cycle.
    """
    import math
    mu0 = 4*np.pi*1e-7
    n, area, length, gap = 20., 35e-6, .042, 70e-6
    k, shift, h0, slope = 850., .06, 20., 22.
    b = np.array([-.28, -.15, -.04, .09, .18, .32])
    mid, width = k*(b-shift), h0+slope*b
    fit = fit_major_loop(b, mid+width, mid-width, turns=n, area=area, length=length, gap=gap, segments=2)
    span = b[-1]-b[0]
    neutral = length*k*shift/(length*k+gap/mu0)
    hc = h0+slope*(b[-1]+b[0])/2
    joules = area*length*2*hc*span
    max_error = length/n*slope*span/2
    rms = length/n*slope*span/math.sqrt(12)
    c = P.Circuit()
    dt = 30e-6
    voltage = n*area*span/dt
    c.V("v", "p", 0, voltage)
    xf = add_transformer(c, "T", [("p",0,n),("s",0,-7)], magnetizing=fit.curve, leakage=[0.,0.],
                         hysteresis=fit.coercive, remanence=fit.relative_linkage(b[0]))
    sim = P.Simulator(c, dt, xf.controls.initial, tol_event=1e-20)
    xf.controls.attach(sim)
    rise = sim.transient(dt)
    c.set("v", -voltage)
    fall = sim.transient(2*dt, t0=dt, x0=rise.x1, key0=rise.final_key, gv0=rise.final_gv,
                         pending0=rise.final_pending, suppress0=rise.final_suppress)
    return finite_max(error(fit.zero_induction, neutral), error(fit.cycle_joules, joules),
               error(fit.rms_current_error, rms), error(fit.max_current_error,max_error),
               error(xf.loss.joules(rise)+xf.loss.joules(fall), joules),
               error(-rise.energy("v")-fall.energy("v"), joules)), 1e-11


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
