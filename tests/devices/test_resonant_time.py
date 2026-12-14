"""Independent LC time-of-flight and work references, including subthreshold excursions."""

from tests.support.numeric import finite_max
from .checks import error, run
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import pwlsim as P
from pwlx.devices import ChargeCurve, node_charge, resonant_transition, zvs_energy


def test_constant_lc_flight():
    """For constant C, v=Vd+(v0−Vd)cos(wt)+i0/(wC)sin(wt).
    Bracket the first rail crossing by the first zero of its derivative.
    """
    cl, ch, l, bus = 1.2e-9, 2.8e-9, 3.2e-6, 30.
    pair = ChargeCurve.linear(cl), ChargeCurve.linear(ch)
    c = cl+ch
    w = 1/math.sqrt(l*c)
    worst = 0.
    for start, target, drive, initial in ((0, bus, 4, 2.), (bus, 0, 5, -.15),
                                          (0, bus, 0, .38), (bus, 0, 53, -.3), (0, bus, 20, 0)):
        sign = np.sign(target-start)
        turn = math.atan2(sign*initial/(w*c), sign*(start-drive))
        def voltage(angle):
            return drive+(start-drive)*math.cos(angle)+initial/(w*c)*math.sin(angle)
        full = sign*(voltage(turn)-target) >= 0
        angle = brentq(lambda a: voltage(a)-target, 0, turn, xtol=1e-15) if full else turn
        i = initial*math.cos(angle) - (start-drive)*w*c*math.sin(angle)
        answer = resonant_transition(*pair, bus, start, target, inductance=l, current=initial, drive=drive)
        assert answer.reached == full
        worst = finite_max(worst, error(answer.time, angle/w), error(answer.voltage, voltage(angle), bus),
                    error(answer.current, i, bus*w*c))
    idle = resonant_transition(*pair, bus, 0, 30, inductance=l, drive=0, current=0)
    assert not idle.reached and idle.time == idle.current == idle.voltage == 0
    return worst, 2e-13


def test_nonlinear_lc_flight():
    """Independent time quadrature uses dt=Csum*dv/i and the energy from terminal
    ∫v dQ quadratures. Compare both polarities to engine diode-clamp event times.
    """
    bus, l = 40., 2.3e-6
    lo = ChargeCurve([0, 4, 17, bus], np.array([0, 11, 20, 28])*1e-9)
    hi = ChargeCurve([0, 2, 11, 26, bus], np.array([0, 6, 17, 26, 30])*1e-9)
    def work(cap, v):
        x = np.r_[cap.voltage[cap.voltage < v], v]
        return np.trapz(x, np.interp(x, cap.voltage, cap.charge))
    def q(cap, v):
        return np.interp(v, cap.voltage, cap.charge)
    def slope(cap, v):
        ix = np.searchsorted(cap.voltage[1:-1], v)
        return np.diff(cap.charge)[ix]/np.diff(cap.voltage)[ix]
    worst = 0.
    for start, stop, drive, i0 in ((0., bus, 7., 1.65), (bus, 0., 31., -1.75)):
        def kinetic(v):
            ds = work(lo, v)+work(hi, bus-v)-work(lo, start)-work(hi, bus-start)
            dqhi = q(hi, bus-start)-q(hi, bus-v)
            dqn = q(lo, v)-q(lo, start)+dqhi
            return .5*l*i0**2 - ds - bus*dqhi + drive*dqn
        def reciprocal_speed(v):
            return (slope(lo, v)+slope(hi, bus-v))/math.sqrt(2*kinetic(v)/l)
        cuts = np.unique(np.r_[lo.voltage, bus-hi.voltage])
        duration = sum(quad(reciprocal_speed, a, b, epsabs=1e-22)[0] for a, b in zip(cuts[:-1], cuts[1:]))
        final_i = np.sign(i0)*math.sqrt(2*kinetic(stop)/l)
        predicted = resonant_transition(lo, hi, bus, start, stop, drive=drive, inductance=l, current=i0)
        assert predicted.reached
        c = P.Circuit()
        c.V("bus", "b", 0, bus)
        c.V("source", "s", 0, drive)
        c.L("l", "s", "x", l, i0=i0)
        c.CQ("lo", "x", 0, lo.table, v0=start)
        c.CQ("hi", "b", "x", hi.table, v0=bus-start)
        a, k = ("x", "b") if i0 > 0 else (0, "x")
        c.D("rail", a, k, 0, .15, math.inf)
        r = P.Simulator(c, duration*1.05, steps=90, tol_event=1e-20).transient(duration*1.05)
        t = next(e["t"] for e in r.switching("rail") if e["new"])
        worst = finite_max(worst, error(predicted.time, duration), error(t, duration),
                    error(predicted.current, final_i), error(np.interp(t, *r.wave("l.i")), final_i))
    return worst, 1e-9


def test_small_midpoint_excursion():
    """A tiny excursion about drive has work C*Δv²/2 and charge C*Δv, including
    the mirrored high-side capacitance. Common rail energy is large on this scale.
    """
    a, dc = 16., 2.**-32
    lo = ChargeCurve([0., 4., 24.], [0., 8e-9, 28e-9])
    hi = ChargeCurve([0., 8., 48.], [0., 32e-9, 112e-9])
    charge = 3e-9*dc
    energy = 1.5e-9*dc**2
    return finite_max(error(node_charge(lo, hi, 48., a, a+dc), charge),
               error(zvs_energy(lo, hi, 48., a, a+dc, drive=a), energy)), 2e-14


def test_grazing_rail_population():
    """At equality the independent rail work leaves zero kinetic energy. A
    1 ppm change in initial current gives either a turnaround or residual
    current Icrit*sqrt(factor²−1). Sweep rail, inductance, polarity and C tables.
    """
    rng = np.random.default_rng(317)
    worst = 0.
    for k in range(96):
        bus, l = 10**rng.uniform(0,3), 10**rng.uniform(-8,-3)
        def curve():
            v = np.r_[0., np.sort(rng.uniform(.01,.99,8))*bus, bus]
            cap = 10**rng.uniform(-11,-8,len(v)-1)
            return ChargeCurve(v, np.r_[0., np.cumsum(cap*np.diff(v))])
        low, high = curve(), curve()
        sign = 1 if k%2 else -1
        a, b = (0., bus) if sign > 0 else (bus, 0.)
        drive = bus*rng.uniform(-.4, .15)
        if sign < 0:
            drive = bus-drive
        def potential(v):
            total = 0.
            for cap, x0, x, bias in ((low,a,v,drive), (high,bus-a,bus-v,bus-drive)):
                grid = np.unique(np.r_[x0, x, cap.voltage[(min(x0,x) < cap.voltage) & (cap.voltage < max(x0,x))]])
                total += np.sign(x-x0)*np.trapz(grid-bias, np.interp(grid, cap.voltage, cap.charge))
            return total
        w = potential(b)
        if w <= 0:
            continue
        threshold = math.sqrt(2*w/l)
        for factor in (1-1e-6, 1., 1+1e-6):
            i = sign*factor*threshold
            ans = resonant_transition(low, high, bus, a, b, inductance=l, current=i, drive=drive)
            assert ans.reached == (factor >= 1.)
            if ans.reached:
                want = sign*threshold*math.sqrt((factor-1)*(factor+1))
                worst = finite_max(worst, error(ans.current, want, threshold))
            else:
                worst = finite_max(worst, error(potential(ans.voltage), .5*l*i*i, w))
    return worst, 1e-10


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
