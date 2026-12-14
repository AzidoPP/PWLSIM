"""Switched-capacitor loss with partially settled edges at periodic operating point."""

from tests.support.numeric import finite_max
from .checks import error, run
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import pwlsim as P
from pwlx.devices import Channel, ChargeCurve, MosfetCaps, add_mosfet, hard_switching_cycle


def test_hard_cycle_closed_form():
    """For constant C, high/low endpoints obey h=B+(l−B)*a and l=h*b.
    Thus h=B(1−a)/(1−ab), and each heat is 0.5*C*initial_drop²*(1−decay²).
    """
    c1, c2, bus, d, rh, rl = 2e-9, 3e-9, 48., .36, 2., 3.
    pair = ChargeCurve.linear(c1), ChargeCurve.linear(c2)
    worst = 0.
    for f in (2e5, 2e6, 20e6, 2e8, 2e9, 2e11):
        a = -d/(f*rh*(c1+c2))
        b = -(1-d)/(f*rl*(c1+c2))
        vh = bus*math.expm1(a)/math.expm1(a+b)
        vl = vh*math.exp(b)
        eh = -(c1+c2)*(bus-vl)**2*math.expm1(2*a)/2
        el = -(c1+c2)*vh**2*math.expm1(2*b)/2
        cyc = hard_switching_cycle(*pair, bus, frequency=f, duty=d, ron_high=rh, ron_low=rl)
        worst = finite_max(worst, error([cyc.low_voltage, cyc.high_voltage], [vl,vh], bus),
                    error(cyc.rising_heat, eh), error(cyc.falling_heat, el), error(cyc.power, f*(eh+el)))
    return worst, 1e-12


def test_partial_edges_pss():
    """Integrate dt=R*C(v)*dv/(rail−v) over the measured segments. Independent
    root solves impose both gate durations. Heat integrates C(v)*|rail−v|dv.
    Compare the analytic predictor and the complete level-2 periodic shooting result.
    """
    b, duty, rh, rl = 24., .41, 3., 5.
    v = np.array([0., 4., 9., 16., 24.])
    kl = np.array([2.6, 1.1, .85, .5])*1e-9
    kh = np.array([1.4, 1.2, .7, .4])*1e-9
    cq = lambda slopes: ChargeCurve(v, np.r_[0., np.cumsum(slopes*np.diff(v))])
    low, high = cq(kl), cq(kh)
    knots = np.unique(np.r_[v, b-v])
    def calc(a, z, rail, r, heat=False):
        if z == a:
            return 0.
        if not heat and rail in (a, z):
            return math.inf
        points = np.r_[a, knots[(a < knots) & (knots < z)], z]
        total = 0.
        for left, right in zip(points[:-1], points[1:]):
            m = (left+right)/2
            cap = kl[np.searchsorted(v[1:-1], m)] + kh[np.searchsorted(v[1:-1], b-m)]
            if heat:
                total += cap*quad(lambda t: abs(rail-t), left, right)[0]
            else:
                total += r*cap*abs(math.log(abs((rail-left)/(rail-right))))
        return total
    worst = 0.
    for f in (15e6, 50e6, 200e6):
        T = 1/f
        def high_endpoint(vl):
            if vl == b:
                return b
            return brentq(lambda vh: calc(vl, vh, b, rh)-duty*T, vl, b, xtol=1e-14)
        vl = brentq(lambda x: calc(x, high_endpoint(x), 0., rl)-(1-duty)*T, 0., b, xtol=1e-14)
        vh = high_endpoint(vl)
        eh, el = calc(vl, vh, b, rh, True), calc(vl, vh, 0., rl, True)
        pred = hard_switching_cycle(low, high, b, frequency=f, duty=duty, ron_high=rh, ron_low=rl)
        c = P.Circuit()
        c.V("bus", "b", 0, b)
        for name, p, n, ck, capacitance, r, init in (("H", "b", "x", "h", high, rh, b),
                                                      ("L", "x", 0, "l", low, rl, 0.)):
            half = ChargeCurve(capacitance.voltage, capacitance.charge/2)
            caps = MosfetCaps(half, half, ChargeCurve.linear(1e-9))
            add_mosfet(c, name, p, n, level=2, gate=ck, channel=Channel(r), caps=caps, vds0=init)
        sim = P.Simulator(c, T, P.halfbridge(T, duty=duty, names=("h","l")), steps=64, tol_event=1e-20)
        r = sim.steady_state(tol=1e-11, n_init=5, max_iter=24, nsamp=64)
        worst = finite_max(worst, error([pred.low_voltage, pred.high_voltage], [vl,vh], b),
                    error([pred.rising_heat, pred.falling_heat], [eh,el], [eh,el]),
                    error([r.value("v(x)", "start"), r.peak("v(x)")["max"]], [vl,vh], b),
                    error([r.energy("H"), r.energy("L")], [eh,el], [eh,el]), r.balance()["rel"])
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
