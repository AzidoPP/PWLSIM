"""Finite-output storage, resonant loading and rectifier conduction on switched circuits."""
from ._checks import main
import math
import numpy as np
from scipy.optimize import brentq, root
import pwlsim as P
from pwlx.control import (GateControl, combine, hysteresis, synchronous_rectifier, transient_steps,
                          voltage_oscillator, voltage_pwm)
from pwlx.control.examples import peak_boost, cot_buck
from ._power_reference import affine, boost_cycle, buck_cycle


def test_loaded_boost_flip_boundary(check):
    """A flip satisfies det(I+J)=0 with J from the two matrices and the moving current edge.
    For infinite output C and finite diode rd, mu=-aDT/expm1(a(1-D)T), a=h*rd/L.
    Output ripple gives a first-order correction in 1/C; the ideal rd limit is D=1/2."""
    t, l, rd, r = 10e-6, 35e-6, 0.02, 1e6
    at = t*r/(r+rd)*rd/l
    stiff = brentq(lambda d: math.expm1(at*(1-d))-at*d, 0.4, 0.6)
    differences = []
    for cap in (5e-6, 20e-6, 80e-6, 320e-6):
        def flip(d):
            return np.linalg.det(np.eye(2)+boost_cycle(d, cap, rd=rd)[2])
        df = brentq(flip, 0.4, 0.6, xtol=2e-15)
        differences.append(stiff-df)
        for d in (df-0.01, df, df+0.01):
            x, _, jac, cmd = boost_cycle(d, cap, rd=rd)
            s = peak_boost(4, x[1], cmd, capacitance=cap, load=8, inductance=l, rectifier_resistance=rd)
            op = s.steady_state(orbit="any", x0={"power.i": 1.03*x[0], "bus.v": 0.98*x[1]}, tol=1e-11, nsamp=24)
            order = [s.state_names.index(n) for n in ("power.i", "bus.v")]
            actual = s.period_map(op.x0)[1][np.ix_(order, order)]
            check.near(op.x0[order], x, scale=[2, 8], tol=1e-9)
            check.near(actual, jac, scale=np.maximum(1, abs(jac)), tol=1e-9)
            mu = min(np.linalg.eigvals(actual).real)
            if d == df:
                check.near(mu, -1, tol=1e-9)
            else:
                check.equal(bool(mu < -1), d > df)
    check.equal(all(0.20 < b/a < 0.28 for a, b in zip(differences, differences[1:])), True)


def test_loaded_boost_smooth_period_doubling(check):
    """At 0.005 duty above the 5 uF flip, solve G(G(x))=x independently. Positive
    valleys and interior pulses keep this two-cycle in continuous conduction. A
    ramp equal to the nominal off slope stabilizes the one-cycle at the same duty."""
    t, l, cap, rd, ro, load, v = 10e-6, 35e-6, 5e-6, 0.02, 1e6, 8., 4.
    dflip = brentq(lambda d: np.linalg.det(np.eye(2)+boost_cycle(d, cap, rd=rd)[2]), 0.4, 0.6)
    duty = dflip+0.005
    x, xs, _, cmd = boost_cycle(duty, cap, rd=rd)
    h = ro/(ro+rd)
    a1 = np.diag([0, -(1/load+1/ro)/cap])
    a2 = np.array([[-h*rd/l, -h/l], [h/cap, -(1/load+1/(ro+rd))/cap]])
    drive = np.array([v/l, 0])
    def advance(x0):
        d = (cmd-x0[0])/(v/l*t)
        y = affine(a2, drive, (1-d)*t) @ affine(a1, drive, d*t) @ np.r_[x0, 1]
        return y[:2]
    sol = root(lambda z: advance(advance(z))-z, x+[0.15, -0.075], tol=1e-11)
    check.equal(sol.success, True)
    z, z1 = sol.x, advance(sol.x)
    duties = (cmd-np.array([z[0], z1[0]]))/(v/l*t)
    check.equal(bool(np.min(duties)>0 and np.max(duties)<0.93 and abs(np.diff(duties)[0])>0.2), True)
    s = peak_boost(v, x[1], cmd, capacitance=cap, load=load, inductance=l, rectifier_resistance=rd)
    ss = s.steady_state(nper=2, x0={"power.i": z[0]*1.001, "bus.v": z[1]*0.999}, tol=1e-11, nsamp=24)
    check.near([ev["t"]/t for ev in ss.switching("main") if ev["new"] == 0], [duties[0], 1+duties[1]], tol=1e-9)
    check.near([ss.value("power.i"), ss.value("bus.v")], z, scale=[2, 8], tol=1e-9)
    ma = -(a2 @ xs+drive)[0]
    _, _, expected, ic = boost_cycle(duty, cap, ma, rd=rd)
    s = peak_boost(v, x[1], ic, slope=ma, capacitance=cap, load=load, inductance=l, rectifier_resistance=rd)
    ss = s.steady_state(x0={"power.i": z[0], "bus.v": z[1]}, tol=1e-11, nsamp=24)
    idx = [s.state_names.index(n) for n in ("power.i", "bus.v")]
    # At the fixed clock phase the ramp banks start at their periodic values.
    j = s.period_map(ss.x0)[1][np.ix_(idx, idx)]
    check.near(j, expected, scale=np.maximum(1, abs(expected)), tol=1e-9)
    check.equal(bool(max(abs(np.linalg.eigvals(j))) < 1), True)


def test_ideal_boost_one_interval_reference(check):
    """With the initial diode resolved at the on-clock section, ideal CCM has the
    independent affine periodic fixed point and two-state saltation derivative."""
    x, _, jac, cmd = boost_cycle(0.47, 5e-6)
    s = peak_boost(4, x[1], cmd, capacitance=5e-6, load=8, inductance=35e-6)
    order = [s.state_names.index(n) for n in ("power.i", "bus.v")]
    end, j, _ = s.period_map({"power.i": x[0], "bus.v": x[1]})
    check.near(end[order], x, scale=[2, 8], tol=1e-9)
    check.near(j[np.ix_(order, order)], jac, scale=np.maximum(1, abs(jac)), tol=1e-9)


def test_cot_buck_with_output_capacitor(check):
    """For each trial off-time close the LC state with a two-stroke affine product.
    Solve vout(0)=Vlo for the off-time. ESR makes the sampled threshold physically observable."""
    ton, lo = 2.5e-6, 4.95
    for load in (2., 4., 8.):
        p = dict(line=12, load=load, inductance=33e-6, capacitance=22e-6, esr=0.18)
        def guard(toff):
            x, _, y = buck_cycle(ton, toff, **p)
            return y @ x-lo
        tf = brentq(guard, ton*0.2, ton*8, xtol=1e-20)
        x, xs, y = buck_cycle(ton, tf, **p)
        s = cot_buck(threshold=lo, on_time=ton, **p)
        ss = s.steady_state_autonomous("timer.start", t_max=10*(ton+tf), tol=1e-11, nsamp=36)
        check.near(ss.info["period"], ton+tf, scale=ton+tf, tol=1e-9)
        check.near([ss.value("power.i"), ss.value("output.v")], x, scale=[3, 5], tol=1e-9)
        check.near(ss.extrema("v(out)"), [lo, y @ xs], scale=y @ xs-lo, tol=1e-9)
        check.near(ss.avg("v(out)"), p["line"]*ton/(ton+tf), scale=lo, tol=1e-9)


def test_voltage_hysteresis_lc_buck(check):
    """Solve two independent threshold equations in the durations of the two LC
    strokes. The CCM solution has positive valley current and finite capacitor ESR."""
    p = dict(line=12., load=4., inductance=33e-6, capacitance=22e-6, esr=0.18)
    vlo, vhi = 4.95, 5.05
    def residual(log_us):
        ton, toff = 1e-6*np.exp(log_us)
        x, xs, y = buck_cycle(ton, toff, **p)
        return [y@x-vlo, y@xs-vhi]
    sol = root(residual, np.log([2.6, 3.7]), tol=1e-11)
    check.equal(sol.success, True)
    ton, toff = 1e-6*np.exp(sol.x)
    c = P.Circuit()
    c.V("line", "v", "0", p["line"])
    c.SW("S", "v", "w", 0, 1e6, "q")
    c.D("D", "0", "w", 0, 0, 1e6)
    c.L("L", "w", "out", p["inductance"], i0=1)
    c.C("C", "cap", "0", p["capacitance"], v0=5)
    c.R("ESR", "out", "cap", p["esr"])
    c.R("R", "out", "0", p["load"])
    s = hysteresis("h", "v(out)", vlo, vhi, "q").simulator(c, 7e-6, steps=48, tol_event=1e-18)
    ss = s.steady_state_autonomous("h.lower", tol=1e-10, nsamp=32)
    check.near(ss.info["period"], ton+toff, scale=ton+toff, tol=1e-9)
    check.near(ss.extrema("v(out)"), [vlo, vhi], scale=vhi-vlo, tol=1e-9)
    check.near([e["t"] for e in ss.switching("S") if e["new"] == 0], [ton], scale=ton+toff, tol=1e-9)


def test_vco_drives_resonant_tank(check):
    """A square source +/-E has odd c_k=2E/(j*pi*k). Divide by the series RLC
    impedance to obtain each complex current coefficient, including its phase."""
    l, c, r, e, kv = 10e-6, 0.22e-6, 2.5, 4, 100e3
    fr = 1/(2*math.pi*math.sqrt(l*c))
    for f in (0.72*fr, fr, 1.42*fr):
        net = P.Circuit()
        net.V("cmd", "cmd", "0", f/kv)
        net.V("top", "top", "0", e)
        net.V("bottom", "bottom", "0", -e)
        net.SW("high", "top", "sw", 0, math.inf, "g")
        net.SW("low", "sw", "bottom", 0, math.inf, "osc.down")
        net.L("tankL", "sw", "lc", l)
        net.C("tankC", "lc", "cr", c)
        net.R("load", "cr", "0", r)
        oscillator = voltage_oscillator(net, "osc", "cmd", "0", hz_per_volt=kv, gate="g")
        sim = oscillator.simulator(net, 1/fr, steps=48, tol_event=1e-18)
        ss = sim.steady_state_autonomous("osc.lower", tol=1e-10, nsamp=47)
        k = np.arange(1, 9)
        w = 2*math.pi*f*k
        ik = (1-(-1.)**k)*e/(1j*math.pi*k*(r+1j*(w*l-1/(w*c))))
        check.near(ss.info["period"]*f, 1, tol=1e-9)
        check.near(ss.fourier("tankL.i", len(k))[1:], ik, scale=e/r, tol=1e-9)


def test_rectifier_reverse_charge(check):
    """Off path is an R load, on path a short. From i0<0 the positive stroke reaches
    zero at tc=tau*log(1-i0*R/Vp). Then i rises linearly and falls with slope -Vn/L.
    During the delayed reverse-current interval Qrev=(Vn/L)*td^2/2."""
    t, high, vp, vn, inductance, r, td = 1., 0.4, 2., 3., 1., 3., 0.04
    tau = inductance/r
    def cycle(i):
        turn = tau*math.log(1-i*r/vp)
        fall = high + vp/vn*(high-turn)
        ioff = -vn/inductance*td
        end = -vn/r+(ioff+vn/r)*math.exp(-(t-fall-td)/tau)
        return end, turn, fall
    i0 = brentq(lambda i: cycle(i)[0]-i, -0.99, -0.1)
    _, rise, zero = cycle(i0)
    ckt = P.Circuit()
    ckt.V("plus", "p", "0", vp)
    ckt.V("minus", "n", "0", -vn)
    ckt.SW("up", "p", "sw", 0, math.inf, "up")
    ckt.SW("down", "sw", "n", 0, math.inf, "down")
    ckt.L("L", "sw", "r", inductance, i0=-0.5)
    ckt.R("path", "r", "0", r)
    ckt.D("freewheel", "r", "0", 0.3, 0.01, math.inf)
    ckt.SW("SR", "r", "0", 0, math.inf, "sr")
    ctl = combine(GateControl(P.pwm(t, high, hi="up", lo="down")),
                  synchronous_rectifier("sync", "L.i", "sr", turnoff_delay=td))
    sim = ctl.simulator(ckt, t, steps=48, tol_event=1e-13)
    ss = sim.steady_state(tol=1e-11, nsamp=34)
    check.near(ss.value("L.i"), i0, tol=1e-9)
    events = ss.switching("SR")
    check.near([e["t"] for e in events], [rise, zero+td], tol=1e-9)
    check.near(events[-1]["i_before"], -vn/inductance*td, tol=1e-9)
    _, reverse = transient_steps(sim, [(zero, {}), (zero+td, {})], start=ss, nsamp=1)
    q = 0.5*vn/inductance*td**2
    check.near(-reverse.integral("SR.i"), q, scale=q, tol=1e-9)


def test_halfbridge_dead_time_and_diode_loss(check):
    """In each dead band KCL gives vsw=Ed-Rd*i. Integrate the four RL exponentials.
    When the low diode conducts, id=(-vsw-Vf)/rd and p=Vf*id+rd*id^2."""
    t, d, dead = 8e-6, 0.43, 0.016*8e-6
    e, l, load, vf, rd, roff = 12, 20e-6, 3., 0.45, 0.05, 1e6
    c = P.Circuit()
    c.V("E", "bus", "0", e)
    c.SW("high", "bus", "w", 0, roff, "hi")
    c.SW("low", "w", "0", 0, roff, "lo")
    c.D("Dhigh", "w", "bus", vf, rd, roff)
    c.D("Dlow", "0", "w", vf, rd, roff)
    c.L("L", "w", "out", l, i0=1)
    c.R("R", "out", "0", load)
    drive = voltage_pwm(c, "p", t, d, "hi", complement="lo", dead_time=dead)
    ss = drive.simulator(c, t, steps=44, tol_event=t*1e-13).steady_state(tol=1e-11, nsamp=36)
    re = 1/(3/roff+1/rd)
    ed = re*(2*e/roff-vf/rd)
    pieces = [(dead, ed, load+re), (d*t-dead, e, load),
              (dead, ed, load+re), ((1-d)*t-dead, 0, load)]
    a, b = 1., 0.
    for h, source, r in pieces:
        m = math.exp(-r*h/l)
        a, b = m*a, m*b+source/r*(1-m)
    current = b/(1-a)
    check.near(ss.value("L.i"), current, scale=current, tol=1e-9)
    charge = diode_energy = 0.
    for h, source, r in pieces:
        tau, inf = l/r, source/r
        delta = current-inf
        one = -math.expm1(-h/tau)
        charge += inf*h+delta*tau*one
        if source == ed:
            base, amp = (re*inf-ed-vf)/rd, re*delta/rd
            q = base*h+amp*tau*one
            sq = base**2*h+2*base*amp*tau*one+0.5*amp**2*tau*(-math.expm1(-2*h/tau))
            diode_energy += vf*q + rd*sq
        elif source == e:
            diode_energy += (e**2/roff)*h
        current += (inf-current)*one
    check.near(ss.avg("L.i"), charge/t, scale=charge/t, tol=1e-9)
    check.near(ss.energy("Dlow"), diode_energy, scale=diode_energy, tol=1e-9)
    check.near([e["t"]/t for e in ss.switching("high")], [dead/t, d], tol=1e-9)


if __name__ == "__main__":
    main(__name__)
