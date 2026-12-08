"""Closed-form AC and time-domain references for linear, clamped and carrier readouts."""
from ._checks import main
import math
import numpy as np
import pwlsim as P
from pwlx.control.analog import (clamp, current_sense, divider, error_amplifier, feedforward,
                                finite_error_amplifier, reference, voltage)
from pwlx.control.carrier import ramp_source
from pwlx.control.compensator import Compensator, compensate


def test_reference_divider_error_and_feedforward(check):
    """A 3:1 divider delivers one quarter of its input. Superposition applies to both drives."""
    c = P.Circuit()
    ref = reference(c, "ref", "refnode", 1.2)
    c.V("line", "in", "0", 4)
    sensed = divider(c, "div", "in", "tap", "0", 30, 10)
    err = error_amplifier(ref, sensed, 5)
    cmd = feedforward(err, "line.v", 0.125)
    ac = P.ac_analysis(c, [17, 310], {"ref": 0.2j, "line": -2})
    tr = P.Simulator(c, 1).transient(0.5)
    for expr, dc, ph in ((ref, 1.2, 0.2j), (sensed, 1, -0.5),
                         (err, 1, 2.5 + 1j), (cmd, 1.5, 2.25 + 1j)):
        check.near(ac.value(expr), [ph, ph], tol=1e-12)
        check.near(tr.avg(expr), dc, tol=1e-12)
    c.set("line", 2)
    step = P.Simulator(c, 1).transient(0.5)
    check.near(step.value(cmd, "end"), 5*(1.2-0.5)+0.25, tol=1e-12)


def test_gain_bandwidth_and_input_loading(check):
    """R-C divider gives A0/(1+s RC), and Yin=sC/(1+sRC). Step is A0*(1-exp(-t/RC))."""
    c = P.Circuit()
    c.V("V", "p", "0", 1)
    gain, pole, r = 120, 700, 2700
    signal = finite_error_amplifier(c, "amp", "p", "0", dc_gain=gain,
                                    gbw_hz=gain*pole, resistance=r)
    freq = np.geomspace(7, 7e4, 19)
    w = 1j * freq / pole
    ac = P.ac_analysis(c, freq, {"V": 1})
    check.near(ac.value(signal), gain/(1+w), scale=abs(gain/(1+w)), tol=1e-11)
    check.near(-ac.i("V"), (w/(1+w))/r, scale=1/r, tol=1e-11)
    tau = 1/(2*math.pi*pole)
    y = P.Simulator(c, 5*tau, steps=40).transient(5*tau, nsamp=45)
    t, v = y.samples(signal)
    check.near(v, gain*(-np.expm1(-t/tau)), scale=gain, tol=1e-11)


def test_current_transducer(check):
    """KCL through shunt and filter gives Vc/Iin=Rs/(1+s(Rs+Rf)C), including loading."""
    rs, gain, fc, rf = 0.17, 7, 350, 0.93
    for filtered in (False, True):
        c = P.Circuit()
        c.I("input", "0", "p", 1)
        filt = dict(cutoff_hz=fc, filter_resistance=rf) if filtered else {}
        sig = current_sense(c, "sense", "p", "0", shunt=rs, gain=gain, **filt)
        f = np.geomspace(7, 2e4, 13)
        expect = gain*rs / (1 + 1j*f/fc) if filtered else np.full(f.shape, gain*rs)
        ac = P.ac_analysis(c, f, {"input": 1})
        check.near(ac.value(sig), expect, scale=np.abs(expect), tol=1e-11)
        t, v = P.Simulator(c, 0.002).transient(0.002, nsamp=33).samples(sig)
        step = -np.expm1(-2*math.pi*fc*t) if filtered else np.ones(t.shape)
        check.near(v, gain*rs*step, scale=gain*rs, tol=1e-11)


def component_transfer(s, r1, c1, r2=None, c2=None, r3=None, c3=None):
    zf = (r2 or 0) + 1/(s*c1)
    if c2 is not None:
        zf = 1 / (1/zf + s*c2)
    yin = 1/r1
    if r3 is not None:
        yin += 1/(r3 + 1/(s*c3))
    return zf * yin


def step_response(t, spec):
    """Inverse Laplace residues of H(s)/s. At a repeated pole use the Laurent derivative."""
    z = [1/(2*math.pi*f) for f in spec.zeros_hz]
    p = [1/(2*math.pi*f) for f in spec.poles_hz]
    y = t + sum(z) - sum(p)
    if len(p) == 2 and p[0] == p[1]:
        tau = p[0]
        q = math.prod(1-x/tau for x in z)
        dq = sum(x*math.prod(1-a/tau for j, a in enumerate(z) if j != i)
                 for i, x in enumerate(z))
        y += (dq + 2*tau*q + q*t)*np.exp(-t/tau)
    else:
        for i, tau in enumerate(p):
            residue = tau*math.prod(1-x/tau for x in z)
            residue /= math.prod(1-other/tau for j, other in enumerate(p) if i != j)
            y += residue*np.exp(-t/tau)
    return spec.integral_gain*y


def verify_transfer(check, spec, expected):
    c = P.Circuit()
    c.V("V", "p", "0", 1)
    sig = compensate(c, "comp", "p", "0", spec, resistance=1800, integrator_inductance=7)
    f = np.geomspace(5, 2e4, 31)
    h = expected(2j*math.pi*f)
    ac = P.ac_analysis(c, f, {"V": 1})
    check.near(ac.value(sig), h, scale=abs(h), tol=1e-10)
    res = P.Simulator(c, 0.008, steps=80).transient(0.008, nsamp=83)
    t, actual = res.samples(sig)
    step = step_response(t, spec)
    check.near(actual, step, scale=max(np.max(abs(step)), 1e-12), tol=1e-10)


def test_compensators_from_components(check):
    """The ideal error gain is Zfeedback/Zinput. The step is the residue formula above."""
    r1, c1 = 2200, 1.2e-6
    for rc in ({}, dict(r2=330), dict(r2=330, c2=110e-9),
               dict(r2=330, c2=110e-9, r3=150, c3=330e-9)):
        spec = Compensator.from_rc(r1, c1, **rc)
        verify_transfer(check, spec, lambda s: component_transfer(s, r1, c1, **rc))


def test_compensators_from_frequencies(check):
    """Independent evaluation of the factored pole/zero polynomial, including a double pole."""
    for z, p in (((), ()), ((80,), ()), ((50,), (1800,)), ((50, 320), (1800,)),
                 ((50, 320), (550, 550)), ((50, 320), (2500, 550))):
        spec = Compensator(25, z, p)
        def expected(s):
            return 25/s*math.prod(1+s/(2*math.pi*f) for f in z)/math.prod(1+s/(2*math.pi*f) for f in p)
        verify_transfer(check, spec, expected)


def test_diode_clamp(check):
    """While clamped, C dv/dt=I-(v-rail)/R; between rails dv/dt=I/C. AC slope is 1 or 0."""
    lo, hi = -0.5, 0.75
    c = P.Circuit()
    c.C("C", "p", "0", 1, v0=-2)
    c.I("I", "0", "p", 1)
    signal = clamp(c, "clip", "p", "0", lower=lo, upper=hi, resistance=1)
    t, out = P.Simulator(c, 3, steps=64).transient(3, nsamp=95).samples(signal)
    leave = math.log(1 + lo - (-2))
    check.near(out, np.clip(lo + t - leave, lo, hi), tol=1e-10)
    for vin in (-1, 0, 2):
        c = P.Circuit()
        c.V("V", "p", "0", vin)
        signal = clamp(c, "clip", "p", "0", lower=lo, upper=hi, resistance=1)
        states = {"clip.floor": int(vin<lo), "clip.ceil": int(vin>hi)}
        ac = P.ac_analysis(c, [3, 1300], {"V": 1}, states=states)
        check.near(ac.value(signal), [int(lo<vin<hi)]*2, tol=1e-12)


def test_carrier_waves_and_spectrum(check):
    """For unit phase u: saw=u or 1-u, triangle=1-|2u-1|. Shift rotates harmonic k.
    Direct integration gives saw c_k=j/(2*pi*k), triangle c_k=((-1)^k-1)/(pi*k)^2."""
    period, low, high = 40e-6, -0.3, 1.7
    k = np.arange(1, 7)
    for shape in ("rising", "falling", "triangle"):
        for phase in (0, 0.137*period):
            c = P.Circuit()
            carrier = ramp_source(c, "carrier", period, low=low, high=high, shape=shape, phase=phase)
            r = P.Simulator(c, period, carrier.gates, steps=48).steady_state(tol=1e-11, nsamp=67)
            t, y = r.samples(carrier.signal)
            frac = ((t-phase)/period) % 1
            w = {"rising": frac, "falling": 1-frac, "triangle": 1-abs(2*frac-1)}[shape]
            check.near(y, low+(high-low)*w, scale=high-low, tol=1e-10)
            fourier = r.fourier(carrier.signal, len(k))
            if shape == "triangle":
                coeff = ((-1.)**k-1)/(math.pi*k)**2
            else:
                coeff = (1 if shape == "rising" else -1)*1j/(2*math.pi*k)
            expected = (high-low)*coeff*np.exp(-2j*math.pi*k*phase/period)
            check.near(fourier[0], 0.5*(low+high), scale=high-low, tol=1e-10)
            check.near(fourier[1:], expected, scale=high-low, tol=1e-10)


def test_carrier_ac_gain_in_active_bank(check):
    """A frozen charging bank obeys delta V/delta I=1/(s C); C is T farads."""
    period = 20e-6
    c = P.Circuit()
    carrier = ramp_source(c, "r", period)
    f = np.geomspace(1e2, 1e5, 6)
    states = {"r.a.bypass": 1, "r.b.discharge": 1, "r.a.select": 1}
    ac = P.ac_analysis(c, f, {"r.a.charge": 1}, states=states)
    z = 1/(2j*math.pi*f*period)
    check.near(ac.value(carrier.signal), z, scale=abs(z), tol=1e-11)


if __name__ == "__main__":
    main(__name__)
