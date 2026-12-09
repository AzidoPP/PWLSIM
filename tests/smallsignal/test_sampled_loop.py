"""Sampled-data loops: a clocked PI on a first-order plant against the exact z-domain closed form.

The plant G(s) = 1/(1 + s tau) is driven by the held PI output (an E source reading the register); its output is
sampled at the clock edges.  With a = exp(-T/tau) the zero-order-hold equivalent is P(z) = (1 - a)/(z - a), with one
sample of computation delay z^-1 P(z).  The backward-Euler PI is C(z) = kp + ki T z/(z - 1).  Independent references:
  multipliers: roots of den(P) den(C) z^d + num(P) num(C) (closed-loop characteristic polynomial);
  digital loop gain (injection added to the PI output register): L(z) = C(z) z^-d P(z);
  analog injection in front of the sampler, Middlebrook ratio of the phasors at f: P0 / (1 + L - P0) with
  P0 = C z^-d G(s) H0(s)/T, H0(s) = (1 - exp(-sT))/s (the sampler folds every other image into L);
  reference to output (baseband): P0/(1 + L); its sideband k: C z^-d G(s_k) H0(s_k)/T / (1 + L).
"""

import math

from ._support import np, relative, run
import pwlsim as P
from pwlx.smallsignal import Injection, Register, Source, floquet, linearize

T, TAU, KP, KI = 1e-4, 3e-4, 0.4, 2000.0
BACKENDS = ("python", "cpp")


def circuit(delay, ratio=1.0):
    c = P.Circuit("sampled pi")
    c.V("Vr", "ref", "0", 0.5)
    c.R("Rr", "ref", "0", 1.0)
    c.Clock("clk", T*ratio)
    c.DiscretePID("pi", "v(ref) - v(sense)", "clk", ts=T*ratio, kp=KP, ki=KI, antiwindup="none")
    held = "pi.y0"
    if delay:
        c.ZOH("d", "pi.y0", "clk")
        held = "d.y0"
    c.E("Eu", "u", "0", held)
    c.R("R", "u", "out", 1.0)
    c.C("C", "out", "0", TAU)
    c.V("Vi", "sense", "out", 0.0)          # analog injection: v(sense) = v(out) + e
    return c


def closed_form(f, delay, period=T):
    s = 2j*np.pi*np.asarray(f, float)
    z = np.exp(s*period)
    a = math.exp(-period/TAU)
    P_z = (1 - a)/(z - a)
    C_z = (KP + KI*period*z/(z - 1))*z**(-delay)
    G = 1/(1 + s*TAU)
    H0 = (1 - np.exp(-s*period))/s
    L = C_z*P_z
    P0 = C_z*G*H0/period
    return L, P0/(1 + L - P0), P0/(1 + L)


def characteristic_roots(delay, period=T):
    a = math.exp(-period/TAU)
    # (z - a)(z - 1) z^d + (1 - a)(kp (z - 1) + ki T z)
    left = np.polymul([1, -a], [1, -1])
    left = np.polymul(left, [1] + [0]*delay)
    right = (1 - a)*np.array([KP + KI*period, -KP])
    return np.roots(np.polyadd(left, right))


def _orbit(be, delay, ratio=1.0):
    sim = P.Simulator(circuit(delay, ratio), T, {}, backend=be)
    return sim.steady_state(tol=1e-12)


def _nonzero(values):
    values = np.asarray(values, complex)
    return np.sort_complex(values[abs(values) > 1e-6])


def test_multipliers():
    worst, detail = 0., []
    for be in BACKENDS:
        for delay in (0, 1):
            orbit = _orbit(be, delay)
            st = floquet(orbit)
            ref = np.sort_complex(characteristic_roots(delay))
            got = _nonzero(st.multipliers)
            assert len(got) == len(ref), (be, delay, st.multipliers, ref)
            worst = max(worst, relative(got, ref))
            # the variational period map of the harmonic model (register reset maps in the saltation chain)
            model = linearize(orbit, {"ref": Source("Vr")}, {"out": "v(out)"})
            got = _nonzero(model.sampled().poles)
            worst = max(worst, relative(got, ref))
            detail.append(f"{be}/d{delay}")
    return worst, 1e-9, *detail


def test_loop_gains():
    f = np.array([3.0, 70.0, 700.0, 2100.0, 4900.0])
    worst = 0.
    for be in BACKENDS:
        for delay in (0, 1):
            orbit = _orbit(be, delay)
            held = "d.y0" if delay else "pi.y0"
            model = linearize(orbit, {"digital": Register(held), "analog": Source("Vi"), "ref": Source("Vr")},
                              {"out": "v(out)", "sense": "v(sense)"})
            L, measured, reference = closed_form(f, delay)
            worst = max(worst, relative(model.digital_loop_gain("digital", f), L))
            probe = Injection("analog", returned="out", driven="sense")
            worst = max(worst, relative(model.loop_gain(probe, f), measured))
            worst = max(worst, relative(model.transfer("ref", "out", f), reference))
    return worst, 1e-9


def test_reference_sidebands():
    f = np.array([70.0, 2100.0])
    worst = 0.
    for be in BACKENDS:
        orbit = _orbit(be, 1)
        model = linearize(orbit, {"ref": Source("Vr")}, {"out": "v(out)"})
        bands = model.sidebands(f, (-2, -1, 1, 3))
        s = 2j*np.pi*f
        z = np.exp(s*T)
        L, _, _ = closed_form(f, 1)
        C_z = (KP + KI*T*z/(z - 1))/z
        for k, h in bands.items():
            sk = s + 2j*np.pi*k/T
            ref = C_z*(1/(1 + sk*TAU))*(1 - np.exp(-sk*T))/sk/T/(1 + L)
            worst = max(worst, relative(h[..., 0, 0], ref))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(run(globals()))
