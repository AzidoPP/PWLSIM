"""Closed-form complex impedances and an exhaustive nonnegative fit reference."""

from tests.support.numeric import finite_max
from .checks import error, run
from itertools import combinations
import math

import numpy as np
import pwlsim as P
from pwlx.devices import (ESRLadder, FosterBranch, add_capacitor, add_esr_ladder, add_inductor, add_pcb_loop,
                          add_resistor_network, add_winding_capacitances, ceramic_curve, fit_esr)


def impedance(c, f, bias=None):
    c.V("ac", "p", 0, 0)
    return P.ac_analysis(c, f, {"ac": 1}, bias=bias).zin("ac")


def test_foster_esr():
    """Z=Rbase+1/(1/Rc+jwC)+1/(1/Rl+1/(jwL)). Fit the real component
    and check the independently stamped complex impedance on shifted frequencies.
    """
    r0, rc, cc, rl, ll = .024, .18, 270e-6, .09, 33e-9
    f = np.geomspace(15, 15e6, 97)
    def z(f):
        jw = 2j*np.pi*f
        return r0 + 1/(1/rc+jw*cc) + 1/(1/rl+1/(jw*ll))
    fit = fit_esr(f, z(f).real, rc_hz=[1/(2*np.pi*rc*cc)], rl_hz=[rl/(2*np.pi*ll)])
    c = P.Circuit()
    add_esr_ladder(c, "loss", "p", 0, fit.ladder)
    other = f*1.07
    ref = z(other)
    return finite_max(fit.max_relative, error(impedance(c, other), ref, abs(ref))), 1e-12


def test_noisy_esr_residual():
    """Enumerate every active subset of three R coefficients. Solve each feasible
    unconstrained fit with SVD and select the least squared fractional error.
    """
    f = np.geomspace(200, 2e6, 37)
    gain = np.column_stack([np.ones_like(f), 1/(1+(f/2e3)**2), 1/(1+(200e3/f)**2)])
    measured = (gain @ np.array([.06, .135, .10]))*(1+.013*np.sin(np.log(f)*3))
    a = gain / measured[:, None]
    best = math.inf
    for size in (1, 2, 3):
        for subset in combinations(range(3), size):
            design = a[:, subset]
            c = np.linalg.lstsq(design, np.ones(len(f)), rcond=None)[0]
            if np.all(c >= 0):
                best = min(best, np.sqrt(np.mean((design@c-1)**2)))
    fit = fit_esr(f, measured, rc_hz=[2e3], rl_hz=[200e3])
    err = fit.ladder.impedance(f).real / measured-1
    return finite_max(error(fit.rms_relative, best), error(fit.max_relative, finite_max(abs(err)))), 1e-12


def test_identified_esr_poles():
    """A 1.6 kHz dielectric pole and a 280 kHz inductive pole generate a noiseless
    real ESR trace. Recover both from offset initial estimates and compare the full
    complex impedance on an independent frequency grid.
    """
    f = np.geomspace(70., 8e6, 100)
    def reference(freq):
        return .038 + .15/(1+1j*freq/1600) + .095/(1+280000/(1j*freq))
    r = reference(f).real
    fit = fit_esr(f, r, rc_hz=[650.], rl_hz=[8e5], refine=True)
    assert fit.refinement_converged
    corners = [p.corner_hz for p in fit.ladder.branches]
    expected = [1600., 280000.]
    ports = P.Circuit()
    add_esr_ladder(ports, "esr", "p", 0, fit.ladder)
    other = f*1.11
    z = reference(other)
    flat = fit_esr(f, np.full_like(f, .12), rc_hz=[300, 1200], rl_hz=[300, 1200], refine=True)
    assert not flat.ladder.branches
    return finite_max(error(corners, expected, expected), error(impedance(ports, other), z, abs(z)),
               error(flat.ladder.resistance, .12), fit.max_relative), 1e-11


def test_esr_step_work():
    """A current step through R||C gives v=IR(1-e^-t/τ), through R||L gives
    v=IR e^-t/τ. The two endpoint energies follow from capacitor voltage and
    inductor current. The net source work also includes the three resistor heats.
    """
    cx, lx, rc, rl, r0, i = 2e-6, .7e-6, .13, .08, .035, 1.9
    # pole time constants are Rc*C and L/Rl respectively
    tc, tl = rc*cx, lx/rl
    model = ESRLadder(r0, (FosterBranch("RC", rc, 1/(2*np.pi*tc)), FosterBranch("RL", rl, 1/(2*np.pi*tl))))
    c = P.Circuit()
    c.I("drive", 0, "p", i)
    add_esr_ladder(c, "esr", "p", 0, model)
    end = 6e-6
    r = P.Simulator(c, end, steps=80).transient(end)
    t, v = r.samples("v(p)")
    expected_v = i*(r0+rc*(-np.expm1(-t/tc))+rl*np.exp(-t/tl))
    charge_v, coil_i = i*rc*(-math.expm1(-end/tc)), i*(-math.expm1(-end/tl))
    stored = .5*(cx*charge_v**2+lx*coil_i**2)
    work = i*i*(r0*end+rc*(end+tc*math.expm1(-end/tc))-rl*tl*math.expm1(-end/tl))
    return finite_max(error(v, expected_v), error(r.stored_energy(), stored),
               error(-r.energy("drive"), work), r.balance()["rel"]), 1e-11


def test_ceramic_esr_esl():
    """dQ/dV is even. Each input interval has the exact mean of its two measured
    capacitances. Series R, L and the bias-dependent C share the phasor current.
    """
    cap = ceramic_curve([0, 3, 9, 18], np.array([4.7, 4.3, 2.2, 1.4])*1e-6, 3)
    esr, esl = .035, 2.2e-9
    f = np.geomspace(100, 100e6, 93)
    jw = 2j*np.pi*f
    worst = 0.
    for voltage, value in ((-30., 1.8), (-6., 3.25), (-1., 4.5), (0., 4.5), (3., 3.875), (15., 1.8)):
        c = P.Circuit()
        add_capacitor(c, "cer", "p", 0, cap, esr=esr, esl=esl)
        ref = esr + jw*esl + 1/(jw*value*1e-6)
        worst = finite_max(worst, error(impedance(c, f, {"cer": voltage}), ref, abs(ref)))
    return worst, 1e-11


def test_winding_and_trace_impedance():
    """(DCR+jwL)||1/(jwCp) for a winding. Opposite trace currents give
    λ_loop=(Lf+Lr-2M)i and Z_loop=R+jw(Lf+Lr-2M).
    """
    f = np.geomspace(12, 50e6, 91)
    jw = 2j*np.pi*f
    c = P.Circuit()
    add_inductor(c, "l", "p", 0, 75e-6, dcr=.65, winding_c=11e-12)
    z = 1/(1/(.65+jw*75e-6) + jw*11e-12)
    winding = error(impedance(c, f), z, abs(z))
    c = P.Circuit()
    add_pcb_loop(c, "loop", "p", 0, forward_l=8e-9, return_l=7e-9, mutual=4.8e-9, resistance=.018)
    ref = .018+jw*5.4e-9
    return finite_max(winding, error(impedance(c, f), ref, abs(ref))), 1e-12


def test_interwinding_admittance():
    """With winding B shorted an AC drive on A makes I_Bsource=jw*C_AB, and
    I_Asource=-jw*(C_Agnd+C_AB). B-to-ground capacitance has zero voltage.
    """
    f = np.geomspace(30, 20e6, 27)
    c = P.Circuit()
    c.V("a", "x", 0, 0)
    c.V("b", "y", 0, 0)
    add_winding_capacitances(c, "stray", [("x", "y", 20e-12), ("x", 0, 8e-12), ("y", 0, 13e-12)])
    r = P.ac_analysis(c, f, {"a": 1})
    jw = 2j*np.pi*f
    return finite_max(error(r.i("a")/jw, -28e-12), error(r.i("b")/jw, 20e-12)), 1e-12


def test_resistor_network():
    """The two bridge dividers present a Thévenin source to the link resistor.
    Its current is (Vleft-Vright)/(Rlink+Rth_left+Rth_right).
    """
    c = P.Circuit()
    c.V("source", "p", 0, 0)
    add_resistor_network(c, "b", [("l1", "p", "l", 22), ("l2", "l", 0, 33), ("r1", "p", "r", 36),
                                 ("r2", "r", 0, 12), ("link", "l", "r", 18)])
    r = P.ac_analysis(c, [1, 1e3, 1e6], {"source": 7})
    current = 7*(33/55-12/48)/(18+22*33/55+36*12/48)
    return error(r.i("b.link"), current), 1e-12


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
