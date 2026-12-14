"""Public-element experiments for CAPABILITY.md. Benchmarks use passive sign convention."""

from tests.support.numeric import finite_max
from .checks import error, run
import math

import numpy as np
import pwlsim as P


def test_sources_resistance_capacitance():
    """KCL gives RC dv/dt + v = V + RI. The zero-ohm link carries (V-v)/R."""
    c = P.Circuit()
    c.V("supply", "p", 0, 7)
    c.R("link", "p", "a", 0)
    c.R("r", "a", "b", 3)
    c.R("open", "b", 0, math.inf)
    c.I("bias", 0, "b", 0.4)
    c.C("c", "b", 0, 0.02, v0=2)
    sim = P.Simulator(c, 0.1)
    worst = 0.0
    for v in (7, 11):
        c.set("supply", v)
        r = sim.transient(0.1)
        t, actual = r.samples("c.v")
        final = v + 3 * 0.4
        ref = final + (2 - final) * np.exp(-t / 0.06)
        worst = finite_max(worst, error(actual, ref), error(r.samples("link.i")[1], (v-ref)/3),
                    error(r.integral("open.i"), 0, 1))
    return worst, 1e-11


def test_charge_segments_and_extensions():
    """At 1 A, t = q(v)-q(-1). Slopes 2,1 F extend to v=-1 and v=5."""
    c = P.Circuit()
    table = [(0, 0), (1, 2), (3, 4)]
    c.CQ("c", "n", 0, table, v0=-1)
    c.I("i", 0, "n", 1)
    r = P.Simulator(c, 8).transient(8)
    t, v = r.samples("c.v")
    voltage = np.where(t <= 4, -1 + t/2, t - 3)
    # E(5) = 2*(1^2)/2 + (5^2-1)/2. E(-1) = 2*(-1)^2/2.
    return finite_max(error(v, voltage), error(r.value("c.q", "end"), 6),
               error(r.stored_energy(), 13), error(r.energy("c"), 12),
               error(P.cq_capacitance(table, 1), 1.5)), 1e-10


def test_clocked_switch_and_diode_iv():
    """A 3-ohm load sets on/off currents. In forward bias, i=(V-Vf)/(R+rd)."""
    c = P.Circuit()
    c.V("v", "p", 0, 6)
    c.SW("s", "p", "n", 0, math.inf, "gate")
    c.R("r", "n", 0, 3)
    c.R("rd", "p", "a", 3)
    c.D("d", "a", 0, 0.8, 0.2, 600)
    sim = P.Simulator(c, 1, {"gate": [(0, 0.4)]})
    r = sim.transient(1)
    c.set("v", -6)
    rev = sim.transient(1)
    return finite_max(error(r.integral("s.i"), 0.8), error(r.avg("d.i"), 5.2/3.2),
               error(rev.avg("d.i"), -6/603)), 1e-12


def test_stored_diode_charge():
    """A fixed forward current gives q(t)=I*tau+(q0-I*tau)*exp(-t/tau)."""
    c = P.Circuit()
    c.I("drive", 0, "a", 2)
    c.D("d", "a", 0, 0.7, 0.05, 1e6, tau=2e-6, q0=1e-6)
    r = P.Simulator(c, 4e-6).transient(4e-6)
    t, q = r.samples("d.q")
    return finite_max(error(q, 4e-6 - 3e-6*np.exp(-t/2e-6)), error(r.avg("d.v"), 0.8)), 1e-11


def test_coupling_and_turns():
    """Port equations give Z_in=jw L11 + (wM)^2/(R+jw L22). XF reflects R/n^2."""
    f = np.array([70., 280., 1100.])
    w = 2*np.pi*f
    c = P.Circuit()
    c.V("v", "p", 0, 0)
    c.L("pL", "p", 0, 1)
    c.L("sL", "s", 0, 1)
    c.K("core", ["pL", "sL"], [[.02, -.009], [-.009, .01]])
    c.R("load", "s", 0, 7)
    r = P.ac_analysis(c, f, {"v": 1})
    zin = 1j*w*.02 + (w*.009)**2/(7+1j*w*.01)
    c = P.Circuit()
    c.V("v", "p", 0, 0)
    c.XF("x", [("p", 0, 2), ("s", 0, -3), ("t", 0, 1)])
    c.R("load", "s", 0, 9)
    x = P.ac_analysis(c, f, {"v": 1})
    return finite_max(error(r.zin("v"), zin, np.abs(zin)), error(x.zin("v"), 4),
               error(x.v("s"), -1.5), error(x.v("t"), .5)), 1e-11


def test_directed_gate_crossings():
    """Undamped LC gives v=sin(t). A relay sets and resets at +0.4 and -0.4."""
    c = P.Circuit()
    c.C("c", "n", 0, 1)
    c.L("l", "n", 0, 1, i0=-1)
    c.V("v", "p", 0, 1)
    c.SW("relay", "p", "a", 0, math.inf, "g")
    c.R("load", "a", 0, 1)
    sim = P.Simulator(c, 6)
    sim.add_trigger("up", "c.v", "g", 1, direction=1, const=-.4)
    sim.add_trigger("down", "c.v", "g", 0, direction=-1, const=.4)
    r = sim.transient(6)
    crossings = [e["t"] for e in r.switching("relay")]
    assert len(crossings) == 2
    return error(crossings, [math.asin(.4), math.pi + math.asin(.4)]), 1e-10


def test_builtin_mosfet_and_digitization():
    """The native fitter holds the first positive C to zero, sorts voltages and
    integrates trapezoids. AC with a blocked body diode sees the output slope.
    Reverse DC bias through a resistor drives the body from source to drain.
    """
    table = P.qv_from_cv([5., 1., 3.], np.array([1., 5., 3.])*1e-9)
    expected_q = np.array([0., 5., 13., 17.])*1e-9
    worst = error(np.asarray(table)[:,1], expected_q)
    c = P.Circuit()
    c.V("drive", "d", 0, 0)
    parts = c.mosfet("q", "d", 0, "g", .2, table, dict(vf=.55, ron=.1, roff=math.inf), math.inf)
    for v, expected in ((-2., 5.), (2., 4.), (3., 3.), (8., 2.)):
        f = 2e5
        ac = P.ac_analysis(c, f, {"drive": 1}, bias={parts["coss"]: v})
        worst = finite_max(worst, error(-ac.i("drive")/(2j*np.pi*f), expected*1e-9))
    c = P.Circuit()
    c.V("sink", "a", 0, -4.75)
    c.R("r", "a", "d", 2.)
    parts = c.mosfet("q", "d", 0, "g", .2, None, dict(vf=.55, ron=.1, roff=math.inf), math.inf)
    r = P.Simulator(c, 1e-3, {"g": 0}).transient(1e-3)
    return finite_max(worst, error(r.avg(parts["bd"]+".i"), 2.)), 1e-12


def test_admissible_storage_tables():
    """Strict dQ/dV>0 and positive-definite L ensure positive incremental energy.
    Check the primitive rejections and the ideal signed-turns limit using XF.
    """
    for table in ([(0,0),(0,1)], [(0,0),(1,-1)], [(0,.2),(1,1)], [(1,1),(2,2)]):
        try:
            P.Circuit().CQ("c", "a", 0, table)
        except P.PWLError:
            pass
        else:
            raise AssertionError("inadmissible charge table was accepted")
    for matrix in ([[1.,1.],[1.,1.]], [[1.,.8],[.6,1.]], [[1.,1.2],[1.2,1.]]):
        c = P.Circuit()
        c.L("p", "a", 0, 1.)
        c.L("s", "b", 0, 1.)
        c.K("k", ["p","s"], matrix)
        try:
            P.Simulator(c, .01)
        except P.PWLError:
            pass
        else:
            raise AssertionError("inadmissible mutual-inductance matrix was compiled")
    c = P.Circuit()
    c.XF("T", [("a",0,1),("b",0,-1)])
    c.R("load", "b", 0, 7.)
    c.V("drive", "a", 0, 0.)
    return error(P.ac_analysis(c, 500., {"drive": 1.}).zin("drive"), 7.), 1e-12


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
