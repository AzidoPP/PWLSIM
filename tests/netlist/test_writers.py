"""Serialization properties and independent target-text/constitutive checks."""
import math
import random
import re

import numpy as np

from tests.support import bars
from .checks import agree, bits, close, run
import pwlsim as P
from pwlx.netlist import (elaborate, parse, simulator, to_circuit, write,
                          write_ngspice, write_simplis)
from pwlx.netlist._engine_access import compiled_matrices


def _same_circuit(a, b):
    assert a.title == b.title and len(a.elements) == len(b.elements)
    for x, y in zip(a.elements, b.elements):
        assert (x.name, x.kind, x.n1, x.n2) == (y.name, y.kind, y.n1, y.n2)
        assert x.p.keys() == y.p.keys()
        for key in x.p:
            if isinstance(x.p[key], float):
                bits(x.p[key], y.p[key])
            else:
                assert x.p[key] == y.p[key]
        if x.kind == "XF":
            assert x.val == y.val
        elif x.val is not None:
            bits(x.val, y.val)


def _same_run(a, b, names, T):
    # a circuit vs its written-and-read copy: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    agree(a.x0, b.x0, what="x0")
    agree(a.x1, b.x1, what="x1")
    for name in names:
        for x, y in zip(a.wave(name), b.wave(name)):
            agree(x, y, what=name)
        peak = bars.scale_of(a.wave(name)[-1], b.wave(name)[-1])
        # a near-zero integral or rms is measured against the waveform's peak (times the span), not against itself
        agree(a.integral(name), b.integral(name), scale=peak*T, what=name+" integral")
        agree(a.rms(name), b.rms(name), scale=peak, what=name+" rms")


def canonical_random():
    """Binary64 canonicalization must preserve the original engine's row order and values."""
    rng = random.Random(104742)
    for i in range(64):
        c = P.Circuit('quoted "title"\nline '+str(i))
        p, x, y = "A", "a", "out.$+"
        c.V("Source α", p, 0, rng.randrange(-16, 24) + .125)
        c.R("wire.$+:", p, x, rng.uniform(1., 6.))
        c.L("winding", x, y, rng.uniform(.3e-3, 3e-3), i0=rng.uniform(-1., 1.))
        c.C("xgate;[]", y, 0, rng.uniform(.6e-6, 4e-6), v0=rng.uniform(-2., 2.))
        c.R("A", y, 0, rng.uniform(8., 32.))
        c.I("a", 0, y, rng.random())
        T = 1e-4
        gates = {}
        if i % 2:
            c.SW("Extra.r", p, y, 2., 100., gate='PWM "G"')
            gates['PWM "G"'] = [(T*.25, T*.75)]
        s = write(c, period=T, gates=gates, tran_stop=T)
        d = elaborate(parse(s))
        b = to_circuit(d)
        _same_circuit(c, b)
        assert write(d) == s
        s0, s1 = P.Simulator(c, T, gates), simulator(d)
        keys = [(0,), (1,)] if gates else [()]
        for key in keys:
            for m0, m1 in zip(compiled_matrices(s0, key), compiled_matrices(s1, key)):
                bits(m0, m1)
        for fn in (lambda sim: sim.transient(T, nsamp=16), lambda sim: sim.steady_state(nsamp=16)):
            _same_run(fn(s0), fn(s1), ["winding.i", "v(a)", "v(out.$+)"], T)
    return 0


def native_specials():
    c = P.Circuit()
    c.XF('t-m', [('p', '0', 2), ('n', '0', -3)])
    c.R('rO', 'n', 0, 2.)
    c.V('in', 'a', 0, -0.)
    c.R('Ri', 'a', 'p', 4.)
    c.CQ('junction', 'n', 0, [(-1., -2.), (0., 0.), (1., 4.)], v0=.25)
    c.L('la', 'a', 0, 3., i0=-.25)
    c.L('lb', 'n', 0, 5., i0=.25)
    c.K('matrix', ['lb', 'la'], [[2., -.2345678901234567], [-.2345678901234567, 4.]])
    c.D('reverse', '0', 'p', .7, .25, 100., tau=.1, q0=.05)
    c.D('ideal', 'n', 'p', 0., 0., math.inf)
    c.R('Open', 'p', 0, math.inf)
    b = to_circuit(elaborate(parse(write(c))))
    _same_circuit(c, b)
    return 0


def external_native_cards():
    """Check target XY/k/M polarity, full-matrix diagonal precedence and distinct target aliases."""
    c = P.Circuit("Lab")
    c.V("Vdrive", "A", 0, 5.)
    c.R("Rl", "a", "0", 10.)
    c.L("L1", "A", 0, 1e-3, i0=.2)
    c.L("L2", "a", 0, 2e-3)
    c.K("K1", ["L1","L2"], [[4e-3, -.003], [-.003, 9e-3]])
    c.D("d1", "a", 0, .5, .1, 1e6)
    c.SW("sw1", "A", "a", .25, 5e5, "g")
    c.CQ("charge", "a", 0, [(-2.,-1e-6),(0.,0.),(3.,3e-6)])
    c.XF("x1", [("A","0", 2), ("secondary","0",-4)])
    c.R("rs", "secondary", 0, 4.)
    gates = {"g":[(.8e-3, 1.25e-3)]}
    ng = write_ngspice(c, period=1e-3, gates=gates, tran_stop=2e-3)
    si = write_simplis(c, period=1e-3, gates=gates, tran_stop=2e-3)
    assert re.search(r"L1 A 0 0\.004 IC=0\.2", ng)
    assert re.search(r"L2 a_2 0 0\.009 IC=0\.0", ng)
    kval = float(re.search(r"(?im)^K\S* L1 L2 (\S+)", ng)[1])
    assert re.search(r"(?m)^b\S* 0 charge_\S+ I = pwl\(v\(a_2,0\),", ng) and " I = max(" in ng
    assert re.search(r"(?im)^e\S* \S+ 0 A 0 -2\.0", ng) and re.search(r"(?im)^f\S* A 0 v\S* 2\.0", ng)
    assert " r=0" in ng and ".tran " in ng and ng.endswith(".end\n")
    assert "M-L1-L2 -0.003" in si and "PWLC" in si and "VPWLR" in si and "N_WIND=2" in si
    assert "VCSW" in si and "PUL V1=0 V2=5" in si and si.endswith(".END\n")
    assert all(len(line) <= 160 for line in si.splitlines() if not line.startswith("*"))
    return close(kval, -.5, tol=3e-16)


def target_source_laws():
    """SIMPLIS phase-to-current VPWLR table reproduces a pulse's four affine segments."""
    d = elaborate(parse("""V1 a 0 PULSE(1 5 0 1m 2m 3m 10m)
R1 a 0 2
I2 0 b SIN(.1 .2 50 3m 4 30)
R2 b 0 3
V3 x 0 PWL(0 1 3m 7)
E1 o 0 a b 2
R3 o 0 4
.tran 10m"""))
    out = write_simplis(d)
    ng = write_ngspice(d)
    lines = re.sub(r"\n\+\s+", " ", out).splitlines()
    model = next(l for l in lines if " VPWLR " in l)
    xy = [(float(x), float(y)) for x,y in re.findall(r"X[0-9]+=([^ ]+) Y[0-9]+=([^ ]+)", model)]
    err = close(np.interp([.05,.25,.5,.9], *zip(*xy)), np.array([3.,5.,3.,1.]))
    assert any(" SIN " in l for l in lines) and any(" COS " in l for l in lines)
    # ngspice SIN holds VO before its delay, the netlist SIN holds VO + VA sin(phase): a delayed SIN with a phase
    # is written as the netlist formula (B-source) with a breakpoint at the delay
    assert "PWL NSEG=2" in out and " PULSE(" in ng and "(time < 0.003) ? (0.1+0.2*sin(0.5235987755982988))" in ng
    assert ".TRAN 0.01 0" in out and re.search(r"(?im)^E1 \d+ 0 \d+ \d+ 2$", out)
    return err


def simplis_ideal_limits():
    """SIMPLIS needs RON > 0, finite ROFF and HYSTWD > 0 (Reference Manual 4.2): a sensed switch without hysteresis
    and with r_on = 0 / r_off = inf is written with HYSTWD = 1e-9 x max(1, |threshold|), RON = r_min, ROFF = 1e12;
    an ideal diode's VPWLR on-slope is 1 / r_min; r_min is the writer's argument (default 1e-6 ohm)"""
    d = elaborate(parse("V1 a 0 PWL(0 0 1m 5)\nR1 a b 1k\nS1 b 0 a 0 sw\n.model sw SW(ron=0 roff=inf vt=2.5)\n"
                        "D1 b c dd\n.model dd D(vf=0 ron=0 roff=inf)\nR2 c 0 1k\n.tran 1m"))
    for r_min in (1e-6, 1e-10):
        out = re.sub(r"\n\+\s+", " ", write_simplis(d, r_min=r_min))
        model = next(l for l in out.splitlines() if l.startswith(".MODEL M_sense_"))
        assert f"RON={r_min:g}" in model and "ROFF=1000000000000" in model and "TH=2.5" in model, model
        assert "HYSTWD=2.5e-09" in model, model
        diode = next(l for l in out.splitlines() if " VPWLR " in l and "MD_" in l)
        slope = float(re.search(r"X2=1 Y2=([^ ]+)", diode)[1])
        close(slope, 1. / r_min, scale=1. / r_min, tol=1e-12)
    return 0.


def unwritable_circuit_content():
    """a writer that takes a Circuit refuses, naming the element, whatever it would have to leave out: the bridge a
    time-varying source (a constant is all it writes), every writer a block, a carrier and the discrete layer"""
    from pwlx import simplis_bridge as SB
    from pwlx.netlist.syntax import ExportError

    def base(source=1.):
        c = P.Circuit("rc")
        c.V("Vin", "in", 0, source)
        c.R("R1", "in", "out", 1e3)
        c.C("C1", "out", 0, 1e-6)
        return c

    writers = (write, write_ngspice, write_simplis)
    for name, add in (("integ", lambda c: c.Integrator("integ", "v(out)")),
                      ("filter", lambda c: c.TF("filter", "v(out)", [1.], [1e-3, 1.])),
                      ("slew", lambda c: c.RateLimiter("slew", "v(out)", 1e3, 1e3)),
                      ("ramp", lambda c: c.Carrier("ramp", P.Sawtooth(0., 1., 1e-4))),
                      ("over", lambda c: c.Comparator("over", "v(out)", .5)),
                      ("tick", lambda c: c.Clock("tick", 1e-4)),
                      ("drive", lambda c: c.LogicSource("drive", "d", 0, "bit", 0., 5., rout=1.))):
        c = base()
        add(c)
        for writer in writers:
            try:
                writer(c, tran_stop=1e-3)
            except ExportError as error:
                assert name in str(error), (writer.__name__, error)
            else:
                raise AssertionError(f"{writer.__name__} wrote a circuit with {name}")
        try:
            SB.export(c, 1e-4, {}, "tran", tran=dict(t_stop=1e-3), precision="full")
        except SB.ExportError as error:
            assert name in str(error), error
        else:
            raise AssertionError(f"simplis_bridge.export wrote a circuit with {name}")
    driven = base(P.Sine(1., 1e3))
    assert "sin" in write(driven, tran_stop=1e-3).lower()
    try:
        SB.export(driven, 1e-3, {}, "tran", tran=dict(t_stop=1e-3), precision="full")
    except SB.ExportError as error:
        assert "Vin" in str(error), error
    else:
        raise AssertionError("simplis_bridge.export wrote a driven source as its offset")

TESTS = [canonical_random, native_specials, external_native_cards, target_source_laws, simplis_ideal_limits,
         unwritable_circuit_content]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
