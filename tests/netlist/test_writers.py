"""Serialization properties and independent target-text/constitutive checks."""
import math
import random
import re

import numpy as np

from .checks import bits, close, run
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


def _same_run(a, b, names):
    bits(a.x0, b.x0)
    bits(a.x1, b.x1)
    for name in names:
        for x, y in zip(a.wave(name), b.wave(name)):
            bits(x, y)
        bits(a.integral(name), b.integral(name))
        bits(a.rms(name), b.rms(name))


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
            _same_run(fn(s0), fn(s1), ["winding.i", "v(a)", "v(out.$+)"])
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


TESTS = [canonical_random, native_specials, external_native_cards, target_source_laws]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
