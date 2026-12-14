"""Segment devices of the registry (pwlr, pwlmap, limiter, ratelimiter, clampint, lq, nmos_sat / pmos_sat, njfet /
pjfet): closed forms on both backends, the core API and the netlist X card giving the same numbers."""
from tests.support.numeric import finite_max
import warnings

import numpy as np
from .checks import error

import pwlsim as P
import pwlx.netlist as N
from pwlx.devices.library import add_device

BACKENDS = ("python", "cpp")


def _sweep(be, kind, params, vgs, sign=1.):
    """drain swept -5 .. 5 V behind 1 mOhm at a fixed gate voltage: (v(d, s), channel current)"""
    c = P.Circuit()
    c.V("Vg", "g", "0", vgs)
    c.V("Vd", "a", "0", P.PWL([0., 1.], [-5., 5.]))
    c.R("Rd", "a", "d", 1e-3)
    add_device(c, kind, "Q", "d", "g", "0", **params)
    r = P.Simulator(c, 1., {}, backend=be).transient(1., nsamp=200)
    return r.samples("v(d)")[1], r.samples("Q.i")[1]


def test_mosfet_saturation_region():
    """nmos_sat ron 0.1, vth 2, gm 1 at v_gs 5 V: i = clip(10 v_ds, -3, 3); pmos_sat mirrored (v_gs -5 V); a gate below
    threshold blocks both directions; imax caps the saturation current"""
    worst = 0.
    for be in BACKENDS:
        v, i = _sweep(be, "nmos_sat", dict(ron=.1, vth=2., gm=1.), 5.)
        worst = finite_max(worst, error(i, np.clip(v / .1, -3., 3.), 3.))
        v, i = _sweep(be, "pmos_sat", dict(ron=.1, vth=2., gm=1.), -5.)
        worst = finite_max(worst, error(i, np.clip(v / .1, -3., 3.), 3.))
        v, i = _sweep(be, "nmos_sat", dict(ron=.1, vth=2., gm=1.), 1.)
        worst = finite_max(worst, error(i, 0. * v, 3.))
        v, i = _sweep(be, "nmos_sat", dict(ron=.1, vth=2., gm=1., imax=1.5), 5.)
        worst = finite_max(worst, error(i, np.clip(v / .1, -1.5, 1.5), 3.))
    return worst, 1e-13


def test_jfet_pinch_off():
    """njfet ron 1, vp -2, idss 1: isat = 0.5 (v_gs + 2) up to 1 A at v_gs = 0; at v_gs -1 V i = clip(v_ds, -0.5,
    0.5); below pinch-off no current; at v_gs 0 the full idss"""
    worst = 0.
    for be in BACKENDS:
        for vgs, isat in ((-1., .5), (-3., 0.), (0., 1.), (.5, 1.)):
            v, i = _sweep(be, "njfet", dict(ron=1., vp=-2., idss=1.), vgs)
            worst = finite_max(worst, error(i, np.clip(v, -isat, isat), 1.))
    return worst, 1e-13


def test_segment_cards_and_core_api():
    """the X card of each segment device and the Circuit method of the same element give the same samples"""
    pairs = [
        ("Vs a 0 SIN(0 2 1k)\nRs a 0 1\nXl a 0 o limiter lo=-.5 hi=1\nRo o 0 1\n.tran 1m",
         lambda c: (c.V("Vs", "a", "0", P.Sine(2., 1e3)), c.R("Rs", "a", "0", 1.), c.Limiter("L", "v(a)", -.5, 1.),
                    c.E("Eo", "o", "0", "L.y0"), c.R("Ro", "o", "0", 1.)), "v(o)"),
        ("Vs a 0 PWL(0 -2 1m 2)\nRs a b .5\nXr b 0 pwlr v1=-1 i1=-.01 v2=0 i2=0 v3=.7 i3=.007 v4=1.5 i4=1\n.tran 1m",
         lambda c: (c.V("Vs", "a", "0", P.PWL([0., 1e-3], [-2., 2.])), c.R("Rs", "a", "b", .5),
                    c.PWLR("R", "b", "0", [-1., 0., .7, 1.5], [-.01, 0., .007, 1.])), "v(b)"),
        ("Vs a 0 2\nR a b 1\nXl b 0 lq i1=-2 f1=-1.1 i2=-1 f2=-1 i3=1 f3=1 i4=2 f4=1.1\n.tran 2",
         lambda c: (c.V("Vs", "a", "0", 2.), c.R("R", "a", "b", 1.),
                    c.LQ("L", "b", "0", [-2., -1., 1., 2.], [-1.1, -1., 1., 1.1])), "v(b)"),
        ("Vs a 0 SIN(0 1 1k)\nRs a 0 1\nXi a 0 o clampint gain=1e4 lo=-.5 hi=1\nRo o 0 1\n.tran 1m",
         lambda c: (c.V("Vs", "a", "0", P.Sine(1., 1e3)), c.R("Rs", "a", "0", 1.),
                    c.Integrator("I", "v(a)", gain=1e4, lower=-.5, upper=1.), c.E("Eo", "o", "0", "I.y0"),
                    c.R("Ro", "o", "0", 1.)), "v(o)"),
        ("Vs a 0 PWL(0 0 1n 1)\nRs a 0 1\nXr a 0 o ratelimiter rise=2k fall=3k\nRo o 0 1\n.tran 1m",
         lambda c: (c.V("Vs", "a", "0", P.PWL([0., 1e-9], [0., 1.])), c.R("Rs", "a", "0", 1.),
                    c.RateLimiter("R", "v(a)", 2e3, 3e3), c.E("Eo", "o", "0", "R.y0"), c.R("Ro", "o", "0", 1.)), "v(o)"),
    ]
    worst = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text, build, probe in pairs:
            deck = N.elaborate(N.parse(text))
            stop = deck.analysis.values[0]
            a = N.simulator(deck).transient(stop, nsamp=64)
            c = P.Circuit()
            build(c)
            b = P.Simulator(c, stop, {}).transient(stop, nsamp=64)
            ya, yb = a.samples(probe)[1], b.samples(probe)[1]
            worst = finite_max(worst, error(ya, yb, finite_max(1., float(np.max(np.abs(yb))))))
    return worst, 1e-12
