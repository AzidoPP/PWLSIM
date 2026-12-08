"""Ideal switched cells and independent two-state reference equations in SI units."""

from ._support import np
from scipy.linalg import expm
from scipy.optimize import root

import pwlsim as P


T, L, C, VG, DUTY = 10e-6, 22e-6, 8e-6, 12., .38


def converter(kind, load, duty=DUTY, vg=VG, *, period=T, ind=L, dcm=False, esr=0., sink=0.,
              rectifier_reverse=None, rectifier_on=0.):
    c = P.Circuit(kind)
    c.V("Vg", "g", "0", vg)
    port, common = ("0", "o") if kind == "buck-boost" else ("o", "0")
    if kind == "buck":
        winding, high, low = ("s", "o"), ("g", "s"), ("0", "s")
    elif kind == "boost":
        winding, high, low = ("g", "s"), ("s", "0"), ("s", "o")
    elif kind == "buck-boost":
        winding, high, low = ("s", "0"), ("g", "s"), ("o", "s")
    else:
        raise ValueError(kind)
    c.L("L", *winding, ind)
    c.C("C", "cap" if esr else port, common, C)
    if esr:
        c.R("ESR", port, "cap", esr)
    c.R("Load", port, common, load)
    c.I("Sink", port, common, sink)
    c.SW("S", *high, 0., np.inf, "hi")
    if rectifier_reverse is None:
        c.SW("Rect", *low, 0., np.inf, "lo")
    else:
        c.D("Rect", *low, 0., rectifier_on, rectifier_reverse)
    sim = P.Simulator(c, period, P.pwm(period, duty, hi="hi", lo="lo" if rectifier_reverse is None else None),
                      steps=40, tol_event=period * 1e-14)
    if dcm and rectifier_reverse is None:
        sim.add_trigger("current zero", "L.i", "lo", 0, direction=-1)
    return sim


def fields(kind, load):
    """i'= (p Vg - q v)/L, v'= (q i - v/R)/C in the on and off states."""
    on = (1., float(kind == "buck"))
    off = (float(kind == "boost"), 1.)
    mats = []
    for p, q in (on, off):
        mats.append(np.array([[0., -q / L, p * VG / L], [q / C, -1 / (load * C), 0.],
                              [0., 0., 0.]]))
    return mats


def reference(kind, load, dcm):
    """CCM fixed point of two affine propagators. In DCM two scalar equations set
    i(t_zero)=0 and v(T)=v(0), with an RC discharge after t_zero."""
    on, off = fields(kind, load)
    ea = expm(on * DUTY * T)
    if dcm:
        def residual(pair):
            v, free = pair
            at_zero = expm(off * free * T) @ ea @ [0., v, 1.]
            return [at_zero[0], at_zero[1] * np.exp(-(1-DUTY-free)*T/(load*C)) - v]

        m = DUTY / (1 - DUTY) if kind == "buck-boost" else 1.
        sol = root(residual, [m * VG, .2], tol=1e-12)
        v, free = sol.x
        assert max(abs(np.array(residual(sol.x)))) < 2e-12 and 0 < free < 1 - DUTY
        x = np.array([0., v])
        eb = expm(off * free * T)
        zero_tail = np.diag([0., np.exp(-(1-DUTY-free)*T/(load*C))])
        tail = zero_tail @ eb[:2, :2]
    else:
        eb = expm(off * (1 - DUTY) * T)
        whole = eb @ ea
        x = np.linalg.solve(np.eye(2) - whole[:2, :2], whole[:2, 2])
        tail = eb[:2, :2]
    edge = ea @ np.r_[x, 1.]
    a = tail @ ea[:2, :2]
    bd = tail @ ((on - off) @ edge)[:2] * T
    bg = (np.eye(2) - a) @ x / VG
    return x, a, np.column_stack([bd, bg])
