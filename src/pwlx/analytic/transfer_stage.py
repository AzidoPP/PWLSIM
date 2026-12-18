"""Four-state transfer-capacitor power stages with explicit copper and capacitor ESR."""
from dataclasses import dataclass

import numpy as np
import pwlsim as P


@dataclass(frozen=True)
class TransferParts:
    supply: float = 6.
    period: float = 0.12
    duty: float = 0.45
    l1: float = 0.55
    l2: float = 0.37
    transfer_c: float = 0.27
    output_c: float = 0.16
    load: float = 2.6
    r1: float = 0.055
    r2: float = 0.04
    transfer_esr: float = 0.13
    output_esr: float = 0.09
    switch_r: float = 0.067
    diode_r: float = 0.041
    diode_drop: float = 0.26


def simulator(cuk, p, *, reverse_r=np.inf, zero_current_switch=False, reduce=False, precision=None):
    c = P.Circuit()
    c.V("E", "p", "0", p.supply)
    c.L("A", "p", "w1", p.l1)
    c.R("Ra", "w1", "a", p.r1)
    c.SW("Q", "a", "0", p.switch_r, np.inf, gate="g")
    c.R("Rt", "a", "tc", p.transfer_esr)
    c.C("Ct", "tc", "b", p.transfer_c)
    c.L("B", "out" if cuk else "0", "w2", p.l2)
    c.R("Rb", "w2", "b", p.r2)
    if zero_current_switch:
        c.SW("D","b","0" if cuk else "out",0.,np.inf,gate="rect")
    else:
        c.D("D", "b", "0" if cuk else "out", p.diode_drop, p.diode_r, reverse_r)
    pos, neg = ("0", "out") if cuk else ("out", "0")
    c.R("Ro", pos, "oc", p.output_esr)
    c.C("Co", "oc", neg, p.output_c)
    c.R("load", pos, neg, p.load)
    edge = p.duty*p.period
    gates = {"g": [(0., edge)]}
    if zero_current_switch:
        gates["rect"] = [(edge,p.period)]
    sim = P.Simulator(c,p.period,gates,steps=31,reduce=reduce,precision=precision)
    if zero_current_switch:
        sim.add_trigger("sum-zero","A.i + B.i","rect",0,direction=-1)
    return sim


def intervals(cuk, p):
    """KCL rows on [i₁,i₂,vtransfer,voutput,1], with internal capacitor voltages."""
    i1, i2, vt, vo, one = np.eye(5)
    stages, branch_rows = [], []
    for on in (True, False):
        it = -i2 if on else i1
        injected = i2 if cuk else (not on)*(i1+i2)
        io = (p.load*injected-vo)/(p.load+p.output_esr)
        u = vo+p.output_esr*io
        transfer_v = vt+p.transfer_esr*it
        if on:
            a = p.switch_r*(i1+i2)
            b = a-transfer_v
        else:
            b = p.diode_drop*one+p.diode_r*(i1+i2)+(0 if cuk else u)
            a = b+transfer_v
        rows = np.vstack(((p.supply*one-a-p.r1*i1)/p.l1, ((-u if cuk else 0)-b-p.r2*i2)/p.l2,
                          it/p.transfer_c, io/p.output_c))
        stages.append((rows[:, :4], rows[:, 4], p.period*(p.duty if on else 1-p.duty)))
        currents = {"A": i1, "Ra": i1, "B": i2, "Rb": i2, "E": -i1, "Q": on*(i1+i2),
                    "D": (not on)*(i1+i2), "Ct": it, "Rt": it, "Co": io, "Ro": io, "load": u/p.load}
        branch_rows.append((currents, {"load.v": u, "Co.v": vo, "Ct.v": vt, "A.i": i1, "B.i": i2}))
    return stages, branch_rows
