"""Capacitors, windings, loop inductance and resistor networks with explicit parasitics."""

import math

import numpy as np

from .assembly import circuit_macro
from .charge import ChargeCurve
from .esr import ESRLadder, add_esr_ladder
from .fitting import fit_cv


def ceramic_curve(voltage, capacitance, segments, *, c_zero=None):
    """Fit differential C(|V|) and reflect Q to give even capacitance on both polarities."""
    positive = fit_cv(voltage, capacitance, segments, c_zero=c_zero)
    return ChargeCurve(np.r_[-positive.voltage[:0:-1], positive.voltage],
                       np.r_[-positive.charge[:0:-1], positive.charge])


def _nonnegative(**values):
    for key, v in values.items():
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{key} must be finite and nonnegative")


@circuit_macro
def add_capacitor(circuit, name, positive, negative, capacitance, *, esr=0., esl=0., v0=0.):
    """Stamp a C or CQ core with a series ESR (ohm or ESRLadder) and ESL (H)."""
    _nonnegative(esl=esl)
    if not math.isfinite(v0):
        raise ValueError("initial capacitor voltage must be finite")
    if not isinstance(capacitance, ChargeCurve) and not (math.isfinite(capacitance) and capacitance > 0):
        raise ValueError("capacitance must be a positive scalar or a ChargeCurve")
    ladder = esr if isinstance(esr, ESRLadder) else ESRLadder(esr)
    pin = positive
    if ladder.resistance or ladder.branches:
        node = name+".after_esr"
        add_esr_ladder(circuit, name+".esr", pin, node, ladder)
        pin = node
    if esl:
        node = name+".plate"
        circuit.L(name+".esl", pin, node, esl)
        pin = node
    if isinstance(capacitance, ChargeCurve):
        return capacitance.add_to(circuit, name, pin, negative, v0=v0)
    return circuit.C(name, pin, negative, capacitance, v0=v0)


@circuit_macro
def add_inductor(circuit, name, positive, negative, inductance, *, dcr=0., winding_c=0., i0=0., v0=0.):
    """Series DCR and L, shunted across the external pins by winding capacitance (F)."""
    _nonnegative(dcr=dcr, winding_c=winding_c)
    if not math.isfinite(inductance) or inductance <= 0 or not all(math.isfinite(x) for x in (i0, v0)):
        raise ValueError("inductance must be positive and initial conditions finite")
    pin = positive
    if dcr:
        pin = name+".winding"
        circuit.R(name+".dcr", positive, pin, dcr)
    circuit.L(name, pin, negative, inductance, i0=i0)
    if winding_c:
        circuit.C(name+".cp", positive, negative, winding_c, v0=v0)
    return name


def loop_inductance(forward_l, return_l, mutual):
    """Closed-loop H from partial inductances. Both current references point along the traces."""
    _nonnegative(forward_l=forward_l, return_l=return_l)
    bound = math.sqrt(forward_l)*math.sqrt(return_l)
    if not math.isfinite(mutual) or abs(mutual) > bound*(1+4*np.finfo(float).eps):
        raise ValueError("mutual inductance must satisfy |M| ≤ sqrt(Lf*Lr)")
    return max(0., math.fsum([forward_l, return_l, -2*mutual]))


@circuit_macro
def add_pcb_loop(circuit, name, positive, negative, *, forward_l, return_l, mutual, resistance=0.):
    """Lumped two-terminal model of a complete trace/return path, including total R in ohm."""
    _nonnegative(resistance=resistance)
    inductance = loop_inductance(forward_l, return_l, mutual)
    if inductance:
        return add_inductor(circuit, name, positive, negative, inductance, dcr=resistance)
    return circuit.R(name, positive, negative, resistance)


@circuit_macro
def add_resistor_network(circuit, name, branches):
    """Stamp (local label, pin1, pin2, ohm) branches. Zero and infinity give a short and open."""
    branches = tuple(branches)
    names = [f"{name}.{label}" for label, _, _, _ in branches]
    if (not branches or len(set(names)) != len(names) or any(n in circuit for n in names)
            or any(not r >= 0 for _, _, _, r in branches)):
        raise ValueError("resistor network needs unique branch labels and nonnegative resistances")
    for n, (_, a, b, r) in zip(names, branches):
        circuit.R(n, a, b, r)
    return names


@circuit_macro
def add_winding_capacitances(circuit, name, links):
    """Stamp lumped electrostatic capacitances between specified winding terminals."""
    links = tuple(links)
    if not links or any(not math.isfinite(c) or c <= 0 for _, _, c in links):
        raise ValueError("winding links require positive finite capacitances")
    return [circuit.C(f"{name}.c{k}", a, b, c) for k, (a, b, c) in enumerate(links, 1)]
