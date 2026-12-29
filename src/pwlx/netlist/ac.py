"""Phasor analysis of a deck: the deck's core circuit (circuit.build: sources, controlled sources, LAPLACE / INTEG
blocks, A cards) through pwlsim.ac_analysis in the deck's fixed switch configuration."""
import cmath
import math
import warnings

import pwlsim as P

from .circuit import build
from .grids import grid
from .sources import mode_block
from .syntax import ElaborationError
from .timing import fixed_states


def warn_bias(circuit, states):
    """warn of the diodes that conduct at the bias of the constant sources: a deck's analysis has every diode blocked"""
    diodes = [e.name for e in circuit.elements if e.kind == "D"]
    if not diodes:
        return
    remedy = "pwlsim.ac_analysis(circuit, ..., operating_point=<steady state>) takes the states from a solution"
    gates = {e.p["gate"]: states.get(e.name, 0) for e in circuit.elements if e.kind == "SW"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            point = P.Simulator(circuit, 1.0, gates, precision="required").steady_state(nsamp=1)
    except P.PWLError as err:
        warnings.warn(f".ac: every diode ({', '.join(diodes)}) is taken as blocked, which is not checked against the bias of the "
                      f"sources: no steady state was found ({err}); {remedy}", stacklevel=4)
        return
    conducting = [e.name for e, on in zip(point.net.d_el, point.key0[len(point.net.sw_el):]) if on]
    if conducting:
        warnings.warn(f".ac: {', '.join(conducting)} conducts at the bias of the sources, but every diode of a deck's .ac is taken "
                      f"as blocked; {remedy}", stacklevel=4)


def ac(deck):
    a = deck.analysis
    frequencies = grid(a.mode, a.values, a.pos)
    for d in deck.elements:
        if mode_block(d):
            # a deck names no operating point, and a mode block's mode depends on its state and input
            raise ElaborationError(d.pos, f"{d.name}: a {mode_block(d)} has no small-signal law without an operating "
                                          "point (its modes are piecewise linear in its state)")
    states = fixed_states(deck, ElaborationError)
    drive = {d.name: cmath.rect(d.ac[0], math.radians(d.ac[1] if len(d.ac) == 2 else 0.))
             for d in deck.elements if d.ac}
    ckt = build(deck).circuit
    warn_bias(ckt, states)
    return P.ac_analysis(ckt, frequencies, drive=drive, states=states)
