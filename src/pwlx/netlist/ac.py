"""Phasor analysis of a deck: the deck's core circuit (circuit.build: sources, controlled sources, LAPLACE / INTEG
blocks, A cards) through pwlsim.ac_analysis in the deck's fixed switch configuration."""
import cmath
import math

import pwlsim as P

from .circuit import build
from .grids import grid
from .sources import mode_block
from .syntax import ElaborationError
from .timing import fixed_states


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
    return P.ac_analysis(ckt, frequencies, drive=drive, states=states)
