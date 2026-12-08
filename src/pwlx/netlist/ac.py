"""Phasor analysis via the engine's public linear network solver."""
import cmath
import math

import numpy as np
import pwlsim as P

from .circuit import passive
from .grids import grid
from .sources import laplace_parts, linear_terms, mode_block
from .syntax import ElaborationError
from .timing import fixed_states
from .topology import NodeGroups


def _voltage_ports(deck, laws, states, native):
    """Choose independent test ports without creating an ideal loop or current cut-set."""
    paths, shorts = NodeGroups(), NodeGroups()
    for d in deck.elements:
        if d.kind == "xf":
            for a, b in zip(d.nodes[::2], d.nodes[1::2]):
                paths.join(a, b)
        elif d.kind in ("c", "cq", "l", "v", "r", "s", "w", "d"):
            r = None
            if d.name in states:
                r = dict(d.params)["ron" if states[d.name] else "roff"]
            elif d.kind == "r":
                r = d.values[0]
            if r != math.inf:
                paths.join(*d.nodes[:2])
            if d.kind == "v" or r == 0.:
                shorts.join(*d.nodes[:2])
    voltage = set()
    if native:
        for d in laws:
            if d.kind in ("e", "h") and shorts.join(*d.nodes[:2]):
                voltage.add(d.name)
                paths.join(*d.nodes[:2])
    for d in laws:
        if paths.join(*d.nodes[:2]):
            voltage.add(d.name)
    return voltage


def _network(deck, ports):
    ckt = P.Circuit(deck.title)
    for d in deck.elements:
        if d.kind in ("v", "i", "e", "f", "g", "h"):
            fn = ckt.V if d.kind == "v" or d.name in ports else ckt.I
            fn(d.name, *d.nodes[:2], 0.)
        elif d.kind in ("s", "w"):
            p = dict(d.params)
            ckt.SW(d.name, *d.nodes[:2], p["ron"], p["roff"])
        else:
            passive(ckt, d)
    return ckt


def _law(r, d):
    """Small-signal value of the controlled quantity: linear terms (the constant is not a phasor), H(j w) of a
    LAPLACE card, gain / (j w) of an INTEG card."""
    if d.form in ("", "linear"):
        _, vterms, iterms = linear_terms(d)
        total = 0.
        for (a, b), g in vterms:
            total = total + g * (r.v(a) - r.v(b))
        for ref, g in iterms:
            total = total + g * r.i(ref)
        return total
    if mode_block(d):
        raise ElaborationError(d.pos, f"{d.name}: a {mode_block(d)} has no small-signal law (its modes are "
                                      "piecewise linear in its state)")
    sense = r.v(d.nodes[2]) - r.v(d.nodes[3]) if d.kind in ("e", "g") else r.i(d.refs[0])
    s = 2j * np.pi * np.asarray(r.f)
    if d.form == "integ":
        return d.values[0] / s * sense
    num, den = laplace_parts(d)
    return np.polyval(num, s) / np.polyval(den, s) * sense


def _residuals(r, laws):
    rows = []
    for d in laws:
        out = r.vel(d.name) if d.kind in ("e", "h") else r.i(d.name)
        rows.append(out - _law(r, d))
    return np.column_stack(rows)


def _equilibrated(H, rhs):
    # Mixed V/A equations can span many decades. The final solution still
    # reports the engine's actual terminal current and differential voltage.
    rows = np.max(abs(H), axis=2, keepdims=True)
    if np.any(rows == 0.):
        raise np.linalg.LinAlgError("dependent constitutive equation")
    H, b = H / rows, rhs[..., None] / rows
    cols = np.max(abs(H), axis=1, keepdims=True)
    if np.any(cols == 0.):
        raise np.linalg.LinAlgError("undetermined test port")
    H = H / cols
    u = np.linalg.solve(H, b)
    u += np.linalg.solve(H, b - H @ u)
    return u[..., 0] / cols[:, 0, :]


def ac(deck):
    a = deck.analysis
    frequencies = grid(a.mode, a.values, a.pos)
    states = fixed_states(deck, ElaborationError)
    drive = {d.name: cmath.rect(d.ac[0], math.radians(d.ac[1] if len(d.ac) == 2 else 0.))
             for d in deck.elements if d.ac}
    laws = [d for d in deck.elements if d.kind in ("e", "f", "g", "h")]
    if not laws:
        return P.ac_analysis(_network(deck, ()), frequencies, drive=drive, states=states)
    # Opening feedback can expose floating islands or ideal transformer loops.
    # The second basis uses only the voltage ports needed for connectivity.
    tried = set()
    reason = ""
    for native in (True, False):
        ports = frozenset(_voltage_ports(deck, laws, states, native))
        if ports in tried:
            continue
        tried.add(ports)
        ckt = _network(deck, ports)

        def solve(inputs):
            return P.ac_analysis(ckt, frequencies, drive=inputs, states=states)

        try:
            base = solve(drive)
            if base.floating:
                reason = f"unreferenced test-port nodes {base.floating}"
                continue
            H = np.stack([_residuals(solve({d.name: 1.}), laws) for d in laws], axis=-1)
            u = _equilibrated(H, -_residuals(base, laws))
            test_drive = {d.name: u[:, j] for j, d in enumerate(laws)}
            return solve(drive | test_drive)
        except (np.linalg.LinAlgError, P.PWLError) as exc:
            reason = str(exc)
    names = ", ".join(d.name for d in laws)
    raise ElaborationError(a.pos, f"singular controlled-source AC equations ({names}): {reason}")
