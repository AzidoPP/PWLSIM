"""Observation of core bits in the control tests: a 1 V level per bit and its recorded edges."""
import math

from tests.support import internals


def watch(c, *bits):
    """node `bit` at 1 V while the bit is high (switch `bit.watch` from a 1 V rail into 1 ohm)"""
    if "watch.rail" not in c:
        c.V("watch.rail", "watch.rail", "0", 1)
    for b in bits:
        c.SW(b + ".watch", "watch.rail", b, 0, math.inf, b)
        c.R(b + ".watch.load", b, "0", 1)


def orbit_map(sim, op, span, pending_shift=None):
    """the engine's exact map over span from a steady state's shooting origin: (state names, end state, d end /
    d start state).  pending_shift (k, dt): the k-th pending action of the origin moved by dt (a check of the
    sensitivity to a pending time)"""
    st = op.info["origin_state"]
    s = op.info.get("origin", 0.0)
    pending = [(float(t), g, v) for t, g, v in st["pending0"]]
    if pending_shift is not None:
        k, dt = pending_shift
        pending[k] = (pending[k][0] + dt, *pending[k][1:])
    o = sim.replay(st["x0"], s, s + span, key0=st["key0"], jac=True, gv0=internals.gate_vector(sim, st["gv0"]),
                   pending0=sim.pending_actions(pending), suppress0=sim.suppressed_guards(st["suppress0"]))
    if o["jac_bad"]:
        raise AssertionError("the exact map has no defined Jacobian on this orbit")
    n = len(sim.net.x_names)
    return list(sim.net.x_names), o["x"], o["Jz"][:n, :n]


def edges(result, bit):
    """[(t, new value)] of the recorded changes of a bit"""
    return [(ev["t"], new) for ev in result.events for name, _, new in ev["changes"] if name == "gate:" + bit]
