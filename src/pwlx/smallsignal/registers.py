"""Held registers of the engine's discrete layer as states of the variational period map.

A sampled block owns registers (state kind 'H', derivative zero).  At an active edge of its clock bit it computes all
new register values from the left limit, r+ = f(r-, u) with u = c (Y z-) + c0 its sampled inputs: a linear map
(ZOH, transfer functions, delays), a PID (saturation and anti-windup choose its rows), a quantizer (locally constant).
The first variation is the reset map

    dr+ = Fr dr- + Fu c dz-,

which replaces the register rows of the identity at that instant.  Generator states (kind 'G') are closed-form
functions of time: their variation is zero.  Logic bits are integers and carry no variation; what a perturbation
moves is the time of a comparator crossing that reads a state or a register.

The writes of one instant follow the engine: every block reads the network that stands before the change that clocks it is
answered; blocks clocked by clock, schedule or delayed bits, themselves or through combinational nodes without delay, write
first; blocks clocked by bits that a comparator or a node with a state changes at that instant write after them and read the
registers they wrote.
"""

from dataclasses import dataclass

import numpy as np
from pwlsim import discrete as D

class OneSidedWriteError(ValueError):
    """A register write sits on a corner of its law at the orbit: a PID output on its limit or a quantizer input on a
    decision level.  Its derivative depends on the side of the perturbation."""


@dataclass
class Round:
    """Writes of one round of an instant: blocks, the configuration whose readout rows they sample, the nominal left
    limit they read."""
    blocks: list
    alg: object
    state: np.ndarray


@dataclass
class WriteMap:
    """dz+ = R dz- + W u for one round: R over the variational coordinates, W per input column."""
    R: np.ndarray
    W: np.ndarray
    rows: np.ndarray                 # the register rows written
    margins: dict                    # quantizer name -> distance of its sampled input to a decision level


def discrete_layer(sim):
    disc = sim.net.discrete
    return disc if disc is not None and (disc.blocks or disc.clocks or disc.nodes or disc.comparators) else None


def written_states(sim):
    """indices of the states a sampled block or a reset writes"""
    disc = sim.net.discrete
    return np.zeros(0, int) if disc is None else np.asarray(disc.reg_index, int)


def generator_states(sim):
    return np.array([i for i, k in enumerate(sim.net.x_kind) if k == "G"], int)


def _first_round_bits(sim, disc):
    """bits whose changes at an instant come from the schedule, a clock or a pending (delayed) action"""
    bits = {c[0] for c in disc.clocks}
    bits.update(i for i in range(len(sim.net.gate_names)) if i not in disc.driven)
    for nd in disc.nodes:
        if nd.delay > 0 or nd.op == D.OP_ONESHOT:
            bits.update(nd.outs)
    for tr in sim.triggers:
        if tr.delay > 0:
            bits.add(tr.gate)
    return sorted(bits)


def start_bits(orbit):
    """bits at the right limit of t0, after the instant at t0 (the triggers and comparators judged and the logic settled
    there); info['gv0'] holds the bits a run starts from, before that instant"""
    return np.array(orbit.gv0, int).ravel()


def bit_trace(orbit):
    """bits at the end of the period and the bit changes at each piece boundary:
    [(prev bits, new bits)] indexed by the following piece (index 0: the period boundary)"""
    sim = orbit.sim
    names = sim.net.gate_names
    count = len(orbit.pieces)
    start = start_bits(orbit)
    changes = [[] for _ in range(count)]
    for event in orbit.events:
        j = event["piece"] % count
        for label, old, new in event["changes"]:
            if label.startswith("gate:"):
                changes[j].append((names.index(label[5:]), old, new))
    gv = start.copy()
    trace = [None]*count
    for j in range(1, count):
        before = gv.copy()
        for i, _, new in changes[j]:
            gv[i] = new
        trace[j] = (before, gv.copy())
    # The period boundary leads from the bits at the end of the period to the start bits (those after the instant at t0).
    trace[0] = (gv.copy(), start.copy())
    return trace


def write_rounds(orbit, configs):
    """[[Round, ...] per boundary] (index: following piece)"""
    sim = orbit.sim
    disc = discrete_layer(sim)
    count = len(orbit.pieces)
    rounds = [[] for _ in range(count)]
    if disc is None or not disc.blocks:
        return rounds
    first_bits = _first_round_bits(sim, disc)
    pieces = orbit.pieces
    for j, (before, after) in enumerate(bit_trace(orbit)):
        clocked = disc.clocked(before, after)
        if not clocked:
            continue
        first = before.copy()
        first[first_bits] = after[first_bits]
        disc.combine(first)
        early = [bi for bi in disc.clocked(before, first) if bi in clocked]
        late = [bi for bi in clocked if bi not in early]
        piece, following = pieces[j-1], pieces[j]
        left = piece.zb.copy()
        old = configs[piece.aid]
        if early:
            rounds[j].append(Round(early, old, left))
        if late:
            mid = following.za.copy()
            for bi in late:
                b = disc.blocks[bi]
                mid[b.off:b.off+b.nreg] = left[b.off:b.off+b.nreg]
            rounds[j].append(Round(late, old, mid))
    return rounds


def _derivative(b, r, u, u_bound):
    """(r+, Fr, Fu, decision distance) at the nominal sample, refusing a corner of the law.  u_bound: the rounding
    bound of each sampled input, (terms + 2) eps |c| |z| (the bound of pwlsim.discrete.DiscreteNet.write).  The
    decision distance of a quantizer is the distance of its sampled input to the nearest decision level that
    changes its output (input units); None for other blocks."""
    eps = np.finfo(float).eps
    if b.btype == D.BLK_QUANT:
        step, off, kmin, kmax, flo, _ = b.params
        x = (float(u[0]) - off)/step
        level = np.floor(x) if flo else np.floor(x + .5)
        # x = (u - off) / step: the input's bound plus two operations on |u| + |off|
        bound = (float(u_bound[0]) + 2*eps*(abs(float(u[0])) + abs(off)))/step
        distance = np.inf
        # the decision between levels L - 1 and L lies at L (floor) or L - 1/2 (round); it changes the output only
        # when both levels lie inside the clipping range
        for upper in (level - 1., level, level + 1., level + 2.):
            edge = upper if flo else upper - .5
            if kmin + 1 <= upper <= kmax:
                distance = min(distance, abs(x - edge))
                if abs(x - edge) <= bound:
                    raise OneSidedWriteError(f"{b.name}: the sampled input {float(u[0]):.17g} sits on a decision level "
                                             f"of the quantizer; its derivative is one-sided")
        return (*D.block_step(b, r, u), distance*step)
    if b.btype == D.BLK_PID:
        kp, ki, kd, ts, lo, hi, aw, kt, form = b.params
        e = float(u[0])
        I, ep = r[0], r[1]
        inc = ki*ts*(e if form == 0 else ep if form == 1 else .5*(e + ep))
        v = kp*e + I + inc + kd*(e - ep)/ts
        # v sums four terms (6 eps of their magnitudes) and carries the error input's bound through its gain
        scale = abs(kp*e) + abs(I) + abs(inc) + abs(kd*(e - ep)/ts)
        gain = abs(kp) + abs(ki*ts) + abs(kd/ts)
        bound = 6*eps*scale + gain*float(u_bound[0])
        for limit in (lo, hi):
            if np.isfinite(limit) and abs(v - limit) <= bound + 2*eps*abs(limit):
                raise OneSidedWriteError(f"{b.name}: the PID output {v:.17g} sits on its limit {limit:.17g}; its "
                                         f"derivative is one-sided")
        if aw == 1 and (v > hi or v < lo) and abs(inc) <= abs(ki*ts)*float(u_bound[0]) + 2*eps*abs(inc):
            raise OneSidedWriteError(f"{b.name}: the clamped integrator increment is zero at the orbit; the clamp "
                                     f"decision is one-sided")
    return (*D.block_step(b, r, u), None)


def reset_saltation(maps, f_minus, f_plus, time_x, time_u, output_drop, projector=None):
    """Jump of an instant with register writes.  One round at an instant with time variation dtau = time_x dz +
    time_u u: dz+ = R dz- + W u + (R f- - f+) dtau (the saltation of a reset map; f- the flow before the instant,
    f+ after the writes).  Several rounds (a fixed instant): R_k ... R_1, each followed by the constraint
    projection of the configuration after the instant."""
    from .coincident import Jump
    n, size, m = len(f_minus), len(time_x), len(time_u)
    moving = bool(np.any(time_x) or np.any(time_u))
    if len(maps) > 1 and moving:
        raise ValueError("register writes in several rounds of one instant whose time varies")

    def project(matrix):
        if projector is None:
            return np.zeros_like(matrix[:n])
        normal, lift = projector
        correction = lift @ (normal @ matrix[:n])
        matrix[:n] -= correction
        return correction

    state, drive = np.eye(size), np.zeros((size, m))
    increment = np.zeros((size, size))
    for k, wm in enumerate(maps):
        state, drive = wm.R @ state, wm.R @ drive + wm.W
        if k + 1 < len(maps):
            project(state)
            project(drive)
    if len(maps) == 1:
        R = maps[0].R
        increment = R - np.eye(size)
        change = R[:n, :n] @ f_minus - f_plus
        state[:n] += np.outer(change, time_x)
        drive[:n] += np.outer(change, time_u)
        increment[:n] += np.outer(change, time_x)
        increment[:n] -= project(state)
    else:
        project(state)
        increment = state - np.eye(size)
    project(drive)
    return Jump(state, drive, np.outer(output_drop, time_x), np.outer(output_drop, time_u), increment)


def write_map(sim, rnd, size, drive, injections, check=None):
    """WriteMap of one round.  drive: (n + sources, m) input directions over z = [x; u]; injections: {state index:
    per-input row} added to the value written into that register; check: the recorded right limit, compared with
    the nominal values the round computes."""
    disc = sim.net.discrete
    n = len(sim.net.x_names)
    m = drive.shape[1]
    R = np.eye(size)
    W = np.zeros((size, m))
    rows, margins = [], {}
    z = rnd.state
    eps = np.finfo(float).eps
    for bi in rnd.blocks:
        b = disc.blocks[bi]
        C = disc.input_rows(b, rnd.alg)
        r = z[b.off:b.off+b.nreg]
        size_u = np.abs(C) @ np.abs(z)
        u_bound = (np.count_nonzero(C, axis=1) + 2)*eps*size_u
        new, Fr, Fu, distance = _derivative(b, r, C @ z, u_bound)
        if distance is not None:
            margins[b.name] = distance
        idx = slice(b.off, b.off+b.nreg)
        if check is not None:
            # the recorded left limit and right limit agree with the propagation to the record's own continuity
            # tolerance (_build_model: 2e-8 of the state scale + 1e-13), carried through the block law
            scale = np.abs(Fr) @ np.abs(r) + np.abs(Fu) @ size_u + np.abs(new)
            if np.any(np.abs(new - check[idx]) > 2e-8*scale + 1e-13):
                raise ValueError(f"the register writes of {b.name} at this instant do not reproduce the recorded "
                                 f"orbit (a write order or sampling configuration the model does not represent)")
        R[idx, :] = 0.
        R[idx, :n] = Fu @ C[:, :n]
        R[idx, idx] += Fr
        W[idx] = Fu @ (C @ drive)
        rows.extend(range(b.off, b.off+b.nreg))
    for i, row in injections.items():
        if i in rows:
            W[i] += row
    return WriteMap(R, W, np.array(rows, int), margins)
