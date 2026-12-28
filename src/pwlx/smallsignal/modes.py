"""Variational laws of the mode blocks (clamped integrator, rate limiter) of a configuration.

A mode block's mode is a position of the configuration key (pwlsim.segments).  Inside a configuration the block is
linear: a free integrator integrates its input, a held integrator and a slewing rate limiter have a state derivative
that no perturbation changes, and a tracking rate limiter's state is its input, an algebraic relation (reduced order).
A mode change is an event of the configuration sequence and is differentiated by the saltation of its guard like
every other event.  This module supplies what the network rows alone do not:

* the state relation each configuration imposes on a perturbation: a held integrator's deviation is 0, the
  deviations x_T of the tracking set T solve (I - R_TT) x_T = R_T,other x + S_T u, with R and S the state and
  source columns of the blocks' input rows; applied at the start of every interval (the engine anchors the nominal
  state and its Jacobian rows the same way);
* the source feedthrough of a tracking state: x_T follows a source u directly, so x_T - L u is the coordinate whose
  interval law has no u' term (lift L, one per interval);
* the refusal of an orbit resting on a mode border over a piece (ModeBlockError).
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pwlsim as P
from pwlsim.constants import EVENT_NAMES as LABELS
from pwlsim.segments import CLAMP, RATE, input_rows, mode_target
from scipy.linalg import expm

MODE_EVENTS = (P.EV_HOLD, P.EV_RELEASE, P.EV_SLEW, P.EV_TRACK)
EVENT_NAMES = {LABELS[code] for code in MODE_EVENTS}      # labels of Result.events[...]['triggered']
WORDS = {RATE: ("tracking", "slewing up", "slewing down"),
         CLAMP: ("free", "held at the upper limit", "held at the lower limit")}


@dataclass(frozen=True)
class ModeRelation:
    """Perturbation relation of one configuration's mode blocks over n states and the source vector.

    projection: n x n map applied to every state deviation entering the configuration (rows of held integrators 0,
    rows of tracking rate limiters their input rows solved for the tracking set, identity elsewhere);
    feedthrough: rows of the tracking set over the sources (len(u) columns, zero elsewhere)."""
    projection: np.ndarray
    feedthrough: np.ndarray
    held: tuple
    tracking: tuple

    @property
    def active(self):
        return bool(self.held or self.tracking)


@lru_cache(maxsize=64)
def _identity(n, columns):
    """the relation of a configuration without mode blocks (read-only, shared)"""
    projection, feedthrough = np.eye(n), np.zeros((n, columns))
    projection.setflags(write=False)
    feedthrough.setflags(write=False)
    return ModeRelation(projection, feedthrough, (), ())


def relation(sim, alg):
    """ModeRelation of configuration alg (a ConfigurationView or a cache entry)."""
    net = sim.net
    n = alg.A.shape[0]
    blocks = getattr(net, "seg", None) or ()
    if not blocks:
        return _identity(n, alg.M.shape[1] - n)
    projection = np.eye(n)
    feedthrough = np.zeros((n, alg.M.shape[1] - n))
    modes = [alg.key[net.moff + j] for j in range(len(blocks))]
    held = tuple(sb.x for sb, m in zip(blocks, modes) if sb.kind != RATE and m)
    tracking = [j for j, (sb, m) in enumerate(zip(blocks, modes)) if sb.kind == RATE and m == 0]
    projection[list(held), :] = 0.
    xs = tuple(blocks[j].x for j in tracking)
    if tracking:
        rows = input_rows(net, np.asarray(alg.Y))[tracking]
        coupling = rows[:, :n].copy()
        loop = np.eye(len(xs)) - coupling[:, list(xs)]
        coupling[:, list(xs)] = 0.
        # (I - R_TT) is regular in every configuration the engine builds (a loop of gain 1 is refused there)
        solved = np.linalg.solve(loop, np.column_stack([coupling, rows[:, n:]]))
        projection[list(xs), :] = solved[:, :n]
        projection[np.ix_(list(xs), list(held))] = 0.      # an input read from a held block: its deviation is 0
        feedthrough[list(xs), :] = solved[:, n:]
    return ModeRelation(projection, feedthrough, held, xs)


def tracking_lift(rel, lift, drive):
    """Lift of the tracking coordinates over the existing state lift `lift` (n x m) for the source drive (len(u) x m):
    with dx = q + (lift + returned) u, the held rows of q are 0 and the tracking rows are projection @ q."""
    out = np.zeros_like(lift)
    if not rel.active:
        return out
    held, xs = list(rel.held), list(rel.tracking)
    out[held] = -lift[held]
    if xs:
        out[xs] = rel.projection[xs] @ (lift + out) + rel.feedthrough[xs] @ drive - lift[xs]
    return out


def settled(net, key, labels, target):
    """every label is a mode event whose block already has its mode of `target` in configuration key: the instant
    that resolved key took the block there (a clamped integrator at its limit is held from its position), so the
    action has no displacement of its own and its variation is the projection of the configuration entered"""
    if not labels:
        return False
    names = [sb.name for sb in getattr(net, "seg", None) or ()]
    for kind, name in labels:
        if kind not in EVENT_NAMES or name not in names:
            return False
        j = net.moff + names.index(name)
        if key[j] != target[j]:
            return False
    return True


def project_jump(rel, size, state, increment, *inputs):
    """Apply the relation of the configuration entered to a boundary variation: (state jump J, J - I, input jumps...),
    the relation padded with the identity on the timer coordinates beyond the n states."""
    if not rel.active:
        return (state, increment, *inputs)
    n = len(rel.projection)
    full = np.eye(size)
    full[:n, :n] = rel.projection
    # J - I as (P - I) + P (J - I): the increment keeps its digits for slow modes
    return (full @ state, (full - np.eye(size)) + full @ increment, *(None if u is None else full @ u for u in inputs))


class ModeBlockError(ValueError):
    """A mode block rests on the border of its mode over a piece of the orbit (a rate limiter whose input slope
    equals its rate limit, a slewing rate limiter on its input, an integrator at its limit with zero input): a
    perturbation selects either mode and the two modes give different dynamics, so the derivative is one-sided."""


# A guard (a mode guard here, a complementarity pair in _engine_access) rests when its value at both ends and the
# middle of a piece and its start slope are within this multiple of eps of the magnitude of its terms.
RESTING_GUARD_EPS = 256
# Two configurations' rows come from the same reduction of the same network: entries that agree to this multiple
# of eps of their size are the same entry computed by a few different operations.
SAME_ROW_EPS = 32


def _moves(net, alg, code, j, row, drive, n):
    """a perturbation of the states or of the driven sources (drive: source columns, len(u) x m, or None) moves the
    guard row; for the rate limit of a tracking block a source the input reads directly moves its slope u' (a tone
    adds s du to it)"""
    eps = np.finfo(float).eps
    if np.any(abs(row[:n]) > 2*SAME_ROW_EPS*eps*np.max(abs(row))):     # above the rounding of the row's terms
        return True
    if drive is None:
        return False
    sensed = [row[n:] @ drive]
    if code == P.EV_SLEW:
        sensed.append(input_rows(net, np.asarray(alg.Y))[j, n:] @ drive)
    return any(np.any(s != 0.) for s in sensed)


def _perturbation_law(sim, orbit, alg, expressions, output_rows, drive):
    """what a perturbation sees in configuration alg: state rows, mode relation, readouts, and their columns of the
    driven sources (drive None: the states only); a constant or an undriven source column is not part of it"""
    n = alg.A.shape[0]
    rel = relation(sim, alg)
    law = [alg.A, rel.projection]
    rows = output_rows(orbit, alg, expressions) if expressions else np.zeros((0, alg.M.shape[1]))
    law.append(rows[:, :n])
    if drive is not None:
        law += [alg.M[:n, n:] @ drive, rel.feedthrough @ drive, rows[:, n:] @ drive]
    return law


def check_borders(orbit, expressions, output_rows, drive=None):
    """Refuse an orbit on which a mode block rests on a mode border over a piece (ModeBlockError naming the block
    and the border).  drive: the source columns of the small-signal inputs (None for the Floquet map).  A border no
    perturbation moves, or whose other mode gives the same state rows and readouts, is not refused."""
    sim = orbit.sim
    net = sim.net
    blocks = getattr(net, "seg", None) or ()
    if not blocks:
        return
    eps = np.finfo(float).eps
    n = len(orbit.x0)
    for p in orbit.pieces:
        alg = orbit.piece_configuration(p)
        mid = expm(alg.M*(.5*(p.tb-p.ta))) @ p.za
        size = np.maximum(np.maximum(abs(p.za), abs(p.zb)), abs(mid))
        rate, rate_size = alg.M @ p.za, abs(alg.M) @ size
        for i, event in enumerate(alg.ev_id):
            code, j, _ = event
            if code not in MODE_EVENTS:
                continue
            row = alg.Cev[i]
            bound = abs(row) @ size
            values = (row @ p.za, row @ mid, row @ p.zb)
            slope = row @ rate
            # a guard whose terms are all zero rests exactly (an input held at 0 by a source of value 0)
            if (max(abs(v) for v in values) > RESTING_GUARD_EPS*eps*bound or
                    abs(slope) > RESTING_GUARD_EPS*eps*max(abs(row) @ rate_size, 1e-300) or
                    not _moves(net, alg, code, j, row, drive, n)):
                continue
            key = list(alg.key)
            key[net.moff + j] = mode_target(event)
            try:
                other = sim.configuration(tuple(key))
                same = all(np.allclose(a, b, rtol=SAME_ROW_EPS*eps, atol=0.)
                           for a, b in zip(_perturbation_law(sim, orbit, alg, expressions, output_rows, drive),
                                           _perturbation_law(sim, orbit, other, expressions, output_rows, drive)))
            except (P.PWLError, np.linalg.LinAlgError):
                same = False
            if same:
                continue
            sb = blocks[j]
            kind = "rate limiter" if sb.kind == RATE else "clamped integrator"
            held = WORDS[sb.kind][alg.key[net.moff + j]]
            border = WORDS[sb.kind][mode_target(event)]
            what = "Floquet map" if drive is None else "small-signal model"
            raise ModeBlockError(
                f"{sb.name}: the {kind} rests on the border between {held} and {border} over "
                f"{p.ta:.9g} .. {p.tb:.9g} s ({held} held by the configuration solver); the two modes give "
                f"different dynamics, so the {what} is one-sided there: move the operating point off the border")
