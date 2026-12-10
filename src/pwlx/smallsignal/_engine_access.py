"""Adapter for recorded orbits and the engine's variational data."""

from dataclasses import dataclass

import numpy as np
import pwlsim as P
from pwlsim.segments import flow_rows
from scipy.linalg import expm

from . import modes
from .coincident import Jump, compose_orders, saltation
from .islands import Stamp, electrical_actions
from .modes import ModeBlockError  # noqa: F401  (re-exported by the package)
from .lifted import Interval, PeriodicModel
from .ports import Edge, Frequency, Register, Source, Threshold
from .registers import generator_states, reset_saltation, start_bits, write_map, write_rounds, written_states
from .timers import timer_plan
from .timing import verify_gate_trace


def check_orbit(orbit):
    if not isinstance(orbit, P.Result) or orbit.kind not in ("steady_state", "autonomous"):
        raise ValueError("a recorded periodic steady state is required")
    sim = orbit.sim
    # A public immutable operating-point snapshot would include source values and revision.
    if (sim.ckt.version != orbit.net.version or sim.net is not orbit.net
            or not np.array_equal(sim.source_vector(), orbit.u)):
        raise ValueError("circuit changed since this orbit was recorded")
    if orbit.kind == "steady_state" and orbit.T != sim.T:
        raise ValueError("clock period changed since this orbit was recorded")
    if not orbit.info.get("complementarity", {"ok": True})["ok"]:
        raise ValueError("periodic orbit failed the engine's diode complementarity audit")
    scale = state_scales(orbit)[:len(orbit.x0)]
    # Generator states are closed-form laws of time; a register written at t0 closes on its left limit.
    regular = np.ones(len(orbit.x0), bool)
    regular[generator_states(sim)] = False
    closure = np.max(abs(orbit.x1-start_state(orbit))[regular]/scale[regular], initial=0.)
    residual = orbit.info["residual"]
    if not np.isfinite(residual) or residual < 0:
        raise ValueError("orbit has no finite nonnegative shooting residual")
    if not np.isfinite(closure) or closure > max(2e-8, 16*residual):
        raise ValueError(f"recorded orbit does not close (scaled endpoint discrepancy {closure:.3g})")
    _check_controls(orbit)


def _check_controls(orbit):
    sim = orbit.sim
    # A public immutable control revision on Result would replace the guard/assignment comparison.
    configs = {p.aid: orbit.piece_configuration(p) for p in orbit.pieces}
    expected = {(j, sign) for j, tr in enumerate(sim.triggers) for sign in (1, -1)
                if tr.direction*sign >= 0}
    for alg in configs.values():
        actual = {(j, sign) for code, j, sign in alg.ev_id if code == P.EV_TRIG}
        if actual != expected:
            raise ValueError("trigger inventory changed since the orbit was recorded")
        for i, (code, j, sign) in enumerate(alg.ev_id):
            if code == P.EV_TRIG:
                trigger = sim.triggers[j]
                guard = trigger.coef @ alg.Y
                guard[len(orbit.x0)+orbit.net.ic] += trigger.const
                if not np.allclose(sign*guard, alg.Cev[i], rtol=16*np.finfo(float).eps, atol=0.):
                    raise ValueError("trigger guard changed since the orbit was recorded")
    gate_names = sim.net.gate_names
    if not gate_names:
        return
    # A gate may control several entries of the switch configuration; clock, comparator and logic bits that drive
    # no switch are not part of it.
    representative = {sw.p["gate"]: i for i, sw in enumerate(sim.net.sw_el)}
    switched = [i for i, name in enumerate(gate_names) if name in representative]
    if not switched:
        return
    disc = sim.net.discrete
    # Bits of the logic network change as the network computes them; the record carries those changes.
    logic = (set(disc.driven) - {c[0] for c in disc.clocks}) if disc is not None else set()
    start = start_bits(orbit)
    commands = []
    if orbit.kind == "steady_state":
        if not sim.triggers and disc is None and not np.array_equal(sim.g0, start):
            raise ValueError("initial clock gates changed since the orbit was recorded")
        # A public schedule iterator should return these repeated interior assignments.
        for t, changes in sim.gate_edges(0., orbit.span):
            commands.extend((t, 1, i, value) for i, value in changes)
    for t, g, v in orbit.info["pending"]:
        commands.append((t, 2, gate_names.index(g), v))
    triggers = {tr.name: tr for tr in sim.triggers}
    for event in orbit.events:
        for kind, name in event["triggered"]:
            if kind == "trigger":
                if name not in triggers:
                    raise ValueError("trigger name changed since the orbit was recorded")
                tr = triggers[name]
                commands.append((event["t"]+tr.delay, 2 if tr.delay else 0, tr.gate, tr.value))
        for label, _, new in event["changes"]:
            if label.startswith("gate:") and gate_names.index(label[5:]) in logic:
                commands.append((event["t"], 3, gate_names.index(label[5:]), new))
    states = {key: [a.key[representative[gate_names[i]]] for i in switched] for key, a in configs.items()}
    position = {i: k for k, i in enumerate(switched)}
    commands = [(t, order, position[i], v) for t, order, i, v in commands if i in position]
    verify_gate_trace(start[switched], [p.tb for p in orbit.pieces], [states[p.aid] for p in orbit.pieces],
                      commands, max(2*sim.tol_t, 64*np.finfo(float).eps*orbit.span))


@dataclass
class TrialMap:
    endpoint: np.ndarray
    increment: np.ndarray
    matrix: np.ndarray
    period: float
    normal: np.ndarray | None
    pattern: tuple
    coincident_actions: bool


def start_state(orbit):
    """State at the left limit of t0: the recorded start is the right limit, after the register writes of t0."""
    x = np.array(orbit.x0, dtype=float)
    written = written_states(orbit.sim)
    x[written] = orbit.x1[written]
    return x


def initial_vector(orbit):
    return np.r_[start_state(orbit), [t for t, _, _ in orbit.info["pending"]]]


def state_scales(orbit):
    # A public orbit coordinate scale should include zero-crossing states and timers.
    extent = np.abs(orbit.x0).copy()
    for piece in orbit.pieces:
        extent = np.maximum(extent, np.maximum(abs(piece.za[:len(extent)]), abs(piece.zb[:len(extent)])))
    return np.r_[np.where(extent > 0, extent, 1.), np.full(len(orbit.info["pending"]), orbit.span)]


def coordinate_names(orbit, groups):
    pending = orbit.info["pending"]
    labels = [", ".join(f"{pending[j][1]}={pending[j][2]}" for j in group) for group in groups]
    return tuple(orbit.sim.state_names) + tuple(f"pending[{i}] {name} (s)" for i, name in enumerate(labels))


def check_basis(orbit, sim):
    if sim is orbit.sim or not isinstance(sim, P.Simulator) or sim.state_names != orbit.sim.state_names:
        raise ValueError("parameter factory must supply a fresh simulator in the same state basis")
    if sim.ckt is orbit.sim.ckt:
        check_orbit(orbit)
    def devices(ckt):
        return [(e.kind, e.name) for e in ckt.elements if e.kind in ("SW", "D", "CQ")]
    if devices(sim.ckt) != devices(orbit.sim.ckt) or set(sim.net.gate_names) != set(orbit.info["gv0"]):
        raise ValueError("parameter factory changed the discrete device or gate coordinates")


def trial_map(orbit, sim, vector, section=None):
    """One return from an arbitrary nearby state, without requiring the perturbed orbit to exist."""
    autonomous = orbit.kind == "autonomous"
    if autonomous != (section is not None):
        raise ValueError("supply the section trigger name for an autonomous orbit only")
    n = len(orbit.x0)
    pending = [(t, g, v) for t, (_, g, v) in zip(vector[n:], orbit.info["pending"])]
    gv = [orbit.info["gv0"][name] for name in sim.net.gate_names]
    normal = None
    # A public period_map with the complete discrete start state would cover all these cases.
    if (not autonomous and orbit.info["nper"] == 1 and not pending
            and not orbit.info["suppress"] and np.array_equal(gv, sim.g0)):
        _, matrix, run = sim.period_map(vector[:n], key0=orbit.key_start, jac=True)
    else:
        triggers = [trigger.name for trigger in sim.triggers]
        if autonomous and section not in triggers:
            raise ValueError(f"unknown section trigger {section!r}")
        index = triggers.index(section) if autonomous else None
        end = 1.25 * orbit.span if autonomous else sim.T * orbit.info["nper"]
        # Public section/period replay (the engine's unrecorded continuation of a run).
        run = sim.replay(vector[:n], 0.0, end, orbit.key_start, jac=True, gv0=gv,
                       pending0=sim.pending_actions(pending),
                       suppress0=sim.suppressed_guards(orbit.info["suppress"]),
                       section=index, nsec=orbit.info["nper"])
        matrix = run["Jz"][:n]
        if autonomous:
            if run["section_hit"] is None:
                raise ValueError("section replay did not reach the named trigger")
            # A public section map should return its guard normal and projected Jacobian.
            guard = sim.configuration(run["key"]).Cev[run["section_hit"][0], :n]
            normal = np.r_[guard, np.zeros(len(pending))]
            if not np.any(normal):
                raise ValueError("section has no state-space normal")
    # A public augmented map should expose pending action times and their derivatives.
    labels = [(sim.net.gate_names[g], v) for _, g, v, _ in run["pending"]]
    if labels != [(g, v) for _, g, v in pending]:
        raise ValueError("the pending gate-action sequence changed on replay")
    timers = []
    rows = [matrix]
    for t, _, _, gradient in run["pending"]:
        if gradient is None:
            raise ValueError("missing event-time derivative for a pending gate action")
        timers.append(t - run["t"])
        rows.append(gradient)
    matrix = np.vstack(rows)
    if run["jac_bad"] or not np.all(np.isfinite(matrix)):
        raise ValueError("engine flagged a non-differentiable event on the orbit")
    dx = (run["x_start"] - vector[:n]) + run["dx"]
    pattern = (run["n_ev"], run["key_start"], run["key"], tuple(run["gv"]), tuple(labels))
    due = sorted([t for t, _, _ in pending if t < run["t"]] +
                 [t for _, t in run["delayed"] if t < run["t"]])
    joint = any(abs(a-b) <= 2*sim.tol_t for a, b in zip(due, due[1:]))
    return TrialMap(np.r_[run["x"], timers], np.r_[dx, np.asarray(timers)-vector[n:]],
                    matrix, run["t"], normal, pattern, joint)


def replay(orbit, section):
    check_orbit(orbit)
    point = trial_map(orbit, orbit.sim, initial_vector(orbit), section)
    if abs(point.period - orbit.span) > 1e-9 * orbit.span:
        raise ValueError("replay did not close at the recorded period")
    if not np.allclose(point.endpoint[:len(orbit.x0)], orbit.x1, rtol=2e-10, atol=1e-13):
        raise ValueError("replayed map endpoint differs from the recorded orbit")
    return point


def independent_guards(orbit):
    triggers = {t.name: (tuple(t.coef), t.const, t.direction) for t in orbit.sim.triggers}
    at_boundary = {}
    for event in orbit.events:
        if not event["changes"]:
            continue
        labels = at_boundary.setdefault(event["piece"] % len(orbit.pieces), set())
        if event["kind"] == "gate":
            labels.add(("scheduled or delayed",))
        for kind, name in event["triggered"]:
            if kind != "diode current zero (recovering)":
                labels.add((kind, triggers[name]) if kind == "trigger" else (kind, name))
        if len(labels) > 1:
            return True
    return False


def output_rows(orbit, alg, expressions):
    # A public configuration.output_row(expr) should return the state/source/constant row.
    rows = []
    for expr in expressions:
        coef, constant = orbit.output_coefficients(expr)
        row = coef @ alg.Y
        row[len(orbit.x0) + orbit.net.ic] += constant
        rows.append(row)
    return np.array(rows)


def starting_readout(orbit, expressions, timer_count):
    # A public right-limit linear readout should include the initial constraint projection.
    alg = orbit.piece_configuration(orbit.pieces[0])
    rows = output_rows(orbit, alg, expressions)[:, :len(orbit.x0)]
    if alg.cons_x is not None:
        rows = rows - (rows @ alg.cons_P) @ alg.cons_x
    return np.pad(rows, ((0, 0), (0, timer_count)))


def readout_snapshot(result, expressions):
    """Affine row and coordinates at the initial right limit, with sources in name order."""
    # A public readout linearization should expose both coefficients and the operating point.
    piece, net = result.pieces[0], result.net
    rows = output_rows(result, result.piece_configuration(piece), expressions)
    n = len(result.x0)
    sources = tuple(sorted(net.ui))
    order = [*range(n), *(n+net.ui[name] for name in sources), n+net.ic]
    return sources, rows[:, order], piece.za[order]


def increment_roundoff_scale(orbit):
    """Absolute motion scale before cancellation in an integrated period increment."""
    scale = np.zeros_like(orbit.x0)
    # A public map increment with an error scale would avoid inspecting the phase fields.
    for p in orbit.pieces:
        field = orbit.piece_configuration(p).M[:len(scale)]
        scale += (p.tb-p.ta)*(abs(field) @ np.maximum(abs(p.za), abs(p.zb)))
    return scale


def _ports(orbit, inputs):
    sim = orbit.sim
    n, m = len(orbit.x0), len(inputs)
    # A public source-column and gate/trigger inventory would provide these indexes.
    drive = np.zeros((len(orbit.u) + n, m))
    fm = np.zeros(m)
    thresholds = {tr.name: np.zeros(m) for tr in sim.triggers}
    edges = []
    injections = {}
    net = sim.net
    held = {name: i for i, (name, kind) in enumerate(zip(net.x_names, net.x_kind)) if kind == "H"}
    for j, port in enumerate(inputs.values()):
        parts = port if isinstance(port, (tuple, list)) else (port,)
        if not parts:
            raise ValueError("empty input description")
        for part in parts:
            if isinstance(part, Source):
                if part.name not in sim.net.ui:
                    raise ValueError(f"unknown independent source {part.name!r}")
                drive[n + sim.net.ui[part.name], j] += 1.
            elif isinstance(part, Threshold):
                if part.name not in thresholds:
                    raise ValueError(f"unknown trigger {part.name!r}")
                thresholds[part.name][j] += 1.
            elif isinstance(part, Edge):
                if orbit.kind == "autonomous":
                    raise ValueError("an autonomous section has no scheduled phase edge")
                if (not 0 <= part.phase < 1 or not np.isfinite(part.seconds_per_unit)
                        or not sim.gate_edges_at(part.phase * sim.T)):
                    raise ValueError("Edge requires a scheduled clock phase and finite seconds per unit")
                edges.append((j, part))
            elif isinstance(part, Frequency):
                if orbit.kind == "autonomous":
                    raise ValueError("free-running frequency is measured as the response to a source or threshold")
                fm[j] += sim.T
            elif isinstance(part, Register):
                if part.name not in held:
                    raise ValueError(f"unknown held register {part.name!r} (registers: {sorted(held)})")
                injections.setdefault(held[part.name], np.zeros(m))[j] += 1.
            else:
                raise ValueError(f"unknown input description {part!r}")
    return drive, thresholds, edges, fm, injections


def _constraint_drive(sim, alg, source):
    """Free MNA directions excited by a source rate in an ideal loop or cut-set."""
    net = sim.net
    zero_x = np.zeros((len(alg.A), source.shape[1]))
    zero_y = np.zeros((net.n_out, source.shape[1]))
    if alg.cons_x is None:
        return zero_x, zero_y
    rhs = -(alg.cons_u @ source)
    if not np.any(abs(rhs) > 64*np.finfo(float).eps*(abs(alg.cons_u) @ abs(source))):
        return zero_x, zero_y
    # A public configuration.source_rate_rows() should expose these two linear maps.
    key = tuple(alg.key[:net.nsw+net.nd])
    struct = net.sd_cache.get(key, {}).get("struct")
    if struct is None:
        g = net.G0.copy()
        if key:
            g[net.sw_rows] = net.sw_tpl[np.arange(len(key)), np.asarray(key)]
        struct = P.reduction_blocks(net, g, alg.key)
    free = np.column_stack([block[4] for block in struct])
    # the state rows of the configuration's modes: held integrators and rate limiters do not follow the network
    velocity = flow_rows(net, alg.key)[0] @ free
    for j, diode in enumerate(net.d_el):
        if net.d_xq[j] >= 0 and alg.key[net.nsw+j]:
            velocity[net.d_xq[j]] += free[net.nn+net.br[diode.name]]
    system = alg.cons_x @ velocity
    if system.shape[0] != system.shape[1]:
        raise ValueError("constraint-rate currents or voltages are underdetermined")
    row_scale = np.max(abs(system), axis=1)
    weights = np.linalg.solve(system/row_scale[:, None], rhs/row_scale[:, None])
    return velocity @ weights, (net.Ysel @ free) @ weights


def _guard_rate(sim, alg, i, rates):
    # A public guard derivative should include algebraic readout dependence on source rates.
    code, element, sign = alg.ev_id[i]
    if code == P.EV_TRIG:
        return sign*(sim.triggers[element].coef @ rates)
    if code == P.EV_DON:
        return rates[sim.net.d_vrow[element]]
    if code == P.EV_DOFF:
        return -rates[sim.net.d_irow[element]]
    return np.zeros(rates.shape[1])


def _guard_time(sim, alg, labels, state, drive, thresholds, rate_rows=None):
    """One isolated transversal crossing, allowing redundant descriptions of the same guard."""
    n, m = alg.A.shape[0], drive.shape[1]
    gradients = []
    flow = alg.M @ state
    for kind, name in labels:
        if kind == "diode current zero (recovering)":
            continue
        count = len(gradients)
        # A public event linearization should return guard derivatives in state and inputs.
        for i, (code, element, sign) in enumerate(alg.ev_id):
            if sim.event_label(code, element) != (kind, name):
                continue
            row = alg.Cev[i]
            speed = row @ flow
            if speed <= 1e-12 * (abs(row) @ abs(flow)):
                continue
            gu = row @ drive
            if rate_rows is not None:
                gu[m//2:] += _guard_rate(sim, alg, i, rate_rows(alg))
            if kind == "trigger":
                gu = gu - sign * thresholds[name]
            gradients.append(-np.r_[row[:n], gu] / speed)
        if len(gradients) == count:
            raise ValueError(f"{kind} {name!r} lacks a transversal guard in the intermediate configuration")
    if not gradients:
        raise ValueError("state event lacks a transversal guard derivative")
    if not all(np.allclose(g, gradients[0], rtol=1e-9, atol=1e-15) for g in gradients[1:]):
        raise ValueError("simultaneous independent guards do not define a single event derivative")
    return gradients[0][:n], gradients[0][n:n+m]


@dataclass
class _Action:
    guards: list
    gates: list
    captures: list
    time_x: np.ndarray
    time_u: np.ndarray


def _action_components(orbit, actions):
    """Translate engine stamp terminals and control readouts into electrical domains."""
    sim = orbit.sim
    parts, coupled = [], {}
    for e in sim.ckt.elements:
        if e.kind not in {"V", "I", "R", "C", "CQ", "L", "K", "XF", "SW", "D"}:
            return [list(range(len(actions)))]
        if e.kind == "K":
            coupled[e.name] = tuple(e.p["lnames"])
            continue
        terminals = tuple(node for a, b, _ in e.val for node in (a, b)) if e.kind == "XF" else (e.n1, e.n2)
        labels = tuple(f"{e.name}.w{i}" for i in range(len(e.val))) if e.kind == "XF" else (e.name,)
        fixed_link = e.kind == "V" or (e.kind == "R" and e.val == 0.)
        gate = e.p["gate"] if e.kind == "SW" else None
        ideal_switch = e.kind == "SW" and min(e.p["ron"], e.p["roff"]) == 0.
        parts.append(Stamp(e.name, terminals, labels, fixed_link, e.kind == "I", gate, ideal_switch))
    # A public trigger should expose the readout names on which it depends.
    reads = {tr.name: tuple(sim.net.out_names[i] for i in np.flatnonzero(tr.coef)) for tr in sim.triggers}
    return electrical_actions(parts, coupled, reads, actions, len(orbit.x0))


def _intermediate(sim, key, target, action, state):
    """Configuration immediately after one independently displaced event group."""
    key = list(key)
    # A public one-group transition should return the consistent intermediate configuration.
    net = sim.net
    for gate, value in action.gates:
        for j, switch in enumerate(net.sw_el):
            if switch.p["gate"] == gate:
                key[j] = value
    for kind, name in action.guards:
        if kind.startswith("diode"):
            j = net.nsw + [e.name for e in net.d_el].index(name)
            key[j] = target[j]
        elif kind.startswith("CQ"):
            j = net.nsw + net.nd + [e.name for e in net.cq_el].index(name)
            key[j] = target[j]
        elif kind in modes.EVENT_NAMES:
            j = net.moff + [sb.name for sb in net.seg].index(name)
            key[j] = target[j]
    try:
        key = sim.consistent_key(state, tuple(key))
        alg = sim.configuration(key)
    except (P.PWLError, np.linalg.LinAlgError) as error:
        raise ValueError("simultaneous event ordering has a singular intermediate configuration") from error
    if alg.cons_x is not None:
        n = len(alg.A)
        residual = alg.cons_x @ state[:n] + alg.cons_u @ state[n:]
        bound = abs(alg.cons_x) @ abs(state[:n]) + abs(alg.cons_u) @ abs(state[n:])
        if np.any(abs(residual) > 1e-9*bound):
            raise ValueError("simultaneous event ordering violates an intermediate storage constraint")
    return alg


def check_unfired_thresholds(orbit, expressions, inputs=None):
    """Detect an otherwise unfired latch touching a refined nominal readout extremum."""
    sim = orbit.sim
    fired = {name for e in orbit.events for kind, name in e["triggered"] if kind == "trigger"}
    fired.update(orbit.info["suppress"])
    ends = np.array([p.tb for p in orbit.pieces])
    for tr in sim.triggers:
        if tr.name in fired:
            continue
        # A comparator bit of the logic network may drive no switch directly.
        switch = next((i for i, sw in enumerate(sim.net.sw_el) if sw.p["gate"] == tr.gate_name), None)
        # A public itinerary would expose mode and active gate values on both sides of this test.
        if switch is not None and all(orbit.piece_configuration(p).key[switch] == tr.value for p in orbit.pieces):
            continue
        peak = orbit.peak(tr.expr)
        scale = max(abs(peak["min"]), abs(peak["max"]), abs(tr.const_user))
        for which in ("min", "max"):
            if abs(peak[which]+tr.const_user) > 256*np.finfo(float).eps*scale:
                continue
            contact = peak["t_"+which]
            sensed = orbit.pieces[min(len(ends)-1, np.searchsorted(ends, contact, side="right"))]
            alg = orbit.piece_configuration(sensed)
            row = tr.coef @ alg.Y
            n = len(orbit.x0)
            gradient = row[:n].copy()
            bound = abs(gradient)
            if alg.cons_x is not None:
                gradient -= (row[:n] @ alg.cons_P) @ alg.cons_x
                bound += (abs(row[:n]) @ abs(alg.cons_P)) @ abs(alg.cons_x)
            possible = np.any(abs(gradient) > 64*np.finfo(float).eps*bound)
            if not possible and inputs:
                drive, thresholds, _, _, _ = _ports(orbit, inputs)
                lift, rate = _constraint_drive(sim, alg, drive[n:])
                drive[:n] = lift
                direct = row @ drive
                possible = (np.any(thresholds[tr.name]) or np.any(tr.coef @ rate) or
                            np.any(abs(direct) > 64*np.finfo(float).eps*(abs(row) @ abs(drive))))
            if not possible:
                continue
            if switch is None:
                raise ValueError(f"unfired comparator {tr.name!r} touches a nominal extremum at "
                                 f"{peak['t_'+which]:.9g} s and drives the logic network")
            due = (contact+tr.delay) % orbit.span
            for side in (-1, 1):
                t = (due+side*max(sim.tol_t, 16*np.finfo(float).eps*orbit.span)) % orbit.span
                p = orbit.pieces[min(len(ends)-1, np.searchsorted(ends, t, side="right"))]
                old = orbit.piece_configuration(p)
                if old.key[switch] == tr.value:
                    continue
                state = expm(old.M*(t-p.ta)) @ p.za
                action = _Action([], [(tr.gate_name, tr.value)], [], np.empty(0), np.empty(0))
                msg = f"unfired threshold {tr.name!r} touches a nominal extremum at {peak['t_'+which]:.9g} s"
                try:
                    other = _intermediate(sim, old.key, old.key, action, state)
                except ValueError as error:
                    raise ValueError(msg) from error
                if not np.allclose(old.M, other.M, rtol=32*np.finfo(float).eps, atol=0.):
                    raise ValueError(msg + " and can change the storage dynamics")
                if expressions and not np.allclose(output_rows(orbit, old, expressions),
                                                   output_rows(orbit, other, expressions),
                                                   rtol=32*np.finfo(float).eps, atol=0.):
                    raise ValueError(msg + " and can change the requested readout")


class RestingPairError(ValueError):
    """A complementarity pair rests on its switching boundary over a piece of the orbit (zero voltage and zero
    current: a segment element operated exactly at a breakpoint, an ideal diode on its threshold), a perturbation
    moves it to either side, and the two sides give different dynamics or readouts: the derivative is one-sided."""


RESTING_GUARD_EPS = modes.RESTING_GUARD_EPS


def check_mode_borders(orbit, expressions, inputs=None):
    """Refuse an orbit on which a mode block rests on a mode border over a piece (modes.ModeBlockError)."""
    if not getattr(orbit.sim.net, "seg", None):
        return
    drive = _ports(orbit, inputs)[0][len(orbit.x0):] if inputs else None
    modes.check_borders(orbit, expressions, output_rows, drive)


def check_resting_pairs(orbit, expressions, inputs=None):
    """Refuse an orbit on which a complementarity pair rests on its boundary (RestingPairError).  Which side the
    configuration solver holds there depends on how the state was reached (a cold start takes the pair off, a warm
    start keeps it as it was), while a sinusoidal perturbation drives it to both sides: no side is the small-signal
    model.  A pair whose guard no perturbation moves (a body diode across a closed ideal switch), or whose other
    side gives the same dynamics and readouts, is not refused."""
    sim = orbit.sim
    net = sim.net
    n = len(orbit.x0)
    eps = np.finfo(float).eps
    drive = None
    ramps = None
    for p in orbit.pieces:
        alg = orbit.piece_configuration(p)
        mid = expm(alg.M*(.5*(p.tb-p.ta))) @ p.za
        size = np.maximum(np.maximum(abs(p.za), abs(p.zb)), abs(mid))
        rate, rate_size = alg.M @ p.za, abs(alg.M) @ size
        for i, (code, j, _) in enumerate(alg.ev_id):
            if code not in (P.EV_DON, P.EV_DOFF):
                continue
            row = alg.Cev[i]
            bound = abs(row) @ size
            values = (row @ p.za, row @ mid, row @ p.zb, row @ rate)
            slope_bound = abs(row) @ rate_size
            if (not bound or max(abs(v) for v in values[:3]) > RESTING_GUARD_EPS*eps*bound or
                    abs(values[3]) > RESTING_GUARD_EPS*eps*max(slope_bound, 1e-300)):
                continue
            gradient = row[:n].copy()
            scale = abs(gradient)
            if alg.cons_x is not None:
                gradient -= (row[:n] @ alg.cons_P) @ alg.cons_x
                scale += (abs(row[:n]) @ abs(alg.cons_P)) @ abs(alg.cons_x)
            moves_state = np.any(abs(gradient) > 64*eps*scale)
            moves = moves_state
            if not moves and inputs:
                if drive is None:
                    drive, _, _, _, _ = _ports(orbit, inputs)
                    drive = drive[n:]
                lift, rate = _constraint_drive(sim, alg, drive)
                full = np.r_[lift, drive]
                moves = np.any(abs(row @ full) > 64*eps*(abs(row) @ abs(full)))
            if not moves:
                continue
            key = list(alg.key)
            key[net.nsw+j] = 1-key[net.nsw+j]
            try:
                other = sim.configuration(tuple(key))
                columns = slice(None) if inputs else slice(0, n)
                same = (np.allclose(alg.M[:n, columns], other.M[:n, columns], rtol=32*eps, atol=0.) and
                        (not expressions or np.allclose(output_rows(orbit, alg, expressions),
                                                        output_rows(orbit, other, expressions),
                                                        rtol=32*eps, atol=0.)))
            except (P.PWLError, np.linalg.LinAlgError):
                same = False
            if same:
                continue
            if ramps is None:
                from pwlsim.segments import ramp_pairs
                ramps = ramp_pairs(sim.ckt)
            name = net.d_el[j].name
            mode = "on" if alg.key[net.nsw+j] else "off"
            what = "Floquet map" if inputs is None else "small-signal model"
            where = f"over {p.ta:.9g} .. {p.tb:.9g} s (pair held {mode} by the configuration solver)"
            if name in ramps:
                element, x = ramps[name]
                raise RestingPairError(
                    f"{element}: the orbit rests on the breakpoint {x:.12g} of this segment element (ramp pair "
                    f"{name}) {where}; the slopes on its two sides differ, so the {what} is one-sided there and "
                    f"which side is held depends on the history of the state: move the operating point off the "
                    f"breakpoint")
            raise RestingPairError(
                f"{name}: the complementarity pair rests on its switching boundary (zero voltage and current) {where}; "
                f"its two modes give different dynamics, so the {what} is one-sided there")


def _boundary_jump(orbit, old, new, piece, following, events, edges, captures, timers,
                   size, drive, thresholds, outputs, section, rate_rows, writes=()):
    sim, n, m = orbit.sim, len(orbit.x0), drive.shape[1]
    zero_x, zero_u = np.zeros(size), np.zeros(m)
    triggers = {tr.name: tr for tr in sim.triggers}
    actions = []
    def add(guards, gates, tx, tu):
        for act in actions:
            if (np.allclose(act.time_x, tx, rtol=1e-11, atol=0.) and
                    np.allclose(act.time_u, tu, rtol=1e-11, atol=0.)):
                act.guards.extend(guards)
                act.gates.extend(gates)
                return act
        act = _Action(list(guards), list(gates), [], tx, tu)
        actions.append(act)
        return act

    labels = [label for e in events if e["kind"] == "state" and e["changes"] for label in e["triggered"]
              if label[0] != "diode current zero (recovering)" and
              (label[0] != "trigger" or not triggers[label[1]].delay)]
    for kind, name in dict.fromkeys(labels):
        label = (kind, name)
        gx, gu = _guard_time(sim, old, [label], piece.zb, drive, thresholds, rate_rows)
        gates = [(triggers[name].gate_name, triggers[name].value)] if kind == "trigger" else []
        add([label], gates, np.pad(gx, (0, size-n)), gu)
    for timer in captures:
        if any(np.any(thresholds[name] != thresholds[timer.names[0]]) for name in timer.names[1:]):
            raise ValueError("shared delayed gates have independently perturbed thresholds")
        guards = [("trigger", name) for name in timer.names]
        gx, gu = _guard_time(sim, old, guards, piece.zb, drive, thresholds, rate_rows)
        add(guards, [], np.pad(gx, (0, size-n)), gu).captures.append(timer)
    changed = {s[5:] for e in events for s, _, _ in e["changes"] if s.startswith("gate:")}
    for timer in timers:
        if not changed or any(g in changed for g, _ in timer.targets):
            tx = np.zeros(size)
            tx[timer.last] = 1.
            add([], timer.targets, tx, zero_u)
    # Public schedule events should include their actual target gates at the closing clock.
    scheduled = sim.gate_edges_at(piece.tb) if section is None else []
    if scheduled:
        tu = np.zeros(m)
        for j, edge in edges:
            if abs((piece.tb/sim.T-edge.phase+.5) % 1.-.5) <= 1.5e-12:
                tu[j] += edge.seconds_per_unit
        add([], [(sim.net.gate_names[i], v) for i, v in scheduled], zero_x, tu)
    if not actions:
        add([], [], zero_x, zero_u)

    readouts = {}
    def row(alg):
        if alg.key not in readouts:
            readouts[alg.key] = output_rows(orbit, alg, outputs.values())
        return readouts[alg.key]

    def step(before, after, act, state_after):
        tx, tu = act.time_x, act.time_u
        if act.guards and before.key != old.key:
            if modes.settled(sim.net, before.key, act.guards, new.key):
                tx, tu = np.zeros_like(tx), np.zeros_like(tu)
            else:
                gx, tu = _guard_time(sim, before, act.guards, piece.zb, drive, thresholds, rate_rows)
                tx = np.pad(gx, (0, size-n))
        drop = row(before) @ piece.zb - row(after) @ state_after
        proj = (after.cons_x, after.cons_P) if after.cons_x is not None else None
        if writes:
            jump = reset_saltation(writes, (before.M @ piece.zb)[:n], (after.M @ state_after)[:n], tx, tu, drop, proj)
        else:
            flow = (before.M @ piece.zb - after.M @ state_after)[:n]
            jump = saltation(flow, tx, tu, drop, proj)
        for timer in act.captures:
            timer.capture(jump.state, jump.input, n, tx[:n], tu)
            idx = slice(timer.first, timer.last+1)
            jump.increment[idx] = jump.state[idx]-np.eye(size)[idx]
        # the mode relation of the configuration this action enters (held rows 0, tracking rows on their inputs,
        # including the sources a tracking block reads directly): a later action of the instant reads these rows
        relation = modes.relation(sim, after)
        if not relation.active:
            return jump
        state, increment, inputs = modes.project_jump(relation, size, jump.state, jump.increment, jump.input)
        inputs[:n] += modes.tracking_lift(relation, drive[:n], drive[n:])
        return Jump(state, inputs, jump.area_state, jump.area_input, increment)

    if len(actions) == 1:
        return step(old, new, actions[0], following.za)
    if writes:
        raise ValueError("register writes at an instant with several independent event times")

    def advance(key, i):
        # A public event itinerary should provide the intermediate modes of simultaneous actions.
        before = sim.configuration(key)
        after = _intermediate(sim, key, new.key, actions[i], piece.zb)
        if rate_rows is not None:
            rate_rows(after)
        return after.key, step(before, after, actions[i], piece.zb)

    identity = Jump(np.eye(size), np.zeros((size, m)), np.zeros((len(outputs), size)),
                    np.zeros((len(outputs), m)), np.zeros((size, size)))
    return compose_orders(old.key, new.key, _action_components(orbit, actions), advance, identity)


def linearize(orbit, inputs, outputs, *, section=None):
    """Build a harmonic model of a driven orbit or a named autonomous section."""
    check_orbit(orbit)
    if not inputs or not outputs:
        raise ValueError("continuous response requires named input and output ports")
    if (orbit.kind == "autonomous") != (section is not None):
        raise ValueError("supply the section trigger name for an autonomous orbit only")
    check_unfired_thresholds(orbit, tuple(outputs.values()), inputs)
    check_mode_borders(orbit, tuple(outputs.values()), inputs)
    check_resting_pairs(orbit, tuple(outputs.values()), inputs)
    if section is not None:
        replay(orbit, section)
    return _build_model(orbit, inputs, outputs, section)


def homogeneous_model(orbit, section):
    """Recorded event variations with a zero input and a zero observation."""
    return _build_model(orbit, ("state",), {"zero": {"1": 0.}}, section, homogeneous=True)


def _build_model(orbit, inputs, outputs, section, homogeneous=False):
    sim, n = orbit.sim, len(orbit.x0)
    if homogeneous:
        drive = np.zeros((len(orbit.u)+n, 1))
        thresholds = {tr.name: np.zeros(1) for tr in sim.triggers}
        edges, fm, injections = [], np.zeros(1), {}
    else:
        drive, thresholds, edges, fm, injections = _ports(orbit, inputs)
    pieces = orbit.pieces
    count = len(pieces)
    by_boundary = [[] for _ in pieces]
    for event in orbit.events:
        by_boundary[event["piece"] % count].append(event)
    if section is not None:
        # A public section itinerary should include its closing guard and next gate action.
        tr = next(t for t in sim.triggers if t.name == section)
        change = [] if tr.delay else [("gate:"+tr.gate_name, 1-tr.value, tr.value)]
        by_boundary[0].append({"kind": "state", "changes": change, "triggered": [("trigger", section)]})
    delayed = {tr.name: tr for tr in sim.triggers if tr.delay > 0}
    firings = []
    for i, group in enumerate(by_boundary):
        for event in group:
            for kind, name in event["triggered"]:
                if kind == "trigger" and name in delayed:
                    tr = delayed[name]
                    signature = (tuple(tr.coef), tr.const, tr.direction)
                    firings.append(((i-1) % count, name, tr.delay, tr.gate_name, tr.value, signature))
    size, captures, actions, keep, groups = timer_plan([p.tb for p in pieces], firings, n,
                                                     orbit.info["pending"], max(8*sim.tol_t, 2e-12*orbit.span))
    # A public variational itinerary should own per-piece dynamics, readouts and projections.
    configs = {p.aid: orbit.piece_configuration(p) for p in pieces}
    relations = {alg.key: modes.relation(sim, alg) for alg in configs.values()}
    readouts = {key: output_rows(orbit, alg, outputs.values()) for key, alg in configs.items()}
    m = len(inputs)
    source = drive[n:].copy()
    first = configs[pieces[0].aid]
    lift, first_rates = _constraint_drive(sim, first, source)
    rate_cache = {first.key: first_rates}
    def rate_rows(alg):
        if alg.key not in rate_cache:
            other, rates = _constraint_drive(sim, alg, source)
            if not np.allclose(other, lift, rtol=2e-11, atol=0.):
                raise ValueError("a changing source-dependent storage constraint needs an impulsive reset map")
            rate_cache[alg.key] = rates
        return rate_cache[alg.key]
    for alg in configs.values():
        rate_rows(alg)
    moving = np.any(lift) or any(np.any(rows) for rows in rate_cache.values())
    rate_guard = np.zeros(m, bool)
    if moving:
        drive[:n] = lift
        drive = np.column_stack([drive, np.zeros_like(drive)])
        thresholds = {name: np.r_[row, np.zeros(m)] for name, row in thresholds.items()}
        # The held input is updated just after the strobe. An ideal derivative sensed
        # by a guard at that instant would be an impulse with no classical crossing.
        for j in range(len(first.ev_id)):
            rate_guard |= _guard_rate(sim, first, j, first_rates) != 0
    # A public readout-coefficient vector would combine individual algebraic source-rate outputs here.
    observed = {key: np.array([orbit.output_coefficients(expr)[0] @ rates for expr in outputs.values()])
                for key, rates in rate_cache.items()} if moving else {}
    # Interval coordinates q = dx - (lift + track[key]) u: a tracking rate limiter follows its sources directly.
    track = {key: modes.tracking_lift(rel, drive[:n, :m], drive[n:, :m]) for key, rel in relations.items()}
    intervals = []
    section_time = None
    # Held registers jump at their writes (reset maps); generator states are laws of time without variation.
    rounds = write_rounds(orbit, configs)
    jumping = np.zeros(n, bool)
    jumping[written_states(sim)] = True
    generators = generator_states(sim)
    jumping[generators] = True
    width = drive.shape[1]
    injected = {i: np.r_[row, np.zeros(width-m)] for i, row in injections.items()}
    strobes, decisions = {}, {}
    for i, piece in enumerate(pieces):
        following = (i + 1) % count
        next_piece = pieces[following]
        old, new = configs[piece.aid], configs[next_piece.aid]
        before, after = readouts[piece.aid], readouts[next_piece.aid]
        events = by_boundary[following]
        scale = np.maximum(abs(piece.za[:n]), abs(piece.zb[:n]))
        if np.any((abs(piece.zb[:n] - next_piece.za[:n]) > 2e-8 * scale + 1e-13) & ~jumping):
            raise ValueError("discontinuous nominal storage state needs an explicit reset derivative")
        writes = [write_map(sim, rnd, size, drive, injected, check=next_piece.za) for rnd in rounds[following]]
        for wm in writes:
            for k in wm.rows:
                strobes.setdefault(int(k), []).append(following)
            for name, distance in wm.margins.items():
                decisions[name] = min(decisions.get(name, np.inf), distance)
        variation = _boundary_jump(orbit, old, new, piece, next_piece, events, edges, captures[i],
                                   actions[i], size, drive, thresholds, outputs, section, rate_rows if moving else None,
                                   writes)
        if len(generators):
            variation.state[generators] = 0.
            variation.input[generators] = 0.
            variation.increment[generators] = -np.eye(size)[generators]
        if section is not None and following == 0:
            gx, gu = _guard_time(sim, old, [("trigger", section)], piece.zb, drive, thresholds,
                                 rate_rows if moving else None)
            section_time = (np.pad(gx, (0, size-n)), gu[:m] + gx @ track[old.key])
        drop = before @ piece.zb - after @ next_piece.za
        own = drive[:, :m].copy()
        own[:n] += track[old.key]
        a = np.zeros((size, size))
        a[:n, :n] = old.A
        b = np.empty((size, len(inputs)))
        b[:n], b[n:] = (old.M @ own)[:n], 0.
        c = np.pad(before[:, :n], ((0, 0), (0, size-n)))
        # Advancing the nominal phase advances the flow and subtracts time from each timer.
        flow = np.r_[(old.M @ piece.za)[:n], -np.ones(size-n)]
        if len(generators):
            a[generators], b[generators], flow[generators] = 0., 0., 0.
        # The jump acts on dx - lift u; this interval's coordinates add track[old] u, the next interval's
        # coordinates satisfy its mode relation (held deviations 0, tracking rows on their inputs).
        jump_input, area_input = variation.input[:, :m], variation.area_input[:, :m]
        if relations[old.key].active:
            lifted = np.pad(track[old.key], ((0, size-n), (0, 0)))
            jump_input, area_input = jump_input + variation.state @ lifted, area_input + variation.area_state @ lifted
        state, increment, jump_input, jump_rate = modes.project_jump(
            relations[new.key], size, variation.state, variation.increment,
            jump_input, variation.input[:, m:] if moving else None)
        intervals.append(Interval(piece.tb - piece.ta, a, b, c, before @ own, state,
                                  jump_input, variation.area_state, area_input,
                                  drop, flow, increment, before @ piece.za,
                                  observed.get(old.key), jump_rate,
                                  variation.area_input[:, m:] if moving else None))
    initial_projection = np.eye(len(keep))
    if first.cons_x is not None:
        initial_projection[:n, :n] -= first.cons_P @ first.cons_x
    initial_projection[:n, :n] = relations[first.key].projection @ initial_projection[:n, :n]
    if injections and section is not None:
        raise ValueError("a digital injection needs a driven orbit")
    names = sim.net.x_names
    samples = {names[i]: (i, tuple(sorted(set(at)))) for i, at in strobes.items() if sim.net.x_kind[i] == "H"}
    injected = {}
    for j, label in enumerate(inputs):
        targets = [names[i] for i, row in injections.items() if row[j]]
        if len(targets) == 1:
            injected[label] = targets[0]
    return PeriodicModel(intervals, orbit.span, inputs, outputs, fm, keep, section_time,
                         coordinate_names(orbit, groups), groups, initial_projection,
                         np.pad(lift + track[first.key], ((0, len(groups)), (0, 0))), rate_guard,
                         np.array([orbit.avg(expr) for expr in outputs.values()]) if section is not None else None,
                         (samples, injected, decisions))
