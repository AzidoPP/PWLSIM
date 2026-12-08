"""Registered piecewise-linear devices: one table, one canonical network, one builder per route.

Every device is an entry of ``DEVICES`` (a :class:`Device`):

``name``
    registry key and netlist subcircuit name (lowercase).
``pins``
    terminal order. Pins listed in ``signals`` are gate-signal names (the schedule or trigger name of a switch), all
    others are circuit nodes.
``params``
    :class:`Param` entries: name, SI unit, default, meaning. ``REQUIRED`` marks a parameter without a default;
    ``None`` marks an optional part that is absent unless the parameter is given. ``card=False`` marks a Python
    object (e.g. a ``ChargeCurve``) that only the Python builder accepts.
``network``
    ``params -> [Prim, ...]``: the canonical form, a network of core primitives (ideal diodes with forward drop,
    on-slope and optional charge recovery, ideal switches, linear R / L / C, sources, linear controlled sources,
    rational transfer functions, the core mode blocks (clamped integrator, rate limiter), sub-devices and the core
    logic network: comparator bits, logic nodes, logic sources).
``writers``
    ``{tool: note}``. The ngspice, SIMPLIS and PLECS writers receive the flattened primitive network (they already
    write every primitive); the note names the tool's own device and how it differs from this network.
``limits``
    what the model leaves out.

Routes built from the same network:

* Python, core API: ``add_device(circuit, kind, name, *pins, **params)`` returns a :class:`Stamp` (element and node
  names, the number of ideal diodes, and the gate controls of sensed switches that a Simulator must attach).
* Netlist: an X card whose subcircuit name is a registry name, e.g. ``Xq1 c b e npn bf=50 vbe=0.7 vbc=0.5``. The
  elaborator asks ``netlist_subcircuit`` for the instance's subcircuit (``subcircuit_text`` shows it).

Core names: the device's main element is called ``name``; every other element ``name.<local>`` and every internal
node ``name.<node>``. Netlist names: ``<instance>:<card>`` where the card name is the local name, prefixed by the
element letter when the local name does not start with it.

Ideal diodes: the configuration of ideal diodes at an instant is found by enumerating at most 6 diodes
(``pwlsim.events``); ``Stamp.diodes`` / ``diode_count`` give each device's contribution.
"""

from dataclasses import dataclass, field
import math

import pwlsim.validate as V
from pwlsim import InputError
from pwlsim.netlist import Circuit as P_Circuit

from .assembly import element_batch
from .controls import Crossing, GateControls

REQUIRED = object()


@dataclass(frozen=True)
class Param:
    name: str
    unit: str
    default: object
    doc: str
    card: bool = True


@dataclass(frozen=True)
class Prim:
    """One primitive of a device network.

    kind: r c l v i d s e f g h x obj b q o cq. Nodes are local: a pin name, an internal node name or '0'.
    value: r / c / l / v / i: number; d: dict(vf, ron, roff, tau); cq: [(v, q), ...] (PWL capacitor); s: dict(ron, roff, gate=bit) for a switch on a
    bit (a signal pin or the local name of a b / q primitive) or dict(ron, roff, control=(a, b), vt, vh, init) for a
    switch sensing v(a) - v(b); x: (device, params); obj: callable(circuit, core_name, core_nodes) for a Python-only
    part.  Core logic (bits named by the primitive's local name): b: comparator bit, value dict(vt, vh, init,
    delay), 1 when the control rises through vt + vh, 0 when it falls through vt - vh; q: logic node, value
    dict(op, inputs, delay, inertial) with op a pwlsim Logic operator or 'latch' (inputs (set, reset), dominant,
    init); o: logic source on nodes (p, n), value dict(bit, vol, voh, rout).
    control (e f g h b): terms ('v', a, b, k) and ('i', local element, k: its current; e f g h: a local sense
    source); const: constant term; laplace: (num, den) applied to the control (one term, gain folded into num);
    block (e f g h, one voltage term of gain 1): the core mode block applied to the control, ('integ', gain, lo, hi)
    a clamped integrator (Circuit.Integrator(lower, upper), card INTEG .. LO= HI=) or ('slew', rise, fall) a rate
    limiter (Circuit.RateLimiter, card SLEW), its initial output ic.
    ic: C v0, L i0, D q0, the block's initial output.
    """

    kind: str
    local: str
    nodes: tuple
    value: object = None
    control: tuple = ()
    const: float = 0.
    laplace: tuple = None
    ic: float = 0.
    block: tuple = None


@dataclass(frozen=True)
class Device:
    name: str
    summary: str
    pins: tuple
    params: tuple
    network: object
    writers: dict
    limits: str
    signals: tuple = ()
    check: object = None

    def resolve(self, given, instance=None):
        """Parameter values with defaults, checked where the device is added (pwlsim.validate): unknown or missing
        parameters, a required parameter given as None, a card parameter that is not a real number, NaN, or
        infinite (only parameters whose default is infinite take an infinite value), and the device's own rules
        (check) raise InputError (a ValueError) naming the device, the instance and the parameter."""
        owner = self.name if instance is None else f"{self.name} {instance}"
        known = {p.name: p for p in self.params}
        unknown = sorted(set(given) - known.keys())
        if unknown:
            raise InputError(f"{owner}: unknown parameter(s) {', '.join(unknown)} "
                             f"(parameters: {', '.join(known)})")
        values = {}
        for p in self.params:
            v = given.get(p.name, p.default)
            if v is REQUIRED or (v is None and p.default is REQUIRED):
                raise InputError(f"{owner}: parameter {p.name} ({p.unit}) is required: {p.doc}")
            if v is not None and p.card:
                v = V.real(owner, p.name, v, infinite=isinstance(p.default, float) and math.isinf(p.default))
            values[p.name] = v
        if self.check is not None:
            try:
                self.check(values)
            except InputError as err:
                raise InputError(f"{owner}: {err}") from None
            except ValueError as err:
                raise InputError(f"{owner}: {err}") from None
        return values

    def primitives(self, values, instance=None):
        """the canonical network for resolved values; a refusal of its primitive rules names the device and the
        instance as resolve does"""
        try:
            return self.network(values)
        except ValueError as err:
            owner = self.name if instance is None else f"{self.name} {instance}"
            raise InputError(f"{owner}: {err}") from None


DEVICES = {}


def register(device):
    if device.name in DEVICES:
        raise ValueError(f"device {device.name!r} already registered")
    DEVICES[device.name] = device
    return device


def device(kind):
    try:
        return DEVICES[kind]
    except (KeyError, TypeError):
        raise InputError(f"unknown device {kind!r} (registered: {', '.join(sorted(DEVICES))})") from None


# ------------------------------------------------------------------------------------------------ checks

def _require(condition, message):
    if not condition:
        raise InputError(message)


def _finite(p, *names):
    for n in names:
        if p.get(n) is not None:
            _require(math.isfinite(p[n]), f"parameter {n} must be finite")


def _nonnegative(p, *names):
    for n in names:
        if p.get(n) is not None:
            _require(p[n] >= 0, f"parameter {n} must be nonnegative")


def _positive(p, *names):
    for n in names:
        if p.get(n) is not None:
            _require(p[n] > 0, f"parameter {n} must be positive")


_POINTS = 8


def _point_params(a, ua, b, ub, required=True):
    """breakpoint parameters (a1, b1) .. (a8, b8) of a PWL curve card; the first two required unless required is
    False (an optional curve)"""
    return tuple(Param(f"{x}{k}", u, REQUIRED if required and k <= 2 else None, f"breakpoint {k}: {x}")
                 for k in range(1, _POINTS + 1) for x, u in ((a, ua), (b, ub)))


def _diode(vf, ron, roff, tau=None):
    _require(math.isfinite(vf) and math.isfinite(ron) and ron >= 0, "diode drop and on-resistance must be finite, "
                                                                     "on-resistance nonnegative")
    _require(roff > ron, "diode off-resistance must exceed its on-resistance")
    _require(tau is None or (math.isfinite(tau) and tau > 0), "diode lifetime must be finite and positive")
    return dict(vf=vf, ron=ron, roff=roff, tau=tau)


# ------------------------------------------------------------------------------------------------ networks

def _diode_network(p, anode="a", cathode="k", junction="cj"):
    out = []
    inner = anode
    if p.get("fr_r") is not None:
        inner = "anode"
        out += [Prim("r", "fr", (anode, inner), p["fr_r"]),
                Prim("l", "fr_l", (anode, inner), p["fr_r"] * p["fr_tau"], ic=p.get("i0") or 0.)]
    out.append(Prim("d", "", (inner, cathode), _diode(p["vf"], p["ron"], p["roff"], p.get("tau")),
                    ic=p.get("q0") or 0.))
    if p.get("cj") is not None:
        out.append(Prim("c", junction, (cathode, anode), p["cj"], ic=p.get("v0") or 0.))
    if p.get("junction") is not None:
        curve, v0 = p["junction"], p.get("v0") or 0.
        out.append(Prim("obj", junction, (cathode, anode),
                        lambda ckt, nm, nodes: curve.add_to(ckt, nm, *nodes, v0=v0)))
    return out


def _check_diode(p):
    _finite(p, "cj", "fr_r", "fr_tau", "q0", "v0", "i0")
    _positive(p, "cj")
    _diode(p["vf"], p["ron"], p["roff"], p.get("tau"))
    _require((p.get("fr_r") is None) == (p.get("fr_tau") is None), "forward recovery needs fr_r and fr_tau")
    _require(p.get("fr_r") is None or (p["fr_r"] > 0 and p["fr_tau"] > 0),
             "forward-recovery resistance and time constant must be positive")
    _require(not p.get("q0") or (p.get("tau") is not None and p["q0"] >= 0),
             "initial stored charge q0 needs a lifetime tau and must be nonnegative")
    _require(not p.get("i0") or p.get("fr_r") is not None, "initial relaxation current i0 needs forward recovery")
    _require(p.get("junction") is None or p.get("cj") is None, "give either cj or a junction charge curve")
    if p.get("junction") is not None:
        from .charge import ChargeCurve
        _require(isinstance(p["junction"], ChargeCurve), "junction must be a ChargeCurve")


_PRIMITIVES = {"ngspice": "flattened primitive network (D as B-source law, LAPLACE as capacitor states)",
               "simplis": "flattened primitive network (PWL diodes and switches are native)",
               "plecs": "flattened primitive network (Diode with Vf / Ron, Switch, controlled sources)"}


def _notes(**notes):
    return {tool: f"{_PRIMITIVES[tool]}; {notes[tool]}" if tool in notes else _PRIMITIVES[tool]
            for tool in _PRIMITIVES}


_DIODE_PARAMS = (
    Param("vf", "V", 0., "forward intercept of the on-state line"),
    Param("ron", "Ohm", 0., "on-state slope"),
    Param("roff", "Ohm", math.inf, "off-state resistance"),
)
_CJ = Param("cj", "F", None, "linear junction capacitance across the pins")
_CJ_V0 = Param("v0", "V", None, "initial junction voltage, cathode minus anode")

register(Device(
    "diode", "rectifier: v = vf + ron i while conducting, i = v / roff while blocking; optional charge-control "
             "reverse recovery (dq/dt = i - q / tau, turn-off at q = 0), linear or charge-curve junction "
             "capacitance, forward-recovery R || L in series",
    ("a", "k"),
    (*_DIODE_PARAMS,
     Param("tau", "s", None, "carrier lifetime of the charge-control recovery"),
     _CJ,
     Param("fr_r", "Ohm", None, "forward-recovery resistance (in parallel with L = fr_r * fr_tau)"),
     Param("fr_tau", "s", None, "forward-recovery relaxation time constant"),
     Param("q0", "C", None, "initial stored charge (needs tau)"),
     _CJ_V0,
     Param("i0", "A", None, "initial current of the forward-recovery inductance"),
     Param("junction", "-", None, "ChargeCurve junction Q(v) (cathode minus anode), instead of cj", card=False)),
    _diode_network,
    _notes(ngspice="the SPICE diode (exponential) is not used",
           simplis="SIMPLIS D is the same two-segment law",
           plecs="PLECS Diode has no charge-control recovery (tau refused by the writer)"),
    "no exponential knee; the recovery is charge control with one lifetime; the junction capacitance is linear "
    "(cj) or a piecewise-linear charge curve (junction, Python route)",
    check=_check_diode))

register(Device(
    "schottky", "Schottky rectifier: majority-carrier diode without stored charge (v = vf + ron i), optional "
                "linear junction capacitance",
    ("a", "k"),
    (*_DIODE_PARAMS, _CJ, _CJ_V0,
     Param("junction", "-", None, "ChargeCurve junction Q(v), instead of cj", card=False)),
    _diode_network, _notes(), "no reverse leakage law beyond roff; no recovery charge by construction",
    check=_check_diode))

register(Device(
    "led", "light-emitting diode: v = vf + ron i while conducting (the current is the light output)",
    ("a", "k"),
    (Param("vf", "V", REQUIRED, "forward intercept of the on-state line"),
     Param("ron", "Ohm", 0., "on-state slope"),
     Param("roff", "Ohm", math.inf, "off-state resistance"), _CJ, _CJ_V0),
    _diode_network, _notes(), "no exponential knee", check=_check_diode))


def _zener_network(p):
    out = [Prim("d", "", ("a", "k"), _diode(p["vf"], p["ron"], p["roff"])),
           Prim("d", "dz", ("k", "a"), _diode(p["vz"], p["rz"], p["roff"]))]
    if p["cj"] is not None:
        out.append(Prim("c", "cj", ("k", "a"), p["cj"], ic=p["v0"] or 0.))
    return out


def _check_zener(p):
    _require(math.isfinite(p["vz"]) and p["vz"] > 0, "zener voltage vz must be positive")
    _finite(p, "cj", "v0")
    _positive(p, "cj")


register(Device(
    "zener", "Zener / unidirectional TVS: forward diode a -> k (vf, ron) and reverse breakdown k -> a (vz, rz)",
    ("a", "k"),
    (Param("vz", "V", REQUIRED, "breakdown voltage (cathode above anode)"),
     Param("rz", "Ohm", 0., "breakdown slope"),
     *_DIODE_PARAMS, _CJ, _CJ_V0),
    _zener_network,
    _notes(ngspice="SPICE D with BV would add the exponential knee",
           simplis="SIMPLIS zener is the same two-segment breakdown law",
           plecs="PLECS has no zener; written as two diodes"),
    "breakdown is a straight line from vz; no temperature coefficient", check=_check_zener))


def _tvs_network(p):
    back = p["vbr_rev"] if p["vbr_rev"] is not None else p["vbr"]
    out = [Prim("d", "", ("a", "b"), _diode(p["vbr"], p["rd"], p["roff"])),
           Prim("d", "drev", ("b", "a"), _diode(back, p["rd"], p["roff"]))]
    if p["cj"] is not None:
        out.append(Prim("c", "cj", ("a", "b"), p["cj"]))
    return out


register(Device(
    "tvs", "bidirectional TVS: breakdown at vbr for v(a, b) > 0 and at vbr_rev for v(b, a) > 0, slope rd",
    ("a", "b"),
    (Param("vbr", "V", REQUIRED, "breakdown voltage for a above b"),
     Param("vbr_rev", "V", None, "breakdown voltage for b above a (default vbr)"),
     Param("rd", "Ohm", 0., "clamping slope"),
     Param("roff", "Ohm", math.inf, "standby resistance"), _CJ),
    _tvs_network, _notes(), "linear clamping law; no surge energy limit",
    check=lambda p: (_require(p["vbr"] > 0 and (p["vbr_rev"] is None or p["vbr_rev"] > 0),
                              "breakdown voltages must be positive"), _positive(p, "cj"))))


def _bridge_network(p, phases):
    law = _diode(p["vf"], p["ron"], p["roff"], p["tau"])
    out = []
    for k, ac in enumerate(phases, 1):
        out.append(Prim("d", f"dp{k}", (ac, "p"), law))
        out.append(Prim("d", f"dn{k}", ("n", ac), law))
        if p["cj"] is not None:
            out.append(Prim("c", f"cp{k}", ("p", ac), p["cj"]))
            out.append(Prim("c", f"cn{k}", (ac, "n"), p["cj"]))
    return out


_BRIDGE_PARAMS = (*_DIODE_PARAMS, Param("tau", "s", None, "carrier lifetime of each diode"),
                  Param("cj", "F", None, "linear junction capacitance of each diode"))

register(Device(
    "bridge", "single-phase diode bridge: dp1 ac1 -> p, dp2 ac2 -> p, dn1 n -> ac1, dn2 n -> ac2 (one law)",
    ("ac1", "ac2", "p", "n"), _BRIDGE_PARAMS, lambda p: _bridge_network(p, ("ac1", "ac2")), _notes(),
    "four identical diodes", check=lambda p: (_diode(p["vf"], p["ron"], p["roff"], p["tau"]), _positive(p, "cj"))))

register(Device(
    "bridge3", "three-phase diode bridge: dpk phase k -> p, dnk n -> phase k (one law)",
    ("a", "b", "c", "p", "n"), _BRIDGE_PARAMS, lambda p: _bridge_network(p, ("a", "b", "c")), _notes(),
    "six identical diodes (the enumeration limit of the configuration search is 6 ideal diodes per circuit)",
    check=lambda p: (_diode(p["vf"], p["ron"], p["roff"], p["tau"]), _positive(p, "cj"))))


# ------------------------------------------------------------------------------------------------ switches

def _coss_curve(p):
    """the ChargeCurve of the output capacitance: coss_curve (Python) or the card points (coss_v1, coss_q1) ..
    (coss_v8, coss_q8), or None"""
    from .charge import ChargeCurve
    vs = [p[f"coss_v{k}"] for k in range(1, _POINTS + 1) if p.get(f"coss_v{k}") is not None]
    qs = [p[f"coss_q{k}"] for k in range(1, _POINTS + 1) if p.get(f"coss_q{k}") is not None]
    if not vs and not qs:
        return p.get("coss_curve")
    _require(len(vs) == len(qs) and len(vs) >= 2, "the C_oss points need coss_v and coss_q in pairs, at least two")
    return ChargeCurve(vs, qs)


def _switch_network(p):
    out = [Prim("s", "", ("d", "s"), dict(ron=p["ron"], roff=p["roff"], gate="g"))]
    if p["body_vf"] is not None:
        out.append(Prim("d", "body", ("s", "d"), _diode(p["body_vf"], p["body_ron"], p["body_roff"], p["body_tau"])))
    if p["coss"] is not None:
        out.append(Prim("c", "coss", ("d", "s"), p["coss"]))
    curve = _coss_curve(p)
    if curve is not None:
        # ChargeCurve.add_to: a constant slope is a linear C, otherwise the PWL charge curve (CQ)
        c = curve.constant_capacitance
        out.append(Prim("c", "coss", ("d", "s"), c) if c is not None else
                   Prim("cq", "coss", ("d", "s"), [tuple(row) for row in curve.table]))
    return out


_BODY = (Param("body_vf", "V", None, "body diode forward intercept (no body diode unless given)"),
         Param("body_ron", "Ohm", 0., "body diode on-slope"),
         Param("body_roff", "Ohm", math.inf, "body diode off-resistance"),
         Param("body_tau", "s", None, "body diode carrier lifetime (charge-control recovery)"))


def _check_switch(p):
    _require(p["ron"] >= 0 and p["roff"] > p["ron"], "switch needs 0 <= ron < roff")
    if p.get("body_vf") is not None:
        _diode(p["body_vf"], p["body_ron"], p["body_roff"], p["body_tau"])
    _positive(p, "coss", "cgs", "cgd", "cds")
    points = any(p.get(f"coss_{x}{k}") is not None for x in "vq" for k in range(1, _POINTS + 1))
    _require(sum((p.get("coss") is not None, p.get("coss_curve") is not None, points)) <= 1,
             "give one of coss, coss_curve and the C_oss points")
    if p.get("coss_curve") is not None:
        from .charge import ChargeCurve
        _require(isinstance(p["coss_curve"], ChargeCurve), "coss_curve must be a ChargeCurve")
    if points:
        _coss_curve(p)


register(Device(
    "mosfet", "MOSFET switched by a gate signal (schedule or trigger): channel ron / roff d - s, optional body "
              "diode s -> d, output capacitance d - s: linear coss, or the PWL charge curve Q(v_ds) through the "
              "points (coss_v1, coss_q1) .. (up to 8, with an explicit (0, 0), increasing, end slopes continued; "
              "the card form of coss_curve)",
    ("d", "s", "g"),
    (Param("ron", "Ohm", REQUIRED, "channel on-resistance"),
     Param("roff", "Ohm", math.inf, "channel off-resistance"), *_BODY,
     Param("coss", "F", None, "linear output capacitance d - s"),
     *_point_params("coss_v", "V", "coss_q", "C", required=False),
     Param("coss_curve", "-", None, "ChargeCurve output capacitance (CQ path), instead of coss", card=False)),
    _switch_network,
    _notes(ngspice="the gate is the schedule's B-source logic; the C_oss curve is a charge state behind a PWL "
                   "B source",
           simplis="the C_oss curve is a SIMPLIS PWL capacitor (PWLC)",
           plecs="PLECS MOSFET with diode is the same law; an odd C_oss curve is a Saturable Capacitor, any other "
                 "a charge integrator driving a voltage source through a 1-D look-up of v(q)"),
    "gate given as a signal; no saturation region (needs PWL element curves)",
    signals=("g",), check=_check_switch))


def _fet_network(p, polarity):
    d, s = "d", "s"
    control = ("g", "s") if polarity > 0 else ("s", "g")
    out = [Prim("s", "", (d, s), dict(ron=p["ron"], roff=p["roff"], control=control, vt=p["vth"], vh=p["vh"],
                                     init=p["init"]))]
    if p["body_vf"] is not None:
        law = _diode(p["body_vf"], p["body_ron"], p["body_roff"], p["body_tau"])
        out.append(Prim("d", "body", (s, d) if polarity > 0 else (d, s), law))
    for local, a, b in (("cgs", "g", "s"), ("cgd", "g", "d"), ("cds", "d", "s")):
        if p[local] is not None:
            out.append(Prim("c", local, (a, b), p[local]))
    return out


def _check_fet(p):
    _check_switch(p)
    _require(math.isfinite(p["vth"]) and math.isfinite(p["vh"]) and p["vh"] >= 0,
             "threshold must be finite and the hysteresis half-width nonnegative")
    _require(p["init"] in (0., 1.), "init must be 0 or 1")


def _fet_params():
    return (Param("ron", "Ohm", REQUIRED, "channel on-resistance"),
            Param("roff", "Ohm", math.inf, "channel off-resistance"),
            Param("vth", "V", REQUIRED, "gate threshold (magnitude of v_gs for p-channel)"),
            Param("vh", "V", 0., "threshold hysteresis half-width: on at vth + vh, off at vth - vh"),
            Param("init", "-", 0., "channel state at t = 0 (the netlist card reconciles it with v_gs at t = 0)"),
            *_BODY,
            Param("cgs", "F", None, "linear gate-source capacitance"),
            Param("cgd", "F", None, "linear gate-drain capacitance"),
            Param("cds", "F", None, "linear drain-source capacitance"))


_FET_NOTE = _notes(ngspice="the channel is a SW with VT / VH (not a level-1 MOSFET)",
                   simplis="the channel is a voltage-controlled switch with the same threshold and hysteresis",
                   plecs="the channel is a Switch driven by a relay on v_gs")
_FET_LIMITS = ("channel is an ideal comparator on v_gs (two core triggers); no saturation region and no "
               "nonlinear capacitance (needs PWL element curves)")

register(Device("nmos", "n-channel MOSFET with an electrical gate: channel on while v(g, s) > vth (hysteresis vh), "
                        "body diode s -> d, linear cgs / cgd / cds",
                ("d", "g", "s"), _fet_params(), lambda p: _fet_network(p, 1), _FET_NOTE, _FET_LIMITS,
                check=_check_fet))
register(Device("pmos", "p-channel MOSFET with an electrical gate: channel on while v(s, g) > vth (hysteresis vh), "
                        "body diode d -> s, linear cgs / cgd / cds",
                ("d", "g", "s"), _fet_params(), lambda p: _fet_network(p, -1), _FET_NOTE, _FET_LIMITS,
                check=_check_fet))


register(Device(
    "bidirectional_switch", "two anti-series switches on one gate signal (p - mid - n)",
    ("p", "n", "g"),
    (Param("ron", "Ohm", REQUIRED, "on-resistance of each switch"),
     Param("roff", "Ohm", REQUIRED, "off-resistance of each switch")),
    lambda p: [Prim("s", "pn", ("p", "mid"), dict(ron=p["ron"], roff=p["roff"], gate="g")),
               Prim("s", "np", ("mid", "n"), dict(ron=p["ron"], roff=p["roff"], gate="g"))],
    _notes(), "both halves switch together", signals=("g",),
    check=lambda p: _require(0 <= p["ron"] < p["roff"] < math.inf, "need 0 <= ron < roff < inf")))


def _igbt_network(p):
    out = []
    c = "c"
    if p["tail_fraction"] is not None:
        out.append(Prim("v", "vsc", ("c", "ci"), 0.))
        c = "ci"
    out += [Prim("d", "dce", (c, "m"), _diode(p["vce0"], p["rce"], p["roff"])),
            Prim("s", "", ("m", "e"), dict(ron=0., roff=p["roff"], gate="g"))]
    if p["tail_fraction"] is not None:
        out += [Prim("d", "dtail", ("c", "t"), _diode(0., 0., p["roff"])),
                Prim("d", "dclamp", ("e", "t"), _diode(0., 0., p["roff"])),
                Prim("f", "ftail", ("t", "e"), control=(("i", "vsc", 1.),),
                     laplace=((p["tail_fraction"],), (p["tail_tau"], 1.)))]
    if p["dvf"] is not None:
        out.append(Prim("d", "dfw", ("e", "c"), _diode(p["dvf"], p["dron"], p["roff"], p["dtau"])))
    if p["coes"] is not None:
        out.append(Prim("c", "coes", ("c", "e"), p["coes"]))
    return out


def _check_igbt(p):
    _diode(p["vce0"], p["rce"], p["roff"])
    if p["dvf"] is not None:
        _diode(p["dvf"], p["dron"], p["roff"], p["dtau"])
    _positive(p, "coes")
    _require((p["tail_fraction"] is None) == (p["tail_tau"] is None), "a tail needs tail_fraction and tail_tau")
    _require(p["tail_fraction"] is None or (p["tail_fraction"] > 0 and p["tail_tau"] > 0),
             "tail fraction and time constant must be positive")


register(Device(
    "igbt", "IGBT switched by a gate signal: c -> e conduction v_ce = vce0 + rce i_ch only while the gate is on "
            "(reverse blocking), optional anti-parallel diode (dvf, dron, dtau), optional coes; optional tail: "
            "i_tail = tail_fraction i_ch / (1 + s tail_tau) from c to e while v_ce >= 0 (the surplus circulates "
            "in an internal clamp diode), so the steady on-state current is (1 + tail_fraction) i_ch",
    ("c", "e", "g"),
    (Param("vce0", "V", 0., "on-state intercept"),
     Param("rce", "Ohm", 0., "on-state slope"),
     Param("roff", "Ohm", math.inf, "off-state resistance of every internal path"),
     Param("dvf", "V", None, "anti-parallel diode forward intercept (no diode unless given)"),
     Param("dron", "Ohm", 0., "anti-parallel diode on-slope"),
     Param("dtau", "s", None, "anti-parallel diode carrier lifetime"),
     Param("coes", "F", None, "linear output capacitance c - e"),
     Param("tail_fraction", "-", None, "tail current per channel current (first-order tail)"),
     Param("tail_tau", "s", None, "tail time constant")),
    _igbt_network,
    _notes(ngspice="no native IGBT; the SPICE IGBT macro (MOS + BJT) is not used",
           simplis="SIMPLIS VCQ / ICQ transistor switch is a resistive law without vce0",
           plecs="PLECS IGBT (Vf + Ron, gate) is the same conduction law; its tail is a turn-off current ramp, "
                 "not this first-order tail"),
    "no latch-up; no turn-on dynamics; the gate is a signal; the tail is one first-order mode",
    signals=("g",), check=_check_igbt))


# ------------------------------------------------------------------------------------------------ bipolar

_BJT_PARAMS = (
    Param("bf", "-", REQUIRED, "forward current gain (collector current per forward base current)"),
    Param("br", "-", 0., "reverse current gain"),
    Param("vbe", "V", REQUIRED, "base-emitter junction intercept"),
    Param("vbc", "V", REQUIRED, "base-collector junction intercept"),
    Param("rbe", "Ohm", 0., "base-emitter junction slope"),
    Param("rbc", "Ohm", 0., "base-collector junction slope"),
    Param("roff", "Ohm", math.inf, "junction off-resistance"),
    Param("rb", "Ohm", 0., "base series resistance"),
    Param("rc", "Ohm", 0., "collector series resistance"),
    Param("re", "Ohm", 0., "emitter series resistance"),
    Param("cje", "F", None, "linear base-emitter capacitance"),
    Param("cjc", "F", None, "linear base-collector capacitance"),
)


def _bjt_network(p, polarity):
    out = []
    node = {}
    for pin, r in (("b", "rb"), ("c", "rc"), ("e", "re")):
        node[pin] = pin + "i" if p[r] > 0 else pin
        if p[r] > 0:
            out.append(Prim("r", r, (pin, node[pin]), p[r]))
    b, c, e = node["b"], node["c"], node["e"]
    be = _diode(p["vbe"], p["rbe"], p["roff"])
    bc = _diode(p["vbc"], p["rbc"], p["roff"])
    # the reverse path has a sense source and a gain only when br > 0
    xc = "xc" if p["br"] > 0 else b
    if polarity > 0:
        out += [Prim("v", "vsbe", (b, "xe"), 0.), Prim("d", "dbe", ("xe", e), be),
                Prim("f", "fc", (c, e), control=(("i", "vsbe", p["bf"]),))]
        if p["br"] > 0:
            out += [Prim("v", "vsbc", (b, xc), 0.), Prim("f", "fe", (e, c), control=(("i", "vsbc", p["br"]),))]
        out.append(Prim("d", "dbc", (xc, c), bc))
    else:
        out += [Prim("d", "dbe", (e, "xe"), be), Prim("v", "vsbe", ("xe", b), 0.),
                Prim("f", "fc", (e, c), control=(("i", "vsbe", p["bf"]),))]
        if p["br"] > 0:
            out += [Prim("v", "vsbc", (xc, b), 0.), Prim("f", "fe", (c, e), control=(("i", "vsbc", p["br"]),))]
        out.append(Prim("d", "dbc", (c, xc), bc))
    if p["cje"] is not None:
        out.append(Prim("c", "cje", (b, e), p["cje"]))
    if p["cjc"] is not None:
        out.append(Prim("c", "cjc", (b, c), p["cjc"]))
    return out


def _check_bjt(p):
    _require(p["bf"] > 0 and p["br"] >= 0, "need bf > 0 and br >= 0")
    _diode(p["vbe"], p["rbe"], p["roff"])
    _diode(p["vbc"], p["rbc"], p["roff"])
    _finite(p, "rb", "rc", "re")
    _nonnegative(p, "rb", "rc", "re")
    _positive(p, "cje", "cjc")


_BJT_NOTE = _notes(ngspice="the SPICE Gummel-Poon BJT (exponential junctions, charge storage) is not used",
                   simplis="SIMPLIS has no BJT primitive (its examples build PWL macros); same network",
                   plecs="PLECS has no BJT component; same network")
_BJT_LIMITS = ("piecewise-linear Ebers-Moll: junctions are two-segment diodes, gains constant, no Early effect, no "
               "stored-charge (storage time) model; saturation v_ce = vbe - vbc + slopes x currents follows from the "
               "two junctions")

register(Device(
    "npn", "NPN, piecewise-linear Ebers-Moll: forward base current i_bf in the b -> e junction (vbe, rbe) drives "
           "bf i_bf from c to e, reverse base current i_br in the b -> c junction (vbc, rbc) drives br i_br from e "
           "to c; cut-off, active, saturation and reverse-active regions follow from the two junctions",
    ("c", "b", "e"), _BJT_PARAMS, lambda p: _bjt_network(p, 1), _BJT_NOTE, _BJT_LIMITS, check=_check_bjt))
register(Device(
    "pnp", "PNP, piecewise-linear Ebers-Moll: junctions e -> b (vbe) and c -> b (vbc), bf i_bf from e to c and "
           "br i_br from c to e",
    ("c", "b", "e"), _BJT_PARAMS, lambda p: _bjt_network(p, -1), _BJT_NOTE, _BJT_LIMITS, check=_check_bjt))


def _transistor(p, bf):
    keys = ("vbe", "vbc", "rbe", "rbc", "roff")
    return dict({k: p[k] for k in keys}, bf=bf, br=p["br"])


register(Device(
    "darlington", "NPN Darlington: driver xq1 (c, b, m) and output xq2 (c, m, e), optional rbe2 from m to e",
    ("c", "b", "e"),
    (Param("bf1", "-", REQUIRED, "driver forward gain"),
     Param("bf2", "-", REQUIRED, "output forward gain"),
     Param("br", "-", 0., "reverse gain of both transistors"),
     *[q for q in _BJT_PARAMS if q.name in ("vbe", "vbc", "rbe", "rbc", "roff")],
     Param("rbe2", "Ohm", None, "resistor across the output base-emitter junction")),
    lambda p: [Prim("x", "xq1", ("c", "b", "m"), ("npn", _transistor(p, p["bf1"]))),
               Prim("x", "xq2", ("c", "m", "e"), ("npn", _transistor(p, p["bf2"]))),
               *([Prim("r", "rbe2", ("m", "e"), p["rbe2"])] if p["rbe2"] is not None else [])],
    _BJT_NOTE, _BJT_LIMITS + "; v_ce(sat) = 2 vbe - vbc of the composition",
    check=lambda p: (_require(p["bf1"] > 0 and p["bf2"] > 0, "gains must be positive"), _positive(p, "rbe2"))))


register(Device(
    "opto", "opto-coupler: LED a -> k (led_vf, led_ron); the LED current i_led injects ctr / bf i_led into the "
            "base of an NPN output transistor (c, e), so the active collector current is ctr i_led and saturation "
            "follows from the transistor's junctions",
    ("a", "k", "c", "e"),
    (Param("led_vf", "V", REQUIRED, "LED forward intercept"),
     Param("led_ron", "Ohm", 0., "LED on-slope"),
     Param("ctr", "-", REQUIRED, "current transfer ratio i_c / i_led in the active region"),
     Param("bf", "-", REQUIRED, "output transistor forward gain"),
     Param("vbe", "V", REQUIRED, "output transistor base-emitter intercept"),
     Param("vbc", "V", REQUIRED, "output transistor base-collector intercept"),
     Param("rbe", "Ohm", 0., "base-emitter slope"),
     Param("rbc", "Ohm", 0., "base-collector slope"),
     Param("roff", "Ohm", math.inf, "off-resistance of every junction")),
    lambda p: [Prim("v", "vsled", ("a", "x"), 0.),
               Prim("d", "dled", ("x", "k"), _diode(p["led_vf"], p["led_ron"], p["roff"])),
               Prim("f", "fph", ("e", "bi"), control=(("i", "vsled", p["ctr"] / p["bf"]),)),
               Prim("x", "xq", ("c", "bi", "e"),
                    ("npn", dict(bf=p["bf"], vbe=p["vbe"], vbc=p["vbc"], rbe=p["rbe"], rbc=p["rbc"],
                                 roff=p["roff"])))],
    _notes(ngspice="no native opto-coupler", simplis="no native opto-coupler", plecs="no opto-coupler component"),
    "CTR constant (no current or temperature dependence), no LED-to-output delay, no isolation capacitance",
    check=lambda p: _require(p["ctr"] > 0 and p["bf"] > 0, "ctr and bf must be positive")))


# ------------------------------------------------------------------------------------------------ analog ICs

def _opamp_network(p):
    gm_in = (("v", "inp", "inn", 1.),)
    out = []
    drive = gm_in
    const = p["vos"]
    if p["slew"] is not None:
        lim = p["slew"] / (2 * math.pi * p["gbw"])
        out += [Prim("e", "ein", ("s1", "ref"), control=gm_in, const=const),
                Prim("r", "rin", ("s1", "s"), 1.),
                Prim("v", "vsp", ("sp", "ref"), lim), Prim("v", "vsn", ("sn", "ref"), -lim),
                Prim("d", "dsp", ("s", "sp"), _diode(0., 0., math.inf)),
                Prim("d", "dsn", ("sn", "s"), _diode(0., 0., math.inf))]
        drive, const = (("v", "s", "ref", 1.),), 0.
    out += [Prim("g", "gin", ("ref", "x"), control=drive, const=const),
            Prim("r", "rp", ("x", "ref"), p["gain"])]
    if p["gbw"] is not None:
        out.append(Prim("c", "cp", ("x", "ref"), 1. / (2 * math.pi * p["gbw"])))
    out += [Prim("v", "vhi", ("hi", "ref"), p["voh"]), Prim("v", "vlo", ("lo", "ref"), p["vol"]),
            Prim("d", "dhi", ("x", "hi"), _diode(0., 0., math.inf)),
            Prim("d", "dlo", ("lo", "x"), _diode(0., 0., math.inf))]
    if p["rout"] > 0:
        out += [Prim("e", "", ("o", "ref"), control=(("v", "x", "ref", 1.),)),
                Prim("r", "rout", ("o", "out"), p["rout"])]
    else:
        out.append(Prim("e", "", ("out", "ref"), control=(("v", "x", "ref", 1.),)))
    return out


def _check_opamp(p):
    _require(math.isfinite(p["gain"]) and p["gain"] > 0, "open-loop gain must be positive")
    _require(p["vol"] < p["voh"], "need vol < voh")
    _finite(p, "vol", "voh", "vos", "rout", "gbw", "slew")
    _positive(p, "gbw", "slew")
    _nonnegative(p, "rout")
    _require(p["slew"] is None or p["gbw"] is not None, "a slew-rate limit needs gbw (the pole capacitance)")


register(Device(
    "opamp", "operational amplifier: transconductance 1 S of v(inp, inn) + vos into gain Ohm || 1 / (2 pi gbw) F "
             "(open-loop gain, one pole at gbw / gain), the pole node clamped to [vol, voh] by ideal diodes (no "
             "windup), unity buffer and rout to out; levels relative to ref; optional slew limit (the input "
             "current clamped to +- slew C)",
    ("inp", "inn", "out", "ref"),
    (Param("gain", "-", REQUIRED, "open-loop DC gain"),
     Param("gbw", "Hz", None, "gain-bandwidth product (no pole unless given)"),
     Param("vol", "V", REQUIRED, "lowest output level (relative to ref)"),
     Param("voh", "V", REQUIRED, "highest output level (relative to ref)"),
     Param("rout", "Ohm", 0., "output resistance"),
     Param("slew", "V/s", None, "slew-rate limit of the pole node (needs gbw)"),
     Param("vos", "V", 0., "input offset voltage")),
    _opamp_network,
    _notes(ngspice="no vendor macromodel; same network", simplis="the SIMPLIS op-amp example (VPWLR clamp) has the "
           "same structure", plecs="PLECS Op-Amp (ideal or with gain) has no slew or clamp; same network"),
    "one pole; output levels fixed relative to ref (not supply-tracking); output current unlimited; no input "
    "bias current or common-mode limits",
    check=_check_opamp))


def _comparator_network(p):
    on = dict(ron=p["rout"], roff=p["roff"])
    return [Prim("v", "vhi", ("hi", "ref"), p["voh"]), Prim("v", "vlo", ("lo", "ref"), p["vol"]),
            Prim("s", "", ("hi", "out"), dict(on, control=("inp", "inn"), vt=p["vt"], vh=p["vh"], init=p["init"])),
            Prim("s", "slo", ("lo", "out"), dict(on, control=("inn", "inp"), vt=-p["vt"], vh=p["vh"],
                                                 init=1. - p["init"]))]


register(Device(
    "comparator", "comparator with a two-level output: out = voh (through rout) after v(inp, inn) rises through "
                  "vt + vh, vol after it falls through vt - vh; two complementary output switches on core "
                  "triggers (exact crossing instants)",
    ("inp", "inn", "out", "ref"),
    (Param("vol", "V", REQUIRED, "low output level (relative to ref)"),
     Param("voh", "V", REQUIRED, "high output level (relative to ref)"),
     Param("rout", "Ohm", REQUIRED, "output resistance (positive)"),
     Param("roff", "Ohm", math.inf, "off-resistance of each output switch"),
     Param("vt", "V", 0., "threshold of v(inp, inn)"),
     Param("vh", "V", 0., "hysteresis half-width"),
     Param("init", "-", 0., "output state at t = 0 (1 = high; the netlist card reconciles it at t = 0)")),
    _comparator_network,
    _notes(ngspice="the switches are SW with VT / VH", simplis="the switches are voltage-controlled switches; the "
           "SIMPLIS comparator primitive is the same output law", plecs="the switches are driven by relays"),
    "no propagation delay; with vh = 0 a comparator inside a loop that slides on its threshold stops with "
    "ChatteringError (sliding motion needs a Filippov mode)",
    check=lambda p: (_require(p["vol"] < p["voh"] and 0 < p["rout"] < p["roff"] and p["vh"] >= 0,
                              "need vol < voh, 0 < rout < roff, vh >= 0"),
                     _require(p["init"] in (0., 1.), "init must be 0 or 1"))))


_LOGIC_NOTE = _notes(ngspice="the logic A cards are XSPICE digital models (pwlx.netlist.ngspice_discrete)",
                     simplis="the logic A cards are classic SIMPLIS logic primitives (pwlx.netlist.simplis_discrete)",
                     plecs="the logic A cards are PLECS logic blocks and C-Scripts (tests.xval.plecs_discrete of the source tree)")


def _thyristor_network(p, turn_off=False):
    """series diode (vf, ron, roff) and switch on the latch bit q: q is set while the gate bit g is high and
    released when g is low and the anode-current bit ion is low (ion rises when the current rises through ilatch,
    falls when it falls through ihold); the series diode lets the closed latch conduct only a -> k (a gate pulse
    without a current above ilatch, e.g. under reverse bias or beside a conducting anti-parallel partner, ends
    without latching).  A GTO also releases on its turn-off gate bit goff."""
    mid, half = 0.5 * (p["ilatch"] + p["ihold"]), 0.5 * (p["ilatch"] - p["ihold"])
    prims = [Prim("d", "", ("a", "m"), _diode(p["vf"], p["ron"], p["roff"])),
             Prim("s", "sw", ("m", "k"), dict(ron=0., roff=p["roff"], gate="q")),
             Prim("b", "ion", (), dict(vt=mid, vh=half, init=0.), control=(("i", "", 1.),)),
             Prim("q", "rel", (), dict(op="nor", inputs=("ion", "g")))]
    reset = "rel"
    if turn_off:
        prims.append(Prim("q", "rst", (), dict(op="or", inputs=("goff", "rel"))))
        reset = "rst"
    prims.append(Prim("q", "q", (), dict(op="latch", inputs=("g", reset), dominant="reset")))
    return prims


def _check_thyristor(p):
    _finite(p, "vf", "ron", "roff", "ihold", "ilatch")
    _diode(p["vf"], p["ron"], p["roff"])
    _require(math.isfinite(p["roff"]), "roff must be finite (the series diode and switch share an internal node)")
    _nonnegative(p, "ihold")
    _require(p["ilatch"] > p["ihold"], "the latching current must exceed the holding current")


_THYRISTOR_PARAMS = (
    Param("vf", "V", REQUIRED, "forward intercept of the on-state line"),
    Param("ron", "Ohm", REQUIRED, "on-state slope"),
    Param("roff", "Ohm", REQUIRED, "blocking resistance (finite)"),
    Param("ilatch", "A", REQUIRED, "latching current: the anode current must rise through it while the gate is high"),
    Param("ihold", "A", 0., "holding current: the latch releases when the anode current falls through it"))

register(Device(
    "scr", "thyristor: conducts a -> k (vf + ron i) once the gate bit g is high while forward biased, stays on "
           "until the anode current falls through ihold with the gate low (latch bit '<name>.q' of the core logic "
           "network; latching current ilatch)",
    ("a", "k", "g"), _THYRISTOR_PARAMS, _thyristor_network, _LOGIC_NOTE,
    "gate as a bit (no gate current, no dv/dt or breakover firing, no turn-on / recovery times)", signals=("g",),
    check=_check_thyristor))

register(Device(
    "gto", "gate turn-off thyristor: the scr latch, released also by the turn-off gate bit goff",
    ("a", "k", "g", "goff"), _THYRISTOR_PARAMS, lambda p: _thyristor_network(p, turn_off=True), _LOGIC_NOTE,
    "as scr; turn-off is instantaneous (no tail, no snubber requirement modelled)", signals=("g", "goff"),
    check=_check_thyristor))

register(Device(
    "triac", "triac: two scr latches anti-parallel between mt2 and mt1 on one gate bit (fires in the direction of "
             "the voltage present)",
    ("mt2", "mt1", "g"), _THYRISTOR_PARAMS,
    lambda p: [Prim("x", "fw", ("mt2", "mt1", "g"), ("scr", dict(p))),
               Prim("x", "rv", ("mt1", "mt2", "g"), ("scr", dict(p)))],
    _LOGIC_NOTE, "as scr, symmetric quadrants", signals=("g",), check=_check_thyristor))


def _relay_network(p):
    mid, half = 0.5 * (p["i_pick"] + p["i_drop"]), 0.5 * (p["i_pick"] - p["i_drop"])
    return [Prim("r", "rc", ("c1", "x"), p["r_coil"]),
            Prim("l", "lc", ("x", "c2"), p["l_coil"]),
            Prim("b", "pick", (), dict(vt=mid, vh=half, init=0.), control=(("i", "lc", 1.),)),
            Prim("q", "ct", (), dict(op="buf", inputs=("pick",), delay=p["delay"])),
            Prim("q", "ctn", (), dict(op="not", inputs=("ct",))),
            Prim("s", "no", ("com", "no"), dict(ron=p["ron"], roff=p["roff"], gate="ct")),
            Prim("s", "nc", ("com", "nc"), dict(ron=p["ron"], roff=p["roff"], gate="ctn"))]


register(Device(
    "relay", "electromechanical relay: coil r_coil + l_coil between c1 and c2; the armature bit picks up when the "
             "coil current rises through i_pick and drops out when it falls through i_drop; the contacts (com - no "
             "closed, com - nc open when picked up) follow the armature after the transport delay 'delay'",
    ("c1", "c2", "com", "no", "nc"),
    (Param("r_coil", "Ohm", REQUIRED, "coil resistance"),
     Param("l_coil", "H", REQUIRED, "coil inductance"),
     Param("i_pick", "A", REQUIRED, "pick-up current (rising coil current)"),
     Param("i_drop", "A", REQUIRED, "drop-out current (falling coil current), below i_pick"),
     Param("delay", "s", 0., "contact transport delay after the armature bit changes"),
     Param("ron", "Ohm", REQUIRED, "closed-contact resistance"),
     Param("roff", "Ohm", REQUIRED, "open-contact resistance")),
    _relay_network, _LOGIC_NOTE,
    "coil current read with its sign (positive c1 -> c2); no contact bounce, no armature dynamics or force law",
    check=lambda p: (_finite(p, "r_coil", "l_coil", "i_pick", "i_drop", "delay"),
                     _require(p["r_coil"] >= 0 and p["l_coil"] > 0, "need r_coil >= 0, l_coil > 0"),
                     _require(p["i_drop"] < p["i_pick"], "need i_drop < i_pick"),
                     _require(p["delay"] >= 0 and 0 <= p["ron"] < p["roff"], "need delay >= 0, 0 <= ron < roff"))))


register(Device(
    "logic_comparator", "comparator with a logic output bit '<name>.cmp' (1 after v(inp, inn) rises through vt + "
                        "vh, 0 after it falls through vt - vh, propagation delay 'delay') driving an output stage "
                        "out = voh / vol through rout (relative to ref)",
    ("inp", "inn", "out", "ref"),
    (Param("vol", "V", REQUIRED, "low output level (relative to ref)"),
     Param("voh", "V", REQUIRED, "high output level (relative to ref)"),
     Param("rout", "Ohm", 0., "output resistance"),
     Param("vt", "V", 0., "threshold of v(inp, inn)"),
     Param("vh", "V", 0., "hysteresis half-width"),
     Param("delay", "s", 0., "propagation delay of both transitions"),
     Param("init", "-", 0., "output bit at a fresh start inside the hysteresis band")),
    lambda p: [Prim("b", "cmp", (), dict(vt=p["vt"], vh=p["vh"], init=p["init"], delay=p["delay"]),
                    control=(("v", "inp", "inn", 1.),)),
               Prim("o", "", ("out", "ref"), dict(bit="cmp", vol=p["vol"], voh=p["voh"], rout=p["rout"]))],
    _LOGIC_NOTE, "single output level pair; the bit is read by core logic (latches, gates, flip-flops)",
    check=lambda p: (_finite(p, "vol", "voh", "rout", "vt", "vh", "delay"),
                     _require(p["vol"] < p["voh"] and p["rout"] >= 0 and p["vh"] >= 0 and p["delay"] >= 0,
                              "need vol < voh, rout >= 0, vh >= 0, delay >= 0"),
                     _require(p["init"] in (0., 1.), "init must be 0 or 1"))))


def _tl431_network(p):
    out = [Prim("g", "ge", ("a", "x"), control=(("v", "r", "a", p["gm"]),), const=-p["gm"] * p["vref"]),
           Prim("r", "rx", ("x", "a"), 1.),
           Prim("d", "dx0", ("a", "x"), _diode(0., 0., math.inf))]
    if p["fp"] is not None:
        out.append(Prim("c", "cx", ("x", "a"), 1. / (2 * math.pi * p["fp"])))
    if p["i_max"] is not None:
        out += [Prim("v", "vmax", ("xm", "a"), p["i_max"]), Prim("d", "dxm", ("x", "xm"), _diode(0., 0., math.inf))]
    out += [Prim("g", "", ("kk", "a"), control=(("v", "x", "a", 1.),)),
            Prim("d", "dk", ("k", "kk"), _diode(p["v_min"], p["ron"], math.inf)),
            Prim("d", "dkc", ("a", "kk"), _diode(0., 0., math.inf))]
    if p["drev"] is not None:
        out.append(Prim("d", "drev", ("a", "k"), _diode(p["drev"], 0., math.inf)))
    return out


register(Device(
    "tl431", "shunt regulator: cathode current i_k = gm (v(r, a) - vref) / (1 + s / (2 pi fp)), clamped to [0, "
             "i_max] (internal node in amperes across 1 Ohm), sunk from k to a while v(k, a) >= v_min + ron i_k; "
             "below that the output saturates at v_min + ron i_k; optional reverse diode a -> k",
    ("k", "a", "r"),
    (Param("vref", "V", REQUIRED, "reference voltage"),
     Param("gm", "A/V", REQUIRED, "transconductance from the reference input to the cathode current"),
     Param("fp", "Hz", None, "pole of the transconductance (none unless given)"),
     Param("i_max", "A", None, "largest cathode current"),
     Param("v_min", "V", REQUIRED, "cathode-anode voltage of the saturated output stage at zero current"),
     Param("ron", "Ohm", 0., "output stage slope"),
     Param("drev", "V", None, "forward intercept of the reverse (anode -> cathode) diode")),
    _tl431_network,
    _notes(ngspice="vendor TL431 macromodels (transistor level) are not used",
           simplis="SIMPLIS TL431 library model is not used; same network", plecs="no TL431 component"),
    "one pole; no minimum bias current; reference input draws no current",
    check=lambda p: (_require(p["gm"] > 0 and p["vref"] > 0 and p["v_min"] >= 0, "need gm > 0, vref > 0, "
                                                                                    "v_min >= 0"),
                     _positive(p, "fp", "i_max"), _nonnegative(p, "ron"))))


register(Device(
    "gyrator", "gyrator: i(p1) = g v(p2, n2), i(p2) = -g v(p1, n1) (currents into the + pins)",
    ("p1", "n1", "p2", "n2"),
    (Param("g", "S", REQUIRED, "gyration conductance"),),
    lambda p: [Prim("g", "", ("p1", "n1"), control=(("v", "p2", "n2", p["g"]),)),
               Prim("g", "g2", ("p2", "n2"), control=(("v", "p1", "n1", -p["g"]),))],
    _notes(), "ideal (lossless, unbounded)",
    check=lambda p: _require(math.isfinite(p["g"]) and p["g"] != 0, "g must be finite and nonzero")))


# ------------------------------------------------------------------------------------------------ segment elements
# The networks of pwlsim.segments (the same lists the Circuit methods PWLMap / Limiter / PWLR / LQ stamp): one
# definition for the core API, the X card and the three tool writers.

def _segment(kind, *args):
    from pwlsim import segments as S
    return [Prim(q.kind, q.local, q.nodes, q.value, control=q.control, const=q.const, ic=q.ic)
            for q in S.NETWORKS[kind](*args)]


def _points(p, a, b):
    xs = [p[f"{a}{k}"] for k in range(1, _POINTS + 1) if p[f"{a}{k}"] is not None]
    ys = [p[f"{b}{k}"] for k in range(1, _POINTS + 1) if p[f"{b}{k}"] is not None]
    from pwlsim import segments as S
    return S.breakpoints("points", xs, ys, (a, b))


def _check_pwlr(p):
    xs, ys = _points(p, "v", "i")
    import numpy as np
    _require(bool(np.all(np.diff(ys) > 0)), "i must increase strictly with v")


register(Device(
    "pwlr", "piecewise-linear resistor: the current from p to n is i(v(p, n)) through up to 8 points (v1, i1) .., the "
            "end segments continued; monotone increasing",
    ("p", "n"), _point_params("v", "V", "i", "A"),
    lambda p: _segment("pwlr", *_points(p, "v", "i")),
    _notes(ngspice="the ramps as ideal diodes behind 1 ohm and B sources (no native PWL resistor card)",
           simplis="SIMPLIS has a native PWL resistor (VPWLR); the ramp network gives the same law",
           plecs="PLECS PWL Resistor needs the curve through the origin; the ramp network has no such limit"),
    "monotone characteristic only (a nonmonotone curve has no unique solution at an instant)", check=_check_pwlr))

register(Device(
    "pwlmap", "static piecewise-linear map of a signal: v(out) = f(v(inp, inn)) through up to 8 points (x1, y1) .., "
              "end segments continued",
    ("inp", "inn", "out"), _point_params("x", "V", "y", "V"),
    lambda p: _segment("pwlmap", *_points(p, "x", "y")),
    _notes(plecs="PLECS 1-D Look-Up holds the end values; the ramp network continues the end slopes"),
    "out is a voltage source to ground", check=lambda p: _points(p, "x", "y")))

register(Device(
    "limiter", "signal limiter: v(out) = min(max(v(inp, inn), lo), hi)", ("inp", "inn", "out"),
    (Param("lo", "V", REQUIRED, "lower limit"), Param("hi", "V", REQUIRED, "upper limit")),
    lambda p: _segment("limiter", p["lo"], p["hi"]),
    _notes(plecs="PLECS Saturation block has the same law", ngspice="XSPICE limit has a smoothing range"),
    "out is a voltage source to ground", check=lambda p: _require(p["lo"] < p["hi"], "lo must be < hi")))

# The two mode blocks of pwlsim.segments (one block state each, the modes in the configuration key): an E reading the
# core block (Prim.block), card form INTEG .. LO= HI= / SLEW; the tool writers write those cards (PLECS native blocks,
# ngspice and SIMPLIS a relaxed state).
register(Device(
    "ratelimiter", "rate limiter: v(out) follows v(inp, inn) with -fall <= d v(out) / dt <= rise", ("inp", "inn", "out"),
    (Param("rise", "V/s", REQUIRED, "largest rising rate"), Param("fall", "V/s", REQUIRED, "largest falling rate"),
     Param("y0", "V", 0., "output at t = 0")),
    lambda p: [Prim("e", "", ("out", "0"), control=(("v", "inp", "inn", 1.),), ic=p["y0"],
                    block=("slew", p["rise"], p["fall"]))],
    _notes(plecs="PLECS Rate Limiter (continuous), its input switched from y0 to the control just after t = 0",
           ngspice="a 1 F state behind a B source x' = clip((u - x) / tau, -fall, rise), tau refined with the ladder",
           simplis="a 1 F state and a PWL resistor (VPWLR): x' = clip((u - x) / tau, -fall, rise), tau 1e-9 of the "
                   "period"),
    "exact slewing; out is a voltage source to ground",
    check=lambda p: _require(p["rise"] > 0 and p["fall"] > 0, "rise and fall must be positive")))

register(Device(
    "clampint", "integrator with limits (no windup): v(out)' = gain v(inp, inn) while inside [lo, hi], held at a limit "
                "while the input pushes into it", ("inp", "inn", "out"),
    (Param("gain", "1/s", 1., "integrator gain"), Param("lo", "V", -math.inf, "lower limit"),
     Param("hi", "V", math.inf, "upper limit"), Param("ic", "V", 0., "output at t = 0")),
    lambda p: [Prim("e", "", ("out", "0"), control=(("v", "inp", "inn", 1.),), ic=p["ic"],
                    block=("integ", p["gain"], p["lo"], p["hi"]))],
    _notes(plecs="PLECS Integrator with limits has the same law",
           ngspice="a 1 F state behind a B source with the limits as relaxed clamps (time tau, refined with the "
                   "ladder)",
           simplis="a 1 F state with the limits as a PWL resistor (VPWLR, relaxation time 1e-9 of the period)"),
    "exact clamp; out is a voltage source to ground",
    check=lambda p: _require(p["lo"] < p["hi"] and p["lo"] <= p["ic"] <= p["hi"], "need lo < hi, ic in [lo, hi]")))


def _check_lq(p):
    import pwlsim.validate as VV
    xs, ys = _points(p, "i", "f")
    VV.charge_curve("lq", list(zip(xs, ys)))


register(Device(
    "lq", "flux-defined PWL inductor (saturating inductor): flux f(i) through up to 8 points (i1, f1) .., through the "
          "origin, increasing; v(p, n) = d flux / dt", ("p", "n"),
    (*_point_params("i", "A", "f", "Wb"), Param("i0", "A", 0., "current at t = 0")),
    lambda p: _segment("lq", *_points(p, "i", "f"), p["i0"]),
    _notes(plecs="PLECS Saturable Inductor (flux-defined, through the origin)",
           simplis="SIMPLIS PWL inductor", ngspice="behind a gyrator as a B-source charge capacitor"),
    "one state (the flux)", check=_check_lq))


def _ramp_prims(k, control, const):
    """the ramp max(0, control + const) as the current of an ideal pair: e<k> drives it behind r<k>, v<k> senses it"""
    return [Prim("e", f"e{k}", (f"s{k}", "0"), control=tuple(control), const=const),
            Prim("r", f"r{k}", (f"s{k}", f"n{k}"), 1.),
            Prim("v", f"v{k}", (f"n{k}", f"m{k}"), 0.),
            Prim("d", f"d{k}", (f"m{k}", "0"), _diode(0., 0., math.inf))]


def _channel_prims(p, isat_terms):
    """the current-limited channel d -> s: i = clip(v(d, s) / ron, -isat, isat), isat = sum of the given current terms
    (ramps of v(g, s)); off resistance roff in parallel.

    Series current limiter: ron from d to ch1 (the device's main element, its current the channel current), then
    two limiting pairs: ch1 - ch2 a current source isat (ch1 -> ch2) beside the ideal diode ch2 -> ch1 (carries
    isat - i >= 0: i <= isat), ch2 - s a current source isat (s -> ch2) beside the ideal diode ch2 -> s (carries
    isat + i >= 0: i >= -isat).  Every configuration of the two pairs is a physical state of the channel (both on:
    v = ron i; one off: the channel is the current source +-isat, the off diode blocking v(d, s) - ron i), and their
    port matrix is positive semidefinite, so a tool that decides each diode by its own current and voltage finds the
    one solution.  (Two ramps of v(d, s) subtracted from the linear channel, the other clip form, admit 'both ramps
    on' as a linear network of conductance -1 / ron that is self-consistent for a source resistance above ron: the
    reference tools settle there or cycle between the ramps, the complementarity solver does not.)"""
    terms = tuple(isat_terms)
    out = [Prim("r", "", ("d", "ch1"), p["ron"]),
           Prim("g", "ia", ("ch1", "ch2"), control=terms),
           Prim("d", "da", ("ch2", "ch1"), _diode(0., 0., math.inf)),
           Prim("g", "ib", ("s", "ch2"), control=terms),
           Prim("d", "db", ("ch2", "s"), _diode(0., 0., math.inf))]
    if math.isfinite(p["roff"]):
        out.append(Prim("r", "roff", ("d", "s"), p["roff"]))
    return out


def _mos_sat_network(p, polarity):
    sign = 1. if polarity == "n" else -1.
    # isat = gm max(0, sign v(g, s) - vth), capped at imax: gm (ramp(vth) - ramp(vth + imax / gm))
    out = _ramp_prims(1, (("v", "g", "s", sign),), -p["vth"])
    isat = [("i", "v1", p["gm"])]
    if math.isfinite(p["imax"]):
        out += _ramp_prims(2, (("v", "g", "s", sign),), -p["vth"] - p["imax"] / p["gm"])
        isat.append(("i", "v2", -p["gm"]))
    return out + _channel_prims(p, isat)


def _jfet_network(p, polarity):
    sign = 1. if polarity == "n" else -1.
    gm = p["idss"] / (-p["vp"])
    # isat = gm max(0, sign v(g, s) - vp) up to idss at v_gs = 0
    out = _ramp_prims(1, (("v", "g", "s", sign),), p["vp"] * -1.) + _ramp_prims(2, (("v", "g", "s", sign),), 0.)
    return out + _channel_prims(p, [("i", "v1", gm), ("i", "v2", -gm)])


_CHANNEL = (Param("ron", "Ohm", REQUIRED, "channel resistance below saturation"),
            Param("roff", "Ohm", math.inf, "off resistance in parallel"))

for pol in ("n", "p"):
    register(Device(
        f"{pol}mos_sat", f"{pol}-channel MOSFET with a saturation region: the channel current d -> s is "
                         f"clip(v(d, s) / ron, -isat, isat), isat = gm max(0, {'' if pol == 'n' else '-'}v(g, s) - vth) "
                         "(capped at imax): PWL output characteristic, linear transfer above threshold",
        ("d", "g", "s"),
        (*_CHANNEL, Param("vth", "V", REQUIRED, "threshold voltage"),
         Param("gm", "S", REQUIRED, "transconductance in saturation"),
         Param("imax", "A", math.inf, "largest saturation current")),
        (lambda pol_: lambda p: _mos_sat_network(p, pol_))(pol),
        _notes(ngspice="SPICE level-1 MOS has the square law; the network (gate ramps, series current limiter) is "
                       "its PWL form",
               simplis="SIMPLIS PWL MOSFET models segment the same characteristic; the network is written",
               plecs="PLECS MOSFET is a switch; the network (controlled current sources beside ideal diodes) "
                     "carries the saturation region"),
        "PWL (no square law); no capacitances (add the CQ C_oss); symmetric channel, no body diode (add one)",
        check=lambda p: _require(p["ron"] > 0 and p["gm"] > 0 and p["imax"] > 0, "ron, gm, imax must be positive")))
    register(Device(
        f"{pol}jfet", f"{pol}-channel JFET: the channel current d -> s is clip(v(d, s) / ron, -isat, isat), isat rising "
                      "linearly from 0 at v_gs = vp (pinch-off) to idss at v_gs = 0",
        ("d", "g", "s"),
        (*_CHANNEL, Param("vp", "V", REQUIRED, "pinch-off voltage (< 0 for the n-channel's v_gs)"),
         Param("idss", "A", REQUIRED, "saturation current at v_gs = 0")),
        (lambda pol_: lambda p: _jfet_network(p, pol_))(pol),
        _notes(ngspice="SPICE JFET has the square law; the network (gate ramps, series current limiter) is its PWL "
                       "form",
               plecs="PLECS has no JFET; the network is written"),
        "PWL (linear transfer); no gate junction (add diodes g -> s, g -> d), no capacitances",
        check=lambda p: _require(p["ron"] > 0 and p["vp"] < 0 and p["idss"] > 0,
                                 "ron > 0, vp < 0, idss > 0 required")))


# ------------------------------------------------------------------------------------------------ flattening

def card_name(prim):
    if prim.kind in "bqo":
        return "a." + (prim.local or prim.kind)          # A cards of the core logic network
    if not prim.local:
        return prim.kind
    return prim.local if prim.local.startswith(prim.kind) else f"{prim.kind}.{prim.local}"


def diode_count(kind, **params):
    """Number of ideal diodes the device contributes (the configuration search enumerates at most 6 per circuit)."""
    dev = device(kind)
    total = 0
    for prim in dev.primitives(dev.resolve(params)):
        if prim.kind == "d":
            total += 1
        elif prim.kind == "x":
            total += diode_count(prim.value[0], **prim.value[1])
    return total


@dataclass
class Stamp:
    """What add_device created: core element names by local name, internal node names, the ideal-diode count and
    the gate controls of sensed switches (merge controls.initial into the gate schedule, then
    controls.attach(simulator))."""

    name: str
    kind: str
    elements: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)
    diodes: int = 0
    controls: GateControls = field(default_factory=GateControls)


def _core_name(name, prim):
    return name if not prim.local else f"{name}.{prim.local}"


def _probe(a, b):
    return [(f"v({n})", s) for n, s in ((a, 1.), (b, -1.)) if n != "0"]


def _stamp_prims(ckt, name, prims, node, stamp):
    sense = {p.local: _core_name(name, p) for p in prims if p.kind == "v"}
    local = {p.local: _core_name(name, p) for p in prims if p.kind != "x"}
    bits = {p.local: _core_name(name, p) for p in prims if p.kind in "bq"}
    initial, crossings = dict(stamp.controls.initial), list(stamp.controls.crossings)

    def bit(b):
        return bits[b] if b in bits else node(b)
    for prim in prims:
        nm = _core_name(name, prim)
        nodes = tuple(node(n) for n in prim.nodes)
        k = prim.kind
        if k == "x":
            sub_kind, sub_params = prim.value
            sub = _add(ckt, sub_kind, nm, nodes, sub_params)
            stamp.elements.update(sub.elements)
            stamp.nodes.update(sub.nodes)
            stamp.diodes += sub.diodes
            initial.update(sub.controls.initial)
            crossings.extend(sub.controls.crossings)
            continue
        stamp.elements[prim.local or k] = nm
        if k == "r":
            ckt.R(nm, *nodes, prim.value)
        elif k == "c":
            ckt.C(nm, *nodes, prim.value, v0=prim.ic)
        elif k == "l":
            ckt.L(nm, *nodes, prim.value, i0=prim.ic)
        elif k == "v":
            ckt.V(nm, *nodes, prim.value)
        elif k == "i":
            ckt.I(nm, *nodes, prim.value)
        elif k == "d":
            v = prim.value
            ckt.D(nm, *nodes, v["vf"], v["ron"], v["roff"], tau=v["tau"], q0=prim.ic)
            stamp.diodes += 1
        elif k == "s":
            v = prim.value
            if "gate" in v:
                ckt.SW(nm, *nodes, v["ron"], v["roff"], gate=bit(v["gate"]))
            else:
                gate = nm + ".gate"
                ckt.SW(nm, *nodes, v["ron"], v["roff"], gate=gate)
                probe = _probe(*(node(n) for n in v["control"]))
                initial[gate] = int(v["init"])
                crossings += [Crossing(gate + ":rise", probe, v["vt"] + v["vh"], 1, gate, 1),
                              Crossing(gate + ":fall", probe, v["vt"] - v["vh"], -1, gate, 0)]
        elif k in "efgh":
            voltage_out = k in "eh"
            terms = prim.control
            if prim.laplace is not None:
                (term,) = terms
                if term[0] == "v":
                    inp = {f"v({n})": s for n, s in ((node(term[1]), 1.), (node(term[2]), -1.)) if n != "0"}
                else:
                    inp = {sense[term[1]] + ".i": 1.}
                num, den = prim.laplace
                ckt.TF(nm + ".tf", inp, [term[-1] * a for a in num], list(den))
                (ckt.E if voltage_out else ckt.G)(nm, *nodes, {nm + ".tf.y0": 1.})
            elif prim.block is not None:
                (_, a, b, _), = terms
                inp = {f"v({n})": s for n, s in ((node(a), 1.), (node(b), -1.)) if n != "0"}
                if prim.block[0] == "integ":
                    _, gain, lo, hi = prim.block
                    ckt.Integrator(nm + ".blk", inp, gain, x0=prim.ic, lower=lo, upper=hi)
                else:
                    _, rise, fall = prim.block
                    ckt.RateLimiter(nm + ".blk", inp, rise, fall, y0=prim.ic)
                (ckt.E if voltage_out else ckt.G)(nm, *nodes, {nm + ".blk.y0": 1.})
            elif len(terms) == 1 and not prim.const and terms[0][0] == "v":
                _, a, b, g = terms[0]
                (ckt.E if voltage_out else ckt.G)(nm, *nodes, (node(a), node(b), g))
            elif len(terms) == 1 and not prim.const:
                _, s, g = terms[0]
                (ckt.H if voltage_out else ckt.F)(nm, *nodes, sense[s], g)
            else:
                control = {}
                for t in terms:
                    if t[0] == "v":
                        for n, s in ((node(t[1]), t[3]), (node(t[2]), -t[3])):
                            if n != "0":
                                control[f"v({n})"] = control.get(f"v({n})", 0.) + s
                    else:
                        key = sense[t[1]] + ".i"
                        control[key] = control.get(key, 0.) + t[2]
                if prim.const:
                    control["1"] = prim.const
                (ckt.E if voltage_out else ckt.G)(nm, *nodes, control or {"1": 0.})
        elif k == "cq":
            ckt.CQ(nm, *nodes, prim.value, v0=prim.ic)
        elif k == "obj":
            prim.value(ckt, nm, nodes)
        elif k == "b":
            v = prim.value
            expr = {}
            for t in prim.control:
                if t[0] == "v":
                    for n, s in ((node(t[1]), t[3]), (node(t[2]), -t[3])):
                        if n != "0":
                            expr[f"v({n})"] = expr.get(f"v({n})", 0.) + s
                else:
                    expr[local[t[1]] + ".i"] = expr.get(local[t[1]] + ".i", 0.) + t[2]
            expr["1"] = prim.const - v["vt"]
            ckt.Comparator(nm, expr, hysteresis=2. * v["vh"], init=int(v["init"]), delay=v.get("delay", 0.))
        elif k == "q":
            v = prim.value
            ins = [bit(b) for b in v["inputs"]]
            if v["op"] == "latch":
                ckt.Latch(nm, *ins, dominant=v.get("dominant", "reset"), init=int(v.get("init", 0)),
                          delay=v.get("delay", 0.))
            else:
                ckt.Logic(nm, v["op"], ins, delay=v.get("delay", 0.), inertial=v.get("inertial", False))
        elif k == "o":
            v = prim.value
            ckt.LogicSource(nm, *nodes, bit(v["bit"]), v["vol"], v["voh"], rout=v.get("rout", 0.))
        else:
            raise AssertionError(k)
    stamp.controls = GateControls(initial, tuple(crossings))


def _add(ckt, kind, name, actual, params):
    dev = device(kind)
    V.name(name, "device instance")
    if len(actual) != len(dev.pins):
        raise InputError(f"{kind} {name}: expected {len(dev.pins)} pins {dev.pins}, got {len(actual)}")
    actual = [a if pin in dev.signals else P_Circuit._n(a) for pin, a in zip(dev.pins, actual)]
    for pin, a in zip(dev.pins, actual):
        (V.bit if pin in dev.signals else V.node)(f"{kind} {name}", f"pin {pin}", a)
    p = dev.resolve(params, name)
    pins = dict(zip(dev.pins, actual))
    stamp = Stamp(name, kind)

    def node(n):
        if n == "0":
            return "0"
        if n in pins:
            return pins[n]
        stamp.nodes[n] = f"{name}.{n}"
        return stamp.nodes[n]
    _stamp_prims(ckt, name, dev.primitives(p, name), node, stamp)
    return stamp


def add_device(circuit, kind, name, *pins, **params):
    """Stamp a registered device on a pwlsim.Circuit through the core API. All elements are validated together
    before the circuit changes. Returns a Stamp."""
    with element_batch(circuit) as batch:
        return _add(batch, kind, name, pins, params)


# ------------------------------------------------------------------------------------------------ netlist

def _num(x):
    x = float(x)
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return repr(x)


def _value_text(terms, const, card):
    parts = []
    for t in terms:
        parts.append(f"{_num(t[3])}*V({t[1]},{t[2]})" if t[0] == "v" else f"{_num(t[2])}*I({card[t[1]]})")
    if const:
        parts.append(_num(const))
    return "{" + " + ".join(parts) + "}"


def subcircuit_text(kind, params=None):
    """The device as a netlist subcircuit (card form of the canonical network) for these parameter values."""
    dev = device(kind)
    p = dev.resolve(dict(params or {}))
    for q in dev.params:
        if not q.card and p[q.name] is not None:
            raise ValueError(f"{kind}: parameter {q.name} is a Python object with no card form")
    prims = dev.primitives(p)
    card = {pr.local: card_name(pr) for pr in prims}
    bitcard = {pr.local: card[pr.local] for pr in prims if pr.kind in "bq"}

    def bit(b):
        return bitcard.get(b, b)
    lines = [f".subckt {kind} {' '.join(dev.pins)}"]
    for pr in prims:
        nm, nodes, k = card[pr.local], " ".join(pr.nodes), pr.kind
        ic = f" IC={_num(pr.ic)}" if pr.ic else ""
        if k in "rcl":
            lines.append(f"{nm} {nodes} {_num(pr.value)}{ic}")
        elif k in "vi":
            lines.append(f"{nm} {nodes} DC {_num(pr.value)}")
        elif k == "d":
            v = pr.value
            model = "m_" + nm.replace(".", "_")
            tau = f" tau={_num(v['tau'])}" if v["tau"] is not None else ""
            lines.append(f".model {model} D(vf={_num(v['vf'])} ron={_num(v['ron'])} roff={_num(v['roff'])}{tau})")
            lines.append(f"{nm} {nodes} {model}{ic}")
        elif k == "s":
            v = pr.value
            model = "m_" + nm.replace(".", "_")
            if "gate" in v:
                lines.append(f".model {model} SW(ron={_num(v['ron'])} roff={_num(v['roff'])})")
                lines.append(f"{nm} {nodes} {bit(v['gate'])} {model}")
            else:
                lines.append(f".model {model} SW(ron={_num(v['ron'])} roff={_num(v['roff'])} vt={_num(v['vt'])} "
                             f"vh={_num(v['vh'])} init={int(v['init'])})")
                lines.append(f"{nm} {nodes} {' '.join(v['control'])} {model}")
        elif k in "efgh":
            terms = pr.control
            if pr.laplace is not None:
                (t,) = terms
                num = " ".join(_num(t[-1] * a) for a in pr.laplace[0])
                den = " ".join(_num(a) for a in pr.laplace[1])
                ctl = f"{t[1]} {t[2]}" if t[0] == "v" else card[t[1]]
                lines.append(f"{nm} {nodes} LAPLACE {ctl} ({num}) ({den})")
            elif pr.block is not None:
                (t,) = terms
                if pr.block[0] == "integ":
                    _, gain, lo, hi = pr.block
                    lim = "".join(f" {k}={_num(v)}" for k, v in (("LO", lo), ("HI", hi)) if math.isfinite(v))
                    lines.append(f"{nm} {nodes} INTEG {t[1]} {t[2]} {_num(gain)} IC={_num(pr.ic)}{lim}")
                else:
                    _, rise, fall = pr.block
                    lines.append(f"{nm} {nodes} SLEW {t[1]} {t[2]} {_num(rise)} {_num(fall)} IC={_num(pr.ic)}")
            elif len(terms) == 1 and not pr.const and (terms[0][0] == "v") == (k in "eg"):
                # the plain card form of the letter: E / G read a voltage, F / H a sensed current (else VALUE)
                t = terms[0]
                ctl = f"{t[1]} {t[2]} {_num(t[3])}" if t[0] == "v" else f"{card[t[1]]} {_num(t[2])}"
                lines.append(f"{nm} {nodes} {ctl}")
            else:
                lines.append(f"{nm} {nodes} VALUE={_value_text(terms, pr.const, card)}")
        elif k == "cq":
            pts = " ".join(f"{_num(v)} {_num(q)}" for v, q in pr.value)
            lines.append(f'.element CQ "{nm}" {nodes} ({pts}){ic}')
        elif k == "x":
            sub_kind, sub_params = pr.value
            args = " ".join(f"{key}={_num(val)}" for key, val in sub_params.items() if val is not None)
            lines.append(f"{nm} {nodes} {sub_kind} {args}".rstrip())
        elif k == "b":
            v = pr.value
            (t,) = pr.control
            gain = t[-1]
            if not gain > 0:
                raise ValueError(f"{kind}: comparator {pr.local} needs a positive control gain for its card form")
            vt, vh = (v["vt"] - pr.const) / gain, v["vh"] / gain
            tail = f"INIT={int(v['init'])} DELAY={_num(v.get('delay', 0.))}"
            if t[0] == "v":
                lines.append(f"{nm} COMP {t[1]} {t[2]} VT={_num(vt)} VH={_num(vh)} {tail}")
            else:
                lines.append(f"{nm} ICOMP {card[t[1]]} IT={_num(vt)} IH={_num(vh)} {tail}")
        elif k == "q":
            v = pr.value
            ins = " ".join(bit(b) for b in v["inputs"])
            if v["op"] == "latch":
                lines.append(f"{nm} LATCH {ins} DOMINANT={int(v.get('dominant', 'reset') == 'set')} "
                             f"INIT={int(v.get('init', 0))} DELAY={_num(v.get('delay', 0.))}")
            else:
                lines.append(f"{nm} {v['op'].upper()} {ins} DELAY={_num(v.get('delay', 0.))} "
                             f"INERTIAL={int(bool(v.get('inertial', False)))}")
        elif k == "o":
            v = pr.value
            lines.append(f"{nm} LSRC {nodes} {bit(v['bit'])} {_num(v['vol'])} {_num(v['voh'])} "
                         f"ROUT={_num(v.get('rout', 0.))}")
        else:
            raise ValueError(f"{kind}: primitive {k!r} ({pr.local}) has no card form")
    lines.append(f".ends {kind}")
    return "\n".join(lines) + "\n"


def netlist_subcircuit(kind, params):
    """Parsed Subcircuit card of one instance (used by pwlx.netlist.elaborate for X cards naming a device)."""
    from ..netlist.parser import parse
    from ..netlist.syntax import Subcircuit
    doc = parse(subcircuit_text(kind, params), f"<device {kind}>")
    (sub,) = [c for c in doc.cards if isinstance(c, Subcircuit)]
    return sub


def describe(kind=None):
    """Plain-text table of the registered devices (or one device): pins, parameters with units and defaults."""
    names = [kind] if kind else sorted(DEVICES)
    out = []
    for n in names:
        d = DEVICES[n]
        out.append(f"{d.name} ({', '.join(d.pins)}): {d.summary}")
        for q in d.params:
            default = "required" if q.default is REQUIRED else ("absent" if q.default is None else q.default)
            out.append(f"    {q.name} [{q.unit}] = {default}: {q.doc}{'' if q.card else ' (Python only)'}")
        out.append(f"    limits: {d.limits}")
    return "\n".join(out)
