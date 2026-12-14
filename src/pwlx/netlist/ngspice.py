"""Generate ngspice text. All exported values and signed currents use SI units."""
import math
import re
from collections import defaultdict

import numpy as np

from .canonical import as_deck, number, quoted
from .deck import Deck
from .discrete import check_export
from .export_common import Identifiers, export_period, freeze_ac
from .frequency_export import target_grid
from .syntax import ExportError
from .timing import gate_intervals, normal_gate
from .sources import laplace_parts, linear_terms, mode_block, pwl_parts, steady_view, value_at


def _gate_wave(timing, period, edge_fraction=2e-5, explicit_until=None):
    """PWL control with 0.5 V at each scheduled edge, including a wrap at t=0."""
    spans = normal_gate(timing, period)
    if isinstance(spans, int):
        return f"DC {spans}", spans
    changes = {}
    for a, b in spans:
        changes[a % period] = changes.get(a % period, 0) + 1
        changes[b % period] = changes.get(b % period, 0) - 1
    changes = sorted((t, sign) for t, sign in changes.items() if sign)
    gaps = [(changes[(j+1) % len(changes)][0] - t) % period for j, (t, _) in enumerate(changes)]
    half = min(.5*edge_fraction * period, min(gaps)/8)
    # The contact switches where the control crosses 0.5, i.e. at the edge t itself. No PWL corner (= ngspice
    # breakpoint) sits at t: the corners at t -/+ half make ngspice step through [t - half, t + half] in a
    # pattern that scales with half, so the one solver step across which the switched waveform jumps (plotted
    # as a ramp) shrinks with the ladder's edge_fraction and the ladder measures that error. With a corner at t
    # the contact would switch exactly on a time point whose side is set by round-off, and the plotted ramp would
    # have the width of ngspice's step next to a breakpoint: errors of ~1e-6 that do not change between ladder
    # levels (corpus clocked_switch, fullbridge_rectifier).
    points = []
    for t, sign in changes:
        for u, v in [(t-half, int(sign < 0)), (t+half, int(sign > 0))]:
            points.append((u % period, v))
    initial = int(any(a == 0 for a, _ in spans))
    points.sort()
    if points[0][0] != 0.:
        t0, y0 = points[-1]
        t1, y1 = points[0]
        y = y0 + (y1-y0) * (period-t0) / (t1+period-t0)
        points.insert(0, (0., y))
    if explicit_until is not None:
        # Only the ramp endpoints are breakpoints. Repeating the t=0 interpolation point
        # would put a solver breakpoint exactly on the threshold at each wrap.
        corners = [(u, v) for t, sign in changes
                   for u, v in ((t-half, int(sign < 0)), (t+half, int(sign > 0)))]
        table = [points[0]]
        for k in range(-1, math.ceil(explicit_until/period) + 1):
            table.extend((k*period + u, v) for u, v in corners if k*period + u > 0.)
        body = " ".join(f"{number(t)} {number(y)}" for t, y in table)
        return f"PWL({body})", initial
    points.append((period, points[0][1]))
    body = " ".join(f"{number(t)} {number(y)}" for t, y in points)
    return f"PWL({body}) r=0", initial


def _device_names(elements, allocator, steady=False):
    targets = {}
    for d in elements:
        kind = {"d": "b", "cq": "g", "xf": "e"}.get(d.kind, d.kind)
        if kind == "r" and d.values[0] == 0:
            kind = "v"
        if d.kind in ("s", "w"):
            p = dict(d.params)
            if d.form=="gate" or any(p[k] in (0., math.inf) for k in ("ron", "roff")):
                kind = "b"
        if d.kind in ("v", "i"):
            route = _route(d, steady)
            if route == "table" and d.kind == "i":
                kind = "g"
            elif route == "formula":
                kind = "b"
        if d.kind in ("e", "f", "g", "h") and d.form:
            kind = "b" if d.form == "linear" else "e" if d.kind in ("e", "h") else "g"
        targets[d.name] = allocator.allocate(d.name, kind)
    return targets


def _complementary(schedules,period):
    """Use one threshold comparison for both sides of an ideal commutation."""
    signatures={};result={}
    for name,spans in schedules.items():
        if isinstance(spans,int):
            continue
        cursor=0.;inverse=[]
        for a,b in spans:
            if a>cursor:inverse.append((cursor,a))
            cursor=b
        if cursor<period:inverse.append((cursor,period))
        if tuple(inverse) in signatures:
            result[name]=signatures[tuple(inverse)]
        else:
            signatures[tuple(spans)]=name
    return result


def _jump_table(d, steady):
    """(prefix, cycle, start, period) of a PULSE or repeating PWL card: prefix = absolute (t, v) points before the
    first cycle, cycle = (tau, v) over one period from tau = 0 to the period, equal times = an instantaneous jump."""
    if d.form == "pulse":
        low, high, delay, rise, fall, width, period = d.values
        cycle = [(0., low), (rise, high), (rise+width, high), (min(period, rise+width+fall), low), (period, low)]
        start = math.fmod(delay, period) - period if steady and delay > 0 else delay
        return ([(0., low)] if start > 0 else []), cycle, start, period
    times, values, repeat, delay = pwl_parts(d)
    j = times.index(repeat)
    period = times[-1] - repeat
    cycle = [(t - repeat, v) for t, v in zip(times[j:], values[j:])]
    if steady:
        return [], cycle, math.fmod(delay + repeat, period) - period if delay + repeat > 0 else 0., period
    return [(t + delay, v) for t, v in zip(times[:j], values[:j])], cycle, delay + repeat, period


def _ramped(points, w):
    """Replace every jump (two equal times) by a linear ramp of width at most w centred on it (narrower where
    the neighbouring knots are closer). A jump at the first point keeps its right value."""
    pts = []
    for t, v in points:
        # a run of points at one time is one jump from its first to its last value (a zero-width spike is none)
        if len(pts) >= 2 and pts[-1][0] == t and pts[-2][0] == t:
            pts[-1] = (t, v)
        elif pts and pts[-1][0] == t and pts[-1][1] == v:
            continue
        else:
            pts.append((t, v))
        if len(pts) >= 2 and pts[-1][0] == pts[-2][0] and pts[-1][1] == pts[-2][1]:
            pts.pop()
    out = []
    k = 0
    while k < len(pts):
        t, v = pts[k]
        if k + 1 < len(pts) and pts[k+1][0] == t:
            after = pts[k+1][1]
            if k == 0:
                out.append((t, after))
            else:
                gap = min(t - pts[k-1][0], (pts[k+2][0] - t) if k + 2 < len(pts) else math.inf)
                half = min(w / 2, gap / 4)
                # the ramp joins the incoming and outgoing segments at t -/+ half (their slopes are kept)
                (ta, va) = pts[k-1]
                left = v + (va - v) * half / (t - ta)
                right = after
                if k + 2 < len(pts):
                    tb, vb = pts[k+2]
                    right = after + (vb - after) * half / (tb - t)
                out.extend([(t - half, left), (t + half, right)])
            k += 2
            continue
        out.append((t, v))
        k += 1
    return out


def _interp(points, t):
    for (a, x), (b, y) in zip(points, points[1:]):
        if a <= t <= b:
            return x if b == a else x + (y - x) * (t - a) / (b - a)
    raise ValueError(t)


def _repeating_pwl(d, steady, edge_fraction):
    """An ngspice PWL with r= that reproduces a PULSE with instantaneous edges or a repeating PWL card. Every
    instantaneous jump becomes a linear ramp of width edge_fraction x period centred on it, so the edge the deck
    contains is the edge the xval ladder refines (it halves edge_fraction per level). Without this an ideal edge
    falls between two ngspice time points and the plotted waveform ramps over one solver step next to a
    breakpoint, a width that does not change with the ladder (corpus pulse_voltage / pulse_current)."""
    prefix, cycle, start, period = _jump_table(d, steady)
    points = list(prefix)
    for k in range(4):
        points.extend((start + k*period + tau, v) for tau, v in cycle)
    points = _ramped(points, edge_fraction * period)
    if points[0][0] < 0:
        y0 = _interp(points, 0.)
        points = [(0., y0)] + [(t, v) for t, v in points if t > 0]
    lo, hi = start + period, start + 2*period
    if lo <= 0:
        lo, hi = start + 2*period, start + 3*period
    inside = [t for t, _ in points if lo <= t <= hi]
    gaps = [(b - a, a, b) for a, b in zip(inside, inside[1:])]
    _, a, b = max(gaps)
    c = a + (b - a) / 2
    yc = _interp(points, c)
    table = [(t, v) for t, v in points if t < c] + [(c, yc)]
    table += [(t, v) for t, v in points if c < t < c + period] + [(c + period, yc)]
    body = " ".join(f"{number(t)} {number(v)}" for t, v in table)
    return f"PWL({body}) r={number(c)}"


def _ramp(lines, ids, nodes, stem, at, width):
    """Node rising linearly from 0 to 1 over [at - width/2, at + width/2] (a refinable step at 'at')."""
    node = nodes.allocate("ramp_" + stem)
    half = min(width / 2, at / 2) if at > 0 else 0.
    pts = [(0., 0.), (at - half, 0.), (at + half, 1.)] if at > 0 else [(0., 1.), (1., 1.)]
    lines.append(f"{ids.allocate('ramp_' + stem, 'v')} {node} 0 PWL("
                 + " ".join(f"{number(t)} {number(v)}" for t, v in pts) + ")")
    return node


def _formula_source(lines, ids, nodes, d, nm, p, n, steady, edge_fraction):
    """B-source for a time law ngspice's own card defines differently (SIN with delay and phase, SFFM / AM with
    a delay, SFFM beyond ngspice's modulation-index limit). The formula is the netlist law (sources.py)."""
    q = "V" if d.kind == "v" else "I"
    pi2 = "2*pi"
    if d.form == "sin":
        vo, va, f, td, th, ph = (*d.values, 0., 0., 0.)[:6]
        phr = number(math.radians(ph))
        u = f"(time-{number(td)})"
        live = f"{number(vo)}+{number(va)}*exp(-{number(th)}*{u})*sin({pi2}*{number(f)}*{u}+{phr})"
        hold = f"{number(vo)}+{number(va)}*sin({phr})"
        # the kink at td is a time point: a PWL corner there is an ngspice breakpoint
        bp = nodes.allocate("bp_" + d.name)
        lines.append(f"{ids.allocate('bp_' + d.name, 'v')} {bp} 0 PWL(0 0 {number(td)} 0 {number(2*td)} 1)")
        lines.append(f"{nm} {p} {n} {q} = (time < {number(td)}) ? ({hold}) : ({live})")
        return
    if d.form == "sffm":
        vo, va, fc, mdi, fs, td, phm, phc = (*d.values, 0., 0., 0.)[:8]
        u = f"(time-{number(td)})"
        live = (f"{number(va)}*sin({pi2}*{number(fc)}*{u}+{number(mdi)}*sin({pi2}*{number(fs)}*{u}"
                f"+{number(math.radians(phm))})+{number(math.radians(phc))})")
        ref = 1. / fs
    else:
        vo, vmo, vma, fm, fc, td, phm, phc = (*d.values, 0., 0., 0.)[:8]
        u = f"(time-{number(td)})"
        live = (f"({number(vmo)}+{number(vma)}*sin({pi2}*{number(fm)}*{u}+{number(math.radians(phm))}))"
                f"*sin({pi2}*{number(fc)}*{u}+{number(math.radians(phc))})")
        ref = 1. / fm
    if td > 0 and not steady:
        node = _ramp(lines, ids, nodes, d.name, td, edge_fraction * ref)
        live = f"v({node})*{live}"
    lines.append(f"{nm} {p} {n} {q} = {number(vo)}+{live}")


def _route(d, steady):
    """How a V / I card is written: 'native', 'table' (repeating PWL with ramped jumps) or 'formula'."""
    if d.form == "pulse":
        return "table" if steady or 0. in d.values[3:5] else "native"
    if d.form == "pwl":
        return "table" if pwl_parts(d)[2] is not None else "native"
    if d.form == "sin":
        vo, va, f, td, th, ph = (*d.values, 0., 0., 0.)[:6]
        return "formula" if td > 0 and math.sin(math.radians(ph)) != 0 and not steady else "native"
    if d.form == "sffm":
        _, _, fc, mdi, fs, td, *_ = (*d.values, 0., 0., 0.)[:8]
        return "formula" if td > 0 or mdi > fc / fs else "native"
    if d.form == "am":
        return "formula" if len(d.values) > 5 and d.values[5] > 0 else "native"
    return "native"


def _native(d, steady):
    """The ngspice source card text of a 'native' route (ngspice 46 manual 4.1)."""
    v = d.values
    if d.form == "dc":
        return "DC " + number(v[0] if v else 0.)
    if d.form == "pwl":
        times, values, _, delay = pwl_parts(d)
        return "PWL(" + " ".join(f"{number(t + delay)} {number(y)}" for t, y in zip(times, values)) + ")"
    if d.form == "sin" and steady:
        vo, va, f, td, th, ph = (*v, 0., 0., 0.)[:6]
        return f"SIN({number(vo)} {number(va)} {number(f)} 0 0 {number(ph - 360. * f * td)})"
    if d.form == "am" and steady:
        vo, vmo, vma, fm, fc, td, phm, phc = (*v, 0., 0., 0.)[:8]
        return (f"AM({number(vo)} {number(vmo)} {number(vma)} {number(fm)} {number(fc)} 0 "
                f"{number(phm - 360. * fm * td)} {number(phc - 360. * fc * td)})")
    return d.form.upper() + "(" + " ".join(map(number, v)) + ")"


def _diode(lines, ids, nodes, d, name, a, k):
    p = dict(d.params)
    ron, roff, vf = p["ron"], p["roff"], p["vf"]
    if not 0 < ron < math.inf and ("tau" in p or ron!=0.):
        raise ExportError(d.pos, f"{d.name}: ngspice diode export requires finite positive ron")
    if "tau" not in p and ron<min(1e-3,roff):
        # Branch-current formulation avoids an enormous transconductance when
        # a conducting micro-ohm junction rides on a large common-mode voltage.
        mid=nodes.allocate("diode_"+d.name)
        sensor=ids.allocate("diode_"+d.name,"v")
        v=f"v({mid},{k})";i=f"i({sensor})"
        leak="0" if math.isinf(roff) else f"{v}/{number(roff)}"
        lines.extend([f"{sensor} {a} {mid} DC 0",
                      f"{name} {mid} {k} V = min(({number(vf)})+{number(ron)}*{i}, {v}+({i}-{leak}))"])
        return
    v = f"v({a},{k})"
    off = "0" if math.isinf(roff) else f"({v}/{number(roff)})"
    on = f"(({v}-({number(vf)}))/{number(ron)})"
    test = f"({v} > {number(vf)})"
    if "tau" in p:
        q = nodes.allocate("recovery_"+d.name)
        lines.append(f"* recovery {quoted(d.name)} = {q} {number(p['tau'])}")
        # A finite transition at zero charge lets Newton time-step the release.
        # State its width in physical units so a reference can refine the model.
        band=1e-6*max(abs(vf)/ron,abs(p.get("ic",0.)/p["tau"]),1e-6)
        width=ids.allocate("width_"+d.name,"p")
        lines.extend([f".param {width}={number(band)}",f"* recovery_band {width} {number(band*p['tau'])} C"])
        weight=f"min(1,max(0,v({q})/{width}))"
        feed=f"max(0,{on}) + {weight}*min(0,{on})"
        lines.extend([f"{ids.allocate('storage_'+d.name,'c')} {q} 0 {number(p['tau'])} "
                      f"IC={number(p.get('ic',0.)/p['tau'])}",
                      f"{ids.allocate('decay_'+d.name,'r')} {q} 0 1",
                      f"{ids.allocate('charge_'+d.name,'b')} 0 {q} I = {feed}"])
        lines.append(f"{name} {a} {k} I = {on} + (1-{weight})*max(0,({off})-({on}))")
    elif roff>ron:
        lines.append(f"{name} {a} {k} I = max({on},{off})")
    else:
        lines.append(f"{name} {a} {k} I = {test} ? {on} : {off}")


CHARGE_RATE_OHM = .1           # (tol) ohm: volts per ampere of the charge form's rate node (_charge_capacitor), so
                               # Newton tests the charge-form current to vntol / CHARGE_RATE_OHM amperes.  Measured
                               # on full and half bridges with PWL C_oss and junction curves and on kV curves held
                               # by a source through ps steps, Gear 2 at reltol 1.6e-5 ... 2.5e-7 (abstol, vntol
                               # scaled as in the xval ladder): 0.03 ... 0.3 ohm run all of them; at 1 ohm Newton
                               # stalls on the rate node through a bridge commutation, at 1e-3 ohm the loose current
                               # test leaves noise in the source branch at ps steps ('timestep too small').


def _charge_capacitor(lines, ids, nodes, d, name, a, b, ic):
    """PWL charge capacitor q(v) = C_min v + r(v): a native capacitor C_min (the smallest incremental capacitance of
    the table) and r, whose slopes are the table's less C_min, in ngspice's charge form (ngspice 46 manual 3.3.9:
    C ... Q = expression is expanded into these three cards): a B current source drives y = r(v(a,b)) / scale
    through an inductor of CHARGE_RATE_OHM x scale henry, whose voltage CHARGE_RATE_OHM x dr/dt a G source of gain
    1 / CHARGE_RATE_OHM returns as dr/dt between the pins (scale: the largest slope of r).  Both parts are current
    (Norton) branches: no capacitor current is a solution unknown.  The charge form differentiates the B source's
    value, so its round-off between Newton iterations (r' times the round-off of the pin voltage) returns as
    current noise / step; the native part carries C_min exactly, so a curve that flattens at high voltage (junction,
    C_oss) adds no noise there, where the pin round-off is largest.  The inductor's IC is r at the initial voltage
    (ngspice's own expansion, y = q in coulombs through 1 H, starts the inductor at zero current)."""
    vv, qq = np.array(d.values).reshape(-1, 2).T
    linear = float(min(np.diff(qq)/np.diff(vv)))
    lines.append(f"{ids.allocate('linear_'+d.name, 'c')} {a} {b} {number(linear)} IC={number(ic)}")
    qq = qq - linear*vv
    slopes = np.diff(qq)/np.diff(vv)
    scale = float(max(slopes))
    if scale <= 0.:
        return
    j = int(np.clip(np.searchsorted(vv, ic)-1, 0, len(vv)-2))
    init = (qq[j]+slopes[j]*(ic-vv[j]))/scale
    rate = nodes.allocate("charge_"+d.name)
    xy = ",".join(f"{number(v)},{number(q/scale)}" for v, q in zip(vv, qq))
    lines.extend([f"{ids.allocate('charge_'+d.name, 'b')} 0 {rate} I = pwl(v({a},{b}),{xy})",
                  f"{ids.allocate('charge_'+d.name, 'l')} {rate} 0 {number(CHARGE_RATE_OHM*scale)} "
                  f"IC={number(init)}",
                  f"{name} {a} {b} {rate} 0 {number(1./CHARGE_RATE_OHM)}"])


def _ideal_contact(lines, ids, nodes, name, a, b, logic, ron, roff):
    v = f"v({a},{b})"
    if min(ron, roff) > 0:
        def current(r):
            return "0" if math.isinf(r) else f"({v}/{number(r)})"
        lines.append(f"{name} {a} {b} I = {logic} ? {current(ron)} : {current(roff)}")
        return
    # The zero-volt sense branch carries the physical contact current. A zero
    # resistance imposes V=0. In an open state V=V+I*1 ohm imposes I=0.
    mid = nodes.allocate("contact_"+name)
    sensor = ids.allocate("contact_"+name, "v")
    lines.append(f"{sensor} {a} {mid} DC 0")
    def voltage(r):
        if r == 0.:
            return "0"
        if math.isinf(r):
            return f"(v({mid},{b}) + i({sensor}))"
        return f"({number(r)}*i({sensor}))"
    lines.append(f"{name} {mid} {b} V = {logic} ? {voltage(ron)} : {voltage(roff)}")


def _ideal_off_isolates(deck):
    """whether some node of the deck has no path to ground through the branches that keep the transient Jacobian of
    ngspice regular (resistors, inductors, capacitors, voltage-defined sources and outputs, PWL charge forms, diodes
    and switches with a finite r_off) once the ideal-off branches (r_off = inf) block: the deck that needs the node
    shunt"""
    if not any(d.kind in ("d", "s", "w") and dict(d.params).get("roff") == math.inf for d in deck.elements):
        return False
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ground = find("0")
    parent[find("gnd")] = ground
    for d in deck.elements:
        for n in d.nodes:
            find(n)
        p = dict(d.params)
        joins = d.kind in ("r", "l", "c", "v", "e", "h", "cq") or (
            d.kind in ("d", "s", "w") and p.get("roff") != math.inf)
        if d.kind == "r" and d.values and d.values[0] == math.inf:
            joins = False
        if joins and len(d.nodes) >= 2:
            ra, rb = find(d.nodes[0]), find(d.nodes[1])
            if ra != rb:
                parent[ra] = rb
    g = find("0")
    return any(find(n) != g for n in list(parent))


RSHUNT_PER_EDGE = 2e7          # (tol) ohm: the node shunt of a deck with ideal-off branches is this over the clock
                               # edge fraction (1e12 ohm at the ladder's first level, doubled per level)
MODE_BLOCK_RELAXATION = 1e-3   # (tol) relaxation time of the mode-block forms per unit of the clock edge width
                               # (clock_edge_fraction x period): 2e-11 of the period at the ladder's first level


def _mode_block(lines, ids, nodes, d, nm, p, n, u, tau):
    """The core mode blocks (pwlsim.segments) as a 1 F state x fed by a B current source, out = x copied by an E / G.

    Clamped integrator (INTEG with LO / HI): x' = gain u - (x - hi)+ / tau + (lo - x)+ / tau: free inside the limits;
    at a limit the state rests beyond it by gain u tau while the control pushes (held, no windup: the state never
    integrates past the limit) and leaves when the control reverses.  Rate limiter (SLEW): x' = min(rise, max(-fall,
    (u - x) / tau)): slewing at a rate while |u - x| > rate tau, tracking with the lag u' tau.  tau is
    MODE_BLOCK_RELAXATION times the writer's clock edge fraction times the export period: the xval ladder halves it
    per level, so the relaxation error (first order in tau) is part of the measured bar, and it stays far below
    ngspice's own truncation error at the corners of min / max (which, at tau = the edge width, scattered the end
    value of a slewing case by 4e-6 of its scale without halving per level)."""
    p_ = dict(d.params)
    k = number(1. / tau)
    state = nodes.allocate("x0_" + d.name)
    x0 = p_.get("ic", 0.)
    if mode_block(d) == "rate limiter":
        rise, fall = d.values[:2]
        law = f"min({number(rise)}, max({number(-fall)}, {k}*(({u})-v({state}))))"
    else:
        terms = [f"({number(d.values[0])})*({u})"]
        if "hi" in p_ and math.isfinite(p_["hi"]):
            terms.append(f"-{k}*max(0, v({state})-({number(p_['hi'])}))")
        if "lo" in p_ and math.isfinite(p_["lo"]):
            terms.append(f"+{k}*max(0, ({number(p_['lo'])})-v({state}))")
        law = "".join(terms)
    lines.append(f"{ids.allocate('x0_' + d.name, 'c')} {state} 0 1 IC={number(x0)}")
    lines.append(f"{ids.allocate('dx0_' + d.name, 'b')} 0 {state} I = {law}")
    lines.append(f"{nm} {p} {n} {state} 0 1")


def _controlled(lines, ids, nodes, models, d, nm, nd, sense, dev, states_out=None, initial=None, cap=1., tau=None):
    """Linear (VALUE / POLY) cards as a B-source; LAPLACE and INTEG cards as capacitor states (below); the core mode
    blocks (INTEG with LO / HI, SLEW) as a relaxed state (_mode_block, relaxation time tau)."""
    p, n = nd[:2]
    q = "V" if d.kind in ("e", "h") else "I"

    def current(ref):
        return f"i({sense[ref][0] if ref in sense else dev[ref]})"
    if d.form == "linear":
        const, vterms, iterms = linear_terms(d)
        nodes_map = {name: target for name, target in zip(d.nodes, nd)}
        terms = [number(const)]
        for (x, y), g in vterms:
            x, y = nodes_map[x], nodes_map[y]
            terms.append(f"({number(g)})*" + (f"v({x})" if y == "0" else f"v({x},{y})"))
        terms += [f"({number(g)})*{current(r)}" for r, g in iterms]
        lines.append(f"{nm} {p} {n} {q} = " + "+".join(terms))
        return
    # LAPLACE / INTEG: the engine's own state realisation (pwlsim.netlist.tf_realisation, frequency-scaled
    # controllable canonical form) as 1 F capacitor states fed by B current sources, output y = C x + D u a
    # B-source copied by an E / G: an exact linear ODE that ngspice integrates with its own truncation-error
    # control, so the xval ladder refines it. (The XSPICE s_xfer code model, ngspice 46 manual 8.2.18, does not
    # refine below 3e-5 of scale in the ladder on case g6a-laplace-integ, so it is not used.)
    import numpy as np
    from pwlsim.netlist import tf_realisation
    if d.kind in ("e", "g"):
        cp, cn = nd[2:4]
        u = f"v({cp})" if cn == "0" else f"v({cp},{cn})"
    else:
        u = current(d.refs[0])
    if mode_block(d):
        _mode_block(lines, ids, nodes, d, nm, p, n, u, tau)
        return
    if d.form == "integ":
        A, B, C, D = np.zeros((1, 1)), np.array([[d.values[0]]]), np.ones((1, 1)), np.zeros((1, 1))
        x0 = [dict(d.params).get("ic", 0.)]
    else:
        num, den = laplace_parts(d)
        num = np.trim_zeros(np.asarray(num, float), "f")
        A, B, C, D, _ = tf_realisation(num if num.size else np.zeros(1), np.trim_zeros(np.asarray(den, float), "f"))
        x0 = [0.] * A.shape[0]
    for (element, k), value in (initial or {}).items():
        if element == d.name:
            x0[k] = value                      # a RESET at t = 0 (start-inclusive) sets the state
    states = [nodes.allocate(f"x{k}_{d.name}") for k in range(A.shape[0])]
    if states_out is not None:
        states_out[d.name] = states
    for k, xk in enumerate(states):
        # state capacitance cap (1 F; 1 nF for a block a RESET tracker sets), its current cap (A x + B u)
        terms = [f"({number(cap * A[k, j])})*v({xj})" for j, xj in enumerate(states) if A[k, j]]
        if B[k, 0]:
            terms.append(f"({number(cap * B[k, 0])})*{u}")
        lines.append(f"{ids.allocate(f'x{k}_' + d.name, 'c')} {xk} 0 {number(cap)} IC={number(x0[k])}")
        lines.append(f"{ids.allocate(f'dx{k}_' + d.name, 'b')} 0 {xk} I = " + ("+".join(terms) or "0"))
    out = nodes.allocate("y_" + d.name)
    terms = [f"({number(C[0, k])})*v({xk})" for k, xk in enumerate(states) if C[0, k]]
    if D[0, 0]:
        terms.append(f"({number(D[0, 0])})*{u}")
    lines.append(f"{ids.allocate('y_' + d.name, 'b')} {out} 0 V = " + ("+".join(terms) or "0"))
    lines.append(f"{nm} {p} {n} {out} 0 1")


def _charge_initials(deck, aliases):
    """Resolve oriented Q-capacitor voltages into ngspice UIC node voltages."""
    charged = [d for d in deck.elements if d.kind == "cq" and dict(d.params).get("ic", 0.) != 0.]
    if not charged:
        return []
    graph = defaultdict(list)
    for d in deck.elements:
        if d.kind == "cq":
            drop = dict(d.params).get("ic", 0.)
        elif d.kind == "v":
            drop = value_at(d, 0.)
        elif d.kind == "r" and d.values[0] == 0.:
            drop = 0.
        else:
            continue
        a, b = d.nodes
        graph[b].append((a, drop, d))
        graph[a].append((b, -drop, d))
    visited, lines = set(), []
    for capacitor in charged:
        anchor = capacitor.nodes[1]
        if anchor in visited:
            continue
        potentials, pending = {anchor: 0.}, [anchor]
        while pending:
            n = pending.pop()
            for other, delta, owner in graph[n]:
                v = potentials[n] + delta
                if other not in potentials:
                    potentials[other] = v
                    pending.append(other)
                else:
                    tol = 32*math.ulp(max(abs(potentials[n]), abs(delta), abs(v)))
                    if abs(potentials[other] - v) > tol:
                        raise ExportError(owner.pos, f"{owner.name}: inconsistent initial voltage loop for "
                                                     "ngspice Q(V) node conditions")
        visited.update(potentials)
        reference = potentials.get("0", 0.)
        for d in charged:
            a, b = d.nodes
            if a in potentials and potentials[a]-reference == potentials[b]-reference:
                raise ExportError(d.pos, f"{d.name}: nonzero Q(V) initial voltage is below binary64 resolution "
                                         "at its node common-mode voltage")
        for n, v in potentials.items():
            if n != "0":
                lines.append(f".ic V({aliases[n]})={number(v-reference)}")
    return lines


_REPEAT = re.compile(r"PWL\(([^()]*)\) r=(\S+)")


def _explicit(law, until):
    """A repeating PWL law 'PWL(t0 v0 ... tn vn) r=c' written as the explicit table of the same waveform up to
    `until` (the cycle (c, tn] appended at tn, 2 tn - c, ...).  ngspice 46 stops a repeated table with 'Timestep too
    small' at a repeat instant late in a run, the step below one ulp of the time (a sawtooth table repeated from
    mid-cycle: at its 108th repeat, 1.095 ms, step 1.4e-19 s, with gear and trap alike); the explicit table runs (every
    corner at its own decimal time, no repeat arithmetic)."""
    def table(m):
        nums = [float(x) for x in m[1].split()]
        pts, c = list(zip(nums[::2], nums[1::2])), float(m[2])
        tn = pts[-1][0]
        cycle = [(t - c, v) for t, v in pts if t > c]
        out, k = list(pts), 0
        while out[-1][0] < until:
            out.extend((tn + k * (tn - c) + tau, v) for tau, v in cycle)
            k += 1
        return "PWL(" + " ".join(f"{number(t)} {number(v)}" for t, v in out) + ")"
    return _REPEAT.sub(table, law)


def write_ngspice(value, *, period=None, gates=None, tran_stop=None, clock_edge_fraction=2e-5, explicit_until=None):
    """Return a flat ngspice deck. tran_stop explicitly selects a target transient for POP data.  explicit_until
    (seconds): every repeating PWL (r=) of the deck -- source tables, clocks, gate and window waves -- is written as
    its explicit table up to that time (_explicit)."""
    steady = isinstance(value, Deck) and bool(value.analysis) and value.analysis.kind == "steady"
    if steady:
        # the periodic steady state the tool approaches by a long transient: held aperiodic sources are DC at
        # their orbit-start value, periodic ones run as their established waveform (sources.steady_view)
        value = steady_view(value)
    deck = as_deck(value, period, gates, tran_stop)
    from . import ngspice_discrete
    layer = check_export(deck, "ngspice", ngspice_discrete.refusal)
    if not 0 < clock_edge_fraction < 1:
        raise ExportError(deck.pos, "clock edge fraction must be between zero and one")
    a = deck.analysis
    if a and a.kind == "steady":
        raise ExportError(a.pos, "ngspice has no matching POP card; choose tran_stop for a transient deck")
    if a and a.kind == "ac":
        deck = freeze_ac(deck)
    dev_ids, node_ids = Identifiers(), Identifiers(["0", "gnd"])
    node = {"0": "0"}
    dev = _device_names(deck.elements, dev_ids, steady)
    for d in deck.elements:
        for n in d.nodes:
            if n not in node:
                node[n] = node_ids.allocate(n)
    lines = ["* " + " ".join((deck.title or "PWL circuit").splitlines())]
    for n, target in node.items():
        if target != n:
            lines.append(f"* node {quoted(n)} = {target}")
    for n, mapped in dev.items():
        if mapped != n:
            lines.append(f"* element {quoted(n)} = {mapped}")
    models, sense, gate_nodes, gate_ic = [], {}, {}, {}
    schedules = deck.gates
    complementary={}
    if any(not isinstance(g, int) for g in schedules.values()):
        schedules = gate_intervals(schedules, export_period(deck))
        complementary=_complementary(schedules,export_period(deck))
    # SPICE F/H/W require an independent voltage-sense branch even when the
    # physical controller is a voltage-defined dependent source.
    for d in deck.elements:
        if d.kind in ("f", "h", "w") or d.form in ("linear", "icomp"):
            for ref in d.refs if d.kind != "a" else d.refs[:1]:
                if not dev[ref].lower().startswith("v") and ref not in sense:
                    sense[ref] = (dev_ids.allocate("sense_" + ref, "v"), node_ids.allocate("sense_" + ref))
    discrete = None
    if layer:
        def gate_law(bit):
            if bit not in deck.gates:
                raise ExportError(deck.pos, f"bit {bit!r} is read by an A card but neither written by one nor a "
                                            "scheduled gate")
            timing = schedules.get(bit, 0)
            return _gate_wave(timing, 1. if isinstance(timing, int) else export_period(deck), clock_edge_fraction)[0]
        discrete = ngspice_discrete.Context(layer, dev_ids, node_ids, node,
                                            lambda ref: sense[ref][0] if ref in sense else dev[ref], gate_law,
                                            export_period(deck), clock_edge_fraction)
    diag = {name: d.values[j*len(d.refs)+j] for d in deck.elements if d.kind == "k"
            for j, name in enumerate(d.refs)}
    for d in deck.elements:
        p = dict(d.params)
        nm, nd = dev[d.name], [node[n] for n in d.nodes]
        if d.name in sense:
            sensor, inner = sense[d.name]
            lines.append(f"{sensor} {nd[0]} {inner} DC 0")
            nd[0] = inner
        head = " ".join([nm, *nd[:2]])
        ic = p.get("ic", 0.)
        if d.kind == "r":
            if d.values[0] == math.inf:
                lines.append(f"* {nm} open")
            else:
                lines.append(head + (" DC 0" if d.values[0] == 0 else " " + number(d.values[0])))
        elif d.kind in ("c", "l"):
            lines.append(f"{head} {number(diag.get(d.name, d.values[0]))} IC={number(ic)}")
        elif d.kind == "cq":
            _charge_capacitor(lines, dev_ids, node_ids, d, nm, *nd[:2], ic)
        elif d.kind == "k":
            M = np.reshape(d.values, (len(d.refs), len(d.refs)))
            for j, first in enumerate(d.refs):
                for k in range(j+1, len(d.refs)):
                    if M[j, k] != 0.:
                        coeff = float(M[j, k]) / (math.sqrt(M[j,j]) * math.sqrt(M[k,k]))
                        link = dev_ids.allocate(f"{nm}_{j+1}_{k+1}", "k")
                        lines.append(f"{link} {dev[first]} {dev[d.refs[k]]} {number(coeff)}")
        elif d.kind == "xf":
            for j in range(1, len(d.values)):
                ratio = d.values[j] / d.values[0]
                mid = node_ids.allocate(f"winding_{nm}_{j}")
                sn = dev_ids.allocate(f"winding_{nm}_{j}", "v")
                es = dev_ids.allocate(f"winding_{nm}_{j}", "e")
                fs = dev_ids.allocate(f"winding_{nm}_{j}", "f")
                lines.extend([f"{sn} {nd[2*j]} {mid} DC 0",
                              f"{es} {mid} {nd[2*j+1]} {nd[0]} {nd[1]} {number(ratio)}",
                              f"{fs} {nd[0]} {nd[1]} {sn} {number(-ratio)}"])
        elif d.kind in ("v", "i"):
            route = _route(d, steady)
            ac = " AC " + " ".join(map(number, d.ac)) if d.ac else ""
            if route == "formula":
                _formula_source(lines, dev_ids, node_ids, d, nm, *nd[:2], steady, clock_edge_fraction)
            elif route == "table" and d.kind == "v":
                lines.append(f"{head} {_repeating_pwl(d, steady, clock_edge_fraction)}{ac}")
            elif route == "table":
                # ngspice 46 manual 4.1.4: r= and td= exist for voltage sources only
                shape = node_ids.allocate("shape_" + d.name)
                lines.append(f"{dev_ids.allocate('shape_' + d.name, 'v')} {shape} 0 "
                             f"{_repeating_pwl(d, steady, clock_edge_fraction)}{ac}")
                lines.append(f"{head} {shape} 0 1")
            else:
                lines.append(f"{head} {_native(d, steady)}{ac}")
        elif d.kind in ("e", "f", "g", "h") and d.form:
            _controlled(lines, dev_ids, node_ids, models, d, nm, nd, sense, dev,
                        discrete.block_states if discrete is not None else None,
                        layer.initial_states() if layer else None,
                        ngspice_discrete.RESET_CAP if layer and d.name in layer.resets() else 1.,
                        MODE_BLOCK_RELAXATION * clock_edge_fraction * export_period(deck) if mode_block(d) else None)
        elif d.kind in ("e", "g"):
            lines.append(f"{head} {nd[2]} {nd[3]} {number(d.values[0])}")
        elif d.kind in ("f", "h"):
            ref = d.refs[0]
            lines.append(f"{head} {sense[ref][0] if ref in sense else dev[ref]} {number(d.values[0])}")
        elif d.kind == "d":
            _diode(lines, dev_ids, node_ids, d, nm, *nd[:2])
        elif d.kind == "a":
            discrete.card(d)
        elif d.kind == "s" and d.name in layer.gated:
            _ideal_contact(lines, dev_ids, node_ids, nm, *nd[:2], f"(v({discrete.analog(d.refs[0])}) > 0.5)",
                           p["ron"], p["roff"])
        elif d.kind in ("s", "w"):
            init = int(p.get("init", 0))
            if d.form == "gate":
                gate = complementary.get(d.refs[0],d.refs[0])
                if gate not in gate_nodes:
                    gn = node_ids.allocate("gate_" + gate)
                    gn_src = dev_ids.allocate("gate_" + gate, "v")
                    timing = schedules.get(gate, 0)
                    law, gate_ic[gate] = _gate_wave(timing, 1. if isinstance(timing, int) else export_period(deck),
                                                    clock_edge_fraction, explicit_until)
                    lines.append(f"{gn_src} {gn} 0 {law}")
                    gate_nodes[gate] = gn
                ctrl, th = f"{gate_nodes[gate]} 0", "VT=0.5 VH=0"
                init = 1-gate_ic[gate] if d.refs[0] in complementary else gate_ic[gate]
            elif d.kind == "w":
                ref = d.refs[0]
                ctrl = sense[ref][0] if ref in sense else dev[ref]
                th = f"IT={number(p.get('it', 0))} IH={number(p.get('ih', 0))}"
            else:
                ctrl = f"{nd[2]} {nd[3]}"
                th = f"VT={number(p.get('vt', 0))} VH={number(p.get('vh', 0))}"
            family = "CSW" if d.kind == "w" else "SW"
            model = f"pwl_sw_{len(models)+1}"
            initial = "ON" if init else "OFF"
            if nm[0].lower() == "b":
                if d.form == "gate":
                    logic_node = gate_nodes[gate]
                else:
                    # The finite control-only switch stores hysteresis. It
                    # drives a boolean condition without loading either power terminal.
                    logic_node = node_ids.allocate("state_"+d.name)
                    supply = node_ids.allocate("logic_"+d.name)
                    lines.append(f"{dev_ids.allocate('logic_'+nm,'v')} {supply} 0 DC 1")
                    lines.append(f"{dev_ids.allocate('logic_'+nm,'r')} {logic_node} 0 1000")
                    switch = dev_ids.allocate("memory_"+nm, d.kind)
                    lines.append(f"{switch} {supply} {logic_node} {ctrl} {model} {initial}")
                    models.append(f".model {model} {family}(RON=1 ROFF=1000000 {th})")
                op=">"
                if d.form=="gate":
                    op=">=" if gate_ic[gate] else ">"
                    if d.refs[0] in complementary:
                        op="<" if gate_ic[gate] else "<="
                _ideal_contact(lines, dev_ids, node_ids, nm, *nd[:2], f"(v({logic_node}) {op} 0.5)",
                              p["ron"], p["roff"])
            else:
                lines.append(f"{head} {ctrl} {model} {initial}")
                models.append(f".model {model} {family}(RON={number(p['ron'])} ROFF={number(p['roff'])} {th})")
    if discrete is not None:
        extra, discrete_models = discrete.finish()
        lines.extend(extra)
        models.extend(discrete_models)
    lines.extend(models)
    if not (a and a.kind == "ac") and _ideal_off_isolates(deck):
        # an ideal-off branch (roff = inf) leaves a node between two blocking branches without a path to ground, and
        # the Jacobian of the branch-current diode / contact form is singular there while Newton passes through such a
        # configuration ('timestep too small' at the initial point): a shunt from every node to ground, refined with
        # the ladder like the clock edges -- only in such a deck (the shunt's conductance is an error of the deck that
        # the ladder removes at first order: it would widen the error bar of every other deck)
        lines.append(f".option rshunt={number(RSHUNT_PER_EDGE / clock_edge_fraction)}")
    lines.extend(_charge_initials(deck, node))
    if a and a.kind == "tran":
        stop = a.values[0]
        step = min(stop, export_period(deck)) / 200
        lines.append(f".tran {number(step)} {number(stop)} UIC")
    if a and a.kind == "ac":
        mode, count, lo, hi = target_grid(a, "ngspice")
        lines.append(f".ac {mode.lower()} {count} {number(lo)} {number(hi)}")
    if explicit_until is not None:
        lines = [_explicit(line, float(explicit_until)) for line in lines]
    return "\n".join([*lines, ".end", ""])
