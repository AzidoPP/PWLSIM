"""Segment elements: piecewise-linear maps, resistors, limits and flux-defined inductors on the one complementarity frame,
and the two mode blocks (clamped integrator, rate limiter) whose modes are positions of the configuration key.

Breakpoint elements.  Every breakpoint of a segment element is one complementarity pair of the configuration solver at
an instant (lcp.py / lcp.cpp): the ramp lambda_k = max(0, u - u_k) of the element's input u at its breakpoint u_k,
realised as the current of an ideal pair (an ideal diode: on-state current >= 0, off-state margin >= 0, product 0) behind
1 ohm driven by a voltage source equal to u - u_k.  The instantaneous solver decides which ramps are active (one
configuration key position per breakpoint), the event search locates where a ramp starts or ends (the pair's guard
crossing zero), and the periodic solver, saltation matrices, conserved quantities and the small-signal linearisation
treat a segment change as the configuration change it is.  Both backends run the same compiled network: the elements
add no mechanism of their own.

    PWLMap(name, input, xs, ys)               y = f(u), f through the points (xs strictly increasing), end segments
                                              continued with their slopes; output '<name>.y0'
    Limiter(name, input, lower, upper)        y = min(max(u, lower), upper); output '<name>.y0'
    PWLR(name, p, n, v_pts, i_pts)            two-terminal i(v) through the points (current from p through the element
                                              to n), end segments continued; monotone increasing (unique solution)
    LQ(name, p, n, i_pts, flux_pts, i0=0)     flux-defined PWL inductor lambda(i) through the points (through the
                                              origin, strictly increasing: a saturating inductor): the PWL capacitor
                                              q(v) = lambda(i) behind a 1 S gyrator; state '<name>.flux.q'

Extension pattern of the breakpoint elements: an element is one network function here, NETWORKS[kind](params) -> [Part],
a list of primitives on local nodes (the element's pins, '0', and internal nodes named '<name>.<local>' when stamped).
The Circuit method stamps that list (stamp); pwlx.devices.library registers the same list as a device (netlist X card,
the three tool writers see the primitives).  Signal inputs are the expression 'v(inp) - v(inn)' of two pins; the
Circuit methods take any input expression.

Mode blocks.  A one-state block (kind 'B', state '<name>.x0', output '<name>.y0' = the state, never in an energy or
power balance, a target of Circuit.Reset) whose state derivative depends on a mode m in {0, 1, 2}.  The modes of all
mode blocks are the last positions of the configuration key (after the switches, diodes and CQ segments, in block
order: net.seg, net.moff), so the configuration of an instant includes them and every layer that handles a
configuration change handles a mode change (cache, event search, saltation of the period map, Floquet multipliers).

    Integrator(name, input, gain, x0, lower, upper)    (Circuit.Integrator with a finite limit)
        m = 0 free:           x' = gain u
        m = 1 at the upper /  x' = 0, x = upper / lower (held, no windup)
          2 at the lower limit
    RateLimiter(name, input, rise, fall, y0)
        m = 0 tracking:       x = u, x' = u' (the input's derivative, a row of the state derivative over z)
        m = 1 / 2 slewing:    x' = rise / -fall

Rows of a configuration (mna.state_space_rows, flow_rows, tracking_rows): the free integrator's row is the block row
gain B u of the network; a held integrator's row is 0; a slewing rate limiter's row is the constant +-rate; the rows
x_T' of the tracking set T solve x_T' = R_T (dz/dt) with R the input rows u = R z of the configuration ((I - R_TT) x_T'
= R_T,other z'_other: chained or fed-back rate limiters; a loop of gain 1 is a SingularConfigError).  A loop or cut-set
constraint of the network that contains a tracking rate limiter's state is refused (its derivative u' is not a row of
the reduced network); held and slewing blocks enter such constraints with their rows.

Guards (event rows over z; an event when a row crosses 0 upward; the event id's sign names the target mode):
    free integrator         x - upper (EV_HOLD, +1),  lower - x (EV_HOLD, -1)       (a finite limit reached)
    held integrator         -gain u (EV_RELEASE, +1) at the upper limit, gain u (EV_RELEASE, -1) at the lower limit
    tracking rate limiter   u' - rise (EV_SLEW, +1),  -u' - fall (EV_SLEW, -1)
    slewing rate limiter    x - u (EV_TRACK, +1) slewing up,  u - x (EV_TRACK, -1) slewing down
A crossing sets the mode it names (integrate.apply_state_actions); the instantaneous solver then decides the instant.

Instant (lcp.solve_instant).  A clamped integrator's mode starts from its position: at a limit (within
CLAMP_POSITION_RTOL of it, the CQ segment band) the held mode, else free.  In every configuration the solver visits, a
mode block departs to the mode a guard names when that guard is resolved positive: beyond the arithmetic bound
4 N eps sum |c||z|, or within it and its first resolved Lie derivative (the CQ segment ladder) positive.  A tracking
rate limiter first checks its position: x - u beyond the band of the instant RTOL_R (|x| + sum |u||z|) +
(max(rise, fall) + |u'|) dt (dt the event-time tolerance: an output that catches its input within dt is the same
instant) starts slewing towards u.  The departures alternate with the pair pivots (as the CQ segments); a mode set that
recurs at one instant is a ChatteringError naming the blocks.

Anchors (anchor, at the start of every interval of a run): a held integrator's state is its limit, a tracking rate
limiter's state is its input (the tracking set's input equations solved together); the Jacobian rows follow (0, the
input rows applied to the Jacobian) - the saltation of the entry event gives the same rows, the anchor removes the
event-location error of the state.  An anchor that moves a state is followed by the projection onto the
configuration's constraints (a capacitor on a block output follows the block).  A Reset writes the block state like
any block state; the mode of the instant follows from the written value.

Limits (validate.limits): lower < upper, lower may be -inf but not +inf, upper may be +inf but not -inf, x0 and every
Reset value of a clamped integrator inside [lower, upper].

The ramp of breakpoint k is the ideal pair '<p>.d<k>' driven by the source '<p>.e<k>' (input - x_k): ramp_pairs reads
them back from a circuit (half-wave symmetry maps a ramp onto the ramp of the mirrored breakpoint).
"""
from collections import namedtuple
import math
import re

import numpy as np

from . import validate as V
from .constants import EV_HOLD, EV_RELEASE, EV_SLEW, EV_TRACK, MACHINE_EPSILON, RESOLUTION_RELATIVE_TOLERANCE  # noqa: F401
from .errors import SingularConfigError

INF = math.inf
IDEAL = dict(vf=0.0, ron=0.0, roff=INF, tau=None)
CLAMP, RATE = 0, 1
MODE_EVENTS = (EV_HOLD, EV_RELEASE, EV_SLEW, EV_TRACK)
CLAMP_POSITION_RTOL = 1e-12   # (tol) a clamped integrator within this distance of a limit, relative to max(|x|,
                              # |limit|), is at the limit (the band of the CQ segment choice)
TRACKING_LOOP_RCOND = 1e-13   # (tol) the tracking set's input equations (I - R_TT) are singular (a loop of gain 1)
                              # below this smallest / largest singular value

# kind: r c l v i d e g cq; value: number (r c l v i), diode dict (d), [(v, q)] (cq); control: [('v', a, b, k) |
# ('i', local v part, k)] and const for e / g; ic: C v0 / CQ v0
Part = namedtuple('Part', 'kind local nodes value control const ic')


def part(kind, local, nodes, value=None, control=(), const=0.0, ic=0.0):
    return Part(kind, local, tuple(nodes), value, tuple(control), float(const), float(ic))


SEGMENT_MIN_RELATIVE_WIDTH = RESOLUTION_RELATIVE_TOLERANCE   # narrowest segment, relative to its own breakpoints
RAMP_FORM_CONDITION = 1e3       # largest ramp-sum condition (digits the ramp form may lose, 3) before the segment form


def breakpoints(name, xs, ys, what=('xs', 'ys')):
    """the breakpoints as arrays; refused (InputError): not the same length >= 2, not strictly increasing, or a
    segment narrower than SEGMENT_MIN_RELATIVE_WIDTH of the span max(|x|) of the breakpoints.  Two resolutions
    meet there: the configuration solver decides a pair at an instant to RESOLUTION_RELATIVE_TOLERANCE of the input's
    magnitude (up to the span where the decision is made), and the gain of a segment, rise / width, enters the rows
    of the element's network, whose reduction decides rank at 1e-13 x dim x the largest entry: beyond 1e9 times the
    unit entries of the element's own network the segment would fall into that band.  The other resolution limits
    depend on the run (docs/reference.md, segment elements): the circuit-scale floor of the decision bands and the
    event-time tolerance -- breakpoints crossed within one event-time tolerance are crossed at one instant."""
    xs = np.atleast_1d(V.array(name, what[0], xs))
    ys = np.atleast_1d(V.array(name, what[1], ys))
    if xs.ndim != 1 or xs.shape != ys.shape or xs.size < 2:
        V.refuse(name, what[0], list(xs), 'and %s must be lists of the same length >= 2' % what[1])
    if np.any(np.diff(xs) <= 0):
        V.refuse(name, what[0], list(xs), 'must increase strictly')
    span = float(np.max(np.abs(xs)))
    w = np.diff(xs)
    k = int(np.argmin(w))
    if w[k] < SEGMENT_MIN_RELATIVE_WIDTH * span:
        V.refuse(name, what[0], list(xs), 'has a segment [%r, %r] of width %.3g, below %g of the breakpoint span %.3g: '
                 'the engine resolves the input and the segment gain only to that fraction' % (
                     float(xs[k]), float(xs[k + 1]), float(w[k]), SEGMENT_MIN_RELATIVE_WIDTH, span))
    return xs, ys


def ramp_condition(xs, ys):
    """the factor by which the ramp form of f (_ramps) can amplify the rounding of its input: sum |s_k - s_(k-1)|
    max(|x_k|, |x|max) over the interior breakpoints (each ramp term is computed from the input to eps of its
    magnitude and weighted by its slope change) against the output's magnitude max(|y|) + |s_end| max(|x|)"""
    slopes = np.diff(ys) / np.diff(xs)
    span = float(np.max(np.abs(xs)))
    terms = float(np.sum(np.abs(np.diff(slopes)))) * span + abs(float(slopes[0])) * span
    out = float(np.max(np.abs(ys))) + max(abs(float(slopes[0])), abs(float(slopes[-1]))) * span
    return terms / out if out > 0.0 else (0.0 if terms == 0.0 else INF)


def _ramps(inp, xs, ys):
    """(parts, control terms, constant) of f(u) of the input u = v(inp[0]) - v(inp[1]).

    Ramp form (ramp_condition <= RAMP_FORM_CONDITION): f(u) = f(x0) + s0 (u - x0) + sum (s_k - s_(k-1))
    max(0, u - x_k): one ideal pair 'd<k>' per interior breakpoint, its current sensed by 'v<k>'.

    Segment form (otherwise: a narrow steep segment next to gentle ones, where the ramp terms cancel): f(u) = y0 +
    s0 min(0, u - x0) + sum s_k clamp(u - x_k, 0, h_k) + s_last max(0, u - x_last), each term bounded by its segment's
    rise, so that f loses no more digits than its input: the clamp of segment k is the node 'w<k>' driven by u - x_k
    through 1 ohm and held between 0 and h_k = x_k+1 - x_k by the ideal pairs 'dl<k>' (to ground) and 'du<k>' (to the
    source 'h<k>'), read by f with weight s_k; the end extensions are ramps ('dx0' below x0 with weight -s0, 'dxe'
    above x_last).  Two pairs per segment with a slope instead of one per breakpoint."""
    slopes = np.diff(ys) / np.diff(xs)
    parts = []
    if ramp_condition(xs, ys) <= RAMP_FORM_CONDITION:
        control = [('v', inp[0], inp[1], float(slopes[0]))] if slopes[0] != 0.0 else []
        const = float(ys[0] - slopes[0] * xs[0])
        for k in range(1, len(xs) - 1):
            ds = float(slopes[k] - slopes[k - 1])
            if ds == 0.0:
                continue
            s, d, m = 's%d' % k, 'n%d' % k, 'm%d' % k
            parts += [part('e', 'e%d' % k, (s, '0'), control=[('v', inp[0], inp[1], 1.0)], const=-float(xs[k])),
                      part('r', 'r%d' % k, (s, d), 1.0),
                      part('v', 'v%d' % k, (d, m), 0.0),
                      part('d', 'd%d' % k, (m, '0'), dict(IDEAL))]
            control.append(('i', 'v%d' % k, ds))
        return parts, control, const
    control, const = [], float(ys[0])

    def ramp(tag, sign, x, weight):
        # max(0, sign (u - x)) behind 1 ohm, its current sensed
        s, d, m = 's' + tag, 'n' + tag, 'm' + tag
        parts.extend([part('e', 'e' + tag, (s, '0'), control=[('v', inp[0], inp[1], float(sign))],
                           const=-float(sign) * float(x)),
                      part('r', 'r' + tag, (s, d), 1.0),
                      part('v', 'v' + tag, (d, m), 0.0),
                      part('d', 'd' + tag, (m, '0'), dict(IDEAL))])
        control.append(('i', 'v' + tag, float(weight)))
    if slopes[0] != 0.0:
        ramp('x0', -1, xs[0], -slopes[0])
    for k in range(len(xs) - 1):
        if slopes[k] == 0.0:
            continue
        a, w, h = 'a%d' % k, 'w%d' % k, 'b%d' % k
        parts += [part('e', 'e%d' % k, (a, '0'), control=[('v', inp[0], inp[1], 1.0)], const=-float(xs[k])),
                  part('r', 'r%d' % k, (a, w), 1.0),
                  part('d', 'dl%d' % k, ('0', w), dict(IDEAL)),
                  part('v', 'h%d' % k, (h, '0'), float(xs[k + 1] - xs[k])),
                  part('d', 'du%d' % k, (w, h), dict(IDEAL))]
        control.append(('v', w, '0', float(slopes[k])))
    if slopes[-1] != 0.0:
        ramp('xe', 1, xs[-1], slopes[-1])
    return parts, control, const


def pwlmap_network(xs, ys):
    """pins inp, inn, out: v(out) = f(v(inp) - v(inn))"""
    parts, control, const = _ramps(('inp', 'inn'), xs, ys)
    return parts + [part('e', '', ('out', '0'), control=control, const=const)]


def limiter_network(lower, upper):
    return pwlmap_network([lower - 1.0, lower, upper, upper + 1.0], [lower, lower, upper, upper])


def pwlr_network(vs, is_):
    """pins p, n: the current i(v(p) - v(n)) from p through the element to n"""
    parts, control, const = _ramps(('p', 'n'), vs, is_)
    return parts + [part('g', '', ('p', 'n'), control=control, const=const)]


def lq_network(i_pts, flux_pts, i0):
    """pins p, n: v(p, n) = d flux / dt, flux = lambda(i), i the branch current from p to n"""
    return [part('cq', 'flux', ('g', '0'), list(zip(i_pts, flux_pts)), ic=i0),
            part('g', 'gq', ('0', 'g'), control=[('v', 'p', 'n', 1.0)]),
            part('g', '', ('p', 'n'), control=[('v', 'g', '0', 1.0)])]


def ramp_pairs(circuit):
    """{pair name: (element, breakpoint)} of every ramp in circuit (module docstring): element is the name the
    segment element was created with ('<name>' of PWLR and of a device, '<name>' of a signal element whose network is
    stamped as '<name>.m'), breakpoint the input value x_k at which the ramp starts"""
    out = {}
    for e in circuit.elements:
        if e.kind != 'D':
            continue
        prefix, _, local = e.name.rpartition('.')
        if not prefix or not re.fullmatch(r'd[0-9]+', local):
            continue
        source = '%s.e%s' % (prefix, local[1:])
        if source not in circuit or circuit[source].kind != 'E':
            continue
        owner = prefix[:-2] if (prefix.endswith('.m') and prefix[:-2] in circuit and
                                circuit[prefix[:-2]].kind == 'LTI') else prefix
        out[e.name] = (owner, -float(circuit[source].val))
    return out


def stamp(circuit, name, parts, pins):
    """add the parts to circuit: part 'l' is element '<name>.<l>' ('' is '<name>'), local node n is pins[n], '0' or
    '<name>.<n>'"""
    def node(n):
        return '0' if n == '0' else pins.get(n, '%s.%s' % (name, n))

    def el(local):
        return name if not local else '%s.%s' % (name, local)

    def control(p):
        out = {}
        for t in p.control:
            if t[0] == 'v':
                for nd, s in ((node(t[1]), t[3]), (node(t[2]), -t[3])):
                    if nd != '0':
                        out['v(%s)' % nd] = out.get('v(%s)' % nd, 0.0) + s
            else:
                out[el(t[1]) + '.i'] = out.get(el(t[1]) + '.i', 0.0) + t[2]
        if p.const:
            out['1'] = p.const
        return out or {'1': 0.0}
    for p in parts:
        nm, nd = el(p.local), [node(n) for n in p.nodes]
        if p.kind == 'r':
            circuit.R(nm, *nd, p.value)
        elif p.kind == 'c':
            circuit.C(nm, *nd, p.value, v0=p.ic)
        elif p.kind == 'v':
            circuit.V(nm, *nd, p.value)
        elif p.kind == 'i':
            circuit.I(nm, *nd, p.value)
        elif p.kind == 'd':
            circuit.D(nm, *nd, p.value['vf'], p.value['ron'], p.value['roff'])
        elif p.kind == 'cq':
            circuit.CQ(nm, *nd, p.value, v0=p.ic)
        elif p.kind in 'eg':
            (circuit.E if p.kind == 'e' else circuit.G)(nm, *nd, control(p))
        else:
            raise AssertionError(p.kind)


class SegmentElements(object):
    """the segment elements of pwlsim.Circuit (module docstring)"""

    def _signal_element(self, name, input, parts):
        """an element of a signal input: the input expression drives the internal node '<name>.inp' (an E source),
        the parts' out node is '<name>.out', read as output '<name>.y0' (a block without state)"""
        from .elements import control_terms
        terms, const = control_terms(name, input)
        ctrl = {}
        for nm, c in terms:
            ctrl[nm] = ctrl.get(nm, 0.0) + c
        if const:
            ctrl['1'] = const
        self.E(name + '.in', name + '.inp', '0', ctrl or {'1': 0.0})
        out = name + '.out'
        stamp(self, name + '.m', parts, {'inp': name + '.inp', 'inn': '0', 'out': out})
        self.LTI(name, [{'v(%s)' % out: 1.0}], np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), [[1.0]])
        return name

    def PWLMap(self, name, input, xs, ys):
        """y = f(input), f the PWL function through (xs, ys) (xs strictly increasing), end segments continued with
        their slopes; output '<name>.y0'"""
        V.name(name)
        xs, ys = breakpoints(name, xs, ys)
        return self._signal_element(name, input, pwlmap_network(xs, ys))

    def Limiter(self, name, input, lower, upper):
        """y = min(max(input, lower), upper); output '<name>.y0'"""
        V.name(name)
        lower, upper = V.real(name, 'lower', lower), V.real(name, 'upper', upper)
        V.ordered(name, 'lower', lower, 'upper', upper)
        breakpoints(name, [lower, upper], [lower, upper], ('lower', 'upper'))      # the same resolvable width
        return self._signal_element(name, input, limiter_network(lower, upper))

    def PWLR(self, name, p, n, v_pts, i_pts):
        """piecewise-linear resistor: the current i(v) from p through the element to n follows the points (v_pts
        strictly increasing, i strictly increasing with v: a passive characteristic with a unique solution), the end
        segments continued with their slopes; the branch current is '<name>.i'"""
        V.name(name)
        vs, is_ = breakpoints(name, v_pts, i_pts, ('v_pts', 'i_pts'))
        if np.any(np.diff(is_) <= 0):
            V.refuse(name, 'i_pts', list(is_), 'must increase strictly with v')
        stamp(self, name, pwlr_network(vs, is_), {'p': self._n(p), 'n': self._n(n)})
        return name

    def LQ(self, name, p, n, i_pts, flux_pts, i0=0.0):
        """flux-defined PWL inductor: flux lambda(i) through the points (i_pts, flux_pts), through the origin and
        strictly increasing in both (a saturating inductor: smaller slopes at large |i|); v = d lambda / dt; the
        branch current is '<name>.i'; state '<name>.flux.q' (the flux); i0: the current at t = 0"""
        V.name(name)
        i_pts, flux_pts = breakpoints(name, i_pts, flux_pts, ('i_pts', 'flux_pts'))
        V.charge_curve(name, list(zip(i_pts, flux_pts)))
        stamp(self, name, lq_network(i_pts, flux_pts, V.real(name, 'i0', i0)), {'p': self._n(p), 'n': self._n(n)})
        return name

    def RateLimiter(self, name, input, rise, fall, y0=0.0):
        """y follows input with -fall <= dy/dt <= rise (input units per second): a mode block (module docstring);
        output '<name>.y0', state '<name>.x0' (the output, y0 at t = 0)"""
        V.name(name)
        rise = V.real(name, 'rise', rise, lo=0.0, lo_open=True)
        fall = V.real(name, 'fall', fall, lo=0.0, lo_open=True)
        y0 = V.real(name, 'y0', y0)
        return self._mode_block(name, input, 0.0, y0, ('rate', rise, fall), ('RateLimiter', rise, fall))

    def _clamped_integrator(self, name, input, gain, x0, lower, upper):
        """Circuit.Integrator with a finite limit: a mode block (module docstring); state '<name>.x0'"""
        if not lower <= x0 <= upper:
            V.refuse(name, 'x0', x0, 'must lie in [lower, upper] = [%r, %r]' % (lower, upper))
        return self._mode_block(name, input, gain, x0, ('clamp', gain, lower, upper),
                                ('Integrator', gain, lower, upper))

    def _mode_block(self, name, input, gain, x0, segment, origin):
        """the one-state block x' = gain u, y = x of the mode block (the rows of its other modes: mna.state_space_rows)"""
        r = self.LTI(name, [input], [[0.0]], [[gain]], [[1.0]], [[0.0]], [x0])
        p = self._byname[name].p
        p['segment'] = segment
        p['origin'] = origin
        return r


NETWORKS = {'pwlmap': pwlmap_network, 'limiter': limiter_network, 'pwlr': pwlr_network, 'lq': lq_network}


# =============================================================================================
# mode blocks in the compiled network
# =============================================================================================
class SegmentBlock(object):
    """one mode block of a compiled network: name, kind (CLAMP / RATE), x (state index), p (CLAMP: gain, lower, upper;
    RATE: rise, fall), coef (its input over the outputs) and const (the input's constant)"""
    __slots__ = ('name', 'kind', 'x', 'p', 'coef', 'const')


def compile_blocks(net):
    """[SegmentBlock] of the network's mode blocks in block order (after mna.control_rows has checked the inputs)"""
    out = []
    for b in net.blocks:
        seg = b.p.get('segment')
        if seg is None:
            continue
        sb = SegmentBlock()
        sb.name = b.name
        sb.kind = CLAMP if seg[0] == 'clamp' else RATE
        sb.x = net.blk_x[b.name]
        sb.p = tuple(float(v) for v in seg[1:])
        (terms, c0), = b.p['inputs']
        coef = np.zeros(net.n_out)
        for nm, c in terms:
            coef[net.out_index[nm]] += c
        sb.coef, sb.const = coef, float(c0)
        out.append(sb)
    return out


def mode_names(net, key):
    """'name:mode' of the mode blocks of a key (describe_key)"""
    words = {CLAMP: ('free', 'upper', 'lower'), RATE: ('tracking', 'rising', 'falling')}
    return ['%s:%s' % (sb.name, words[sb.kind][key[net.moff + j]]) for j, sb in enumerate(net.seg)]


def clamp_mode(sb, x):
    """the mode of a clamped integrator from its state: at a limit (CLAMP_POSITION_RTOL) held, else free"""
    gain, lower, upper = sb.p
    band = CLAMP_POSITION_RTOL * max(abs(x), *(abs(v) for v in (lower, upper) if math.isfinite(v)))
    if math.isfinite(upper) and x >= upper - band:
        return 1
    if math.isfinite(lower) and x <= lower + band:
        return 2
    return 0


def flow_rows(net, key):
    """(Dsel, Ddir) of configuration key: the network's rows with the rows of the held integrators 0 and the slewing
    rate limiters' constant rates (the tracking rows are set after the solve: tracking_rows)"""
    Dsel, Ddir = net.Dsel, net.Ddir
    copied = False
    for j, sb in enumerate(net.seg):
        m = key[net.moff + j]
        if m == 0:
            continue
        if not copied:
            Dsel, Ddir = Dsel.copy(), Ddir.copy()
            copied = True
        Dsel[sb.x] = 0.0
        Ddir[sb.x] = 0.0
        if sb.kind == RATE:
            Ddir[sb.x, net.n + net.ic] = sb.p[0] if m == 1 else -sb.p[1]
    return Dsel, Ddir


def tracking_states(net, key):
    """state indices of the rate limiters tracking in configuration key"""
    return [sb.x for j, sb in enumerate(net.seg) if sb.kind == RATE and key[net.moff + j] == 0]


def input_rows(net, Y):
    """the mode blocks' inputs u = U z of a configuration with output rows Y (nmode x N, the constant on the '1'
    column)"""
    U = np.zeros((len(net.seg), net.N))
    for j, sb in enumerate(net.seg):
        U[j] = sb.coef @ Y
        U[j, net.n + net.ic] += sb.const
    return U


def _tracking_solve(net, key, T, A, B):
    """X with (I - R_TT) X = B for the tracking set T (A = I - R_TT); a loop of gain 1 is a SingularConfigError"""
    if A.shape[0] == 1:
        if abs(A[0, 0]) > TRACKING_LOOP_RCOND:
            return B / A[0, 0]
    else:
        s = np.linalg.svd(A, compute_uv=False)
        if s[-1] > TRACKING_LOOP_RCOND * s[0]:
            return np.linalg.solve(A, B)
    raise SingularConfigError('singular configuration [%s]: the rate limiters %s track their inputs through a loop of '
                              'gain 1 (y = u has no unique solution)'
                              % (net.describe_key(key), [net.seg[j].name for j in T]))


def tracking_rows(net, key, AB, U):
    """the rows x_T' = u_T' of the tracking rate limiters, in place in AB (n x N): (I - R_TT) x_T' = R_T,other AB_other
    with R the input rows U restricted to the states"""
    T = [j for j, sb in enumerate(net.seg) if sb.kind == RATE and key[net.moff + j] == 0]
    if not T:
        return
    xs = [net.seg[j].x for j in T]
    R = U[T][:, :net.n].copy()
    A = np.eye(len(T)) - R[:, xs]
    R[:, xs] = 0.0
    AB[xs] = _tracking_solve(net, key, T, A, R @ AB)


def anchor(net, a, z, Jz):
    """the held values of configuration a's modes (module docstring, Anchors): returns (z, Jz) with the states of the
    held integrators at their limits and of the tracking rate limiters at their inputs, the Jacobian rows alike; z and
    Jz are returned as they are when no state moves"""
    if not net.seg:
        return z, Jz
    key = a.key
    T, xs = [], []
    held = []
    for j, sb in enumerate(net.seg):
        m = key[net.moff + j]
        if sb.kind == CLAMP:
            if m:
                held.append((sb.x, sb.p[2] if m == 1 else sb.p[1]))
        elif m == 0:
            T.append(j)
            xs.append(sb.x)
    if not held and not T:
        return z, Jz
    zn = z.copy()
    Jn = None if Jz is None else Jz.copy()
    for x, v in held:
        zn[x] = v
        if Jn is not None:
            Jn[x] = 0.0
    if T:
        R = a.seg_u[T].copy()
        A = np.eye(len(T)) - R[:, xs]
        R[:, xs] = 0.0
        zn[xs] = _tracking_solve(net, key, T, A, (R @ zn)[:, None])[:, 0]
        if Jn is not None:
            Jn[xs] = _tracking_solve(net, key, T, A, R @ Jn)
    if np.array_equal(zn, z) and (Jz is None or np.array_equal(Jn, Jz)):
        return z, Jz
    return zn, Jn


def mode_target(event):
    """the mode an event id (kind, block, sign) of a mode guard names"""
    kind, _, sign = event
    if kind in (EV_HOLD, EV_SLEW):
        return 1 if sign > 0 else 2
    return 0


def _resolved_rise(a, row, z):
    """the sign of the first resolved Lie derivative of the guard row at z is positive (the arithmetic bound
    4 N eps sum |c||z| at every order, as charge departures)"""
    norm = np.linalg.norm(a.M, 1)
    if norm == 0.0:
        return False
    generator = a.M / norm
    derivative = row
    for _ in range(z.size):
        derivative = derivative @ generator
        slope = derivative @ z
        error = (4 * z.size * MACHINE_EPSILON) * (np.abs(derivative) @ np.abs(z))
        if abs(slope) > error:
            return slope > 0.0
    return False


def departures(net, a, z, time_tolerance):
    """[(block index, mode)] of the mode blocks that leave their mode in configuration a at z (module docstring,
    Instant): a tracking rate limiter away from its input, else the first guard of the block resolved positive"""
    out = []
    if not net.seg:
        return out
    arith = 4 * z.size * MACHINE_EPSILON
    done = set()
    for j, sb in enumerate(net.seg):
        if sb.kind == RATE and a.key[net.moff + j] == 0:
            u = a.seg_u[j]
            d = z[sb.x] - u @ z
            band = (RESOLUTION_RELATIVE_TOLERANCE * (abs(z[sb.x]) + np.abs(u) @ np.abs(z))
                    + (max(sb.p) + abs(a.M[sb.x] @ z)) * time_tolerance)
            if abs(d) > band:
                out.append((j, 2 if d > 0 else 1))
                done.add(j)
    for i, event in enumerate(a.ev_id):
        if event[0] not in MODE_EVENTS or event[1] in done:
            continue
        row = a.Cev[i]
        g = row @ z
        unc = arith * (np.abs(row) @ np.abs(z))
        if g > unc or (abs(g) <= unc and _resolved_rise(a, row, z)):
            out.append((event[1], mode_target(event)))
            done.add(event[1])
    return out


def guard_rows(net, key, M, U):
    """[(row, kind, block, sign)] of the mode guards of configuration key (module docstring, Guards)"""
    out = []
    n, N, ic = net.n, net.N, net.n + net.ic
    for j, sb in enumerate(net.seg):
        m = key[net.moff + j]
        if sb.kind == CLAMP:
            gain, lower, upper = sb.p
            if m == 0:
                if math.isfinite(upper):
                    r = np.zeros(N)
                    r[sb.x] = 1.0
                    r[ic] = -upper
                    out.append((r, EV_HOLD, j, 1))
                if math.isfinite(lower):
                    r = np.zeros(N)
                    r[sb.x] = -1.0
                    r[ic] = lower
                    out.append((r, EV_HOLD, j, -1))
            elif m == 1:
                out.append((-gain * U[j], EV_RELEASE, j, 1))
            else:
                out.append((gain * U[j], EV_RELEASE, j, -1))
        else:
            rise, fall = sb.p
            if m == 0:
                r = M[sb.x].copy()
                r[ic] -= rise
                out.append((r, EV_SLEW, j, 1))
                r = -M[sb.x]
                r[ic] -= fall
                out.append((r, EV_SLEW, j, -1))
            else:
                r = -U[j]
                r[sb.x] += 1.0
                out.append((r if m == 1 else -r, EV_TRACK, j, 1 if m == 1 else -1))
    return out
