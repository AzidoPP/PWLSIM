import numpy as np
from .errors import InputError, PWLError
from .netlist import Circuit


class SymmetryState:
    """Current declared half-period permutation."""
    permutation = None


def declare_symmetry(net, circuit, triggers, state, check_schedule, check_trajectory,
        pairs=(), nodes=(), negate=(), keep=(), check=True):
    """declare the half-period symmetry of a symmetric converter, x(T/2) = S x(0) on the
    periodic orbit, for steady_state(symmetry=True) (shooting over T/2: about half the cost).

    pairs   element pairs that exchange their roles after T/2, e.g. ('Q1', 'Q3'),
            ('D5', 'D6'), ('Cj5', 'Cj6'); a MOSFET pair also pairs its body diodes and C_oss;
            an optional third entry gives the sign of the state map (+1 / -1)
    nodes   node pairs exchanged by the mirror, e.g. ('a', 'b'), ('r1', 's0'): the sign of
            the state map of every element follows from its terminals (image terminals in
            the same order: +1, swapped: -1)
    negate  elements mapped onto themselves with the opposite sign (e.g. the series tank
            Lr, Cr between the bridge legs: i(t + T/2) = -i(t))
    keep    elements mapped onto themselves with the same sign
    Elements not mentioned map onto themselves with the sign implied by 'nodes'.  A segment
    element (pwlsim.segments: PWLR, PWLMap, Limiter) is declared by its own name, its sign
    being that of its input: a PWLR between mirrored nodes, or any of them in negate, maps the
    ramp of breakpoint x onto the ramp of -x with the complementary state (an odd
    characteristic: input u > x <=> -u < -x); keep / sign +1 maps each ramp onto the ramp of
    the same breakpoint (of the paired element).  A segment element whose image is not
    determined that way, or whose breakpoints do not correspond under the sign, is refused
    (PWLError naming it).  The gates
    are mapped through the switch pairs; the schedule must satisfy
    gate_pi(g)(t + T/2) = gate_g(t).  check=True verifies the map functionally: from the
    state after two transient periods, the run over [T/2, T] from S x equals S times the run
    over [0, T/2] from x (to 1e-8 of the state scales).
    Returns the symmetry data (dict); remove with clear_symmetry()."""
    ckt = circuit
    blk = sorted({e.name for e, k in zip(net.x_el, net.x_kind) if k in ('B', 'H')})
    gen = sorted({e.name for e, k in zip(net.x_el, net.x_kind) if k == 'G'})
    if gen:
        from .errors import SymmetryError
        raise SymmetryError('set_symmetry: the circuit has time-varying sources (%s): the half-period map of their '
                            'generator states is not declared (not supported yet)' % ', '.join(gen))
    if blk:
        from .errors import SymmetryError
        raise SymmetryError('set_symmetry: the circuit has block states or held registers (%s): their half-period '
                            'map is not declared' % ', '.join(blk))
    if triggers:
        raise PWLError('set_symmetry: state-triggered gating is not supported with the '
                       'half-period symmetry')
    sigma = {}
    for item in nodes:
        a, b = Circuit._n(item[0]), Circuit._n(item[1])
        for nd_ in (a, b):
            if nd_ == '0':
                raise PWLError('set_symmetry: ground cannot be mirrored')
            if nd_ not in net.nid:
                raise PWLError('set_symmetry: unknown node %r' % nd_)
        if (a in sigma and sigma[a] != b) or (b in sigma and sigma[b] != a):
            raise PWLError('set_symmetry: node %r mapped twice' % a)
        sigma[a], sigma[b] = b, a

    def sg(nd_):
        return sigma.get(nd_, nd_)
    emap = {}

    def add_pair(a, b, s):
        for nm in (a, b):
            if nm not in ckt:
                raise PWLError('set_symmetry: unknown element %r' % nm)
            if nm in emap:
                raise PWLError('set_symmetry: element %r declared twice' % nm)
        if ckt[a].kind != ckt[b].kind:
            raise PWLError('set_symmetry: %s (%s) and %s (%s) are of different kinds'
                           % (a, ckt[a].kind, b, ckt[b].kind))
        if ckt[a].kind in ('XF', 'K'):
            raise PWLError('set_symmetry: %s: transformers / coupling groups are mapped through '
                           'their nodes and inductors, not as pairs' % a)
        emap[a] = (b, s)
        if a != b:
            emap[b] = (a, s)
    for item in pairs:
        a, b = item[0], item[1]
        s = int(item[2]) if len(item) > 2 else None
        add_pair(a, b, s)
        if ckt[a].kind == 'SW':
            for sfx in ('.bd', '.coss'):
                ha, hb = (a + sfx) in ckt, (b + sfx) in ckt
                if ha != hb:
                    raise PWLError('set_symmetry: %s has %s%s but %s has not' % (a, a, sfx, b))
                if ha and (a + sfx) not in emap:
                    add_pair(a + sfx, b + sfx, s if sfx == '.coss' else None)
    for nm in negate:
        add_pair(nm, nm, -1)
    for nm in keep:
        add_pair(nm, nm, +1)

    def orient(nm, img):
        e, f = ckt[nm], ckt[img]
        a1, a2 = sg(e.n1), sg(e.n2)
        if (a1, a2) == (f.n1, f.n2):
            return 1
        if (a1, a2) == (f.n2, f.n1):
            return -1
        return None
    n = net.n
    S = np.zeros((n, n))
    for i, e in enumerate(net.x_el):
        img, s = emap.get(e.name, (e.name, None))
        o = orient(e.name, img)
        if s is None:
            s = o
        if s is None and net.x_kind[i] == 'Dq':
            s = 1                       # stored charge of a diode (q >= 0) maps onto its image
        if s is None:
            raise PWLError('set_symmetry: the image of %s (%s, %s-%s) is not determined by the node '
                           'map: declare it in pairs, negate or keep' % (e.name, e.kind, e.n1, e.n2))
        if net.x_kind[i] in ('CQ', 'Dq') and s != 1:
            raise PWLError('set_symmetry: %s (%s) can only be mapped with sign +1: its charge segments are indexed '
                           'from the lowest charge and are not mirrored by the half-period map' % (e.name, e.kind))
        S[net.xi[img], i] = s
    perm = {}
    for lst, tag in ((net.sw_el, 'sw'), (net.d_el, 'd'), (net.cq_el, 'cq')):
        names = [e.name for e in lst]
        p_ = np.arange(len(lst))
        for j, e in enumerate(lst):
            img = emap.get(e.name, (e.name, None))[0]
            if img not in names:
                raise PWLError('set_symmetry: the image %r of %s is not a %s' % (img, e.name, tag))
            if tag == 'd' and orient(e.name, img) not in (1, None) and \
                    emap.get(e.name, (e.name, None))[1] is None:
                raise PWLError('set_symmetry: diode %s maps onto %s with reversed polarity'
                               % (e.name, img))
            p_[j] = names.index(img)
        perm[tag] = p_
    d_flip = segment_ramp_map(ckt, net, emap, orient, perm['d'])
    gmap = {}
    for e in net.sw_el:
        img = emap.get(e.name, (e.name, None))[0]
        ga, gb = e.p['gate'], ckt[img].p['gate']
        if gmap.get(ga, gb) != gb:
            raise PWLError('set_symmetry: gate %r would map to two gates' % ga)
        gmap[ga] = gb
    gperm = np.array([net.gate_names.index(gmap.get(g, g)) for g in net.gate_names], dtype=int)
    for tag, p_ in list(perm.items()) + [('gates', gperm)]:
        if len(p_) and not np.array_equal(p_[p_], np.arange(len(p_))):
            raise PWLError('set_symmetry: the %s map is not an exchange of pairs' % tag)
    if len(d_flip) and not np.array_equal(d_flip[perm['d']], d_flip):
        raise PWLError('set_symmetry: a ramp and its image are mapped with different signs')
    if n and not np.allclose(S @ S, np.eye(n)):
        raise PWLError('set_symmetry: the state map is not an involution (S S != I)')
    sym = dict(S=S, sw=perm['sw'], d=perm['d'], d_flip=d_flip, cq=perm['cq'], gperm=gperm, ginv=gperm.copy(),
               pairs=list(pairs), nodes=list(nodes), negate=list(negate), keep=list(keep),
               version=circuit.version)
    state.permutation = sym
    check_schedule(sym)
    if check:
        err = check_trajectory(sym)
        sym['check_error'] = err
        if err > 1e-8:
            state.permutation = None
            raise PWLError('set_symmetry: the declared map is not a symmetry of the circuit: '
                           'the mirrored half-period run differs from the mapped state by %.2e '
                           '(worst %s)' % (err, sym.get('check_worst')))
    return sym


def segment_ramp_map(ckt, net, emap, orient, d_perm):
    """the ramps of the segment elements (segments.ramp_pairs) under the declared map: d_perm[j] (in place) = the
    ramp of the image breakpoint, returned flip[j] = 1 where the state is complemented (sign -1)"""
    from .segments import ramp_pairs
    flip = np.zeros(len(net.d_el), dtype=np.int32)
    ramps = ramp_pairs(ckt)
    if not ramps:
        return flip
    index = {e.name: j for j, e in enumerate(net.d_el)}
    owners = {}
    for pair, (owner, x) in ramps.items():
        owners.setdefault(owner, {})[x] = pair
    for owner, points in sorted(owners.items()):
        for pair in points.values():
            if pair in emap:
                raise PWLError('set_symmetry: %s is a ramp of the segment element %s: declare %s, not its ramps'
                               % (pair, owner, owner))
        img, s = emap.get(owner, (owner, None))
        if s is None and owner in ckt and ckt[owner].kind == 'G' and img in ckt:
            s = orient(owner, img)               # a PWLR: the sign of its terminal voltage under the node map
        bps = sorted(points)
        if s is None:
            raise PWLError('set_symmetry: the image of the segment element %s (breakpoints %s) is not determined by '
                           'the node map: declare it in pairs, negate (odd characteristic) or keep'
                           % (owner, bps))
        if img not in owners:
            raise PWLError('set_symmetry: the image %r of the segment element %s has no breakpoints' % (img, owner))
        image = owners[img]
        if sorted(s * x for x in bps) != sorted(image):
            raise PWLError('set_symmetry: the segment element %s maps onto %s with sign %+d, but its breakpoints %s '
                           'map to %s and %s has %s: the ramps do not correspond'
                           % (owner, img, s, bps, sorted(s * x for x in bps), img, sorted(image)))
        for x, pair in points.items():
            j = index[pair]
            d_perm[j] = index[image[s * x]]
            flip[j] = 1 if s < 0 else 0
    return flip


def clear_permutation(state):
    state.permutation = None


def permute_configuration(net, sym, key):
    """configuration of the mirrored state: diode states and CQ segments exchanged with their
    images (an involution: the same map in both directions), the ramps of an odd segment element
    with the complementary state (d_flip); switch states follow the gates"""
    nsw, nd = net.nsw, net.nd
    k = list(key)
    new = list(key)
    flip = sym.get('d_flip')
    for j in range(nsw):
        new[sym['sw'][j]] = k[j]
    for j in range(nd):
        new[nsw + sym['d'][j]] = (1 - k[nsw + j]) if flip is not None and flip[j] else k[nsw + j]
    for c in range(net.ncq):
        new[nsw + nd + sym['cq'][c]] = k[nsw + nd + c]
    return tuple(new)


def check_half_trajectory(net, period, propagate, scale_vector, sym, x=None, nper=2):
    """functional check of the declared symmetry: from a state x (default: after nper
    transient periods from the element initial conditions) simulate [0, T/2] -> x1, and from
    S x simulate [T/2, T] -> x2; a symmetry gives x2 = S x1.  Returns max |x2 - S x1| / scale
    (scale = running maximum of each state, at least the engine's stored-energy / circuit scale of
    that state, floored at 1e-6 of the largest state of its kind)."""
    n = net.n
    if n == 0:
        return 0.0
    T = period
    S = sym['S']
    if x is None:
        x = net.x0_default.copy()
        for _ in range(nper):
            x = propagate(x, 0.0, T, None)['x']
    o1 = propagate(x, 0.0, 0.5 * T, None)
    x1 = o1['x']
    o2 = propagate(S @ x, 0.5 * T, T, None)
    x2 = o2['x']
    sc = np.maximum(np.abs(x1), np.abs(x2))
    sc = np.maximum(sc, np.abs(x))
    sc = np.maximum(sc, scale_vector())    # running maxima, energy and floor scales
    kinds = np.array(net.x_kind)
    for k in set(net.x_kind):
        sel = kinds == k
        sc[sel] = np.maximum(sc[sel], 1e-6 * sc[sel].max() + 1e-300)
    e = np.abs(x2 - S @ x1) / sc
    i = int(np.argmax(e))
    sym['check_worst'] = '%s: %.6g (mirrored run) vs %.6g (S x(T/2))' % (net.x_names[i], x2[i],
                                                                      (S @ x1)[i])
    return float(e.max())


def check_half_schedule(period, edges, gate_names, values_at, sym):
    """gate_pi(g)(t + T/2) = gate_g(t) at the midpoints of all constant pieces"""
    T = period
    ts = sorted(set([0.0] + [te for (te, _, _) in edges] +
                    [(te + 0.5 * T) % T for (te, _, _) in edges] + [0.5 * T]))
    ts.append(T)
    gp = sym['gperm']
    for t_a, t_b in zip(ts[:-1], ts[1:]):
        if t_b - t_a <= 1e-12 * T:
            continue
        tm = 0.5 * (t_a + t_b)
        g1 = values_at(tm)
        g2 = values_at(tm + 0.5 * T)
        if not np.array_equal(g2[gp], g1):
            raise InputError('set_symmetry: the gate schedule is not half-period symmetric under '
                           'the gate map at t = %.6g s (gates %s, after T/2 mapped %s)'
                           % (tm, dict(zip(gate_names, g1.tolist())),
                              dict(zip(gate_names, g2[gp].tolist()))))


def select_symmetry(state, circuit, triggers, check_schedule, symmetry):
    if not symmetry:
        return None
    sym = symmetry if isinstance(symmetry, dict) else state.permutation
    if sym is None:
        raise InputError('steady_state(symmetry=True) needs set_symmetry() first')
    if sym.get('version') != circuit.version:
        raise InputError('the circuit changed structurally after set_symmetry(): call it again')
    if triggers:
        raise InputError('the half-period symmetry does not support state-triggered gating')
    check_schedule(sym)
    return sym
