"""Test circuits (element tuples of mp_reference).  Each returns (elements, gates, T)."""
INF = float('inf')


def share2d(r, T=1e-3, roff=INF):
    """C1 10 V closes through S (r) at T/2 onto Cb; D1 (0.5 V, r) to C_c1, D2 (2.0 V, 3 r) to C_c2, loads"""
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0),
          ('SW', 'S', 'a', 'b', r, roff, 'g'),
          ('C', 'Cb', 'b', '0', 1e-6, 0.0), ('R', 'Rb', 'b', '0', 1e3),
          ('D', 'D1', 'b', 'c1', 0.5, r, roff), ('C', 'Cc1', 'c1', '0', 1e-6, 0.0), ('R', 'Rc1', 'c1', '0', 1e3),
          ('D', 'D2', 'b', 'c2', 2.0, 3 * r, roff), ('C', 'Cc2', 'c2', '0', 0.5e-6, 0.0), ('R', 'Rc2', 'c2', '0', 2e3)]
    return el, {'g': [(0.5 * T, T)]}, T


def pump(r):
    """Loaded two-diode pump with a 10 V supply charging C1 through 1 kohm."""
    el, gates, period = share2d(r)
    el[0] = (*el[0][:5], 5.0)
    return [('V', 'Vs', 's', '0', 10.0), ('R', 'Rs', 's', 'a', 1e3), *el], gates, period


def dip(r1, r2, vcl, rd, T=1e-3):
    """C1 10 V closes through S (r1) at T/2 onto Cb (0.1 uF); Cb -> Cc (1 uF) through r2; clamp D (vf 0, rd) from b to a
    source vcl.  v_b overshoots (peak below 10/1.1) and settles at 10/2.1."""
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0),
          ('SW', 'S', 'a', 'b', r1, INF, 'g'),
          ('C', 'Cb', 'b', '0', 0.1e-6, 0.0),
          ('R', 'R2', 'b', 'c', r2),
          ('C', 'Cc', 'c', '0', 1e-6, 0.0),
          ('D', 'Dcl', 'b', 'k', 0.0, rd, INF),
          ('V', 'Vcl', 'k', '0', vcl),
          ('R', 'Rl', 'c', '0', 1e4)]
    return el, {'g': [(0.5 * T, T)]}, T


def dip_peak(r1, r2):
    """peak of v_b without the clamp (mpmath)"""
    import mpmath as mp
    from . import mp_reference as refnet
    el, g, T = dip(r1, r2, 1e6, 1.0)
    net = refnet.Net(el)
    M, rows = net.solve_mode({'g': 1}, {'Dcl': False})
    z = mp.matrix([10, 0, 0, 1])
    md = refnet.Modal(M, z)
    r = rows['Cb'][0]
    # maximum on a geometric grid then golden refinement
    fastest = max(abs(m) for m in md.mu)
    t = mp.mpf('1e-3') / fastest
    best = (mp.mpf(-1), t)
    while t < 1e3 / fastest:
        v = md.value(r, t)
        if v > best[0]:
            best = (v, t)
        t *= mp.mpf('1.01')
    lo, hi = best[1] / mp.mpf('1.02'), best[1] * mp.mpf('1.02')
    f = lambda s: -md.value(r, s)
    for _ in range(200):
        a = lo + (hi - lo) * mp.mpf('0.382')
        b = lo + (hi - lo) * mp.mpf('0.618')
        if f(a) < f(b):
            hi = b
        else:
            lo = a
    return md.value(r, (lo + hi) / 2), (lo + hi) / 2


def buck_dcm(r_on, roff, T=10e-6, duty=0.3, n=1):
    el = [('V', 'Vin', 'in', '0', 12.0),
          ('SW', 'S', 'in', 'sw', r_on, roff, 'g'),
          ('D', 'D', '0', 'sw', 0.5, r_on, roff),
          ('L', 'L', 'sw', 'o', 10e-6, 0.0),
          ('C', 'Co', 'o', '0', 10e-6, 5.0),
          ('R', 'Rl', 'o', '0', 50.0)]
    return el, {'g': [(0.0, duty * T)]}, T


def boost_snub(r, T=10e-6, duty=0.5, cs=1e-9, roff=1e9):
    el = [('V', 'Vin', 'in', '0', 12.0),
          ('L', 'L', 'in', 'x', 10e-6, 2.0),
          ('SW', 'S', 'x', '0', r, roff, 'g'),
          ('C', 'Cs', 'x', '0', cs, 0.0),
          ('D', 'D', 'x', 'o', 0.5, 1e-2, roff),
          ('C', 'Co', 'o', '0', 10e-6, 20.0),
          ('R', 'Rl', 'o', '0', 20.0)]
    return el, {'g': [(0.0, duty * T)]}, T


def dip2(r1, r2, vcl, rd, T=1e-3, Rl=2.0 ** 13):
    """dip with conductances that sum exactly in double (powers of two): no stamping rounding"""
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0),
          ('SW', 'S', 'a', 'b', r1, INF, 'g'),
          ('C', 'Cb', 'b', '0', 0.1e-6, 0.0),
          ('R', 'R2', 'b', 'c', r2),
          ('C', 'Cc', 'c', '0', 1e-6, 0.0),
          ('D', 'Dcl', 'b', 'k', 0.0, rd, INF),
          ('V', 'Vcl', 'k', '0', vcl),
          ('R', 'Rl', 'c', '0', Rl)]
    return el, {'g': [(0.5 * T, T)]}, T


def dip2_peak(r1, r2):
    import mpmath as mp
    from . import mp_reference as refnet
    el, g, T = dip2(r1, r2, 1e6, 1.0)
    net = refnet.Net(el)
    M, rows = net.solve_mode({'g': 1}, {'Dcl': False})
    md = refnet.Modal(M, mp.matrix([10, 0, 0, 1]))
    r = rows['Cb'][0]
    fastest = max(abs(m) for m in md.mu)
    t = mp.mpf('1e-3') / fastest
    best = (mp.mpf(-1), t)
    while t < 1e3 / fastest:
        v = md.value(r, t)
        if v > best[0]:
            best = (v, t)
        t *= mp.mpf('1.01')
    lo, hi = best[1] / mp.mpf('1.02'), best[1] * mp.mpf('1.02')
    f = lambda s: -md.value(r, s)
    for _ in range(200):
        a = lo + (hi - lo) * mp.mpf('0.382')
        b = lo + (hi - lo) * mp.mpf('0.618')
        if f(a) < f(b):
            hi = b
        else:
            lo = a
    return md.value(r, (lo + hi) / 2), (lo + hi) / 2


def three_diode_loop(r, T=0.7e-3):
    """a capacitor closes through a switch onto three diodes in a loop (other values, finite r_off); the switch opens
    while two diodes conduct: the configuration after that gate edge reads their currents through r"""
    el = [('C', 'C1', 'a', '0', 2.2e-6, 7.3), ('SW', 'S', 'a', 'b', 0.6 * r, 1e11, 'g'),
          ('C', 'Cb', 'b', '0', 0.47e-6, 0.25), ('R', 'Rb', 'b', '0', 2.7e3),
          ('D', 'D1', 'b', 'c1', 0.3, 1.7 * r, 1e11), ('C', 'Cc1', 'c1', '0', 0.68e-6, 0.1), ('R', 'Rc1', 'c1', '0', 1.5e3),
          ('D', 'D2', 'b', 'c2', 1.1, 0.4 * r, 1e11), ('C', 'Cc2', 'c2', '0', 0.33e-6, 0.0), ('R', 'Rc2', 'c2', '0', 3.3e3),
          ('D', 'D3', 'c1', 'c2', 0.2, 2.3 * r, 1e11)]
    return el, {'g': [(0.37 * T, 0.81 * T)]}, T
