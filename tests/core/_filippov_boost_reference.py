"""Independent high-precision Filippov solution of a peak-current boost with a sliding current limit.

Circuit: V_in into L (current i) to the switch node; an ideal switch from the switch node to ground, gated by a
reset-dominant latch q; an ideal diode from the switch node to the output (C, voltage v, in parallel with R).  A clock
of period T is high on [k T, k T + T/2) and sets the latch (an edge at k T; the latch holds its bit when the clock is
low); a comparator on i with threshold I and no hysteresis resets it (reset dominates while both are asserted).

Fields, from Kirchhoff's laws (state x = (i, v)):
    on   (switch closed, diode blocking: v > 0):     L i' = V_in,       C v' = -v / R
    off  (switch open, diode conducting, i > 0):     L i' = V_in - v,   C v' = i - v / R
    dcm  (switch open, i = 0, diode blocking: v >= V_in):  i' = 0,      C v' = -v / R
    sliding on the surface g = i - I = 0 (clock high, the comparator resets and the latch sets again at once):
         x' = (1 - mu) f_on + mu f_off,  mu = g'_on / (g'_on - g'_off)   (Filippov's convex combination; here
         affine in the switch, so Utkin's equivalent control is the same field); mu is the share of 'off'.
    The surface is attractive iff g'_on > 0 and g'_off < 0 (checked at every entry); the segment ends at mu = 0
    (g'_on = 0) or mu = 1 (g'_off = 0) or at the clock's falling edge (no set: the latch stays reset, 'off').

Integration: mpmath at DPS digits, a Taylor series of order ORDER per step (coefficients by the recurrence of the
field; for the sliding field mu is the series quotient of two affine series), the step chosen so that the last two
terms stay below 10^-(DPS-6) of the state scale; event functions (affine in x) are polynomials in the step and their
first sign change is located by bisection to the working precision; clock edges are step ends.
Self-check: on the sliding segments C v v' = V_in I - v^2 / R exactly (d(v^2)/dt is affine in v^2): the closed form
v^2(t) = u_inf + (v0^2 - u_inf) exp(-2 t / (R C)), u_inf = V_in I R, is compared with the Taylor solution.

    solve(t_end, params=None, start=None) -> dict(t, x=(i, v) mpf, mode, segments=[dict(mode, t0, t1, x0, x1,
        mu_min, mu_max)], closed_form_dev=largest relative deviation of the sliding self-check);
        start=dict(t, x, mode) continues from an earlier result (a perturbed state: sensitivities)
"""
from __future__ import annotations

import mpmath as mp

DPS = 40
ORDER = 36
SCAN = 24                     # sign samples per step for the first root of an event polynomial

PARAMS = dict(vin=5.0, L=22e-6, C=100e-6, R=20.0, I=2.8, T=1e-5, i0=0.0, v0=5.0)


class _Circuit:
    def __init__(self, p):
        f = lambda k: mp.mpf(p[k])          # the binary double values of the parameters, exactly
        self.vin, self.L, self.C, self.R, self.I, self.T = (f(k) for k in ('vin', 'L', 'C', 'R', 'I', 'T'))
        z = mp.mpf(0)
        # affine fields x' = A x + b, x = (i, v)
        self.fields = {
            'on': (((z, z), (z, -1 / (self.R * self.C))), (self.vin / self.L, z)),
            'off': (((z, -1 / self.L), (1 / self.C, -1 / (self.R * self.C))), (self.vin / self.L, z)),
            'dcm': (((z, z), (z, -1 / (self.R * self.C))), (z, z)),
        }
        self.c = (mp.mpf(1), z)               # surface normal: g = i - I

    def rate(self, mode, x):
        A, b = self.fields[mode]
        return [A[r][0] * x[0] + A[r][1] * x[1] + b[r] for r in range(2)]

    def g_rate(self, mode, x):
        r = self.rate(mode, x)
        return self.c[0] * r[0] + self.c[1] * r[1]


def _series(ckt, mode, x0):
    """Taylor coefficients X[k] (k = 0..ORDER) of the solution from x0 under the field of mode, and the series of mu
    for the sliding mode"""
    n = ORDER
    X = [list(x0)] + [[mp.mpf(0), mp.mpf(0)] for _ in range(n)]
    M = []
    if mode != 'slide':
        A, b = ckt.fields[mode]
        for k in range(n):
            for r in range(2):
                d = A[r][0] * X[k][0] + A[r][1] * X[k][1] + (b[r] if k == 0 else 0)
                X[k + 1][r] = d / (k + 1)
        return X, M
    (Aa, ba), (Ab, bb) = ckt.fields['on'], ckt.fields['off']
    c = ckt.c
    FA, DF, N, Dn = [], [], [], []
    for k in range(n):
        fa = [Aa[r][0] * X[k][0] + Aa[r][1] * X[k][1] + (ba[r] if k == 0 else 0) for r in range(2)]
        fb = [Ab[r][0] * X[k][0] + Ab[r][1] * X[k][1] + (bb[r] if k == 0 else 0) for r in range(2)]
        FA.append(fa)
        DF.append([fb[r] - fa[r] for r in range(2)])
        N.append(c[0] * fa[0] + c[1] * fa[1])                       # g'_on
        Dn.append(c[0] * (fa[0] - fb[0]) + c[1] * (fa[1] - fb[1]))  # g'_on - g'_off
        M.append((N[k] - mp.fsum(Dn[j] * M[k - j] for j in range(1, k + 1))) / Dn[0])
        for r in range(2):
            d = FA[k][r] + mp.fsum(M[j] * DF[k - j][r] for j in range(k + 1))
            X[k + 1][r] = d / (k + 1)
    return X, M


def _poly(coef, tau):
    s = mp.mpf(0)
    for a in reversed(coef):
        s = s * tau + a
    return s


def _step_size(X, scale, h_max):
    eps = mp.mpf(10) ** (-(DPS - 6))
    h = h_max
    for k in (ORDER - 1, ORDER):
        a = max(abs(X[k][0]) / scale[0], abs(X[k][1]) / scale[1])
        if a > 0:
            h = min(h, (eps / a) ** (mp.mpf(1) / k))
    return h


def _first_root(G, h, direction, sign0):
    """first tau in (0, h] where the polynomial G leaves sign0 through zero in the given direction (+1 rising,
    -1 falling, 0 either); None if it does not"""
    prev_t, prev = mp.mpf(0), sign0
    for j in range(1, SCAN + 1):
        t = h * j / SCAN
        val = _poly(G, t)
        s = 1 if val > 0 else -1 if val < 0 else 0
        if s != prev:
            if direction * prev <= 0 and prev != 0:
                if s == 0:
                    return t
                lo, hi = prev_t, t
                for _ in range(mp.mp.prec + 4):
                    mid = (lo + hi) / 2
                    vm = _poly(G, mid)
                    if (vm > 0) - (vm < 0) == prev:
                        lo = mid
                    else:
                        hi = mid
                return hi
            prev = s
        prev_t = t
    return None


def _sign_start(G, scale):
    """sign of an event polynomial just after tau = 0 (from the first nonzero coefficient beyond the rounding)"""
    tiny = mp.mpf(10) ** (-(DPS - 8)) * scale
    for a in G:
        if abs(a) > tiny:
            return 1 if a > 0 else -1
        tiny = 0
    return 0


def _on_grid(t, T):
    """a time given in double precision within 1e-9 T of a clock edge (a multiple of T / 2) is that edge"""
    k = mp.nint(2 * t / T)
    return k * T / 2 if abs(t - k * T / 2) <= T * mp.mpf('1e-9') else t


def solve(t_end, params=None, start=None):
    p = dict(PARAMS, **(params or {}))
    with mp.workdps(DPS):
        ckt = _Circuit(p)
        T, I, vin = ckt.T, ckt.I, ckt.vin
        t_end = _on_grid(mp.mpf(t_end), T)
        scale = (I, max(vin, mp.mpf(1)))
        if start is None:
            x = [mp.mpf(p['i0']), mp.mpf(p['v0'])]
            t = mp.mpf(0)
            mode = 'on' if x[0] < I else 'off'      # the clock edge at t = 0 sets the latch
        else:                                       # a continued run: (t, x, mode) of an earlier result
            t, x, mode = _on_grid(mp.mpf(start['t']), T), [mp.mpf(v) for v in start['x']], start['mode']
            if t == mp.nint(t / T) * T and mode in ('off', 'dcm') and x[0] < I:
                mode = 'on'                         # a start on a rising clock edge: the latch sets
        segments = []
        seg = dict(mode=mode, t0=t, x0=list(x), mu=[])
        worst = mp.mpf(0)

        def close(t1, x1):
            mu = seg.pop('mu')
            seg.update(t1=t1, x1=list(x1), mu_min=min(mu) if mu else None, mu_max=max(mu) if mu else None)
            segments.append(dict(seg))

        def attractive(x_):
            return ckt.g_rate('on', x_) > 0 and ckt.g_rate('off', x_) < 0

        while t < t_end:
            k = int(mp.floor(t / T * (1 + mp.mpf(10) ** (-DPS + 5))))
            high = t < k * T + T / 2
            t_edge = min(k * T + T / 2 if high else (k + 1) * T, t_end)
            X, M = _series(ckt, mode, x)
            h = min(_step_size(X, scale, t_edge - t), t_edge - t)
            # event functions of the mode: (name, coefficients, direction)
            gi = [X[j][0] - (I if j == 0 else 0) for j in range(ORDER + 1)]
            events = []
            if mode == 'on':
                events.append(('i=I', gi, +1))
            elif mode == 'off':
                events.append(('i=0', [X[j][0] for j in range(ORDER + 1)], -1))
                events.append(('i=I down', gi, -1))
            elif mode == 'dcm':
                events.append(('v=Vin', [X[j][1] - (vin if j == 0 else 0) for j in range(ORDER + 1)], -1))
            else:   # slide: mu = 0 or 1, i.e. g'_on = 0 or g'_off = 0 (affine in x along the series)
                for name, fm in (('mu=0', 'on'), ('mu=1', 'off')):
                    A, b = ckt.fields[fm]
                    G = [mp.fsum(ckt.c[r] * (A[r][0] * X[j][0] + A[r][1] * X[j][1] + (b[r] if j == 0 else 0))
                                 for r in range(2)) for j in range(ORDER + 1)]
                    events.append((name, G, 0))
            hit = None
            for name, G, direction in events:
                s0 = _sign_start(G, scale[0] if name.startswith('i') else scale[1] if name == 'v=Vin'
                                 else vin / ckt.L)
                tau = _first_root(G, h, direction, s0)
                if tau is not None and (hit is None or tau < hit[1]):
                    hit = (name, tau)
            tau = hit[1] if hit else h
            x1 = [_poly([X[j][r] for j in range(ORDER + 1)], tau) for r in range(2)]
            if mode == 'slide':
                for j in range(9):
                    seg['mu'].append(_poly(M, tau * j / 8))
                x1[0] = I
                # closed-form check of the sliding flow: v^2 affine in exp(-2 t / (R C))
                tau_rc = ckt.R * ckt.C
                u_inf = vin * I * ckt.R
                v_cf = mp.sqrt(u_inf + (x[1] ** 2 - u_inf) * mp.exp(-2 * tau / tau_rc))
                worst = max(worst, abs(v_cf - x1[1]) / abs(v_cf))
            t = t_edge if (hit is None and h == t_edge - t) else t + tau
            x = x1
            new = mode
            if hit:
                name = hit[0]
                if name == 'i=I':                   # comparator high: the latch resets
                    x[0] = I
                    new = 'slide' if (high and attractive(x)) else 'off'
                elif name == 'i=I down':            # comparator low: the latch sets if the clock is high
                    x[0] = I
                    if high:
                        if not attractive(x):
                            raise RuntimeError('surface not attractive at %s' % mp.nstr(t, 15))
                        new = 'slide'
                elif name == 'i=0':
                    x[0] = mp.mpf(0)
                    new = 'dcm'
                elif name == 'v=Vin':
                    x[1] = vin
                    new = 'off'
                elif name == 'mu=1':                # g'_off = 0: the off field leaves the surface upward
                    new = 'off'
                elif name == 'mu=0':                # g'_on = 0: the on field leaves the surface downward
                    new = 'on'
            elif t == t_edge and t < t_end:
                if high:                            # falling edge: no set; a sliding latch ends reset
                    if mode == 'slide':
                        new = 'off'
                else:                               # rising edge: the latch sets unless the comparator is high
                    if x[0] < I and mode in ('off', 'dcm'):
                        new = 'on'
                    elif x[0] == I and mode == 'off' and attractive(x):
                        new = 'slide'
            if new != mode:
                close(t, x)
                mode = new
                seg = dict(mode=mode, t0=t, x0=list(x), mu=[])
        close(t, x)
        return dict(t=t, x=x, mode=mode, segments=segments, closed_form_dev=worst)


if __name__ == '__main__':
    import sys
    import time
    t0 = time.perf_counter()
    r = solve(float(sys.argv[1]) if len(sys.argv) > 1 else 2e-4)
    sl = [s for s in r['segments'] if s['mode'] == 'slide']
    print('end', [mp.nstr(v, 25) for v in r['x']], 'segments', len(r['segments']), 'sliding', len(sl),
          'closed-form dev', mp.nstr(r['closed_form_dev'], 3), '%.1f s' % (time.perf_counter() - t0))
    for s in sl[:3] + sl[-2:]:
        print(mp.nstr(s['t0'], 20), mp.nstr(s['t1'], 20), mp.nstr(s['mu_min'], 10), mp.nstr(s['mu_max'], 10))
