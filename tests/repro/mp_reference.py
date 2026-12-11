"""Independent high-precision reference for small PWL circuits (mpmath, no pwlsim code).

Elements (tuples): ('R', name, a, b, R), ('C', name, a, b, C, v0), ('L', name, a, b, L, i0), ('V', name, a, b, E),
('SW', name, a, b, ron, roff, gate), ('D', name, a, k, vf, ron, roff).  Node '0' is ground.
Diode on: i = (v - vf)/ron; off: i = v/roff; state = on iff v > vf (switching at v = vf both ways, the
pwlsim convention).  Switch: ron when its gate is 1.
Gate schedule: dict gate -> list of (t_on, t_off) inside [0, T).

States: capacitor voltages, inductor currents.  Within a mode z' = M z, z = [x; 1]; solved by eigen-decomposition
(mpmath).  Crossings: geometric + uniform time grid, bisection.  Integrals (charge, v*i) in closed form per piece.
"""
import mpmath as mp

mp.mp.dps = 50


class Net(object):
    def __init__(self, elements):
        self.el = elements
        nodes = []
        for e in elements:
            for n in e[2:4]:
                if n != '0' and n not in nodes:
                    nodes.append(n)
        self.nodes = nodes
        self.caps = [e for e in elements if e[0] == 'C']
        self.inds = [e for e in elements if e[0] == 'L']
        self.diodes = [e for e in elements if e[0] == 'D']
        self.sws = [e for e in elements if e[0] == 'SW']
        self.nx = len(self.caps) + len(self.inds)

    def ni(self, n):
        return None if n == '0' else self.nodes.index(n)

    def solve_mode(self, gates, dmode):
        """returns (M (nx+1 square, last row 0), rows: dict name -> (v row, i row)) linear in z=[x;1]"""
        nn = len(self.nodes)
        vsrc = self.caps + [e for e in self.el if e[0] == 'V']
        nv = len(vsrc)
        dim = nn + nv
        nz = self.nx + 1
        G = mp.zeros(dim, dim)
        RHS = mp.zeros(dim, nz)

        def stamp_g(a, b, g):
            ia, ib = self.ni(a), self.ni(b)
            if ia is not None:
                G[ia, ia] += g
            if ib is not None:
                G[ib, ib] += g
            if ia is not None and ib is not None:
                G[ia, ib] -= g
                G[ib, ia] -= g

        def stamp_i(a, b, col, val):
            # current val flowing from a to b through the element (leaves a, enters b)
            ia, ib = self.ni(a), self.ni(b)
            if ia is not None:
                RHS[ia, col] -= val
            if ib is not None:
                RHS[ib, col] += val

        branch = {}
        for e in self.el:
            k = e[0]
            if k == 'R':
                stamp_g(e[2], e[3], 1 / mp.mpf(e[4]))
                branch[e[1]] = ('g', 1 / mp.mpf(e[4]), 0)
            elif k == 'SW':
                r = e[4] if gates.get(e[6], 0) else e[5]
                g = 0 if r == float('inf') else 1 / mp.mpf(r)
                stamp_g(e[2], e[3], g)
                branch[e[1]] = ('g', g, 0)
            elif k == 'D':
                on = dmode[e[1]]
                r = e[5] if on else e[6]
                g = 0 if r == float('inf') else 1 / mp.mpf(r)
                stamp_g(e[2], e[3], g)
                # i = g (v - vf) when on: a current source g vf from k to a
                if on and g != 0:
                    stamp_i(e[3], e[2], self.nx, g * mp.mpf(e[4]))
                branch[e[1]] = ('g', g, g * mp.mpf(e[4]) if on else 0)
        for j, e in enumerate(self.inds):
            col = len(self.caps) + j
            stamp_i(e[2], e[3], col, 1)
        for j, e in enumerate(vsrc):
            row = nn + j
            ia, ib = self.ni(e[2]), self.ni(e[3])
            if ia is not None:
                G[row, ia] += 1
                G[ia, row] += 1
            if ib is not None:
                G[row, ib] -= 1
                G[ib, row] -= 1
            if e[0] == 'C':
                RHS[row, j] = 1
            else:
                RHS[row, self.nx] = mp.mpf(e[4])
        W = mp.inverse(G) * RHS

        def vrow(a, b):
            r = [mp.mpf(0)] * nz
            ia, ib = self.ni(a), self.ni(b)
            for c in range(nz):
                r[c] = (W[ia, c] if ia is not None else 0) - (W[ib, c] if ib is not None else 0)
            return r

        rows = {}
        M = mp.zeros(nz, nz)
        for e in self.el:
            k = e[0]
            v = vrow(e[2], e[3])
            if k in ('R', 'SW', 'D'):
                _, g, off = branch[e[1]]
                i = [g * v[c] for c in range(nz)]
                i[self.nx] -= off
            elif k in ('C', 'V'):
                j = vsrc.index(e)
                # MNA branch current of the source row flows from a into the element... current entering node a
                # from the source equals W[row]; element current a->b through element = -W? sign: the variable is the
                # current from a through the source to b in the standard stamp (G[ia,row]=+1 means it leaves a)
                i = [W[nn + j, c] for c in range(nz)]
            elif k == 'L':
                col = len(self.caps) + self.inds.index(e)
                i = [mp.mpf(1) if c == col else mp.mpf(0) for c in range(nz)]
            rows[e[1]] = (v, i)
        for j, e in enumerate(self.caps):
            ii = rows[e[1]][1]
            for c in range(nz):
                M[j, c] = ii[c] / mp.mpf(e[4])
        for j, e in enumerate(self.inds):
            vv = rows[e[1]][0]
            for c in range(nz):
                M[len(self.caps) + j, c] = vv[c] / mp.mpf(e[4])
        return M, rows


class Modal(object):
    """z(t) = sum_i alpha_i e^{mu_i t} for every linear output r.z"""

    def __init__(self, M, z0):
        n = M.rows
        E, V = mp.eig(M)
        self.mu = E
        c = mp.lu_solve(V, z0)
        self.V, self.c = V, c
        self.n = n

    def coef(self, r):
        return [mp.fsum(r[k] * self.V[k, i] for k in range(self.n)) * self.c[i] for i in range(self.n)]

    def value(self, r, t):
        a = self.coef(r)
        return mp.re(mp.fsum(a[i] * mp.exp(self.mu[i] * t) for i in range(self.n)))

    def state(self, t):
        return [mp.re(mp.fsum(self.V[k, i] * self.c[i] * mp.exp(self.mu[i] * t) for i in range(self.n)))
                for k in range(self.n)]

    def int1(self, r, tau):
        a = self.coef(r)
        s = 0
        for i in range(self.n):
            m = self.mu[i]
            s += a[i] * (tau if abs(m) == 0 else mp.expm1(m * tau) / m)
        return mp.re(s)

    def int2(self, r1, r2, tau):
        a, b = self.coef(r1), self.coef(r2)
        s = 0
        for i in range(self.n):
            for j in range(self.n):
                m = self.mu[i] + self.mu[j]
                s += a[i] * b[j] * (tau if abs(m) == 0 else mp.expm1(m * tau) / m)
        return mp.re(s)


def simulate(elements, T, gates_sched, t_end=None, dmode0=None, log=False, grid_ratio=1.01, n_uniform=4000):
    net = Net(elements)
    t_end = T if t_end is None else t_end
    x = []
    for e in net.caps:
        x.append(mp.mpf(e[5]))
    for e in net.inds:
        x.append(mp.mpf(e[5]))
    z = mp.matrix(x + [1])
    dmode = dict((d[1], False) for d in net.diodes) if dmode0 is None else dict(dmode0)
    # gate edges
    edges = set([mp.mpf(0)])
    for g, iv in gates_sched.items():
        for a, b in iv:
            edges.add(mp.mpf(a))
            edges.add(mp.mpf(b))
    edges = sorted(t for t in edges if t < t_end)
    edges.append(mp.mpf(t_end))

    def gates_at(t):
        return dict((g, int(any(mp.mpf(a) <= t < mp.mpf(b) for a, b in iv))) for g, iv in gates_sched.items())

    charge = dict((e[1], mp.mpf(0)) for e in elements)
    energy = dict((e[1], mp.mpf(0)) for e in elements)
    events = []
    t = mp.mpf(0)
    ie = 0
    n_ev = 0
    while t < t_end:
        while ie + 1 < len(edges) and edges[ie + 1] <= t:
            ie += 1
        t_next_edge = edges[ie + 1]
        gates = gates_at(t)
        # consistent diode mode at t (flip violated diodes, one at a time, smallest index first)
        ztol = mp.mpf(10) ** (-mp.mp.dps + 15) * max([mp.mpf(1)] + [abs(q) for q in z])
        for _ in range(64):
            M, rows = net.solve_mode(gates, dmode)
            bad = None
            for d in net.diodes:
                v = mp.fsum(rows[d[1]][0][c] * z[c] for c in range(len(z)))
                vf = mp.mpf(d[4])
                if abs(v - vf) <= ztol * max(1, abs(vf)):
                    continue
                if dmode[d[1]] and v < vf:
                    bad = d
                    break
                if (not dmode[d[1]]) and v > vf:
                    bad = d
                    break
            if bad is None:
                break
            dmode[bad[1]] = not dmode[bad[1]]
            events.append((t, bad[1], int(dmode[bad[1]]), 'instant'))
        md = Modal(M, z)
        tau_max = t_next_edge - t
        # event functions: s_d(t) = v_d - vf with sign convention (on: need >= 0; off: need <= 0)
        fns = []
        for d in net.diodes:
            r = list(rows[d[1]][0])
            r[net.nx] -= mp.mpf(d[4])
            sgn = 1 if dmode[d[1]] else -1
            fns.append((d, r, sgn))
        # time grid
        rates = [abs(m) for m in md.mu if abs(m) > 0]
        fastest = max(rates) if rates else mp.mpf(1) / tau_max
        slowest_osc = max([abs(mp.im(m)) for m in md.mu] + [mp.mpf(0)])
        grid = set()
        tt = mp.mpf('1e-4') / fastest
        while tt < tau_max:
            grid.add(tt)
            tt *= grid_ratio
        nu = n_uniform
        for k in range(1, nu + 1):
            grid.add(tau_max * k / nu)
        # oscillating modes: steps of pi / (8 omega) while they live (60 time constants of their decay)
        for m in md.mu:
            w = abs(mp.im(m))
            if w > 0:
                span = min(tau_max, 60 / max(abs(mp.re(m)), tau_max ** -1))
                k_n = int(min(span * w / (mp.pi / 8), 20000)) + 1
                for k in range(1, k_n + 1):
                    grid.add(span * k / k_n)
        grid = sorted(grid)
        t_hit = None
        d_hit = None
        prev = mp.mpf(0)
        pv = [sgn * md.value(r, 0) for (d, r, sgn) in fns]
        for g in grid:
            vals = [sgn * md.value(r, g) for (d, r, sgn) in fns]
            hit = [i for i, v in enumerate(vals) if v < 0 and not (pv[i] < 0 and g == grid[0] and False)]
            if hit:
                # bisect each, take earliest
                best = None
                for i in hit:
                    d, r, sgn = fns[i]
                    lo, hi = prev, g
                    for _ in range(200):
                        mid = (lo + hi) / 2
                        if sgn * md.value(r, mid) < 0:
                            hi = mid
                        else:
                            lo = mid
                        if hi - lo <= mp.mpf(10) ** (-45) * max(hi, mp.mpf('1e-30')):
                            break
                    if best is None or hi < best[0]:
                        best = (hi, i)
                t_hit, d_hit = best
                break
            prev, pv = g, vals
        tau = tau_max if t_hit is None else t_hit
        for e in elements:
            v, i = rows[e[1]]
            charge[e[1]] += md.int1(i, tau)
            energy[e[1]] += md.int2(v, i, tau)
        z = mp.matrix(md.state(tau))
        z[net.nx] = 1
        t = t + tau
        if t_hit is not None:
            d = fns[d_hit][0]
            dmode[d[1]] = not dmode[d[1]]
            events.append((t, d[1], int(dmode[d[1]]), 'cross'))
            n_ev += 1
            if n_ev > 2000:
                raise RuntimeError('too many events')
    names = [e[1] for e in net.caps] + [e[1] for e in net.inds]
    state = dict((names[k], z[k]) for k in range(net.nx))
    return dict(state=state, charge=charge, energy=energy, events=events, dmode=dmode)


def to_pwlsim(P, elements, title='c'):
    c = P.Circuit(title)
    for e in elements:
        k = e[0]
        if k == 'R':
            c.R(e[1], e[2], e[3], e[4])
        elif k == 'C':
            c.C(e[1], e[2], e[3], e[4], v0=e[5])
        elif k == 'L':
            c.L(e[1], e[2], e[3], e[4], i0=e[5])
        elif k == 'V':
            c.V(e[1], e[2], e[3], e[4])
        elif k == 'SW':
            c.SW(e[1], e[2], e[3], ron=e[4], roff=e[5], gate=e[6])
        elif k == 'D':
            c.D(e[1], e[2], e[3], e[4], e[5], e[6])
    return c
