"""Independent branch-tableau oracle with modal propagation, root isolation and quadrature.

Inputs are plain circuit records. Time inside the solver is measured in periods.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

EPS = np.finfo(float).eps
GRID, WEIGHTS = {}, {}
for order in (8, 16, 32):
    GRID[order], WEIGHTS[order] = np.polynomial.legendre.leggauss(order)


class ReferenceError(ValueError):
    """The independent model could not establish a comparison at the stated accuracy."""


def segment(curve, x, axis):
    return int(np.clip(np.searchsorted(curve[:,axis], x, side="right")-1, 0, len(curve)-2))


def crossing(f, lo, hi, flo, fhi):
    """Bracket-preserving secant iterations with bisection safeguards."""
    for _ in range(75):
        if hi-lo <= 5*EPS*max(1.,abs(hi)):
            return (lo+hi)/2
        x = (lo*fhi-hi*flo)/(fhi-flo)
        if not lo+.1*(hi-lo) < x < hi-.1*(hi-lo):
            x = (hi+lo)/2
        val = f(x)
        if val == 0.:
            return x
        if val < 0.:
            lo, flo = x, val
        else:
            hi, fhi = x, val
    raise ReferenceError("root bracket did not contract")


class Mode:
    def __init__(self, a, outputs, guards, condition):
        self.a, self.outputs = a, outputs
        self.labels = [g[0] for g in guards]
        self.guards = np.array([g[1] for g in guards])
        self.values, self.vectors = np.linalg.eig(a)
        cond = np.linalg.cond(self.vectors)
        self.inverse = np.linalg.inv(self.vectors) if cond < 1e4 else None
        self.condition = max(condition, cond if self.inverse is not None else 1.)
        self.rate = max(abs(self.values), default=0.)
        self.transitions = {}

    def at(self, z, dt):
        dt = np.asarray(dt)
        if self.inverse is not None:
            coeff = self.inverse @ z
            return ((np.exp(dt[...,None]*self.values)*coeff) @ self.vectors.T).real
        if dt.ndim == 0:
            return self.transition(float(dt)) @ z
        return np.array([self.transition(float(t)) @ z for t in dt])

    def transition(self, dt):
        if dt not in self.transitions:
            self.transitions[dt] = expm(self.a*dt)
        return self.transitions[dt]

    def advance(self, z, dt, level):
        if level == 0:
            return self.at(z, dt)
        # Independent Padé algorithm with two half steps; no dependence on the modal basis.
        count = 2**level
        h = self.transition(dt/count)
        for _ in range(count):
            z = h @ z
        return z

    def uniform(self,z,step,n):
        values=np.empty((n,len(z)))
        values[0]=z
        matrix=self.transition(step)
        for i in range(1,n):
            values[i]=matrix @ values[i-1]
        return values

    def gauss_states(self,z,width,n,order,level):
        step=width/n
        local=.5*(1+GRID[order])*step
        if level==0:
            times=(np.arange(n)[:,None]*step+local).ravel()
            return self.at(z,times)
        starts=self.uniform(z,step,n)
        halves=np.stack([self.transition(dt/(2**level)) for dt in local])
        mats=np.linalg.matrix_power(halves,2**level)
        return np.einsum("qij,kj->kqi",mats,starts).reshape(-1,len(z))


@dataclass
class Orbit:
    final: np.ndarray
    pieces: list
    events: list
    final_key: tuple


class Reference:
    def __init__(self, spec):
        self.spec = spec
        self.t = spec["period"]
        self.branches = [e for e in spec["elements"] if e["kind"] != "K"]
        self.nodes = sorted({n for e in self.branches for n in (e["a"],e["b"]) if n != "0"})
        self.ns = len(self.nodes)
        self.inc = np.zeros((self.ns,len(self.branches)))
        self.states, self.initial, self.variables, self.observables = [], [], {}, []
        self.diodes, self.caps, self.switches, self.windings = [], [], [], []
        self.curves = {}
        for j,e in enumerate(self.branches):
            k, name = e["kind"], e["name"]
            for n,sgn in ((e["a"],1),(e["b"],-1)):
                if n != "0":
                    self.inc[self.nodes.index(n),j] += sgn
            self.observables.extend([name+".v",name+".i"])
            if k == "SW":
                self.switches.append(j)
            if k == "D":
                self.diodes.append(j)
            if k == "L":
                self.windings.append(j)
            if k == "CQ":
                self.caps.append(j)
                self.curves[j] = np.asarray(e["curve"])
            if k in ("C","CQ","L") or (k == "D" and e.get("tau")):
                self.variables[j] = len(self.states)
                suffix = {"L":".i","C":".v","CQ":".q","D":".q"}[k]
                self.states.append(name+suffix)
                value = e.get("initial",0.)
                if k == "CQ":
                    cv = self.curves[j]
                    ix = segment(cv,value,0)
                    dv,dq = cv[ix+1]-cv[ix]
                    value = cv[ix,1]+(value-cv[ix,0])*dq/dv
                self.initial.append(value)
                if suffix == ".q":
                    self.observables.append(name+suffix)
        if not self.states or not self.nodes:
            raise ReferenceError("comparison needs nodes and at least one state")
        self.initial = np.array(self.initial)
        self.eye = np.eye(len(self.initial)+1)
        self.inductance = np.diag([self.branches[i]["value"] for i in self.windings])
        for e in spec["elements"]:
            if e["kind"] == "K":
                by_name = [self.branches[i]["name"] for i in self.windings]
                ii = [by_name.index(n) for n in e["members"]]
                self.inductance[np.ix_(ii,ii)] = e["matrix"]
        self.modes = {}
        self.gate_names = [self.branches[i]["gate"] for i in self.switches]
        self.used_gates = sorted(set(self.gate_names))
        self.edges = {0.,1.}
        for g in self.used_gates:
            self.edges.update(x % 1. for ab in spec["gates"][g] for x in ab)
        self.edges = sorted(self.edges)
        self.key_names = [self.branches[i]["name"] for i in self.switches+self.diodes+self.caps]

    def gates(self, time):
        def high(g):
            return int(any((time-a) % 1. < b-a for a,b in self.spec["gates"][g]))
        return tuple(high(g) for g in self.gate_names)

    def mode(self, key):
        if key in self.modes:
            return self.modes[key]
        switches,diodes,caps = key
        config = dict(zip(self.switches+self.diodes+self.caps,switches+diodes+caps))
        m = self.ns
        n = len(self.branches)
        # Unknowns are all node potentials and all oriented branch currents.
        tableau = np.zeros((m+n,m+n))
        tableau[:m,m:] = self.inc
        rhs = np.zeros((m+n,len(self.eye)))
        for j,e in enumerate(self.branches):
            row = tableau[m+j]
            k = e["kind"]
            if k in ("I","L"):
                row[m+j] = 1.
                if k == "I":
                    rhs[m+j,-1] = e["value"]
                else:
                    rhs[m+j,self.variables[j]] = 1.
                continue
            row[:m] = self.inc[:,j]
            if k in ("SW","D","R"):
                r = e["value"] if k == "R" else e["on" if config[j] else "off"]
                if r is None:
                    row[:m] = 0.
                    row[m+j] = 1.
                else:
                    row[m+j] = -r
                    if k == "D" and config[j]:
                        rhs[m+j,-1] = e["vf"]
            elif k == "V":
                rhs[m+j,-1] = e["value"]
            elif k == "C":
                rhs[m+j,self.variables[j]] = 1.
            elif k == "CQ":
                i = config[j]
                (v,q),(v1,q1) = self.curves[j][i:i+2]
                slope = (v1-v)/(q1-q)
                rhs[m+j,self.variables[j]] = slope
                rhs[m+j,-1] = v-slope*q
            else:
                raise ReferenceError("unknown primitive "+k)
        # Scale equation rows before solving. Singular reduced circuits are outside the oracle.
        norm = np.maximum(np.max(abs(tableau),axis=1),1e-100)
        tableau /= norm[:,None]
        cond = np.linalg.cond(tableau)
        if not math.isfinite(cond) or cond*EPS >= .01:
            raise np.linalg.LinAlgError("branch tableau is numerically singular")
        solution = np.linalg.solve(tableau, rhs/norm[:,None])
        volt = self.inc.T @ solution[:m]
        current = solution[m:]
        a = np.zeros_like(self.eye)
        if self.windings:
            a[[self.variables[j] for j in self.windings]] = np.linalg.solve(self.inductance,volt[self.windings])
        obs, guards = [], []
        for j,e in enumerate(self.branches):
            k = e["kind"]
            obs.extend([volt[j],current[j]])
            if k in ("C","CQ"):
                xi = self.variables[j]
                a[xi] = current[j] / (e["value"] if k == "C" else 1.)
                if k == "CQ":
                    qrow = self.eye[xi]
                    obs.append(qrow)
                    i = config[j]
                    cv = self.curves[j]
                    if i > 0:
                        guards.append(((j,"CQ segment down"),cv[i,1]*self.eye[-1]-qrow))
                    if i+2 < len(cv):
                        guards.append(((j,"CQ segment up"),qrow-cv[i+1,1]*self.eye[-1]))
            if k == "D":
                if e.get("tau"):
                    xi = self.variables[j]
                    qrow = self.eye[xi]
                    obs.append(qrow)
                    a[xi] = -qrow/e["tau"]
                    if config[j]:
                        a[xi] += current[j]
                        guards.append(((j,"diode off (q=0)"),-qrow))
                        guards.append(((j,"diode current zero (recovering)"),-current[j]))
                elif config[j]:
                    guards.append(((j,"diode off (i=0)"),-current[j]))
                if not config[j]:
                    guards.append(((j,"diode on"),volt[j]-e["vf"]*self.eye[-1]))
        self.modes[key] = Mode(a*self.t,np.array(obs),guards,cond)
        return self.modes[key]

    def consistent(self,z,gates,caps,prefer=None):
        # Choose a feasible complementarity configuration, including the right-hand derivative at a tie.
        choices = list(itertools.product((0,1),repeat=len(self.diodes)))
        if prefer in choices:
            choices.remove(prefer)
            choices.insert(0,prefer)
        for d in choices:
            key = (gates,d,caps)
            try:
                mode = self.mode(key)
            except np.linalg.LinAlgError:
                # An open cut-set may have no algebraic solution at this state. Try the other diode states.
                continue
            ok = True
            for j,on in zip(self.diodes,d):
                e = self.branches[j]
                q = z[self.variables[j]] if e.get("tau") else 0.
                if q > 5e-13:
                    ok = ok and bool(on)
                    continue
                offset = self.observables.index(e["name"]+".v")
                row = -mode.outputs[offset+1] if on else mode.outputs[offset]-e["vf"]*self.eye[-1]
                v = row @ z
                if v > 5e-13 or (abs(v) <= 5e-13 and row @ (mode.a @ z) > 1e-11):
                    ok = False
                    break
            if ok:
                return key
        raise ReferenceError("no locally feasible diode configuration")

    @staticmethod
    def first_event(mode,z,width,level):
        if not mode.labels:
            return None
        # Resolve fast decays and oscillations; the refined pass halves the scan spacing.
        n = max(8, math.ceil(width*mode.rate*2)) * 2**level
        if n>16384:
            raise ReferenceError("event-isolation grid exceeds the controlled-stiffness domain")
        tt = np.linspace(0.,width,n+1)
        states=mode.at(z,tt) if level==0 else mode.uniform(z,width/n,n+1)
        yy = states @ mode.guards.T
        derivative=mode.guards @ mode.a
        slopes=states @ derivative.T
        initial = mode.guards @ z
        yy[0] = initial
        cand = []
        for i,row in enumerate(mode.guards):
            # A surface touched at the left endpoint fires only after a new negative excursion.
            armed = initial[i] < -32*EPS
            direct=(yy[:-1,i] <= 0.) & (yy[1:,i] > 0.)
            hump=(yy[:-1,i] < 0.) & (yy[1:,i] <= 0.) & (slopes[:-1,i]>0.) & (slopes[1:,i]<0.)
            valley=(yy[1:,i]>0.) & (slopes[:-1,i]<0.) & (slopes[1:,i]>0.)
            for at in np.flatnonzero(direct|hump|valley):
                lo,flo=tt[at],yy[at,i]
                hi,fhi=tt[at+1],yy[at+1,i]
                if (at==0 and not armed) or flo>0.:
                    if not valley[at]:
                        continue
                    # A newly activated surface may move away from zero and return within the first cell.
                    lo=crossing(lambda s:derivative[i] @ mode.advance(z,s,level),
                                lo,hi,slopes[at,i],slopes[at+1,i])
                    minimum=mode.advance(z,lo,level)
                    flo=row @ minimum
                    if flo>=-32*EPS*(abs(row) @ abs(minimum)):
                        continue
                if hump[at]:
                    hi=crossing(lambda s:-derivative[i] @ mode.advance(z,s,level),
                                tt[at],hi,-slopes[at,i],-slopes[at+1,i])
                    extremum=mode.advance(z,hi,level)
                    fhi=row @ extremum
                    if fhi<=32*EPS*(abs(row) @ abs(extremum)):
                        continue
                root = crossing(lambda s: row @ mode.advance(z,s,level),lo,hi,flo,fhi)
                if root > 12*EPS:
                    cand.append((root,mode.labels[i]))
                    break
        if not cand:
            return None
        root = min(a for a,b in cand)
        return root, [label for at,label in cand if abs(at-root) < 16*EPS]

    def period(self, x, level=0, record=True, initial_key=None):
        z = np.r_[x,1.]
        caps = tuple(segment(self.curves[j],z[self.variables[j]],1) for j in self.caps)
        pieces,events = [],[]
        previous = initial_key
        for start,stop in zip(self.edges,self.edges[1:]):
            gates = self.gates((start+stop)/2)
            key = self.consistent(z,gates,caps,previous[1] if previous else None)
            if start>0. and previous is not None and key != previous and record:
                events.append((start,"gate",self.changes(previous,key),()))
            pos = start
            count = 0
            while pos < stop:
                mode = self.mode(key)
                hit = self.first_event(mode,z,stop-pos,level)
                dt = stop-pos if hit is None else hit[0]
                if record:
                    pieces.append((pos,pos+dt,z.copy(),mode))
                z = mode.advance(z,dt,level)
                z[-1] = 1.
                if hit is None:
                    break
                pos += dt
                d = list(key[1])
                cq = list(key[2])
                tags = []
                for j,name in hit[1]:
                    tags.append((name,self.branches[j]["name"]))
                    if name.startswith("CQ"):
                        ix = self.caps.index(j)
                        cq[ix] += 1 if name.endswith("up") else -1
                    elif name == "diode on":
                        d[self.diodes.index(j)] = 1
                    elif name.startswith("diode off"):
                        d[self.diodes.index(j)] = 0
                        if j in self.variables:
                            z[self.variables[j]] = 0.
                new = self.consistent(z,gates,tuple(cq),tuple(d))
                if record:
                    events.append((pos,"state",self.changes(key,new),tuple(sorted(tags))))
                key = new
                count += 1
                if count > 100:
                    raise ReferenceError("unresolved repeated event")
            caps,previous = key[2],key
        return Orbit(z[:-1],pieces,events,previous)

    def changes(self,old,new):
        a,b = sum(old,()),sum(new,())
        changes = [(n,i,j) for n,i,j in zip(self.key_names,a,b) if i!=j]
        changed_gates = {(g,i,j) for g,i,j in zip(self.gate_names,old[0],new[0]) if i!=j}
        changes += [("gate:"+g,i,j) for g,i,j in changed_gates]
        return tuple(sorted(changes))

    def measurements(self, orbit, ts, level):
        y = np.empty((len(ts),len(self.observables)))
        moments = np.zeros((3,len(self.observables)), dtype=np.longdouble)
        order = (8,16,32)[min(level,2)]
        dt_total = 0.
        vi = [(self.observables.index(e["name"]+".v"),self.observables.index(e["name"]+".i")) for e in self.branches]
        vix,iix = np.transpose(vi)
        for a,b,z,m in orbit.pieces:
            sel = (ts >= a) & (ts < b)
            if sel.any():
                times=ts[sel]-a
                ys=m.at(z,times) if level==0 else np.array([m.advance(z,dt,level) for dt in times])
                y[sel] = ys @ m.outputs.T
            # Composite Gauss-Legendre quadrature on each smooth mode.
            n = max(1,math.ceil((b-a)*m.rate/3))*2**level
            if n*order>250000:
                raise ReferenceError("quadrature grid exceeds the controlled-stiffness domain")
            h = (b-a)/n
            u = (m.gauss_states(z,b-a,n,order,level) @ m.outputs.T).astype(np.longdouble)
            w = np.tile(WEIGHTS[order], n).astype(np.longdouble)*(.5*h*self.t)
            moments[0] += w @ u
            moments[1] += w @ (u*u)
            moments[2,:len(vi)] += w @ (u[:,vix]*u[:,iix])
            dt_total += b-a
        if abs(dt_total-1) > 2e-13:
            raise ReferenceError("recorded time does not cover a period")
        return dict(samples=y, final=orbit.final, integral=np.asarray(moments[0],float),
                    integral_sq=np.asarray(moments[1],float), energy=np.asarray(moments[2,:len(vi)],float),
                    event_times=np.array([e[0] for e in orbit.events]),
                    sequence=[e[1:] for e in orbit.events])

    def settle(self,initial=None):
        x = self.initial.copy() if initial is None else np.array(initial,copy=True)
        last = math.inf
        key = None
        level = 0
        for it in range(1,401):
            if it in (40,120) and level < (1 if it==40 else 2):
                level+=1
                last=math.inf
            orbit = self.period(x,level=level,record=False,initial_key=key)
            new=orbit.final
            delta = float(max(abs(new-x)))
            ratio = delta/last if last > 1e-15 else 0.
            same = key==orbit.final_key
            x,last,key = new,delta,orbit.final_key
            if same and delta/max(.01,1-min(ratio,.99)) < 2e-13:
                # A short excursion can arise only near the settled orbit. Check its own event sequence too.
                lo=self.period(x,level=level,initial_key=key)
                hi=self.period(x,level=level+1,initial_key=key)
                sequence_ok = [e[1:] for e in lo.events]==[e[1:] for e in hi.events]
                time_ok = sequence_ok and all(abs(a[0]-b[0])<=1e-11 for a,b in zip(lo.events,hi.events))
                closure=max(abs(hi.final-x))
                if time_ok and hi.final_key==key and closure<=5e-13:
                    for _ in range(2):
                        hi=self.period(hi.final,level=level+1,record=False,initial_key=key)
                    if max(abs(hi.final-x))<=1e-12 and hi.final_key==key:
                        return hi.final,it+3,key,level
                if level>=3:
                    raise ReferenceError("settled orbit did not agree under event-grid refinement")
                level+=1
                x,key,last=hi.final,hi.final_key,math.inf
        raise ReferenceError("physical settling failed to establish a periodic state in 400 periods")
