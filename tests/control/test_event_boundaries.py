"""Multi-rate control, repeated crossings and independent piecewise integrals at arbitrary cuts."""
from ._checks import main
import math
import numpy as np
import pwlsim as P
from pwlx.control import sampled_pwm, transient_steps
from ._bits import edges
from .test_capability import buck_sink


def test_delayed_hysteresis_at_arbitrary_cuts(check):
    """Positive slopes +2/-1 A/s give Imin=2-td_on, Imax=3+2*td_off.
    Exact triangular primitives check every partial integral, including exact
    transport deadlines and cuts on both sides of comparator crossings."""
    rise_delay, fall_delay = 1/32, 1/16
    low, high = 2-rise_delay, 3+2*fall_delay
    ton, toff = (high-low)/2, high-low
    period = ton+toff
    s = buck_sink(1.5, {"q": 1})
    s.add_trigger("lower", "L.i", "q", 1, direction=-1, const=-2, delay=rise_delay)
    s.add_trigger("upper", "L.i", "q", 0, const=-3, delay=fall_delay)
    upper, lower = ton-fall_delay, period-rise_delay
    end = 3*period
    rng = np.random.default_rng(391)
    cuts = {0.0, end, *rng.uniform(0.01, end-0.01, 23)}
    for cycle in range(3):
        for relative in (upper, ton, lower, period):
            t = cycle*period+relative
            deltas = (-1e-5, 1e-5) if relative in (upper, lower) else (-1e-5, 0, 1e-5)
            for delta in deltas:
                if 0 < t+delta < end:
                    cuts.add(t+delta)
    times = sorted(cuts)
    def current(t):
        u = t % period
        return low+2*u if u <= ton else high-(u-ton)
    def primitive(t):
        n, u = divmod(t, period)
        z = n*period*(low+high)/2
        if u <= ton:
            return z+low*u+u*u
        v = u-ton
        return z+ton*(low+high)/2+high*v-0.5*v*v
    first = s.transient(times[1], x0={"L.i": low}, gv0={"q": 1}, nsamp=3)
    spans = [first]+transient_steps(s, [(t, {}) for t in times[2:]], start=first, nsamp=3)
    for a, b, result in zip(times, times[1:], spans):
        check.near(result.value("L.i", "end"), current(b), scale=high, tol=1e-9)
        check.near(result.integral("L.i"), primitive(b)-primitive(a), scale=period*high, tol=1e-9)
        u = b % period
        if min(abs(u-m) for m in (0, upper, ton, lower, period)) < 1e-10:
            continue
        pending = ((ton-u, 0) if upper < u < ton else ((period-u, 1) if lower < u else None))
        if pending is None:
            check.equal(result.final_pending, [])
        else:
            check.equal([p[1:] for p in result.final_pending], [("q", pending[1])])
            check.near(result.final_pending[0][0], pending[0], scale=period, tol=1e-9)


def requested_runs(codes, edge, length):
    """Build the ideal high union from pulse placement and merge consecutive identical states."""
    spans = []
    for k, code in enumerate(codes):
        w = np.clip(code, 0., 1.)
        if w == 0:
            continue
        gap = 1-w
        offset = {"trailing": 0., "leading": gap, "double": gap/2}[edge]
        a, b = k+offset, k+offset+w
        if spans and abs(spans[-1][1]-a) < 2e-14:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    runs, pos = [], 0.
    for a, b in spans:
        if a>pos:
            runs.append((pos, a, 0))
        runs.append((a, b, 1))
        pos = b
    if pos<length:
        runs.append((pos, length, 0))
    return runs


def inertial_leg(runs, dead):
    """the complementary outputs of an inertial dead-time leg for the request runs [(a, b, bit)] (request 0 before
    t = 0): the delayed request follows every change that persists for the dead time, dead later; high = request
    and delayed request, low = neither.  Returns [(a, b, 1 high / 0 low / None neither)]"""
    changes = [(a, bit) for a, b, bit in runs]
    delayed, level = [], 0
    for k, (c, bit) in enumerate(changes):
        if bit == level:
            continue
        following = changes[k+1][0] if k+1 < len(changes) else math.inf
        if following-c >= dead:
            delayed.append((c+dead, bit))
            level = bit
    cuts = sorted({0.0, runs[-1][1], *(a for a, _, _ in runs), *(c for c, _ in delayed if c < runs[-1][1])})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        mid = 0.5*(a+b)
        req = next(bit for x, y, bit in runs if x <= mid < y)
        late = 0
        for c, bit in delayed:
            if c <= mid:
                late = bit
        out.append((a, b, 1 if req and late else (0 if not req and not late else None)))
    return out


def test_dead_time_multicycle_random_restarts(check):
    """A sampled PWM of a circulating code sequence with a dead-time leg.  The legs follow the inertial interlock
    of the request runs (a run shorter than the dead time is absorbed, a run that persists turns its side on one
    dead time late); on each interval the physical RC follows the active Thevenin source.  The reference uses
    pulse interval unions and circuit equations independent of the engine; runs are cut at random times."""
    codes = [-0.1, 0.021, 1.2, 1, 0.35, 0.96, 0, 0.03, 0.68, 0.742, 0.105, 0., 1.1]
    duration, dead, cap, supply = len(codes), 0.07, 0.6, 2.3
    cuts = sorted({0., float(duration), *np.random.default_rng(814).uniform(0.01, duration-0.01, 15),
                   *[float(i) for i in range(1, duration)]})
    m = len(codes)
    rotate = np.roll(np.eye(m), 1, axis=1)
    for edge in ("trailing", "leading", "double"):
        c = P.Circuit()
        c.V("E", "p", "0", supply)
        c.SW("high", "p", "x", 0.9, math.inf, "hi")
        c.SW("low", "x", "0", 0.7, math.inf, "lo")
        c.C("C", "x", "0", cap, v0=0.1)
        c.R("R", "x", "0", 2.6)
        c.Clock("clk", 1)
        c.DiscreteLTI("code", [{"1": 0.0}], rotate, np.zeros((m, 1)), np.eye(m)[:1], [[0.0]], clock="clk",
                      x0=codes, y0=[0.0])
        sampled_pwm(c, "p", 1, "code.y0", "hi", edge=edge, clock="clk", complement="lo", dead_time=dead)
        sim = P.Simulator(c, 1, {}, steps=32, tol_event=1e-13)
        modes = inertial_leg(requested_runs(codes, edge, duration), dead)
        v, previous = 0.1, None
        for left, right in zip(cuts, cuts[1:]):
            area = 0.
            for a, b, bit in modes:
                dt = min(b, right)-max(a, left)
                if dt <= 0:
                    continue
                conductance = 1/2.6+(1/0.9 if bit == 1 else (1/0.7 if bit == 0 else 0))
                target = (supply/0.9 if bit == 1 else 0)/conductance
                tau = cap/conductance
                one = -math.expm1(-dt/tau)
                area += target*dt+(v-target)*tau*one
                v += (target-v)*one
            if previous is None:
                trace = sim.transient(right, nsamp=3)
            else:
                trace, = transient_steps(sim, [(right, {})], start=previous, nsamp=3)
            previous = trace
            check.near(trace.x1[sim.state_names.index("C.v")], v, scale=supply, tol=1e-9)
            check.near(trace.avg("C.v"), area/(right-left), scale=supply, tol=1e-9)


def test_filtered_ringing_crossings(check):
    """A comparator on an unloaded filter (core block) of sin(wt): the first-order filter gives
    |H| sin(wt+arg H), two lag poles the sum of the two lags, a direct feed-through the input itself.  Every rise
    and fall over four oscillations is at its phase-shifted zero."""
    w = 8*math.pi
    period = 2*math.pi/w
    for poles in ((), (1.,), (0.8, 0.5)):
        c = P.Circuit()
        c.C("C", "x", "0", 1)
        c.L("L", "x", "0", 1/w**2, i0=-w)
        if not poles:
            c.LTI("obs", ["C.v"], [], [], [], [[1.0]])
            phasor = 1+0j
        elif len(poles) == 1:
            p, = poles
            phasor = p/(1j*w+p)
            c.LTI("obs", ["C.v"], [[-p]], [[p]], [[1.0]], x0=[phasor.imag])
        else:
            p, q = poles
            first = p/(1j*w+p)
            phasor = first*q/(1j*w+q)
            c.LTI("obs", ["C.v"], [[-p, 0], [q, -q]], [[p], [0]], [[0, 1]], x0=[first.imag, phasor.imag])
        c.Comparator("up", "obs.y0", 0.0)
        tr = P.Simulator(c, 1, {}, steps=16, tol_event=1e-13).transient(1.1, nsamp=1)
        shift = (-np.angle(phasor)/w) % period
        for value, move in ((1, 0.), (0, period/2)):
            actual = [t for t, v in edges(tr, "up") if v == value]
            expected = [t for t in (shift+move+k*period for k in range(6)) if t < 1.1-1e-9]
            check.near(actual, expected, tol=1e-9)


if __name__ == "__main__":
    main(__name__)
