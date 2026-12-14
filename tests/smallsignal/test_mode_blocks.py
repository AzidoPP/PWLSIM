"""Small signal of orbits through the mode blocks (rate limiter, clamped integrator) against closed forms, finite
differences of the period map and time-domain injection.

Inside a mode a block is linear: a free integrator integrates its input, a held integrator and a slewing rate
limiter have a state derivative no perturbation changes (input gain 0), and a tracking rate limiter's state is its
input (input gain 1, an algebraic relation).  At every mode change the block's output is continuous, so the other
states see no flow jump; the saltation of the block's own row is a projection: entering a hold sets the deviation to
0 (dx+ = dx - (gain u) dx / (gain u)), catching the input sets it to the input's deviation (dx+ = dx - (rate - u')
(dx - du) / (rate - u')), leaving a hold or starting to slew keeps it (the flow of the block row is continuous at a
state-dependent crossing, and a scheduled change does not move in time).  The references below are written from
these laws for each circuit: the orbit from its own event equations, the variational pieces from the hand-written
matrices, the harmonic transfers from a generic envelope integral (reference_harmonics) of those pieces.
"""

from tests.support.numeric import available_backends, finite_max
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, fsolve

import pwlsim as P
from pwlsim.segments import CLAMP
from pwlx.smallsignal import Injection, ModeBlockError, Parameter, Source, floquet, linearize, sampled_parameters

from ._support import run

# relative accuracy of orbits, multipliers and harmonic transfers against the closed forms
CLOSED_FORM_RTOL = 1e-11
ORDERS = (-1, 0, 1)
EPS = np.finfo(float).eps


def both_backends(test):
    """run the test with the Python and the C++ backend (when the core library is built) and report the worse"""
    def run_both():
        results, previous = [], P.get_backend()
        try:
            for backend in available_backends():
                P.set_backend(backend)
                results.append((backend, test()))
        finally:
            P.set_backend(previous)
        ratio = finite_max(r[0]/r[1] for _, r in results)
        return (ratio, 1., *(f"[{backend}] " + " ".join(map(str, r[2:])) for backend, r in results))
    run_both.__name__, run_both.__doc__ = test.__name__, test.__doc__
    return run_both


def root(g, a, b):
    return brentq(g, a, b, xtol=1e-18, rtol=4*EPS, maxiter=500)


def reference_harmonics(pieces, period, f, orders=ORDERS):
    """Sidebands {k: H_k(f)} of the piecewise system with pieces (h, A, B, C, D, J, K): dx' = A dx + B u on the
    piece, y = C dx + D u, the jump dx -> J dx + K u at its end; unit input u = exp(s t).  The periodic envelope
    q = exp(-s t) dx obeys q' = (A - s) q + B and q(T) = q(0); H_k is the Fourier coefficient of y exp(-s t) at
    k / period."""
    s = 2j*np.pi*f
    n = pieces[0][1].shape[0]

    def generator(A, B):
        g = np.zeros((n+1, n+1), complex)
        g[:n, :n], g[:n, n:] = A - s*np.eye(n), B
        return g
    phi, b = np.eye(n, dtype=complex), np.zeros((n, 1), complex)
    for h, A, B, C, D, J, K in pieces:
        e = expm(generator(A, B)*h)
        phi = J @ e[:n, :n] @ phi
        b = J @ (e[:n, :n] @ b + e[:n, n:]) + K
    q0 = np.linalg.solve(np.eye(n)-phi, b)
    out = {}
    for k in orders:
        w = 2j*np.pi*k/period
        q, t, total = q0.copy(), 0., np.zeros(pieces[0][3].shape[0], complex)
        for h, A, B, C, D, J, K in pieces:
            g = generator(A, B)
            big = np.zeros((2*(n+1), 2*(n+1)), complex)
            big[:n+1, :n+1], big[:n+1, n+1:] = (g - w*np.eye(n+1))*h, np.eye(n+1)*h
            integral = expm(big)[:n+1, n+1:] @ np.r_[q[:, 0], 1.]
            total += np.exp(-w*t)*(C @ integral[:n] + np.ravel(D)*integral[n])
            e = expm(g*h)
            q = J @ (e[:n, :n] @ q + e[:n, n:]) + K
            t += h
        out[k] = total/period
    return out


def worst_sidebands(model, inp, outputs, pieces_of, freqs):
    """largest error of the model's sidebands of input inp against reference_harmonics, relative to the largest
    reference magnitude of each output"""
    worst = 0.
    for f in freqs:
        got = model.sidebands(f, list(ORDERS))
        ref = reference_harmonics(pieces_of(inp), model.period, f)
        for i, name in enumerate(outputs):
            scale = finite_max(abs(ref[k][i]) for k in ORDERS)
            o, j = model.outputs.index(name), model.inputs.index(inp)
            worst = finite_max(worst, finite_max(abs(got[k][o, j]-ref[k][i]) for k in ORDERS)/scale)
    return worst


def difference_jacobian(sim, orbit, rel=1e-5):
    """differences of the engine's period map in every state (the map itself, not its Jacobian): central, or
    one-sided of second order into the admissible side for a clamped integrator starting at a limit (a state
    beyond its limit is outside the block's domain), at steps h and h / 2 combined by Richardson extrapolation.
    Returns (derivative, error bound): the change between the two steps plus the rounding 32 eps |F| / h."""
    x0 = orbit.x0
    limits = {sb.x: sb.p[1:] for sb in sim.net.seg if sb.kind == CLAMP}
    image = lambda x: np.asarray(sim.period_map(x, key0=orbit.key_start, jac=False)[0])
    centre = image(x0)
    best, bound = np.zeros((len(x0), len(x0))), np.zeros((len(x0), len(x0)))
    for j in range(len(x0)):
        lower, upper = limits.get(j, (-np.inf, np.inf))
        steps = []
        for h in (rel*finite_max(1., abs(x0[j])), .5*rel*finite_max(1., abs(x0[j]))):
            e = np.zeros(len(x0))
            e[j] = h
            side = 1. if x0[j] - h < lower else -1. if x0[j] + h > upper else 0.
            if side:
                steps.append(side*(-3*centre + 4*image(x0+side*e) - image(x0+2*side*e))/(2*h))
            else:
                steps.append((image(x0+e)-image(x0-e))/(2*h))
        best[:, j] = steps[1] + (steps[1]-steps[0])/3
        bound[:, j] = abs(steps[1]-steps[0]) + 32*EPS*np.max(abs(centre))/h
    return best, bound


def map_checks(sim, orbit, model):
    """the analytic return map (floquet, sampled model) against differences of the period map: the largest error
    in units of the differences' own error bound"""
    fd, bound = difference_jacobian(sim, orbit)
    return finite_max(np.max(abs(floquet(orbit).matrix - fd)/bound), np.max(abs(model.sampled().A - fd)/bound))


def verdict(closed, differences, labels):
    """(worst ratio to its bar, 1, detail): closed-form errors against CLOSED_FORM_RTOL, finite-difference errors
    already in units of their own error bound"""
    ratio = finite_max([e/CLOSED_FORM_RTOL for e in closed] + list(differences))
    detail = " ".join(f"{name}={value:.2g}" for name, value in zip(labels, (*closed, *differences)))
    return ratio, 1., detail


def multiplier_error(orbit, expected):
    """largest multiplier against the closed form; the remaining ones (reset by a hold or tracking) are 0"""
    lam = np.sort(abs(floquet(orbit).multipliers))[::-1]
    expected = np.sort(abs(np.atleast_1d(expected)))[::-1]
    return finite_max(abs(lam[:len(expected)]/expected-1).max(), lam[len(expected):].max(initial=0.))


T = 1e-3
TAU = 6e-4


def _square(c, source, node, low="0"):
    c.SW("Hi", source, node, 0., np.inf, "hi")
    c.SW("Lo", node, low, 0., np.inf, "lo")


def _rc(c, block):
    c.E("Ey", "y", "0", block + ".y0")
    c.R("R", "y", "o", 1.)
    c.C("C", "o", "0", TAU)


# ---------------------------------------------------------------------- rate limiter in a first-order loop
LOOP = dict(vr=1., k=.5, rise=4e3, fall=5e3)


def rate_loop(vr=LOOP["vr"]):
    """u = v(r) - k v(o), v(r) a 0 / vr square; the rate limiter drives the RC v(o)"""
    c = P.Circuit()
    c.V("Vr", "a", "0", vr)
    _square(c, "a", "r")
    c.RateLimiter("rl", {"v(r)": 1., "v(o)": -LOOP["k"]}, LOOP["rise"], LOOP["fall"])
    _rc(c, "rl")
    return P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))


def rate_loop_closed(vr=LOOP["vr"], low=0.):
    """orbit and variational pieces: after each edge u jumps and y slews at the rate from its value until it meets
    u = level - k v (t1), then tracks: v' = (level - (1 + k) v)/tau"""
    k, rise, fall = LOOP["k"], LOOP["rise"], LOOP["fall"]

    def slew(y0, v0, rate, t):
        return y0 + rate*(t-TAU) + (v0-y0+rate*TAU)*np.exp(-t/TAU)

    def half(v0, level, other, rate):
        y0 = other - k*v0
        t1 = root(lambda t: y0 + rate*t - (level - k*slew(y0, v0, rate, t)), 0., T/2)
        v1 = slew(y0, v0, rate, t1)
        vinf = level/(1+k)
        return t1, vinf + (v1-vinf)*np.exp(-(1+k)*(T/2-t1)/TAU)

    def cycle(v0):
        t1, vh = half(v0, vr, low, rise)
        t2, ve = half(vh, low, vr, -fall)
        return ve, t1, t2
    v0 = root(lambda v: cycle(v)[0]-v, -vr, vr)
    _, t1, t2 = cycle(v0)
    factor = lambda t: (np.exp(-t/TAU) - k*(1-np.exp(-t/TAU)))*np.exp(-(1+k)*(T/2-t)/TAU)
    # states (dy, dv); input dVr; outputs v(o), rl.y0
    slewing = np.array([[0., 0.], [1/TAU, -1/TAU]])
    tracking = np.array([[0., 0.], [0., -(1+k)/TAU]])
    track = lambda g: (np.array([[0., -k], [0., 1.]]), np.array([[g], [0.]]))
    zero = np.zeros((2, 1))
    out_slew, out_track = np.array([[0., 1.], [1., 0.]]), lambda g: (np.array([[0., 1.], [0., -k]]), np.array([0., g]))

    def pieces(_):
        (jh, kh), (jl, kl) = track(1.), track(low / vr)
        return [(t1, slewing, zero, out_slew, np.zeros(2), jh, kh),
                (T/2-t1, tracking, np.array([[0.], [1/TAU]]), *out_track(1.), jh, kh),
                (t2, slewing, zero, out_slew, np.zeros(2), jl, kl),
                (T/2-t2, tracking, np.array([[0.], [low/(vr*TAU)]]), *out_track(low / vr), jl, kl)]
    return dict(x0=(v0, -k*v0), times=(t1, T/2+t2), pieces=pieces,
                multiplier=lambda catches: factor(catches[0])*factor(catches[1]-T/2))


@both_backends
def test_rate_limiter_loop():
    """Rate limiter inside a first-order loop with a square reference: slewing after each edge (perturbation gain
    0, the output keeps the input's deviation at the edge), tracking after the catch-up (gain 1, reduced order:
    y = vr - k v).  Multiplier: prod over the halves of [e^(-t1/tau) - k (1 - e^(-t1/tau))] e^(-(1+k)(T/2 - t1)/tau)
    with t1 the slewing share, and 0 for the rate limiter's own state.  Transfers vr -> v(o), rl.y0 against the
    closed form; the analytic map against central differences of the period map; the held-input B against
    sampled_parameters (two-sided differences of the map in the source)."""
    sim = rate_loop()
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    ref = rate_loop_closed()
    names = sim.state_names
    orbit_error = finite_max(abs(orbit.x0[names.index("C.v")]-ref["x0"][0]), abs(orbit.x0[names.index("rl.x0")]-ref["x0"][1]))
    catches = [e["t"] for e in orbit.events if e["triggered"] == [("rate limiter tracking", "rl")]]
    assert len(catches) == 2, orbit.events
    timing = finite_max(abs(np.array(catches)-ref["times"]))
    assert timing <= sim.tol_t, (timing, sim.tol_t)
    model = linearize(orbit, {"vr": Source("Vr")}, {"v": "v(o)", "y": "rl.y0"})
    transfer = worst_sidebands(model, "vr", ("v", "y"), ref["pieces"], np.array([0., .07, .49, 1.3, 3.1])/T)
    # the closed-form multiplier at the engine's catch times; floquet replays the period with the event tolerance
    # tol_t, so its bar adds the closed form's sensitivity to the catch times times tol_t
    lam, step = ref["multiplier"](catches), 1e-9*T
    sensitivity = sum(abs(ref["multiplier"](np.add(catches, d)) - ref["multiplier"](np.subtract(catches, d)))/(2*step)
                      for d in np.eye(2)*step)/abs(lam)
    mult = multiplier_error(orbit, lam)/(1 + sensitivity*sim.tol_t/CLOSED_FORM_RTOL)
    mapping = map_checks(sim, orbit, model)
    held = sampled_parameters(orbit, {"vr": Parameter(LOOP["vr"], rate_loop)}, {"v": "v(o)"})
    bound = held.differences["vr"].error[:len(held.B)]
    column = np.max(abs(held.B[:, 0] - model.sampled().B[:, 0])/(bound + 64*EPS*abs(held.B[:, 0]).max()))
    return verdict((orbit_error, mult, transfer), (mapping, column),
                   ("orbit", "multiplier", "transfer", "map(fd)", "B(fd)")) + (f"catch={timing:.2g}s",)


# ----------------------------------------------------------- clamped PI in a first-order loop (anti-windup)
PI = dict(vr=1., kp=.5, ki=2e4, lower=-.05, upper=1.05, tau=1.5e-4)


def clamped_pi(vr=PI["vr"]):
    """e = v(r) - v(m), v(m) = v(o) + the series injection Vinj (0 V); y = kp e + x, x the clamped integral of
    ki e; y drives the RC v(o)"""
    c = P.Circuit()
    c.V("Vr", "a", "0", vr)
    _square(c, "a", "r")
    c.V("Vinj", "m", "o", 0.)
    c.Integrator("pi", {"v(r)": 1., "v(m)": -1.}, gain=PI["ki"], lower=PI["lower"], upper=PI["upper"])
    c.E("Ey", "y", "0", {"v(r)": PI["kp"], "v(m)": -PI["kp"], "pi.y0": 1.})
    c.R("R", "y", "o", 1.)
    c.C("C", "o", "0", PI["tau"])
    return P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))


def pi_closed(vr=PI["vr"], low=0.):
    """the hybrid orbit of (x, v) from its own laws: free x' = ki (r - v), v' = (kp (r - v) + x - v)/tau; held at a
    limit x' = 0 until the error reverses; a free integral reaching a limit holds.  Events located by brentq on the
    exact piece solutions; the fixed point by iterating the map and polishing with fsolve."""
    kp, ki, lo, hi = PI["kp"], PI["ki"], PI["lower"], PI["upper"]
    free = np.array([[0., -ki], [1/PI["tau"], -(1+kp)/PI["tau"]]])
    held = np.array([[0., 0.], [0., -(1+kp)/PI["tau"]]])

    def law(mode, r):
        if mode == "free":
            return free, np.array([ki*r, kp*r/PI["tau"]])
        limit = hi if mode == "upper" else lo
        return held, np.array([0., (kp*r + limit)/PI["tau"]])

    def advance(mode, r, z, t):
        A, b = law(mode, r)
        g = np.zeros((3, 3))
        g[:2, :2], g[:2, 2] = A, b
        return (expm(g*t) @ np.r_[z, 1.])[:2]

    def guard(mode, r, z):
        if mode == "free":
            return max(z[0] - hi, lo - z[0])
        return (z[1] - r) if mode == "upper" else (r - z[1])        # release when the error reverses

    def half(mode, r, z, record):
        t = 0.
        while True:
            grid = np.linspace(0., T/2-t, 401)
            values = [guard(mode, r, advance(mode, r, z, s)) for s in grid]
            hit = next((i for i in range(1, len(grid)) if values[i] > 0 >= values[i-1]), None)
            if hit is None:
                record.append((mode, r, T/2-t))
                return mode, advance(mode, r, z, T/2-t)
            h = root(lambda s: guard(mode, r, advance(mode, r, z, s)), grid[hit-1], grid[hit])
            record.append((mode, r, h))
            z = advance(mode, r, z, h)
            t += h
            mode = ("upper" if z[0] > (lo+hi)/2 else "lower") if mode == "free" else "free"
            if mode != "free":
                z[0] = hi if mode == "upper" else lo

    def cycle(z, record=None):
        record = [] if record is None else record
        mode, z = half("free", vr, np.asarray(z, float), record)
        mode, z = half(mode, low, z, record)
        assert mode == "free"
        return z
    z = np.zeros(2)
    for _ in range(60):
        z = cycle(z)
    z = fsolve(lambda w: cycle(w)-w, z, xtol=1e-15)
    record = []
    cycle(z, record)
    return z, record


def pi_pieces(record, inp):
    """variational pieces (states dx, dv) for input 'vr' (the reference level r / vr) or 'inj' (e -= inj);
    outputs v(o), v(m) = v(o) + inj; entering a hold sets dx = 0"""
    kp, ki = PI["kp"], PI["ki"]
    pieces = []
    for i, (mode, r, h) in enumerate(record):
        g = (r / PI["vr"]) if inp == "vr" else -1.
        if mode == "free":
            A, B = np.array([[0., -ki], [1/PI["tau"], -(1+kp)/PI["tau"]]]), np.array([[ki*g], [kp*g/PI["tau"]]])
        else:
            A, B = np.array([[0., 0.], [0., -(1+kp)/PI["tau"]]]), np.array([[0.], [kp*g/PI["tau"]]])
        entering = record[(i+1) % len(record)][0] != "free" and mode == "free"
        J = np.diag([0., 1.]) if entering else np.eye(2)
        D = np.array([0., 1. if inp == "inj" else 0.])
        pieces.append((h, A, B, np.array([[0., 1.], [0., 1.]]), D, J, np.zeros((2, 1))))
    return pieces


@both_backends
def test_clamped_pi_loop():
    """Clamped PI (anti-windup by holding the integral at its limit) in a first-order loop with a square
    reference: in each half the integral reaches its limit, holds (dx = 0, input gain 0) until the error reverses,
    then integrates (gain ki).  The multiplier is the product of the piece exponentials with the hold projection
    diag(0, 1) at each hold entry (one multiplier 0); the loop gain -v(o)/v(m) at the series injection and the
    reference transfer against the closed form; the map against central differences of the period map."""
    sim = clamped_pi()
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    z, record = pi_closed()
    names = sim.state_names
    orbit_error = finite_max(abs(orbit.x0[names.index("pi.x0")]-z[0]), abs(orbit.x0[names.index("C.v")]-z[1]))
    modes = [m for m, _, _ in record]
    assert modes.count("upper") == 1 and modes.count("lower") == 1, record
    # event times: the closed form's against the engine's (located to its event tolerance tol_t)
    expected = np.cumsum([h for _, _, h in record])[[0, 1, 3, 4]]
    found = np.array([e["t"] for e in orbit.events if e["kind"] == "state"])
    timing = abs(found - expected).max()
    assert len(found) == 4 and timing <= sim.tol_t, (orbit.events, record)

    def multiplier(times):
        durations = np.diff(np.r_[0., times[:2], T/2, times[2:], T])
        phi = np.eye(2)
        for h, A, _, _, _, J, _ in pi_pieces([(m, r, h) for (m, r, _), h in zip(record, durations)], "vr"):
            phi = J @ expm(A*h) @ phi
        lam = np.linalg.eigvals(phi)
        return lam[np.argmax(abs(lam))].real
    # the multiplier moves with the hold and release instants: its bar adds the closed form's own sensitivity
    # to them times the event tolerance
    lam, step = multiplier(expected), 1e-9*T
    shifts = np.eye(4)*step
    sensitivity = sum(abs(multiplier(expected+d)-multiplier(expected-d))/(2*step) for d in shifts)/abs(lam)
    mult = multiplier_error(orbit, lam)/(CLOSED_FORM_RTOL + sensitivity*sim.tol_t)
    model = linearize(orbit, {"vr": Source("Vr"), "inj": Source("Vinj")}, {"o": "v(o)", "m": "v(m)"})
    freqs = np.array([0., .07, .49, 1.3])/T
    pieces = lambda inp: pi_pieces(record, inp)
    transfer = finite_max(worst_sidebands(model, inp, ("o", "m"), pieces, freqs) for inp in ("vr", "inj"))
    loop = model.loop_gain(Injection("inj", "o", "m"), freqs[1:])
    ref = [reference_harmonics(pieces("inj"), T, f, (0,))[0] for f in freqs[1:]]
    ref_loop = np.array([-r[0]/r[1] for r in ref])
    loop_error = abs(loop-ref_loop).max()/abs(ref_loop).max()
    mapping = map_checks(sim, orbit, model)
    return verdict((orbit_error, transfer, loop_error), (mult, mapping),
                   ("orbit", "transfer", "loop", "multiplier/bar", "map(fd)")) + (
                       f"events={timing:.2g}s |T| at {freqs[1]:.0f} Hz = {abs(loop[0]):.4g}",)


# ---------------------------------------------------------------------------- soft-start ramp and hold
RAMP = dict(rate=2e3, fall=4e3, top=.5)


def soft_start(rate=RAMP["rate"]):
    """a clamped integrator [0, top] of a +rate / -fall square: ramps up and holds at top, ramps down and holds at 0;
    its output drives the RC v(o)"""
    c = P.Circuit()
    c.V("Va", "a", "0", rate)
    c.V("Vb", "b", "0", -RAMP["fall"])
    c.SW("Hi", "a", "r", 0., np.inf, "hi")
    c.SW("Lo", "b", "r", 0., np.inf, "lo")
    c.Integrator("ss", "v(r)", gain=1., lower=0., upper=RAMP["top"])
    _rc(c, "ss")
    return P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))


@both_backends
def test_soft_start_ramp():
    """Soft-start ramp: the integral of the ramp rate holds at the top (a state-dependent hold entry, dx -> 0) and is
    released at the falling edge (a scheduled release); the ramp-rate perturbation passes while ramping (dx' = da)
    and is erased by the hold.  Multipliers exp(-T/tau) and 0; transfers Va -> v(o), ss.y0 against the closed form;
    the DC gain of the mean output top^2 / (2 rate^2 T) (the hold starts at top / rate)."""
    sim = soft_start()
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    a, b, top = RAMP["rate"], RAMP["fall"], RAMP["top"]
    t_up, t_down = top/a, top/b
    A = np.array([[0., 0.], [1/TAU, -1/TAU]])
    hold = np.diag([0., 1.])
    out = np.array([[0., 1.], [1., 0.]])
    zero, none = np.zeros((2, 1)), np.zeros(2)

    def pieces(_):
        return [(t_up, A, np.array([[1.], [0.]]), out, none, hold, zero),
                (T/2-t_up, A, zero, out, none, np.eye(2), zero),
                (t_down, A, zero, out, none, hold, zero),
                (T/2-t_down, A, zero, out, none, np.eye(2), zero)]
    model = linearize(orbit, {"rate": Source("Va")}, {"v": "v(o)", "y": "ss.y0"})
    transfer = worst_sidebands(model, "rate", ("v", "y"), pieces, np.array([0., .07, .49, 1.3])/T)
    dc = abs(model.transfer("rate", "y", 0.).real/(top**2/(2*a**2*T))-1)
    holds = [e["t"] for e in orbit.events if e["triggered"] == [("integrator limit", "ss")]]
    timing = finite_max(abs(np.array(holds)-(t_up, T/2+t_down)))
    assert len(holds) == 2 and timing <= sim.tol_t, (orbit.events, timing)
    mult = multiplier_error(orbit, np.exp(-T/TAU))
    mapping = map_checks(sim, orbit, model)
    return verdict((mult, transfer, dc), (mapping,), ("multiplier", "transfer", "dc", "map(fd)"))


@both_backends
def test_coincident_holds():
    """Two identical soft-start integrators on the same input hold at the same instant (one boundary, two mode
    events), each driving its own RC (tau and tau / 2): the composed variation must not depend on the order of the
    two holds.  Multipliers exp(-T/tau), exp(-2T/tau) and 0; transfers against the closed form of each channel."""
    c = soft_start().ckt
    c.Integrator("s2", "v(r)", gain=1., lower=0., upper=RAMP["top"])
    c.E("E2", "y2", "0", "s2.y0")
    c.R("R2", "y2", "o2", 1.)
    c.C("C2", "o2", "0", TAU/2)
    sim = P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    together = [e["triggered"] for e in orbit.events if len(e["triggered"]) == 2]
    assert len(together) == 2, orbit.events
    a, b, top = RAMP["rate"], RAMP["fall"], RAMP["top"]
    t_up, t_down = top/a, top/b
    # states (dx1, dv1, dx2, dv2)
    A = np.zeros((4, 4))
    A[1, :2], A[3, 2:] = (1/TAU, -1/TAU), (2/TAU, -2/TAU)
    hold = np.diag([0., 1., 0., 1.])
    out = np.array([[0., 1., 0., 0.], [0., 0., 0., 1.]])
    zero, none, ramp = np.zeros((4, 1)), np.zeros(2), np.array([[1.], [0.], [1.], [0.]])

    def pieces(_):
        return [(t_up, A, ramp, out, none, hold, zero), (T/2-t_up, A, zero, out, none, np.eye(4), zero),
                (t_down, A, zero, out, none, hold, zero), (T/2-t_down, A, zero, out, none, np.eye(4), zero)]
    model = linearize(orbit, {"rate": Source("Va")}, {"v1": "v(o)", "v2": "v(o2)"})
    transfer = worst_sidebands(model, "rate", ("v1", "v2"), pieces, np.array([0., .07, .49, 1.3])/T)
    mult = multiplier_error(orbit, [np.exp(-T/TAU), np.exp(-2*T/TAU)])
    mapping = map_checks(sim, orbit, model)
    return verdict((mult, transfer), (mapping,), ("multiplier", "transfer", "map(fd)")) + (floquet(orbit).method,)


# ------------------------------------------------------- rate-limited follower of a smooth input (cascade)
FOLLOW = dict(vs=1., tau1=1e-4, tau2=1.2e-4, rise=2500., fall=3000.)


def follower(vs=FOLLOW["vs"]):
    """u = v(c2) of two buffered RC stages driven by a 0 / vs square: u' is continuous at the edges, rises past
    the rise limit (tracking -> slewing at a state-dependent surface u' = rise), the output catches u later"""
    c = P.Circuit()
    c.V("Vs", "a", "0", vs)
    _square(c, "a", "p")
    c.R("R1", "p", "c1", 1.)
    c.C("C1", "c1", "0", FOLLOW["tau1"])
    c.E("Eb", "b", "0", "v(c1)")
    c.R("R2", "b", "c2", 1.)
    c.C("C2", "c2", "0", FOLLOW["tau2"])
    c.RateLimiter("rl", "v(c2)", FOLLOW["rise"], FOLLOW["fall"])
    return P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))


def follower_closed(vs=FOLLOW["vs"]):
    t1, t2, rise, fall = FOLLOW["tau1"], FOLLOW["tau2"], FOLLOW["rise"], FOLLOW["fall"]
    A = np.array([[-1/t1, 0.], [1/t2, -1/t2]])

    def flow(level, z, t):
        g = np.zeros((3, 3))
        g[:2, :2], g[:2, 2] = A, [level/t1, 0.]
        return (expm(g*t) @ np.r_[z, 1.])[:2]
    # periodic cascade: z(T) = z(0)
    h1 = lambda z: flow(vs, z, T/2)
    M = np.column_stack([flow(0., h1(e) - h1(np.zeros(2)), T/2) for e in np.eye(2)])
    c0 = np.linalg.solve(np.eye(2)-M, flow(0., h1(np.zeros(2)), T/2))
    slope = lambda level, z, t: (A @ flow(level, z, t) + [level/t1, 0.])[1]
    events = []
    z = c0
    for level, rate, sign in ((vs, rise, 1.), (0., -fall, -1.)):
        start = 0. if sign > 0 else T/2
        grid = np.linspace(0., T/2, 2001)
        s = [sign*slope(level, z, t) - abs(rate) for t in grid]
        i = next(i for i in range(1, len(grid)) if s[i] > 0 >= s[i-1])
        ts = root(lambda t: sign*slope(level, z, t) - abs(rate), grid[i-1], grid[i])
        ys = flow(level, z, ts)[1]
        gap = lambda t: sign*(flow(level, z, t)[1] - (ys + rate*(t-ts)))
        j = next(j for j in range(1, len(grid)) if grid[j] > ts and gap(grid[j]) < 0)
        tc = root(gap, max(grid[j-1], ts*(1+1e-9)), grid[j])
        events.append((start+ts, start+tc))
        z = flow(level, z, T/2)
    return c0, events


@both_backends
def test_rate_limited_follower():
    """Rate limiter following a smooth input: tracking until u' reaches the rise limit (a state-dependent change
    with continuous flow: no jump), slewing (the deviation held), catching up (dy -> du), tracking; the same with
    the fall limit.  Multipliers exp(-T/tau1), exp(-T/tau2) and 0; transfers Vs -> rl.y0, v(c2) against the
    closed form; the map against central differences of the period map."""
    sim = follower()
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    c0, events = follower_closed()
    t1, t2 = FOLLOW["tau1"], FOLLOW["tau2"]
    slews = [e["t"] for e in orbit.events if e["triggered"] == [("rate limit", "rl")]]
    catches = [e["t"] for e in orbit.events if e["triggered"] == [("rate limiter tracking", "rl")]]
    expected = np.array(events)
    timing = finite_max(abs(np.array(slews)-expected[:, 0]).max(), abs(np.array(catches)-expected[:, 1]).max())
    assert len(slews) == 2 and len(catches) == 2 and timing <= sim.tol_t, (orbit.events, events, timing)
    names = sim.state_names
    orbit_error = finite_max(abs(orbit.x0[names.index("C1.v")]-c0[0]), abs(orbit.x0[names.index("C2.v")]-c0[1]))
    Ac = np.array([[-1/t1, 0., 0.], [1/t2, -1/t2, 0.], [0., 0., 0.]])
    track = np.array([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
    out_track, out_slew = np.array([[0., 1., 0.], [0., 1., 0.]]), np.array([[0., 0., 1.], [0., 1., 0.]])
    zero, none = np.zeros((3, 1)), np.zeros(2)
    drive = np.array([[1/t1], [0.], [0.]])
    (s1, c1), (s2, c2) = expected

    def pieces(_):
        return [(s1, Ac, drive, out_track, none, track, zero), (c1-s1, Ac, drive, out_slew, none, track, zero),
                (T/2-c1, Ac, drive, out_track, none, track, zero), (s2-T/2, Ac, zero, out_track, none, track, zero),
                (c2-s2, Ac, zero, out_slew, none, track, zero), (T-c2, Ac, zero, out_track, none, track, zero)]
    model = linearize(orbit, {"vs": Source("Vs")}, {"y": "rl.y0", "u": "v(c2)"})
    transfer = worst_sidebands(model, "vs", ("y", "u"), pieces, np.array([0., .07, .49, 1.3, 3.1])/T)
    mult = multiplier_error(orbit, [np.exp(-T/t1), np.exp(-T/t2)])
    mapping = map_checks(sim, orbit, model)
    return verdict((orbit_error, mult, transfer), (mapping,),
                   ("orbit", "multiplier", "transfer", "map(fd)")) + (f"events={timing:.2g}s",)


# ---------------------------------------------------------------------------------- resting on a border
def _refused(call, block):
    try:
        call()
    except ModeBlockError as error:
        assert str(error).startswith(block + ":"), error
        return str(error)
    raise AssertionError(f"{block}: an orbit resting on a mode border was not refused")


@both_backends
def test_mode_border_refused():
    """A rate limiter tracking the soft-start ramp whose slope equals its rise limit (tracking and slewing give the
    same orbit, different perturbation laws), and a clamped integrator held at its limit by a zero input that a
    source sets (released by any negative perturbation): linearize refuses with ModeBlockError naming the block.
    Perturbations of the states do not move either border, so floquet gives the multipliers (exp(-T/tau), 0)."""
    sim = soft_start()
    c = sim.ckt
    c.RateLimiter("rl", "ss.y0", RAMP["rate"], 1e6)
    sim = P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    text = _refused(lambda: linearize(orbit, {"rate": Source("Va")}, {"v": "v(o)"}), "rl")
    # the fall rate source does not act while the rate limiter rests (the ramp up): no refusal for it
    linearize(orbit, {"fall": Source("Vb")}, {"v": "v(o)"})
    worst = multiplier_error(orbit, np.exp(-T/TAU))
    c = P.Circuit()
    c.V("Va", "a", "0", RAMP["rate"])
    c.V("Vz", "z", "0", 0.)
    c.SW("Hi", "a", "r", 0., np.inf, "hi")
    c.SW("Lo", "z", "r", 0., np.inf, "lo")
    c.Integrator("ss", "v(r)", gain=1., lower=0., upper=RAMP["top"], x0=RAMP["top"])
    _rc(c, "ss")
    sim = P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    _refused(lambda: linearize(orbit, {"zero": Source("Vz")}, {"v": "v(o)"}), "ss")
    held = linearize(orbit, {"rate": Source("Va")}, {"v": "v(o)"})      # Va does not move the resting guard
    worst = finite_max(worst, abs(held.transfer("rate", "v", 0.)), multiplier_error(orbit, np.exp(-T/TAU)))
    return worst, CLOSED_FORM_RTOL, text[:150]


# ------------------------------------------------------------------------------ time-domain injection
def sine_injection(build, offset, out, f, amplitude, warm_periods=40, cycles=2):
    """peak output phasor at f per unit input phasor from the engine's transient with the exact source law
    offset +- amplitude sin(2 pi f t) (pwlsim.Sine), centred (+a and -a: even orders cancel), after warm_periods
    clock periods rounded up to whole injection cycles; the exact Fourier coefficient over `cycles` cycles"""
    span = 1/f
    warm = np.ceil(warm_periods*T/span)*span
    phasor = {}
    for sign in (1., -1.):
        sim = build(P.Sine(sign*amplitude, f, offset=offset))
        start = sim.transient(warm, record=False)
        res = sim.transient(warm + cycles*span, t0=warm, x0=start["x"], key0=start["key"], nsamp=1)
        phasor[sign] = 2*res.fourier(out, cycles, T=cycles*span)[cycles]
    return (phasor[1.]-phasor[-1.])/(2*amplitude*-1j)        # a sin(w t) has the peak phasor -j a


@both_backends
def test_time_domain_injection():
    """The engine's own transient with an exact sinusoidal source law (independent of the small-signal chain)
    against linearize for the rate-limiter loop and the clamped PI.  Frequencies 1/(N T): the injection cycle spans
    whole clock periods (the orbit's harmonics are orthogonal to the fundamental) and 2 f T is not an integer (no
    image).  The finite amplitude moves the mode changes; the centred difference leaves O(a^2): the bar is the
    change between amplitudes 2a and a (three times the O(a^2) error that remains at a)."""
    worst, detail = 0., []
    for label, build, value, out in (("rate", rate_loop, LOOP["vr"], "v(o)"), ("pi", clamped_pi, PI["vr"], "v(o)")):
        orbit = build().steady_state(tol=1e-12, nsamp=20)
        model = linearize(orbit, {"vr": Source("Vr")}, {"out": out})
        freqs = 1/(np.array([14, 3])*T)
        predicted = model.transfer("vr", "out", freqs)
        peak = orbit.peak(out)
        rounding = 64*EPS*finite_max(abs(peak["min"]), abs(peak["max"]))/1e-3     # the phasors' rounding over 2 a
        for f, h in zip(freqs, predicted):
            coarse, fine = (sine_injection(build, value, out, f, a) for a in (2e-3, 1e-3))
            bar = abs(fine-coarse) + rounding
            worst = finite_max(worst, abs(fine-h)/bar)
            detail.append(f"{label}@{f:.0f}Hz: err={abs(fine/h-1):.2g} bar={bar/abs(h):.2g}")
    return worst, 1., " ".join(detail)


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
