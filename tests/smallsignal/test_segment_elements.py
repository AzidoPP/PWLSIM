"""Small signal of orbits through the segment elements (pwlsim.segments) against closed forms.

A segment element is continuous in its input, so a breakpoint crossing has no state jump and no saltation
term: on each piece the variation obeys the scalar law of the segment it is on (the limiter's slope 0 or 1,
the map's slope, the PWL resistor's segment conductance, the PWL inductor's segment inductance), and the
harmonic transfer is the integral of those laws over the pieces.  An orbit resting exactly on a breakpoint
has no derivative (the two sides differ and the side held depends on the history of the state): it is
refused with RestingPairError naming the element and the breakpoint.
"""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.optimize import brentq
from pwlx.smallsignal import RestingPairError, Source, floquet, linearize
import pwlsim as P

# relative accuracy of the orbit, the multipliers and the harmonic transfers against the closed forms
CLOSED_FORM_RTOL = 1e-12
ORDERS = (-1, 0, 1)


def _integ(a, h):
    return np.expm1(a*h)/a if a != 0 else h


def closed_harmonics(pieces, period, freqs, orders=ORDERS):
    """Sidebands {k: [len(freqs)] complex} of y = cx x + cu u for x' = a x + b u on consecutive pieces
    (h, a, b, cx, cu) driven by u = exp(s t), s = 2 pi j f: the periodic factor p of x = exp(s t) p(t)
    obeys p' = (a - s) p + b, and sideband k is its output's Fourier coefficient at k / period."""
    out = {k: np.zeros(len(freqs), complex) for k in orders}
    for j, f in enumerate(freqs):
        s = 2j*np.pi*f
        forced, phi = 0., 1.
        for h, a, b, _, _ in pieces:
            phi *= np.exp((a-s)*h)
            forced = np.exp((a-s)*h)*forced + b*_integ(a-s, h)
        for k in orders:
            w = -2j*np.pi*k/period
            q, t, total = forced/(1-phi), 0., 0.
            for h, a, b, cx, cu in pieces:
                A = a-s
                state = q*_integ(A+w, h) + b/A*(_integ(A+w, h)-_integ(w, h))
                total += np.exp(w*t)/period*(cx*state + cu*_integ(w, h))
                q = np.exp(A*h)*q + b*_integ(A, h)
                t += h
            out[k][j] = total
    return out


def _compare(model, pieces_by_output, period, freqs):
    """Largest error of the model's sidebands against the closed forms, relative to the largest closed-form
    magnitude of each output (absolute where the closed form is zero: a saturated element)."""
    actual = model.sidebands(freqs, list(ORDERS))
    worst = 0.
    for i, pieces in enumerate(pieces_by_output):
        ref = closed_harmonics(pieces, period, freqs)
        scale = finite_max(finite_max(abs(ref[k]).max() for k in ORDERS), 1.)
        worst = finite_max(worst, finite_max(abs(actual[k][:, i, 0]-ref[k]).max() for k in ORDERS)/scale)
    return worst


# ----------------------------------------------------------------------------------------------- control path
T, DUTY, R, CAP, KFB = 1e-3, .4, 1., 2e-3, .5
FREQS = np.array([0., .07, .49, 1.3])/T


def control_loop(u0, element, kfb=KFB):
    """A switched RC fed by the output y of a segment element whose input is u = Vr - kfb v(a): the element sits
    in the control path of a sampled feedback.  element: ("limiter", lower, upper) or ("map", xs, ys)."""
    c = P.Circuit()
    c.V("Vr", "r", "0", u0)
    if element[0] == "limiter":
        c.Limiter("lim", {"v(r)": 1., "v(a)": -kfb}, element[1], element[2])
    else:
        c.PWLMap("lim", {"v(r)": 1., "v(a)": -kfb}, element[1], element[2])
    c.E("Es", "s", "0", "lim.y0")
    c.SW("High", "s", "b", 0., np.inf, "hi")
    c.SW("Low", "0", "b", 0., np.inf, "lo")
    c.R("R", "b", "a", R)
    c.C("C", "a", "0", CAP)
    sim = P.Simulator(c, T, P.pwm(T, DUTY, hi="hi", lo="lo"))
    return sim, sim.steady_state(tol=1e-12)


def control_region(u0, slope, intercept, low, high, element):
    """Closed form of the orbit held on one segment y = slope u + intercept (low < u < high on the whole orbit):
    orbit start, multiplier and sidebands of v(a) and of the element output against the engine"""
    tau = R*CAP
    a_on, a_off = -(1+slope*KFB)/tau, -1./tau
    e1, e2 = np.exp(a_on*DUTY*T), np.exp(a_off*(1-DUTY)*T)
    v_on = (slope*u0+intercept)/(1+slope*KFB)
    v0 = v_on*(1-e1)*e2/(1-e1*e2)
    v1 = v_on+(v0-v_on)*e1
    u_range = (u0-KFB*v1, u0-KFB*v0)
    assert low < min(u_range) and finite_max(u_range) < high, ("orbit leaves the segment", u_range)
    sim, orbit = control_loop(u0, element)
    model = linearize(orbit, {"ref": Source("Vr")}, {"v": "C.v", "y": "lim.y0"})
    on, off = (DUTY*T, a_on, slope/tau), ((1-DUTY)*T, a_off, 0.)
    pieces_v = [(*on, 1., 0.), (*off, 1., 0.)]
    pieces_y = [(*on, -slope*KFB, slope), (*off, -slope*KFB, slope)]
    errors = (abs(orbit.x0[0]/v0-1), abs(floquet(orbit).multipliers[0]/(e1*e2)-1),
              _compare(model, [pieces_v, pieces_y], T, FREQS))
    return finite_max(errors)


def test_limiter_regions():
    """Limiter [0.2, 1] in the control path: below (y = 0.2, slope 0), inside (y = u, slope 1), above (y = 1,
    slope 0), each orbit on one segment; and a PWL map inside its middle segment (slope 2.5).  Closed forms:
    on-interval rate -(1 + slope kfb)/RC, input gain slope/RC, multiplier exp(rates x durations)."""
    limiter = ("limiter", .2, 1.)
    cases = (("below", .1, 0., .2, -np.inf, .2, limiter), ("inside", 1., 1., 0., .2, 1., limiter),
             ("above", 1.5, 0., 1., 1., np.inf, limiter),
             ("map", 1.2, 2.5, -1.15, .5, 1.5, ("map", [0., .5, 1.5, 2.], [0., .1, 2.6, 2.7])))
    worst, detail = 0., []
    for label, u0, slope, intercept, low, high, element in cases:
        e = control_region(u0, slope, intercept, low, high, element)
        worst = finite_max(worst, e)
        detail.append(f"{label}={e:.2g}")
    return worst, CLOSED_FORM_RTOL, " ".join(detail)


def test_limiter_crossing():
    """u0 = 1.2: the limiter clips (y = 1) at the start of the on-interval and leaves the clip where
    v = (u0 - 1)/kfb; it re-enters the clip in the off-interval (no effect: the switch is open).  The field is
    continuous at both crossings (no saltation): the variation follows rate -1/RC (clipped) and
    -(1 + kfb)/RC with input gain 1/RC (inside)."""
    u0, upper, tau = 1.2, 1., R*CAP
    vk = (u0-upper)/KFB
    v_in = u0/(1+KFB)

    def cycle(v0):
        t1 = tau*np.log((upper-v0)/(upper-vk))
        v1 = v_in+(vk-v_in)*np.exp(-(1+KFB)*(DUTY*T-t1)/tau)
        return v1*np.exp(-(1-DUTY)*T/tau), t1, v1
    v0 = brentq(lambda v: cycle(v)[0]-v, 0., vk, xtol=1e-16, rtol=4*np.finfo(float).eps)
    _, t1, v1 = cycle(v0)
    t3 = tau*np.log(v1/vk)
    assert 0 < t1 < DUTY*T and 0 < t3 < (1-DUTY)*T
    sim, orbit = control_loop(u0, ("limiter", .2, upper))
    model = linearize(orbit, {"ref": Source("Vr")}, {"v": "C.v", "y": "lim.y0"})
    a_in = -(1+KFB)/tau
    clip_on, inside_on = (t1, -1/tau, 0.), (DUTY*T-t1, a_in, 1/tau)
    inside_off, clip_off = (t3, -1/tau, 0.), ((1-DUTY)*T-t3, -1/tau, 0.)
    pieces_v = [(*p, 1., 0.) for p in (clip_on, inside_on, inside_off, clip_off)]
    pieces_y = [(*clip_on, 0., 0.), (*inside_on, -KFB, 1.), (*inside_off, -KFB, 1.), (*clip_off, 0., 0.)]
    multiplier = np.exp(-t1/tau + a_in*(DUTY*T-t1) - (1-DUTY)*T/tau)
    crossings = sum(1 for e in orbit.events if e["kind"] == "state")
    assert crossings == 2, orbit.events
    errors = (abs(orbit.x0[0]/v0-1), abs(floquet(orbit).multipliers[0]/multiplier-1),
              _compare(model, [pieces_v, pieces_y], T, FREQS))
    return finite_max(errors), CLOSED_FORM_RTOL, "orbit=%.2g multiplier=%.2g transfer=%.2g" % errors


# ------------------------------------------------------------------------------------------------- PWL load
LOAD_V, LOAD_I = [0., 1., 2., 3.], [0., .5, 2.5, 2.75]      # conductances 0.5, 2, 0.25 S


def load_circuit(vs, cap):
    c = P.Circuit()
    c.V("Vs", "g", "0", vs)
    c.SW("High", "g", "b", 0., np.inf, "hi")
    c.SW("Low", "0", "b", 0., np.inf, "lo")
    c.R("R", "b", "a", R)
    c.C("C", "a", "0", cap)
    c.PWLR("Rx", "a", "0", LOAD_V, LOAD_I)
    sim = P.Simulator(c, T, P.pwm(T, .5, hi="hi", lo="lo"))
    return sim, sim.steady_state(tol=1e-12)


def _segment(k):
    g = (LOAD_I[k+1]-LOAD_I[k])/(LOAD_V[k+1]-LOAD_V[k])
    return g, LOAD_I[k]-g*LOAD_V[k]


def test_pwl_load_regions():
    """Switched RC loaded by a PWL resistor, orbit on one segment i = g v + c (below 1 V: 0.5 S, between 1 and
    2 V: 2 S, above 2 V: 0.25 S): rate -(1/R + g)/C in both intervals, input gain 1/(RC) while on, the load
    current varies by g dv."""
    cap = 1e-2
    worst, detail = 0., []
    for label, vs, k in (("below", 2., 0), ("inside", 4.5, 1), ("above", 10.5, 2)):
        g, c0 = _segment(k)
        a = -(1/R+g)/cap
        e = np.exp(a*T/2)
        v_on, v_off = (vs/R-c0)/(1/R+g), -c0/(1/R+g)
        v0 = (v_off*(1-e) + e*v_on*(1-e))/(1-e*e)
        v1 = v_on+(v0-v_on)*e
        assert LOAD_V[k] < v0 < v1 < LOAD_V[k+1] or (k == 2 and LOAD_V[k] < v0), (label, v0, v1)
        sim, orbit = load_circuit(vs, cap)
        model = linearize(orbit, {"line": Source("Vs")}, {"v": "C.v", "i": "Rx.i"})
        on, off = (T/2, a, 1/(R*cap)), (T/2, a, 0.)
        errors = (abs(orbit.x0[0]/v0-1), abs(floquet(orbit).multipliers[0]/(e*e)-1),
                  _compare(model, [[(*on, 1., 0.), (*off, 1., 0.)], [(*on, g, 0.), (*off, g, 0.)]], T, FREQS))
        worst = finite_max(worst, *errors)
        detail.append(f"{label}={finite_max(errors):.2g}")
    return worst, CLOSED_FORM_RTOL, " ".join(detail)


def test_pwl_load_crossing():
    """Vs = 3 V, C = 2 mF: the load voltage crosses the 1 V knee upward in the on-interval and downward in the
    off-interval (four pieces: 0.5 S, 2 S, 2 S, 0.5 S); the current is continuous at the knee (no saltation)."""
    vs, cap, knee = 3., 2e-3, LOAD_V[1]
    segs = [_segment(0), _segment(1)]

    def law(k, u):
        g, c0 = segs[k]
        return -(1/R+g)/cap, (u/R-c0)/(1/R+g)

    def reach(v, k, u, target):
        a, inf = law(k, u)
        return np.log((target-inf)/(v-inf))/a

    def advance(v, k, u, h):
        a, inf = law(k, u)
        return inf+(v-inf)*np.exp(a*h)

    def cycle(v0):
        t1 = reach(v0, 0, vs, knee)
        v1 = advance(knee, 1, vs, T/2-t1)
        t3 = reach(v1, 1, 0., knee)
        return advance(knee, 0, 0., T/2-t3), t1, v1, t3
    v0 = brentq(lambda v: cycle(v)[0]-v, 0., knee, xtol=1e-16, rtol=4*np.finfo(float).eps)
    _, t1, v1, t3 = cycle(v0)
    assert 0 < t1 < T/2 and 0 < t3 < T/2 and v1 > knee
    sim, orbit = load_circuit(vs, cap)
    model = linearize(orbit, {"line": Source("Vs")}, {"v": "C.v", "i": "Rx.i"})
    spans = ((t1, 0, 1/(R*cap)), (T/2-t1, 1, 1/(R*cap)), (t3, 1, 0.), (T/2-t3, 0, 0.))
    pieces_v = [(h, law(k, 0.)[0], b, 1., 0.) for h, k, b in spans]
    pieces_i = [(h, law(k, 0.)[0], b, segs[k][0], 0.) for h, k, b in spans]
    multiplier = np.exp(sum(h*law(k, 0.)[0] for h, k, _ in spans))
    crossings = sum(1 for e in orbit.events if e["kind"] == "state")
    assert crossings == 2, orbit.events
    errors = (abs(orbit.x0[0]/v0-1), abs(floquet(orbit).multipliers[0]/multiplier-1),
              _compare(model, [pieces_v, pieces_i], T, FREQS))
    return finite_max(errors), CLOSED_FORM_RTOL, "orbit=%.2g multiplier=%.2g transfer=%.2g" % errors


# ---------------------------------------------------------------------------------------- PWL inductor
def test_flux_inductor_regions():
    """Switched RL with a saturating PWL inductor (1 mH for |i| < 1 A, 0.1 mH beyond), orbit inside one segment:
    L_k di/dt = v - R i, rate -R/L_k, input gain 1/L_k while on, multiplier exp(-R T / L_k)."""
    period, res = 1e-4, 1.
    freqs = np.array([0., .07, .49, 1.3])/period
    worst, detail = 0., []
    for label, vs, ind in (("linear", 1., 1e-3), ("saturated", 4., 1e-4)):
        c = P.Circuit()
        c.V("Vs", "g", "0", vs)
        c.SW("High", "g", "b", 0., np.inf, "hi")
        c.SW("Low", "0", "b", 0., np.inf, "lo")
        c.R("R", "b", "a", res)
        c.LQ("L", "a", "0", [-2., -1., 1., 2.], [-1.1e-3, -1e-3, 1e-3, 1.1e-3])
        sim = P.Simulator(c, period, P.pwm(period, .5, hi="hi", lo="lo"))
        orbit = sim.steady_state(tol=1e-12)
        a = -res/ind
        e = np.exp(a*period/2)
        i0 = vs/res*(1-e)*e/(1-e*e)
        i1 = vs/res+(i0-vs/res)*e
        assert (abs(i1) < 1.) == (label == "linear") and (i0 > 1.) == (label == "saturated"), (i0, i1)
        model = linearize(orbit, {"line": Source("Vs")}, {"i": "L.i"})
        pieces = [(period/2, a, 1/ind, 1., 0.), (period/2, a, 0., 1., 0.)]
        errors = (abs(orbit.value("L.i", "start")/i0-1), abs(floquet(orbit).multipliers[0]/(e*e)-1),
                  _compare(model, [pieces], period, freqs))
        worst = finite_max(worst, *errors)
        detail.append(f"{label}={finite_max(errors):.2g}")
    return worst, CLOSED_FORM_RTOL, " ".join(detail)


# ------------------------------------------------------------------------------------------ at a breakpoint
def _refused(orbit, inputs, outputs, element, breakpoint):
    try:
        linearize(orbit, inputs, outputs)
    except RestingPairError as error:
        text = str(error)
        assert text.startswith(element+":") and f"breakpoint {breakpoint:.12g}" in text, text
        return text
    raise AssertionError(f"{element}: linearize at the breakpoint {breakpoint} was not refused")


def test_breakpoint_refused():
    """Open loop (kfb = 0), Vr exactly at the lower (0.2) and upper (1) limit: the limiter input rests on the
    breakpoint for the whole period.  The response to +dVr and -dVr differs (slope 1 above / 0 below the lower
    limit), and the side the configuration solver holds depends on the history (a cold start holds the ramp
    off, a warm start from the other configuration holds it on): linearize refuses with RestingPairError naming
    the limiter and the breakpoint, from either held side.  The state does not move the pair, so the Floquet
    multiplier exists: exp(-T/RC).  Likewise a PWL resistor biased by a current source exactly at its 1 V knee
    (its voltage feeds the switched RC through a controlled source)."""
    worst, held = 0., []
    for limit in (.2, 1.):
        sim, orbit = control_loop(limit, ("limiter", .2, 1.), kfb=0.)
        worst = finite_max(worst, abs(floquet(orbit).multipliers[0]/np.exp(-T/(R*CAP))-1))
        _refused(orbit, {"ref": Source("Vr")}, {"v": "C.v"}, "lim", limit)
        ramp = sim.net.nsw + [e.name for e in sim.net.d_el].index("lim.m.d%d" % (1 if limit == .2 else 2))
        key = list(orbit.key_start)
        key[ramp] = 1 - key[ramp]
        other = sim.steady_state(x0=orbit.x0, key0=tuple(key), tol=1e-12)
        assert other.key_start[ramp] != orbit.key_start[ramp], "the warm start did not hold the other side"
        worst = finite_max(worst, abs(other.x0[0]/orbit.x0[0]-1))
        _refused(other, {"ref": Source("Vr")}, {"v": "C.v"}, "lim", limit)
        held.append(f"{limit:g}:{orbit.key_start[ramp]}/{other.key_start[ramp]}")
    c = P.Circuit()
    c.I("Ib", "0", "nb", .5)
    c.PWLR("Rb", "nb", "0", LOAD_V, LOAD_I)
    c.E("Es", "s", "0", "v(nb)")
    c.SW("High", "s", "b", 0., np.inf, "hi")
    c.SW("Low", "0", "b", 0., np.inf, "lo")
    c.R("R", "b", "a", R)
    c.C("C", "a", "0", CAP)
    sim = P.Simulator(c, T, P.pwm(T, DUTY, hi="hi", lo="lo"))
    orbit = sim.steady_state(tol=1e-12)
    worst = finite_max(worst, abs(orbit.value("v(nb)", "start")-LOAD_V[1]))
    text = _refused(orbit, {"bias": Source("Ib")}, {"v": "C.v"}, "Rb", LOAD_V[1])
    return worst, CLOSED_FORM_RTOL, "held cold/warm " + " ".join(held), "|", text[:160]


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
