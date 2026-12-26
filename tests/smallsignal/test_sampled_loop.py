"""Sampled-data loops: a clocked PI on a first-order plant against the exact z-domain closed form.

The plant G(s) = 1/(1 + s tau) is driven by the held PI output (an E source reading the register); its output is
sampled at the clock edges.  With a = exp(-T/tau) the zero-order-hold equivalent is P(z) = (1 - a)/(z - a), with one
sample of computation delay z^-1 P(z).  The backward-Euler PI is C(z) = kp + ki T z/(z - 1).  Independent references:
  multipliers: roots of den(P) den(C) z^d + num(P) num(C) (closed-loop characteristic polynomial);
  digital loop gain (injection added to the PI output register): L(z) = C(z) z^-d P(z);
  analog injection in front of the sampler, Middlebrook ratio of the phasors at f: P0 / (1 + L - P0) with
  P0 = C z^-d G(s) H0(s)/T, H0(s) = (1 - exp(-sT))/s (the sampler folds every other image into L);
  reference to output (baseband): P0/(1 + L); its sideband k: C z^-d G(s_k) H0(s_k)/T / (1 + L).
"""

from tests.support.numeric import finite_max
import math

from ._support import np, relative, run
import pwlsim as P
from pwlx.smallsignal import Injection, Register, Source, floquet, linearize

T, TAU, KP, KI = 1e-4, 3e-4, 0.4, 2000.0
BACKENDS = ("python", "cpp")


def circuit(delay, ratio=1.0, fraction=0.0):
    """delay: one sample of computation delay (a ZOH on the controller clock reads the PID output before the PID
    writes); fraction: the PID output written fraction T after its sample instead"""
    c = P.Circuit("sampled pi")
    c.V("Vr", "ref", "0", 0.5)
    c.R("Rr", "ref", "0", 1.0)
    c.Clock("clk", T*ratio)
    c.DiscretePID("pi", "v(ref) - v(sense)", "clk", ts=T*ratio, kp=KP, ki=KI, antiwindup="none", delay=fraction*T)
    held = "pi.y0"
    if delay:
        c.ZOH("d", "pi.y0", "clk")
        held = "d.y0"
    c.E("Eu", "u", "0", held)
    c.R("R", "u", "out", 1.0)
    c.C("C", "out", "0", TAU)
    c.V("Vi", "sense", "out", 0.0)          # analog injection: v(sense) = v(out) + e
    return c


def closed_form(f, delay, period=T):
    s = 2j*np.pi*np.asarray(f, float)
    z = np.exp(s*period)
    a = math.exp(-period/TAU)
    P_z = (1 - a)/(z - a)
    C_z = (KP + KI*period*z/(z - 1))*z**(-delay)
    G = 1/(1 + s*TAU)
    H0 = (1 - np.exp(-s*period))/s
    L = C_z*P_z
    P0 = C_z*G*H0/period
    return L, P0/(1 + L - P0), P0/(1 + L)


def characteristic_roots(delay, period=T):
    a = math.exp(-period/TAU)
    # (z - a)(z - 1) z^d + (1 - a)(kp (z - 1) + ki T z)
    left = np.polymul([1, -a], [1, -1])
    left = np.polymul(left, [1] + [0]*delay)
    right = (1 - a)*np.array([KP + KI*period, -KP])
    return np.roots(np.polyadd(left, right))


def _orbit(be, delay, ratio=1.0):
    sim = P.Simulator(circuit(delay, ratio), T, {}, backend=be)
    return sim.steady_state(tol=1e-12)


def _nonzero(values):
    values = np.asarray(values, complex)
    return np.sort_complex(values[abs(values) > 1e-6])


def test_multipliers():
    worst, detail = 0., []
    for be in BACKENDS:
        for delay in (0, 1):
            orbit = _orbit(be, delay)
            st = floquet(orbit)
            ref = np.sort_complex(characteristic_roots(delay))
            got = _nonzero(st.multipliers)
            assert len(got) == len(ref), (be, delay, st.multipliers, ref)
            worst = finite_max(worst, relative(got, ref))
            # the variational period map of the harmonic model (register reset maps in the saltation chain)
            model = linearize(orbit, {"ref": Source("Vr")}, {"out": "v(out)"})
            got = _nonzero(model.sampled().poles)
            worst = finite_max(worst, relative(got, ref))
            detail.append(f"{be}/d{delay}")
    return worst, 1e-9, *detail


def test_loop_gains():
    f = np.array([3.0, 70.0, 700.0, 2100.0, 4900.0])
    worst = 0.
    for be in BACKENDS:
        for delay in (0, 1):
            orbit = _orbit(be, delay)
            held = "d.y0" if delay else "pi.y0"
            model = linearize(orbit, {"digital": Register(held), "analog": Source("Vi"), "ref": Source("Vr")},
                              {"out": "v(out)", "sense": "v(sense)"})
            L, measured, reference = closed_form(f, delay)
            worst = finite_max(worst, relative(model.digital_loop_gain("digital", f), L))
            probe = Injection("analog", returned="out", driven="sense")
            worst = finite_max(worst, relative(model.loop_gain(probe, f), measured))
            worst = finite_max(worst, relative(model.transfer("ref", "out", f), reference))
    return worst, 1e-9


def test_reference_sidebands():
    f = np.array([70.0, 2100.0])
    worst = 0.
    for be in BACKENDS:
        orbit = _orbit(be, 1)
        model = linearize(orbit, {"ref": Source("Vr")}, {"out": "v(out)"})
        bands = model.sidebands(f, (-2, -1, 1, 3))
        s = 2j*np.pi*f
        z = np.exp(s*T)
        L, _, _ = closed_form(f, 1)
        C_z = (KP + KI*T*z/(z - 1))/z
        for k, h in bands.items():
            sk = s + 2j*np.pi*k/T
            ref = C_z*(1/(1 + sk*TAU))*(1 - np.exp(-sk*T))/sk/T/(1 + L)
            worst = finite_max(worst, relative(h[..., 0, 0], ref))
    return worst, 1e-9


def test_above_nyquist():
    """above half the sample rate: the digital loop gain is periodic in f (L(z) at f + fs equals L at f); the analog
    probe is not (P0 / (1 + L - P0) at 1.3 fs and 2.7 fs)"""
    f = np.array([700.0, 2100.0])
    fs = 1/T
    worst = 0.
    for be in BACKENDS:
        model = linearize(_orbit(be, 1), {"digital": Register("d.y0"), "analog": Source("Vi")},
                          {"out": "v(out)", "sense": "v(sense)"})
        base = model.digital_loop_gain("digital", f)
        worst = finite_max(worst, relative(model.digital_loop_gain("digital", f + fs), base))
        worst = finite_max(worst, relative(model.digital_loop_gain("digital", f + 3*fs), base))
        high = np.array([1.3*fs, 2.7*fs])
        _, measured, _ = closed_form(high, 1)
        probe = Injection("analog", returned="out", driven="sense")
        worst = finite_max(worst, relative(model.loop_gain(probe, high), measured))
    return worst, 1e-9


def test_fractional_delay():
    """computation delay delta T: the register that drives the plant is written delta T after the sample.
    P_delta(z) = ((1 - c) z + c - a) / (z (z - a)), c = exp(-(1 - delta) T / tau) (modified z-transform of the held
    first-order response); analog injection: P0 carries exp(-s delta T)"""
    delta = 0.3
    f = np.array([3.0, 700.0, 4900.0])
    s = 2j*np.pi*f
    z = np.exp(s*T)
    a, cc = math.exp(-T/TAU), math.exp(-(1 - delta)*T/TAU)
    Cz = KP + KI*T*z/(z - 1)
    L = Cz*((1 - cc)*z + cc - a)/(z*(z - a))
    P0 = Cz*np.exp(-s*delta*T)*(1 - np.exp(-s*T))/s/(1 + s*TAU)/T
    roots = np.roots(np.polyadd(np.polymul(np.polymul([1, 0], [1, -a]), [1, -1]),
                                np.polymul([1 - cc, cc - a], [KP + KI*T, -KP])))
    worst = 0.
    for be in BACKENDS:
        sim = P.Simulator(circuit(0, fraction=delta), T, {}, backend=be)
        orbit = sim.steady_state(tol=1e-12)
        worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), np.sort_complex(roots)))
        model = linearize(orbit, {"digital": Register("pi.y0"), "analog": Source("Vi")},
                          {"out": "v(out)", "sense": "v(sense)"})
        worst = finite_max(worst, relative(model.digital_loop_gain("digital", f), L))
        probe = Injection("analog", returned="out", driven="sense")
        worst = finite_max(worst, relative(model.loop_gain(probe, f), P0/(1 + L - P0)))
    return worst, 1e-9


def test_two_samples_per_orbit():
    """the controller clock at half the orbit period: two writes per orbit, the orbit map is the square of the sample
    map, the register samples give the z-domain loop gain at the sample period"""
    f = np.array([3.0, 700.0, 4900.0])
    worst = 0.
    for be in BACKENDS:
        orbit = _orbit(be, 1, 0.5)
        ref = np.sort_complex(characteristic_roots(1, T/2)**2)
        worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), ref))
        model = linearize(orbit, {"digital": Register("d.y0"), "ref": Source("Vr")}, {"out": "v(out)"})
        assert model.registers["d.y0"] == 2
        L, _, reference = closed_form(f, 1, T/2)
        worst = finite_max(worst, relative(model.digital_loop_gain("digital", f), L))
        worst = finite_max(worst, relative(model.transfer("ref", "out", f), reference))
    return worst, 1e-9


def test_saturated_and_quantized():
    """zero-gain registers: a PID held on its output limit (tracking anti-windup) and a quantizer inside one step
    return a zero digital loop gain and the open-loop multipliers; a quantizer input on a decision level is refused
    (its derivative is one-sided)"""
    from pwlx.smallsignal import OneSidedWriteError
    f = np.array([70.0, 2100.0])
    a = math.exp(-T/TAU)
    worst = 0.
    for be in BACKENDS:
        c = P.Circuit("saturated")
        c.V("Vr", "ref", "0", 0.5)
        c.R("Rr", "ref", "0", 1.0)
        c.Clock("clk", T)
        c.DiscretePID("pi", "v(ref) - v(out)", "clk", ts=T, kp=KP, ki=KI, upper=0.3, antiwindup="track")
        c.E("Eu", "u", "0", "pi.y0")
        c.R("R", "u", "out", 1.0)
        c.C("C", "out", "0", TAU)
        orbit = P.Simulator(c, T, {}, backend=be).steady_state(tol=1e-12)
        model = linearize(orbit, {"digital": Register("pi.y0")}, {"out": "v(out)"})
        worst = finite_max(worst, float(np.max(abs(model.digital_loop_gain("digital", f)))))
        worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), [a]))
        q = P.Circuit("quantized")
        q.V("Vr", "ref", "0", 0.5)
        q.R("Rr", "ref", "0", 1.0)
        q.Clock("clk", T)
        q.Quantizer("adc", "v(ref) + 0.03", "clk", 0.25)
        q.E("Eu", "u", "0", "adc.y0")
        q.R("R", "u", "out", 1.0)
        q.C("C", "out", "0", TAU)
        orbit = P.Simulator(q, T, {}, backend=be).steady_state(tol=1e-12)
        model = linearize(orbit, {"digital": Register("adc.y0"), "ref": Source("Vr")}, {"out": "v(out)"})
        worst = finite_max(worst, float(np.max(abs(model.transfer("ref", "out", f)))))
        q.set("Vr", 0.5 - 0.03 + 0.125)            # the sampled input on the decision level between 0.5 and 0.75
        orbit = P.Simulator(q, T, {}, backend=be).steady_state(tol=1e-12)
        try:
            linearize(orbit, {"ref": Source("Vr")}, {"out": "v(out)"})
            raise AssertionError("a quantizer input on a decision level must be refused")
        except OneSidedWriteError:
            pass
    return worst, 1e-12


def _period_map_check(sim, orbit, model, steps=(1e-6, 1e-7)):
    """M J0 against J0 (central differences of the engine's period map from the left-limit start), one value per
    step size: the model's map runs between right limits at t0 (M = J0 Phi), the engine's between left limits"""
    from pwlx.smallsignal._engine_access import initial_vector
    n = len(orbit.x0)
    M, J0 = model.sampled().A[:n, :n], model.intervals[-1].J[:n, :n]
    x0 = initial_vector(orbit)[:n]
    gv = [orbit.info["gv0"][g] for g in sim.net.gate_names]
    cols = [i for i in range(n) if sim.net.x_kind[i] != "G"]

    def end(x):
        return sim.replay(x, 0.0, orbit.span, orbit.key_start, gv0=gv,
                          pending0=sim.pending_actions(orbit.info["pending"]),
                          suppress0=sim.suppressed_guards(orbit.info["suppress"]))["x"]
    errors = []
    ix = np.ix_(cols, cols)
    for step in steps:
        fd = np.zeros((n, n))
        for i in cols:
            h = step*finite_max(1., abs(x0[i]))
            e = np.zeros(n)
            e[i] = h
            fd[:, i] = (end(x0 + e) - end(x0 - e))/(2*h)
        errors.append(relative((M @ J0)[ix], (J0 @ fd)[ix]))
    return errors


def test_register_write_and_mode_action():
    """one clock edge with a register write and a mode action: a ZOH writes h = v(s) + 0.3 v(out) (s a cosine of
    period 2 T, sampled at +1 and -1), a clamped integrator integrates h + 0.2, reaches its upper limit and is held
    until the edge at T, where the write reverses its input and releases it.  Order: the write, then the mode
    relation of the configuration entered (the released integrator sees the written value).  Against central
    differences of the engine's period map at two step sizes."""
    from pwlx.smallsignal.modes import relation
    worst, detail = 0., []
    for be in BACKENDS:
        c = P.Circuit("write and release")
        c.Clock("clk", T)
        c.V("Vs", "s", "0", P.Cosine(1.0, 1/(2*T)))
        c.R("Rs", "s", "0", 1.0)
        c.ZOH("h", "v(s) + 0.3*v(out)", "clk")
        c.Integrator("ig", "h.y0 + 0.2", gain=1.25/T, x0=0.0, lower=-10.0, upper=0.5)
        c.E("Eu", "u", "0", "ig.y0")
        c.R("R", "u", "out", 1.0)
        c.C("C", "out", "0", TAU)
        sim = P.Simulator(c, T, {}, backend=be)
        sim.bisect_rtol = 1e-14
        orbit = sim.steady_state(tol=1e-12)
        held = [p.ta for p in orbit.pieces if relation(sim, orbit.piece_configuration(p)).held]
        assert held and orbit.info["nper"] == 2, (be, held, orbit.info["nper"])
        model = linearize(orbit, {"digital": Register("h.y0")}, {"out": "v(out)"})
        errors = _period_map_check(sim, orbit, model)
        worst = finite_max(worst, *errors)
        worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), _nonzero(model.sampled().poles)))
        detail.append(f"{be}: fd {errors[0]:.1e} / {errors[1]:.1e}")
    return worst, 1e-6, *detail


def test_quantizer_in_loop():
    """an ADC (step 0.1) inside the sampled PI loop: the model opens the loop at the quantizer (digital loop gain 0,
    multipliers of the open loop {a, 1, 0 ...}) and reports the distance of the sampled output to the nearest
    decision level (the round decision levels lie at odd multiples of 0.05)"""
    f = np.array([100.0, 1000.0])
    a = math.exp(-T/TAU)
    worst = 0.
    for be in BACKENDS:
        c = P.Circuit("adc loop")
        c.V("Vr", "ref", "0", 0.5)
        c.R("Rr", "ref", "0", 1.0)
        c.Clock("clk", T)
        c.Quantizer("adc", "v(out)", "clk", 0.1)
        c.DiscretePID("pi", "v(ref) - adc.y0", "clk", ts=T, kp=KP, ki=KI, antiwindup="none")
        c.E("Eu", "u", "0", "pi.y0")
        c.R("R", "u", "out", 1.0)
        c.C("C", "out", "0", TAU)
        orbit = P.Simulator(c, T, {}, backend=be).steady_state(tol=1e-12)
        model = linearize(orbit, {"digital": Register("pi.y0")}, {"out": "v(out)"})
        worst = finite_max(worst, float(np.max(abs(model.digital_loop_gain("digital", f)))))
        worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), np.sort_complex([a, 1.])))
        v = orbit.x1[orbit.sim.net.x_names.index("C.v")]          # the sample at t0, the left limit
        ref = 0.05 - abs(v - 0.1*round(v/0.1))
        worst = finite_max(worst, abs(model.quantizers["adc"] - ref)/ref)
    return worst, 1e-9


def test_comparator_clocked_write():
    """a register written at a comparator crossing (a moving instant): the reset-map saltation (R f- - f+) dtau
    against central differences of the engine's period map and against the engine's own monodromy"""
    worst, detail = 0., []
    # the second form samples the carrier itself at the moving instant (its rate enters R f-)
    for sampled in ("0.9 - 0.6*v(out)", "0.5*car + 0.6 - 0.9*v(out)"):
        for be in BACKENDS:
            c = P.Circuit("crossing sampler")
            c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
            c.Comparator("cmp", "car", "v(out)")
            c.ZOH("h", sampled, "cmp")
            c.E("Eu", "u", "0", "h.y0")
            c.R("R", "u", "out", 1.0)
            c.C("C", "out", "0", TAU)
            sim = P.Simulator(c, T, {}, backend=be)
            sim.bisect_rtol = 1e-14
            orbit = sim.steady_state(tol=1e-12)
            model = linearize(orbit, {"digital": Register("h.y0")}, {"out": "v(out)"})
            errors = _period_map_check(sim, orbit, model)
            worst = finite_max(worst, *errors)
            worst = finite_max(worst, relative(_nonzero(floquet(orbit).multipliers), _nonzero(model.sampled().poles)))
            detail.append(f"{be}: fd {errors[0]:.1e} / {errors[1]:.1e}")
    return worst, 1e-6, *detail


def test_writes_through_an_inverter():
    """two registers in a chain at one clock edge, the second clocked by the inverse of the clock: both read the state before
    any write (a loop with one sample of delay), against differences of the engine's period map and its monodromy"""
    worst, detail = 0., []
    for be in BACKENDS:
        c = P.Circuit("chain")
        c.V("Vr", "ref", "0", 0.5)
        c.R("Rr", "ref", "0", 1.0)
        c.Clock("clk", T)
        c.Logic("nclk", "not", ["clk"])
        c.ZOH("a", "v(ref) - v(out)", "clk")
        c.ZOH("b", "0.6*a.y0", "nclk", edge="fall")
        c.E("Eu", "u", "0", "b.y0")
        c.R("R", "u", "out", 1.0)
        c.C("C", "out", "0", TAU)
        sim = P.Simulator(c, T, {}, backend=be)
        orbit = sim.steady_state(tol=1e-12)
        model = linearize(orbit, {"digital": Register("b.y0")}, {"out": "v(out)"})
        errors = _period_map_check(sim, orbit, model)
        # x+ = e x + (1 - e) b+, a+ = -x, b+ = 0.6 a with e = exp(-T / TAU): x writes b one sample late
        e = math.exp(-T/TAU)
        poles = np.linalg.eigvals([[e, (1 - e)*0.6], [-1., 0.]])
        worst = finite_max(worst, *errors, relative(_nonzero(model.sampled().poles), np.sort_complex(poles)),
                           relative(_nonzero(floquet(orbit).multipliers), np.sort_complex(poles)))
        detail.append(f"{be}: fd {errors[0]:.1e} / {errors[1]:.1e}")
    return worst, 1e-6, *detail


if __name__ == "__main__":
    raise SystemExit(run(globals()))
