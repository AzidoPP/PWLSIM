"""Digitally controlled buck (voltage mode, trailing-edge DPWM) against the exact discrete-time small-signal model.

The output is sampled at the clock edges t_k = kT, a backward-Euler PID computes y_k, a ZOH register applies it one
sample later as the duty command d_k of a sawtooth DPWM (switch on at t_k, off where the carrier meets d_k).  With
x = [i_L, v_C], dx/dt = A x + B v_sw (the same A in both switch states), the exact sampled model (Maksimovic and Zane,
small-signal discrete-time modelling of digitally controlled PWM converters) is
    x_{k+1} = Phi x_k + Gamma d_k,  Phi = exp(A T),  Gamma = exp(A (1 - D) T) B V_g T,
G_vd(z) = c (zI - Phi)^-1 Gamma and the digital loop gain L(z) = z^-1 C(z) G_vd(z).  The duty D comes from the
same closed form (sampled output equal to the reference).  A trailing edge moved by T dd is an impulse of area
V_g T dd at (k + D) T, so an analog injection in front of the sampler measures P0 / (1 + L - P0) with
P0 = z^-1 C(z) V_g H(s) exp(-s D T), H(s) = c (sI - A)^-1 B.  Closed-loop load and line responses use the open-loop
continuous response Y_ol and its samples V_ol: Y = Y_ol - P0 V_ol / (1 + L).
A second case samples every second switching period (the orbit spans both): x_{k+1} = Phi^2 x_k + (Phi + I) Gamma
d_k.  The variational period map is also compared with central differences of the engine's own period map.
"""

from tests.support.numeric import finite_max
import math

from scipy.linalg import expm
from scipy.optimize import brentq

from ._support import np, relative, run
import pwlsim as P
from pwlx.smallsignal import Injection, Register, Source, floquet, linearize
from pwlx.smallsignal._engine_access import initial_vector

T, VG, VREF, L, C, R = 1e-5, 12.0, 5.0, 20e-6, 20e-6, 2.0
KP, KI, KD = 0.01, 300.0, 0.0
BACKENDS = ("python", "cpp")
A = np.array([[0., -1/L], [1/C, -1/(R*C)]])
B = np.array([1/L, 0.])
c = np.array([0., 1.])


def circuit(every=1):
    ck = P.Circuit("digital buck")
    ck.V("Vin", "in", "0", VG)
    ck.SW("S1", "in", "sw", 0.0, math.inf, "q")
    ck.SW("S2", "sw", "0", 0.0, math.inf, "qn")
    ck.L("L1", "sw", "out", L)
    ck.C("C1", "out", "0", C)
    ck.R("RL", "out", "0", R)
    ck.I("Iload", "out", "0", 0.0)
    ck.V("Vi", "sense", "out", 0.0)
    ck.Clock("clk", every*T, duty=0.5)
    ck.DiscretePID("pi", "%r - v(sense)" % VREF, "clk", ts=every*T, kp=KP, ki=KI, kd=KD, lower=0.0, upper=1.0)
    ck.ZOH("d", "pi.y0", "clk")
    ck.Carrier("car", P.Sawtooth(0.0, 1.0, T))
    ck.Comparator("q", "d.y0", "car")
    ck.Logic("qn", "not", ["q"])
    return ck


def orbit(be, every=1):
    sim = P.Simulator(circuit(every), T, {}, backend=be)
    sim.bisect_rtol = 1e-14
    return sim.steady_state(tol=1e-12)


def _on_integral(h, s=0.):
    """int_0^h exp(A (h - t)) B exp(s t) dt"""
    m = np.zeros((3, 3), complex)
    m[:2, :2], m[:2, 2], m[2, 2] = A, B, s
    return expm(m*h)[:2, 2]


def duty(every=1):
    """D with the sampled output equal to the reference"""
    phi = expm(A*T)

    def sampled(D):
        step = expm(A*(1 - D)*T) @ _on_integral(D*T).real*VG
        mono, forced = np.linalg.matrix_power(phi, every), sum(np.linalg.matrix_power(phi, j) @ step for j in range(every))
        return c @ np.linalg.solve(np.eye(2) - mono, forced) - VREF
    return brentq(sampled, 0.05, 0.95, xtol=1e-15)


def model(f, every=1):
    D = duty(every)
    Ts = every*T
    s = 2j*np.pi*np.asarray(f, float)
    z = np.exp(s*Ts)
    phi = expm(A*T)
    gamma = expm(A*(1 - D)*T) @ B*VG*T
    mono = np.linalg.matrix_power(phi, every)
    gamma = sum(np.linalg.matrix_power(phi, j) for j in range(every)) @ gamma
    Cz = (KP + KI*Ts*z/(z - 1) + KD*(1 - 1/z)/Ts)/z
    out = {}
    Gvd = np.array([c @ np.linalg.solve(zk*np.eye(2) - mono, gamma) for zk in np.atleast_1d(z)]).reshape(z.shape)
    H = np.array([c @ np.linalg.solve(sk*np.eye(2) - A, B) for sk in np.atleast_1d(s)]).reshape(s.shape)
    Lz = Cz*Gvd
    out["L"] = Lz
    if every == 1:
        P0 = Cz*VG*H*np.exp(-s*D*T)
        out["measured"] = P0/(1 + Lz - P0)
        Zol = np.array([c @ np.linalg.solve(sk*np.eye(2) - A, [0., -1/C]) for sk in np.atleast_1d(s)]).reshape(s.shape)
        out["load"] = Zol*(1 - P0/(1 + Lz))
        g = np.array([expm(A*(1 - D)*T) @ _on_integral(D*T, sk) for sk in np.atleast_1d(s)])
        Vol = np.array([c @ np.linalg.solve(zk*np.eye(2) - phi, gk) for zk, gk in zip(np.atleast_1d(z), g)]).reshape(s.shape)
        out["line"] = H*D - P0*Vol/(1 + Lz)
    # closed-loop sampled map over the left limits [x; I; e_prev; y; d] at t_k: the edge of the period that starts
    # at t_k uses d = y(t_k-), the output the PID computed one sample earlier
    kT = KI*Ts
    M = np.zeros((6, 6))
    M[:2, :2], M[:2, 4] = mono, gamma
    M[2, :2], M[2, 2] = -kT*c, 1.
    M[3, :2] = -c
    M[4, :2], M[4, 2], M[4, 3] = -(KP + kT + KD/Ts)*c, 1., -KD/Ts
    M[5, 4] = 1.
    out["multipliers"] = np.linalg.eigvals(M)
    out["D"] = D
    return out


def circuit_double():
    """double update: samples and duty writes at the valley and the peak of a triangle carrier (clock T/2); the
    switch is on while the triangle is below the duty register"""
    ck = P.Circuit("double update buck")
    ck.V("Vin", "in", "0", VG)
    ck.SW("S1", "in", "sw", 0.0, math.inf, "q")
    ck.SW("S2", "sw", "0", 0.0, math.inf, "qn")
    ck.L("L1", "sw", "out", L)
    ck.C("C1", "out", "0", C)
    ck.R("RL", "out", "0", R)
    ck.Clock("clk", T/2, duty=0.5)
    ck.DiscretePID("pi", "%r - v(out)" % VREF, "clk", ts=T/2, kp=KP, ki=KI, lower=0.0, upper=1.0)
    ck.ZOH("d", "pi.y0", "clk")
    ck.Carrier("tri", P.Triangle(0.0, 1.0, T))
    ck.Comparator("q", "d.y0", "tri")
    ck.Logic("qn", "not", ["q"])
    return ck


def _half_step(mono, gamma, kts):
    """sampled map of half a period over the left limits [x; I; e_prev; y; d]; the duty is y(t-) plus the injection,
    the second column (the duty register takes the same value)"""
    M = np.zeros((6, 6))
    N = np.zeros(6)
    M[:2, :2], M[:2, 4], N[:2] = mono, gamma, gamma
    M[2, :2], M[2, 2] = -kts*c, 1.
    M[3, :2] = -c
    M[4, :2], M[4, 2] = -(KP + kts)*c, 1.
    M[5, 4], N[5] = 1., 1.
    return M, N


def double_update(da, db, f):
    """lifted closed form over one switching period: multipliers, the PI equilibrium residual and the component at f
    of the duty-register samples per unit injection at both writes"""
    half = expm(A*T/2)
    ga = expm(A*(1 - da)*T/2) @ B*VG*T/2          # falling edge at da T/2
    gb = expm(A*db*T/2) @ B*VG*T/2                # rising edge at T - db T/2
    Ma, Na = _half_step(half, ga, KI*T/2)
    Mb, Nb = _half_step(half, gb, KI*T/2)
    # periodic orbit at these duties: x(T/2), x(T) from the closed form; the PI equations of the two samples
    on = lambda h: _on_integral(h).real*VG
    step_a = lambda x: half @ x + expm(A*(1 - da)*T/2) @ on(da*T/2)
    step_b = lambda x: expm(A*db*T/2) @ (expm(A*(1 - db)*T/2) @ x) + on(db*T/2)
    mono = (expm(A*T/2) @ expm(A*T/2))
    forced = step_b(step_a(np.zeros(2)))
    x0 = np.linalg.solve(np.eye(2) - mono, forced)
    e0, e1 = VREF - c @ x0, VREF - c @ step_a(x0)
    out = {"multipliers": np.linalg.eigvals(Mb @ Ma), "integral": e0 + e1, "x0": x0}
    # a sequence analyser: drive the half-step recursion from rest with e[m] = exp(s t_m) at the writes t_m = m T/2,
    # record the duty samples x[m] = y(t_m-) + e[m], and take the component at f of the second half of the record
    # (the first half lets the transient decay: max |multiplier| ^ periods below 1e-16)
    radius = finite_max(abs(out["multipliers"]))
    periods = 2*int(np.ceil(np.log(1e-16)/np.log(radius)))
    resp = []
    for sk in np.atleast_1d(2j*np.pi*np.asarray(f, float)):
        chi = np.zeros(6, complex)
        x, t = [], []
        for m in range(2*periods):
            tm = m*T/2
            e = np.exp(sk*tm)
            x.append(chi[4] + e)
            t.append(tm)
            M, N = (Ma, Na) if m % 2 == 0 else (Mb, Nb)
            chi = M @ chi + N*e
        x, t = np.array(x[periods:]), np.array(t[periods:])
        resp.append(np.mean(x*np.exp(-sk*t)))
    out["L"] = 1/np.array(resp) - 1
    return out


def test_double_update():
    worst = 0.
    f = np.array([60., 2500., 17000.])
    for be in BACKENDS:
        sim = P.Simulator(circuit_double(), T, {}, backend=be)
        sim.bisect_rtol = 1e-14
        op = sim.steady_state(tol=1e-12)
        names = sim.net.x_names
        # the duty registers of the two half periods: written at 0 (right limit x0) and at T/2 (left limit x1)
        da, db = op.x0[names.index("d.y0")], op.x1[names.index("d.y0")]
        ref = double_update(da, db, f)
        assert abs(ref["integral"]) < 1e-10, ref["integral"]
        worst = finite_max(worst, relative(op.x1[[names.index("L1.i"), names.index("C1.v")]], ref["x0"]))
        got = _nonzero(floquet(op).multipliers)
        worst = finite_max(worst, relative(got, _nonzero(ref["multipliers"])))
        lin = linearize(op, {"digital": Register("d.y0")}, {"out": "v(out)"})
        assert lin.registers["d.y0"] == 2, lin.registers
        worst = finite_max(worst, relative(lin.digital_loop_gain("digital", f), ref["L"]))
    return worst, 1e-9


def _nonzero(values):
    values = np.asarray(values, complex)
    return np.sort_complex(values[abs(values) > 1e-7])


def test_operating_point():
    worst = 0.
    for be in BACKENDS:
        for every in (1, 2):
            op = orbit(be, every)
            names = op.sim.net.x_names
            worst = finite_max(worst, abs(op.x0[names.index("d.y0")] - duty(every)))
    return worst, 1e-10


def test_multipliers():
    worst = 0.
    for be in BACKENDS:
        for every in (1, 2):
            op = orbit(be, every)
            ref = _nonzero(model(1., every)["multipliers"])
            got = _nonzero(floquet(op).multipliers)
            assert len(got) == len(ref), (be, every, got, ref)
            worst = finite_max(worst, relative(got, ref))
            lin = linearize(op, {"ref": Source("Vin")}, {"out": "v(out)"})
            worst = finite_max(worst, relative(_nonzero(lin.sampled().poles), ref))
    return worst, 1e-9


def test_loop_gains_and_closed_loop():
    f = np.array([50., 900., 4000., 11000., 31000.])
    worst = 0.
    for be in BACKENDS:
        for every in (1, 2):
            op = orbit(be, every)
            lin = linearize(op, {"digital": Register("d.y0"), "analog": Source("Vi"), "load": Source("Iload"),
                                 "line": Source("Vin")}, {"out": "v(out)", "sense": "v(sense)"})
            ref = model(f/every if every > 1 else f, every)
            fx = f/every if every > 1 else f
            worst = finite_max(worst, relative(lin.digital_loop_gain("digital", fx), ref["L"]))
            if every == 1:
                probe = Injection("analog", returned="out", driven="sense")
                worst = finite_max(worst, relative(lin.loop_gain(probe, f), ref["measured"]))
                worst = finite_max(worst, relative(lin.transfer("load", "out", f), ref["load"]))
                worst = finite_max(worst, relative(lin.transfer("line", "out", f), ref["line"]))
    return worst, 1e-8


def test_period_map_differences():
    """the variational period map (register reset maps, DPWM edge sensitivity) against central differences of the
    engine's period map.  The model's map runs from the right limit at t0 (after the writes of t0, jump J0) to the
    next one, M = J0 Phi; the engine's runs between left limits, Phi J0: M J0 = J0 (Phi J0)."""
    worst = 0.
    for be in BACKENDS:
        op = orbit(be)
        sim = op.sim
        n = len(op.x0)
        lin = linearize(op, {"line": Source("Vin")}, {"out": "v(out)"})
        M = lin.sampled().A[:n, :n]
        J0 = lin.intervals[-1].J[:n, :n]
        x0 = initial_vector(op)[:n]
        gv = [op.info["gv0"][g] for g in sim.net.gate_names]
        kinds = sim.net.x_kind
        cols = [i for i in range(n) if kinds[i] != "G"]

        def end(x):
            r = sim.replay(x, 0.0, op.span, op.key_start, gv0=gv, pending0=sim.pending_actions(op.info["pending"]),
                           suppress0=sim.suppressed_guards(op.info["suppress"]))
            return r["x"]
        fd = np.zeros((n, n))
        for i in cols:
            h = 1e-6*finite_max(1., abs(x0[i]))
            e = np.zeros(n)
            e[i] = h
            fd[:, i] = (end(x0 + e) - end(x0 - e))/(2*h)
        worst = finite_max(worst, relative((M @ J0)[np.ix_(cols, cols)], (J0 @ fd)[np.ix_(cols, cols)]))
    return worst, 1e-6


if __name__ == "__main__":
    raise SystemExit(run(globals()))
