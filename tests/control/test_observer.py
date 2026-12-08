"""Closed-form and block-exponential checks for unloaded analog readouts (core LTI blocks)."""
from ._checks import main
import math
import numpy as np
from scipy.linalg import expm
import pwlsim as P
from pwlx.control import Compensator, compensator_block, guarded_voltage_pwm, linear
from .test_analog import step_response
from .test_logic import rc_plant
from ._power_reference import affine
from ._bits import orbit_map


def rc_source(r, cap):
    c = P.Circuit()
    c.V("step", "bus", "0", 1)
    c.R("R", "bus", "p", r)
    c.C("C", "p", "0", cap)
    return c


def test_nonloading_amplifier(check):
    """A nonideal source R feeding C has pole p1; the unloaded readout block adds p2
    without drawing input current. The normalized unit response is
    1-(p2 exp(-p1*t)-p1 exp(-p2*t))/(p2-p1).  The plant's AC current is that of the bare RC."""
    r, cap, p2, gain = 4000, 0.47e-6, 1500., -7.
    p1 = 1/(r*cap)
    f = np.geomspace(2, 2e4, 17)
    s = 2j*np.pi*f
    ac = P.ac_analysis(rc_source(r, cap), f, {"step": 1})
    check.near(-ac.i("step"), (s*cap)/(1+s/p1), scale=1/r, tol=1e-11)
    ckt = rc_source(r, cap)
    ckt.LTI("amp", ["C.v"], [[-p2]], [[p2]], [[gain]])
    sim = P.Simulator(ckt, 1e-3, {})
    for t in (0.00013, 0.00082, 0.0029, 0.008):
        tr = sim.transient(t, nsamp=1)
        check.near(tr.value("amp.y0", "end"), gain*(1-(p2*math.exp(-p1*t)-p1*math.exp(-p2*t))/(p2-p1)),
                   scale=abs(gain), tol=1e-10)
        check.near(tr.value("C.v", "end"), 1-math.exp(-p1*t), tol=1e-11)
    check.equal([e.name for e in ckt.elements], ["step", "R", "C"])


def test_compensator_blocks_type_i_ii_iii(check):
    """Partial-fraction inverse of H(s)/s for a step, for the core realisation of type I, II and III
    compensators (compensator_block).  The double pole uses the analytic repeated-pole residue in test_analog."""
    c = P.Circuit()
    c.V("source", "p", "0", 1)
    c.R("load", "p", "0", 1)
    specs = [Compensator(15), Compensator(50, (70,), ()), Compensator(45, (60,), (350,)),
             Compensator(135, (80, 150), (360,)), Compensator(95, (70, 170), (600, 600))]
    outputs = [compensator_block(c, f"c{j}", "source.v", spec) for j, spec in enumerate(specs)]
    sim = P.Simulator(c, 1e-3, {})
    for t in (3e-5, 0.00037, 0.00134, 0.0042):
        tr = sim.transient(t, nsamp=1)
        for out, spec in zip(outputs, specs):
            expected = step_response(np.array([t]), spec)[0]
            check.near(tr.value(out, "end"), expected, scale=max(1, abs(expected)), tol=1e-10)


def test_coupled_blocks_and_algebraic_loop(check):
    """With e1=u-0.4*y2 and e2=y1 (direct terms in both blocks), the equilibrium of a unit input is the DC transfer
    H1(0)=G1(0)/(1+0.4*G1(0)*G2(0)), H2(0)=G2(0)*H1(0): the algebraic loop is solved inside the network.  A
    unit direct self-feedback is a singular loop and is refused."""
    c = P.Circuit()
    c.V("V", "p", "0", 1)
    c.R("R", "p", "0", 1)
    c.LTI("f", [{"V.v": 1, "g.y0": -0.4}], [[-4]], [[4]], [[1.3]], [[0.2]])
    c.LTI("g", ["f.y0"], [[-7]], [[7]], [[0.8]], [[0.3]])
    a, b = 0.2+1.3, 0.3+0.8
    pred = a/(1+0.4*a*b)
    ss = P.Simulator(c, 1.0, {}).steady_state(tol=1e-13)
    check.near(ss.avg("f.y0"), pred, scale=pred, tol=1e-11)
    check.near(ss.avg("g.y0"), b*pred, scale=b*pred, tol=1e-11)
    c = P.Circuit()
    c.V("V", "p", "0", 1)
    c.R("R", "p", "0", 1)
    c.LTI("x", [{"x.y0": 1, "V.v": 1}], [[-1]], [[1]], [[1]], [[1]])
    try:
        P.Simulator(c, 1.0, {}).transient(1.0, nsamp=1)
    except P.PWLError:
        pass
    else:
        raise AssertionError("singular readout interconnection accepted")


def test_block_integrates_subsample_pulse(check):
    """For a voltage pulse [a,b], y(T)=exp[-p(T-b)]*(1-exp[-p(b-a)]).
    No uniform sample lies inside the short pulse; the block integrates it exactly."""
    a, b, p = 0.217, 0.21704, 0.8
    c = P.Circuit()
    c.V("V", "s", "0", 1)
    c.SW("S", "s", "out", 0, math.inf, "q")
    c.R("R", "out", "0", 1)
    c.LTI("lp", ["v(out)"], [[-p]], [[p]], [[1.0]])
    sim = P.Simulator(c, 1, {"q": [(a, b)]}, steps=28)
    tr = sim.transient(4.0, t0=3.0, nsamp=1)
    check.near(np.max(np.abs(tr.samples("v(out)")[1])), 0., tol=1e-14)
    ref = math.exp(-p*(1-b))*(-math.expm1(-p*(b-a)))
    check.near(tr.value("lp.y0", "end"), ref, scale=ref, tol=1e-9)


def test_zero_burden_pi_compares_continuously(check):
    """At periodic closure D=r/E. RC charging gives the clock voltage, and the
    unsampled error integral at the switching instant fixes the integrator offset."""
    t, tau, ref, ki, kp, bias = 0.1, 0.35, 0.4, 1.2, 0.2, 0.4
    ckt = rc_plant(tau)
    ckt.V("target", "ref", "0", ref)
    amp = compensator_block(ckt, "amp", {"target.v": 1, "C.v": -1}, Compensator(ki, (ki/(2*math.pi*kp),)))
    guarded_voltage_pwm(ckt, "p", t, linear((1, amp), offset=bias), "hi", complement="lo")
    sim = P.Simulator(ckt, t, {}, steps=32)
    ss = sim.steady_state(x0={"C.v": 0.38}, tol=1e-11, origin=0.0)
    d, a = ref, math.exp(-t/tau)
    x = (math.exp(-(1-d)*t/tau)-a)/(1-a)
    xs = 1+(x-1)*math.exp(-d*t/tau)
    area = (ref-1)*d*t-(x-1)*tau*(-math.expm1(-d*t/tau))
    integral = d-bias-kp*(ref-xs)-ki*area
    names, xe, jz = orbit_map(sim, ss, t)
    iv, ii = names.index("C.v"), names.index("amp.x0")
    check.near(ss.x0[[iv, ii]], [x, integral], tol=1e-9)
    check.near(ss.avg("C.v"), ref, tol=1e-9)
    ac = np.array([[-1/tau, 0], [-ki, 0]])
    h = np.array([-kp, 1.])
    f1, f0 = np.array([(1-xs)/tau, ki*(ref-xs)]), np.array([-xs/tau, ki*(ref-xs)])
    salt = np.eye(2)-np.outer(f1-f0, h)/(h@f1-1/t)
    jac = expm(ac*((1-d)*t)) @ salt @ expm(ac*d*t)
    check.near(jz[np.ix_([iv, ii], [iv, ii])], jac, tol=1e-10)


def test_zero_burden_type_iii_closed_orbit(check):
    """A passive LC buck feeds a core type III block. Use KVL/KCL and two independent
    low-pass ODEs to solve the combined fixed-duty linear orbit at D=Vref/Vin."""
    t, l, cap, load, vin, ref = 10e-6, 47e-6, 33e-6, 4., 12., 5.
    spec = Compensator(258, (1500, 3000), (22000, 48000))
    ki = spec.integral_gain
    p1, p2 = 2*math.pi*np.array(spec.poles_hz)
    z1, z2 = 1/(2*math.pi*np.array(spec.zeros_hz))
    b, c = z1+z2-1/p1-1/p2, z1*z2-1/(p1*p2)
    a = np.array([[0., -1/l, 0., 0., 0.], [1/cap, -1/(cap*load), 0., 0., 0.],
                  [0., -ki, 0., 0., 0.], [0., -p1, 0., -p1, 0.], [0., 0., 0., p2, -p2]])
    off = np.array([0, 0, ki*ref, p1*ref, 0])
    d = ref/vin
    u = affine(a, off+np.array([vin/l, 0, 0, 0, 0]), t*d)
    v = affine(a, off, t*(1-d))
    g = v@u
    obs = [0, 1, 3, 4]
    z = np.zeros(5)
    z[obs] = np.linalg.solve(np.eye(4)-g[np.ix_(obs, obs)], g[obs, -1])
    command = np.array([0, 0, 1, ki*c*p2, ki*(b-c*p2)])
    # The constant duty feed-forward supplies d, so the feedback command is zero at the trip.
    z[2] = -command@(u@np.r_[z, 1])[:5]
    ckt = P.Circuit()
    ckt.V("line", "v", "0", vin)
    ckt.V("ref", "ref", "0", ref)
    ckt.SW("high", "v", "sw", 0, math.inf, "hi")
    ckt.SW("low", "sw", "0", 0, math.inf, "lo")
    ckt.L("power", "sw", "out", l)
    ckt.C("output", "out", "0", cap)
    ckt.R("load", "out", "0", load)
    amp = compensator_block(ckt, "amp", {"ref.v": 1, "output.v": -1}, spec)
    guarded_voltage_pwm(ckt, "p", t, linear((1, amp), offset=d), "hi", complement="lo")
    sim = P.Simulator(ckt, t, {}, steps=32, tol_event=t*1e-13)
    start = {"power.i": z[0]*1.002, "output.v": z[1]*0.999, **{f"amp.x{i}": z[i+2]+0.0001 for i in range(3)}}
    ss = sim.steady_state(x0=start, tol=1e-12, origin=0.0)
    names = list(sim.net.x_names)
    ids = [names.index(nm) for nm in ("power.i", "output.v", "amp.x0", "amp.x1", "amp.x2")]
    check.near(ss.x0[ids], z, scale=[2, 5, 1, 1, 1], tol=1e-9)
    check.near(ss.avg("output.v"), ref, scale=ref, tol=1e-9)
    dissipation = ss.integral_sq("output.v")/(load*t)
    check.near(-ss.avg("line.i")*vin, dissipation, scale=dissipation, tol=1e-9)
    check.near(ss.avg("ref.i"), 0, tol=1e-12)


if __name__ == "__main__":
    main(__name__)
