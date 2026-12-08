"""Independent switched-system and small-signal checks for the regulated voltage-mode buck."""
from ._checks import main
import numpy as np
import pwlsim as P
from pwlx.control.examples import voltage_buck, BuckValues
from pwlx.control import transient_steps
from ._buck_reference import BuckReference


def coordinates(sim, q):
    names = sim.state_names
    a = np.zeros((5, len(names)))
    b = np.zeros((len(names), 5))
    for row, name, scale in ((0, "power.i", 1), (1, "output.v", 1),
                             (2, "amp.L.i", q.sense_resistance), (3, "amp.C.v", 1),
                             (4, "flux.i", q.auxiliary_inductance*q.compensator.integral_gain)):
        k = names.index(name)
        a[row, k], b[k, row] = scale, 1/scale
    a[4, names.index("power.i")] = q.inductance*q.compensator.integral_gain
    b[names.index("flux.i"), 0] = -q.inductance/q.auxiliary_inductance
    return a, b


def verify_orbit(check, s, ss, ref, q):
    a, _ = coordinates(s, q)
    check.near(a @ ss.x0, ref.orbit(), scale=[2, 5, 1, 1, 1], tol=1e-9)
    check.near(ss.avg("output.v"), ref.reference, scale=ref.reference, tol=1e-9)
    check.near(ss.avg("power.i"), ref.reference/s.ckt["load"].val, scale=2, tol=1e-9)
    check.near([e["t"]/q.period for e in ss.switching("high") if e["new"] == 0],
               [ref.reference/ref.line], tol=1e-9)
    check.near(ss.info["period_residual"], 0, tol=1e-9)


def test_cold_orbit_and_fixed_duty_control(check):
    """Zero mean integral error fixes D=Vref/Vin. Solve the four linear periodic
    states at that D, then solve the threshold for the integrator's offset. With
    duty clamped independently, mean Vo=Vin*D and the integral drifts by (Vref-Vo)T."""
    q = BuckValues()
    s = voltage_buck(values=q)
    ss = s.steady_state(tol=1e-11, nsamp=37)
    verify_orbit(check, s, ss, BuckReference(q), q)
    fixed = 0.30
    gates = dict(s.gates)
    gates.update(P.pwm(q.period, fixed, hi="hi", lo="lo"))
    open_loop = P.Simulator(s.ckt, q.period, gates, steps=48, tol_event=q.period*1e-13)
    _, b = coordinates(s, q)
    x = b @ BuckReference(q).orbit(fixed)
    start = dict(zip(s.state_names, x))
    start["mod.carrier.b.C.v"] = 0.5
    tr = open_loop.transient(q.period, x0=start, nsamp=24)
    a, _ = coordinates(s, q)
    check.near(tr.avg("output.v"), 12*fixed, scale=5, tol=1e-9)
    flux_rate = (a @ (tr.x1-tr.x0))[4]/(q.compensator.integral_gain*q.period)
    check.near(flux_rate, 5-12*fixed, scale=5, tol=1e-9)


def test_closed_orbit_continuation(check):
    """At every load and line endpoint the independent charge and volt-second balances still hold."""
    q = BuckValues()
    s = voltage_buck(values=q)
    ss = s.steady_state(tol=1e-11, nsamp=24)
    line, load = 12, 4
    for name, target in (("load", 2.6), ("line", 15.5), ("load", 6.1), ("line", 9.5)):
        initial = load if name == "load" else line
        ss = s.steady_state_continuation(name, target, start=initial, steps=3,
                                         x0=ss.x0, key0=ss.key0, n_init=1, tol=1e-11, nsamp=24)
        if name == "load":
            load = target
        else:
            line = target
        check.equal(s.ckt[name].val, target)
        check.equal(len(ss.info["continuation"]) >= 2, True)
        verify_orbit(check, s, ss, BuckReference(q, line=line, load=load), q)


def test_switched_linearization(check):
    """The analytic saltation matrix differentiates both affine flows and the moving PWM edge."""
    q = BuckValues()
    s = voltage_buck(values=q)
    ss = s.steady_state(tol=1e-11, nsamp=24)
    _, jac, _ = s.period_map(ss.x0)
    a, b = coordinates(s, q)
    expected, _ = BuckReference(q).tangent("step")
    check.near(a @ jac @ b, expected, scale=np.maximum(1, abs(expected)), tol=1e-9)


def test_soft_start(check):
    """A 40-clock DAC ramp drives both the reference and feed-forward. Independently
    integrate each switch interval and solve its PWM voltage crossing. All storage
    states initially have zero energy apart from the clock carrier's phase."""
    q = BuckValues()
    s = voltage_buck(reference=0, values=q)
    n = 40
    steps = [((k+1)*q.period, {"reference": 5*(k+1)/n}) for k in range(n)]
    segs = transient_steps(s, steps, nsamp=4)
    x = np.zeros(5)
    a, _ = coordinates(s, q)
    for k, seg in enumerate(segs):
        x, d = BuckReference(q, reference=5*(k+1)/n).cycle(x)
        check.near(a @ seg.x1, x, scale=[2, 5, 1, 1, 1], tol=1e-9)
        check.near([e["t"]/q.period-k for e in seg.switching("high") if e["new"] == 0], [d], tol=1e-9)
    ref = BuckReference(q)
    hold = transient_steps(s, [((n+100)*q.period, {})], start=segs[-1], nsamp=1)[0]
    for _ in range(100):
        x, _ = ref.cycle(x)
    check.near(a @ hold.x1, x, scale=[2, 5, 1, 1, 1], tol=1e-9)


def settling(values, final):
    distance = abs(values-final)
    return int(np.flatnonzero(distance > 0.02*max(distance))[-1]+1)


def compare_step(check, par, amplitude):
    q = BuckValues()
    s = voltage_buck(values=q)
    ss = s.steady_state(tol=1e-11, nsamp=24)
    ref = BuckReference(q)
    x0 = ref.orbit()
    jac, b = ref.tangent(par)
    for m, n in ((1.0, 220), (0.5, 22)):
        dp = m*amplitude
        base = 12 if par == "line" else 0
        ref_step = BuckReference(q, line=12+dp if par == "line" else 12, step=dp if par == "step" else 0)
        tr = transient_steps(s, [(n*q.period, {par: base+dp})], start=ss, nsamp=1)[0]
        _, sampled = tr.samples("output.v")
        actual = np.r_[sampled, tr.value("output.v", "end")]-x0[1]
        linear, exact = [0.0], [0.0]
        dx, x = np.zeros(5), x0.copy()
        for _ in range(n):
            dx = jac @ dx + b*dp
            linear.append(dx[1])
            x, _ = ref_step.cycle(x)
            exact.append(x[1]-x0[1])
        linear = np.asarray(linear)
        check.near(actual, exact, scale=5, tol=1e-9)
        error = max(abs(actual[:22]-linear[:22]))
        if m == 1:
            full_error = error
            check.equal(np.argmax(abs(actual)), np.argmax(abs(linear)))
            asymptote = ref_step.orbit()[1]-x0[1]
            lin_asymptote = np.linalg.solve(np.eye(5)-jac, b*dp)[1]
            check.equal(abs(settling(actual, asymptote)-settling(linear, lin_asymptote)) <= 2, True)
        else:
            # Taylor's remainder is quadratic in step amplitude on this smooth
            # single-crossing branch. Halving the step divides the error by four.
            check.equal(0.20 < error/full_error < 0.30, True)


def test_load_step_and_dominant_poles(check):
    """A 0.1 A output-current step tests sampled overshoot, settling and second-order remainder."""
    compare_step(check, "step", 0.1)


def test_line_step_and_dominant_poles(check):
    """A 0.3 V line step changes on-state voltage and the state-dependent switching instant."""
    compare_step(check, "line", 0.3)


def test_ringdown_of_dominant_modes(check):
    """Opposite small displacements along an independent eigenvector isolate its
    linear response. A real mode has y[n+1]=mu*y[n]. A complex pair obeys
    y[n+2]=2*Re(mu)*y[n+1]-|mu|^2*y[n]. Fit decays to actual switched transients."""
    q = BuckValues()
    sim = voltage_buck(values=q)
    op = sim.steady_state(tol=1e-11, nsamp=24)
    _, embed = coordinates(sim, q)
    jac, _ = BuckReference(q).tangent("line")
    multipliers, vectors = np.linalg.eig(jac)
    real = max((j for j, val in enumerate(multipliers) if val.imag == 0), key=lambda j: multipliers[j].real)
    ringing, = np.flatnonzero(multipliers.imag > 0)
    n, amplitude = 28, 2e-4
    for j in (real, ringing):
        mu = multipliers[j]
        vector = vectors[:, j]/vectors[1, j]
        displacement = amplitude*embed@vector.real
        readings = []
        for sign in (-1, 1):
            tr = sim.transient(n*q.period, x0=op.x0+sign*displacement, key0=op.key0,
                               gv0=op.info["gv0"], pending0=op.info["pending"],
                               suppress0=op.info["suppress"], nsamp=1)
            readings.append(np.r_[tr.samples("output.v")[1], tr.value("output.v", "end")])
        signal = (readings[1]-readings[0])/(2*amplitude)
        check.near(signal, (mu**np.arange(n+1)).real, tol=2e-7)
        if j == real:
            fitted = (signal[1:]@signal[:-1])/(signal[:-1]@signal[:-1])
        else:
            u, v = np.linalg.lstsq(np.column_stack((signal[1:-1], signal[:-2])), signal[2:], rcond=None)[0]
            fitted = (u+1j*np.sqrt(-4*v-u*u))/2
        check.near(fitted, mu, tol=2e-7)


if __name__ == "__main__":
    main(__name__)
