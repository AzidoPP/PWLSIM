"""Sampled held inputs, clock-aligned output, poles, finite zeros and steps."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from ._converters import C, DUTY, T, VG, converter, reference
from pwlx.smallsignal import Parameter, SampledModel, sampled_parameters
from pwlx.smallsignal.examples.peak_current import current_mode
import pwlsim as P


def check_cells(load, dcm):
    worst = 0.
    for kind in ("buck", "boost", "buck-boost"):
        x, a, b = reference(kind, load, dcm)

        def build(duty=DUTY, vg=VG):
            return converter(kind, load, duty, vg, dcm=dcm)

        orbit = build().steady_state(x0=x, n_init=0, nsamp=2, tol=1e-11)
        model = sampled_parameters(orbit, {
            "d": Parameter(DUTY, lambda v: build(duty=v)),
            "g": Parameter(VG, lambda v: build(vg=v))},
            {"current": "L.i", "voltage": "C.v", "supply": "Vg.v"})
        worst = finite_max(worst, relative(orbit.x0, x), relative(model.A, a),
                    relative(model.B[:, 0], b[:, 0]), relative(model.B[:, 1], b[:, 1]),
                    relative(model.C, [[1, 0], [0, 1], [0, 0]]),
                    relative(model.D, [[0, 0], [0, 0], [0, 1]]))
        # CH(z) from the inverse of the 2x2 matrix zI-A via its adjugate.
        for z in (1., -.93 + .12j, .3 + .7j):
            adj = np.array([[z - a[1, 1], a[0, 1]], [a[1, 0], z - a[0, 0]]])
            expected = adj @ b / ((z - a[0, 0]) * (z - a[1, 1]) - a[0, 1] * a[1, 0])
            worst = finite_max(worst, relative(model.z_response(z)[:2], expected))
    return worst, 1e-9


def test_ccm_three_cells():
    """Two conducting intervals give Bd=Eoff(fon-foff)T. Homogeneity of the
    periodic orbit gives Bg=(I-A)x*/Vg."""
    return check_cells(2.4, False)


def test_dcm_three_cells():
    """Unilateral rectifier opens at i=0. The free-flight duration comes from zero
    current. At that surface the voltage slope is continuous and the normal current
    derivative is erased, giving the projection diag(0,1) before the RC idle factor."""
    return check_cells(100., True)


def test_sampled_channel():
    """Diagonal realization has poles 0.4,0.7 and an unobservable mode 0.93.
    Partial fractions give H=1/(z-.4)-.5/(z-.7), zero at z=1, and geometric step sums."""
    a = np.diag([.4, .7, .93])
    model = SampledModel(a, np.ones((3, 1)), [[1., -.5, 0.]], [[0.]], T, ("u",), ("y",))
    z = np.exp(2j * np.pi * .21)
    k = np.arange(15)
    want = (1 - .4 ** k) / .6 - .5 * (1 - .7 ** k) / .3
    zeros = model.zeros()
    assert zeros.shape == (1,)
    return finite_max(abs(zeros[0] - 1), finite_max(abs(model.step(14)[:, 0] - want)),
               abs(model.response(.21 / T)[0, 0] - (1/(z-.4) - .5/(z-.7))),
               finite_max(abs(np.sort(model.poles) - [.4, .7, .93]))), 1e-12


def test_held_frequency():
    """Clock length derivative for a switched RC: d(xend)/df =
    -[D exp(a2 (1-D)T) f1(xedge) + (1-D) f2(xend)] / f^2, at fixed x0."""
    fs, duty, cap, ron, roff, r = 1 / T, .31, C, 1.7, 83., 5.

    def build(freq):
        c = P.Circuit()
        c.V("V", "in", "0", VG)
        c.SW("S", "in", "o", ron, roff, "g")
        c.C("C", "o", "0", cap)
        c.R("R", "o", "0", r)
        return P.Simulator(c, 1 / freq, {"g": [(0., duty / freq)]}, steps=20)

    orbit = build(fs).steady_state()
    model = sampled_parameters(orbit, {"Hz": Parameter(fs, build)}, {"out": "C.v"})
    a1, a2 = [-(1/rs+1/r)/cap for rs in (ron, roff)]
    x = orbit.x0[0]
    lim1, lim2 = [VG * r / (r + rs) for rs in (ron, roff)]
    xe = lim1 + (x - lim1)*np.exp(a1*duty*T)
    b = -(duty*np.exp(a2*(1-duty)*T)*a1*(xe-lim1) + (1-duty)*a2*(x-lim2)) / fs**2
    return abs(model.B[0, 0]/b - 1), 1e-9


def test_phase_and_reference():
    """Shifting a complete clock by phi translates its steady trajectory:
    dx*/dphi=-xdot(0), hence Bphi=-(I-A)xdot(0). The current comparator trips
    dt/dIref=1/(m1+ma) later, changing endpoint current by (m1+m2)dt."""
    phase = .13*T

    def build(p):
        c = P.Circuit()
        c.V("V", "in", "0", VG)
        c.SW("S", "in", "o", 1., 11., "g")
        c.C("C", "o", "0", C)
        c.R("R", "o", "0", 3.)
        return P.Simulator(c, T, {"g": [(p, p+.32*T)]})

    orbit = build(phase).steady_state()
    phi = sampled_parameters(orbit, {"phase": Parameter(phase, build)}, {"out": "C.v"})
    v = orbit.x0[0]
    a = np.exp(-T*((1+.3333333333333333)*.32+(1/11+1/3)*.68)/C)
    expected = -(1 - a)*((VG-v)/11 - v/3)/C
    duty, slope = .49, 7.5e4
    sim, guess = current_mode(duty, slope)
    orbit = sim.steady_state(x0=guess, n_init=0, tol=1e-11)
    ref = sampled_parameters(orbit, {"peak": Parameter(7., lambda p: current_mode(duty, slope, peak=p)[0])},
                             {"i": "L.i"})
    return finite_max(abs(phi.B[0, 0]/expected-1),
               abs(ref.B[0, 0]/((VG/18e-6)/(VG*(1-duty)/18e-6+slope))-1)), 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
