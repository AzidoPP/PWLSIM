"""A real fold of clocked RC fixed points and a complex-pair boundary of PWM feedback."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.optimize import brentq
import pwlsim as P
from pwlx.smallsignal import Parameter, boundaries, floquet, saddle_node, stability
from pwlx.smallsignal.examples.buck_loop import buck_loop
from .test_feedback import network


def folded_rc(threshold):
    c = P.Circuit()
    c.V("Va", "a", "0", 2.)
    c.V("Vb", "b", "0", 1.8)
    c.SW("Slow", "a", "o", 1., np.inf, "slow")
    c.SW("Fast", "b", "o", .5, np.inf, "fast")
    c.R("R", "o", "0", 1.)
    c.C("C", "o", "0", 1.)
    s = P.Simulator(c, 1., {"slow": [(0., .5)], "fast": [(.49, .5)]},
                    steps=40, tol_event=1e-14)
    s.add_trigger("accelerate", "C.v", "fast", 1, const=-threshold)
    return s


def test_saddle_node_circuit():
    """Slow RC charging to h, faster charging until T/2, then discharge. Composition
    gives F(x)=d*1.4-K(1-x)^2, d=exp(-.5), K=d*exp(-2)*(1.4-h)/(1-h)^2.
    Two roots coalesce at K=1/[4(1-1.4d)], with no fixed point on the other
    side. Both parameter transversality and quadratic curvature are known."""
    d = np.exp(-.5)
    delta = 1-1.4*d
    kcrit = 1/(4*delta)
    pref = d*np.exp(-2)
    b = kcrit/pref
    hcrit = 1 - (1+np.sqrt(1+1.6*b))/(2*b)
    xcrit = 1-2*delta
    h0 = hcrit-.0006
    k = pref*(1.4-h0)/(1-h0)**2
    worst = 0.
    for sign in (-1., 1.):
        x = 1-(1+sign*np.sqrt(1-4*k*delta))/(2*k)
        orbit = folded_rc(h0).steady_state(orbit="any", x0=[x], n_init=0, tol=1e-11)
        fold = saddle_node(orbit, Parameter(h0, folded_rc), scales=[1.])
        dh = -pref*(2*(1.4-hcrit)/(1-hcrit)**3 - 1/(1-hcrit)**2)*(1-xcrit)**2
        worst = finite_max(worst, abs(fold.parameter-hcrit), abs(fold.state[0]-xcrit),
                    abs(abs(fold.transversality/dh)-1), abs(abs(fold.curvature/(2*kcrit))-1))
    return worst, 1e-9, f"h={hcrit:.9f} V, x={xcrit:.9f} V"


def neutral_loop_frequency(f, harmonics=5000):
    """Natural PWM characteristic for unit controller scale, including alias returns and
    the nominal compensator slope. A non-real unit multiplier occurs where 1+a H=0."""
    fs, duty = 1e5, .38
    k = np.r_[np.arange(-harmonics, 0), np.arange(1, harmonics+1)]
    carrier = 2j*np.pi*k*fs
    def block(s):
        p, c, *_ = network(s, "II")
        return 12*p*c
    s = 2j*np.pi*f
    return block(s) + np.sum(block(carrier)*(np.exp(2j*np.pi*k*duty)-1) + block(s+carrier))


def test_neimark_sacker_circuit():
    """The real type-II controller gain giving a neutral oscillation is -1/Re H
    at Im H=0. The pair angle is 2pi f/fs. H is the independent Fourier/PWM
    characteristic, evaluated without a Floquet or a period-map derivative."""
    f = brentq(lambda hz: neutral_loop_frequency(hz).imag, 13500., 33000.)
    scale = -1/neutral_loop_frequency(f).real
    base, _ = buck_loop()
    seed = base.steady_state(orbit="any")

    def evaluate(p):
        s, _ = buck_loop(gain_scale=p)
        return floquet(s.steady_state(orbit="any", x0=seed.x0, n_init=0, nsamp=2, tol=1e-10))

    hits = boundaries(scale*np.array([.96, 1.04]), evaluate, xtol=1e-10)
    hit, = hits
    assert hit.kind == "Neimark-Sacker" and hit.direction == "outward"
    return finite_max(abs(hit.parameter/scale-1), abs(hit.multiplier-np.exp(2j*np.pi*f/1e5))), 1e-9, (
        f"gain scale={scale:.9g}, oscillation={f:.6f} Hz")


def test_unit_circle_contact():
    """A sampled parabola touches +1 without exchanging stability. An exactly
    neutral independent mode along the whole branch contributes no isolated crossing."""
    def evaluate(p):
        return stability(np.diag([1-(p-.3)**2, -1.]), 1.)
    hit, = boundaries([.1, .3, .5], evaluate)
    assert hit.kind == "saddle-node" and hit.direction == "tangent"
    return abs(hit.parameter-.3) + abs(hit.multiplier-1.), 1e-12


def test_free_running_fold():
    """An RC relaxation clock traverses .25 to .75 and back in two half-seconds.
    Its section drives the same quadratic charging return F(x)=1.4*d-K*(1-x)^2.
    The persistent autonomous phase and coalescing transverse +1 are distinct."""
    def build(h):
        c = P.Circuit()
        c.V("One", "one", "0", 1.)
        c.SW("Charge", "one", "cdrive", 0., np.inf, "clock")
        c.SW("Discharge", "0", "cdrive", np.inf, 0., "clock")
        c.R("Rclk", "cdrive", "clk", .5/np.log(3))
        c.C("Clock", "clk", "0", 1., v0=.25)
        c.V("Va", "va", "0", 2.)
        c.V("Vb", "vb", "0", 1.8)
        c.SW("Slow", "va", "out", 1., np.inf, "clock")
        c.SW("Fast", "vb", "out", .5, np.inf, "fast")
        c.R("R", "out", "0", 1.)
        c.C("C", "out", "0", 1.)
        sim = P.Simulator(c, 1., {"clock": 0, "fast": 0}, steps=50, tol_event=1e-14)
        sim.add_trigger("low", "Clock.v", "clock", 1, direction=-1, const=-.25)
        sim.add_trigger("high", "Clock.v", "clock", 0, const=-.75)
        sim.add_trigger("reset", "Clock.v", "fast", 0, const=-.75)
        sim.add_trigger("accelerate", "C.v", "fast", 1, const=-h)
        return sim
    decay = np.exp(-.5)
    delta = 1-1.4*decay
    b = 1/(4*delta*decay*np.exp(-2))
    hc = 1-(1+np.sqrt(1+1.6*b))/(2*b)
    h0 = hc-.0006
    k = decay*np.exp(-2)*(1.4-h0)/(1-h0)**2
    x = 1-(1-np.sqrt(1-4*k*delta))/(2*k)
    orbit = build(h0).steady_state_autonomous("low", orbit="any", x0=[.25, x], gv0={"clock": 1, "fast": 0},
                                               n_init=0, suppress0=["low"], tol=1e-11)
    spectrum = floquet(orbit, section="low")
    fold = saddle_node(orbit, Parameter(h0, build), section="low", scales=[1., 1.])
    assert len(spectrum.transverse) == 1 and spectrum.multipliers[0] == 1.
    return finite_max(abs(fold.parameter-hc), finite_max(abs(fold.state-[.25, 1-2*delta])),
               abs(spectrum.transverse[0]-(1-np.sqrt(1-4*k*delta)))), 1e-9


def test_fold_with_paired_delay():
    """Two identical threshold comparators drive parallel conductances after the
    same delay. The slow RC reaches vs=1-(1-h)exp(-2d) before the action.
    The exact map remains 1.4*exp(-.5)-K*(1-x)^2 with
    K=exp(-.5-4*(.5-d))*(1.4-vs)/(1-h)^2, so its discriminant gives the fold."""
    delay = .025
    def build(h):
        c = P.Circuit()
        c.V("Va", "a", "0", 2.)
        c.V("Vb", "b", "0", 1.8)
        c.SW("Slow", "a", "o", 1., np.inf, "slow")
        gates = {"slow": [(0., .5)]}
        for name in ("first", "second"):
            c.SW(name, "b", "o", 1., np.inf, name)
            gates[name] = [(.49, .5)]
        c.R("R", "o", "0", 1.)
        c.C("C", "o", "0", 1.)
        sim = P.Simulator(c, 1., gates, steps=40, tol_event=1e-15)
        for name in ("first", "second"):
            sim.add_trigger(name, "C.v", name, 1, const=-h, delay=delay)
        return sim
    delta = 1-1.4*np.exp(-.5)
    pref, ed = np.exp(-.5-4*(.5-delay)), np.exp(-2*delay)
    b = 1/(4*delta*pref)
    hc = 1-(ed+np.sqrt(ed**2+1.6*b))/(2*b)
    h0 = hc-.0006
    k = pref*(.4+(1-h0)*ed)/(1-h0)**2
    x = 1-(1-np.sqrt(1-4*k*delta))/(2*k)
    orbit = build(h0).steady_state(orbit="any", x0=[x], n_init=0, tol=1e-10)
    fold = saddle_node(orbit, Parameter(h0, build), scales=[1.])
    return finite_max(abs(fold.parameter-hc), abs(fold.state[0]-(1-2*delta))), 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
