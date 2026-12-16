"""Every source and controlled-source card: parse -> elaborate -> run on both engine backends ->
closed form (1e-12 of the stated scale unless a tabulated law states its own error), and the two backends
against each other. The laws are the core's exact generators (sources.py); nothing is rebuilt per interval."""
import math

import numpy as np

from .checks import agree, close, run
import pwlsim as P
from pwlsim import get_backend, set_backend
from pwlx.netlist import ElaborationError, elaborate, parse, simulate

TAU = 2 * math.pi


def both(text, nsamp=64, probe=None):
    """Results on the C++ and the Python backend; the two agree within bars.TOOL_RESOLUTION of the probe's scale
    (tests/support/bars.py)."""
    out = []
    previous_backend = get_backend()
    try:
        for backend in ("cpp", "python"):
            set_backend(backend)
            out.append(simulate(elaborate(parse(text)), nsamp=nsamp))
    finally:
        set_backend(previous_backend)
    if probe:
        (t0, y0), (t1, y1) = out[0].samples(probe), out[1].samples(probe)
        # two backends: bars.TOOL_RESOLUTION of the probe's scale (tests/support/bars.py)
        agree(y1, y0, scale=max(1., float(np.max(np.abs(y0)))), what=probe)
    return out


def check_wave(results, probe, law, scale, tol=1e-12):
    worst = 0.
    for r in results:
        t, y = r.samples(probe)
        worst = max(worst, close(y, np.array([law(x) for x in t]), scale=scale, tol=tol))
    return worst


def sin_delay_phase_damping():
    """SIN(VO VA F TD THETA PHASE): VO + VA sin(PHASE) before TD (netlist convention), then the damped wave."""
    rs = both("V1 a 0 SIN(.5 2 1k .3m 400 30)\nR1 a 0 1\n.tran 3m", 300, "v(a)")
    ph = math.radians(30)
    return check_wave(rs, "v(a)", lambda t: .5 + 2*math.sin(ph) if t < .3e-3 else
                      .5 + 2*math.exp(-400*(t-.3e-3))*math.sin(TAU*1e3*(t-.3e-3)+ph), 2.5)


def pulse_edges():
    """PULSE with a finite rise, an instantaneous fall and a delay into a resistor; and the zero-edge square."""
    worst = 0.
    for spec in ("1 5 .2m .1m 0 .3m 1m", "-2 4 0 0 0 .5m 1m"):
        lo, hi, td, tr, tf, pw, per = map(float, spec.replace("m", "e-3").split())
        rs = both(f"I1 0 a PULSE({spec})\nR1 a 0 2\n.tran 3m", 200, "v(a)")

        def law(t):
            if t < td:
                return 2*lo
            u = (t - td) % per
            if u < tr:
                return 2*(lo + (hi-lo)*u/tr)
            if u < tr + pw:
                return 2*hi
            if u < tr + pw + tf:
                return 2*(hi + (lo-hi)*(u-tr-pw)/tf)
            return 2*lo
        worst = max(worst, check_wave(rs, "v(a)", law, 10.))
        worst = max(worst, close(rs[0].integral("v(a)"), rs[1].integral("v(a)"), scale=1e-2))
    return worst


def pwl_delay_and_repeat():
    """PWL ... TD= moves the table; R=1m repeats [1m, 3m] forever (ngspice 46 manual 4.1.4)."""
    rs = both("V1 a 0 PWL(0 0 1m 1 2m -1 3m 1) R=1m TD=.5m\nR1 a 0 1\n.tran 9m", 300, "v(a)")
    tab = ([0, 1e-3, 2e-3, 3e-3], [0, 1, -1, 1])

    def law(t):
        u = t - .5e-3
        if u >= 3e-3:
            u = 1e-3 + (u - 1e-3) % 2e-3
        return float(np.interp(u, *tab))
    once = both("V1 a 0 PWL(0 0 1m 1 2m -1) TD=.5m\nR1 a 0 1\n.tran 4m", 100, "v(a)")
    return max(check_wave(rs, "v(a)", law, 1.),
               check_wave(once, "v(a)", lambda t: float(np.interp(t - .5e-3, [0, 1e-3, 2e-3], [0, 1, -1])), 1.))


def exp_source():
    """EXP(V1 V2 TD1 TAU1 TD2 TAU2), SPICE law (ngspice 46 manual 4.1.3)."""
    rs = both("V1 a 0 EXP(-1 2 .5m .4m 2m .3m)\nR1 a 0 1\n.tran 4m", 200, "v(a)")

    def law(t):
        y = -1.
        if t >= .5e-3:
            y += 3*(1 - math.exp(-(t-.5e-3)/.4e-3))
        if t >= 2e-3:
            y -= 3*(1 - math.exp(-(t-2e-3)/.3e-3))
        return y
    return check_wave(rs, "v(a)", law, 2.)


def am_source():
    """AM(VO VMO VMA FM FC TD PHASEM PHASEC): VO before TD, three exact sines after (ngspice 46 manual 4.1.6)."""
    rs = both("V1 a 0 AM(.5 2 1.8 200 5k 1m 30 45)\nR1 a 0 1\n.tran 6m", 2000, "v(a)")
    r = math.radians
    return check_wave(rs, "v(a)", lambda t: .5 if t < 1e-3 else
                      .5 + (2 + 1.8*math.sin(TAU*200*(t-1e-3) + r(30)))*math.sin(TAU*5e3*(t-1e-3) + r(45)), 4.3)


def sffm_source():
    """SFFM(VO VA FC MDI FS TD PHM PHC): not an exponential polynomial, tabulated with the stated relative error
    (result info 'tabulation'); VO before TD."""
    rs = both("V1 a 0 SFFM(.5 2 2k 3 200 1m 30 45)\nR1 a 0 1\n.tran 6m", 2000, "v(a)")
    r = math.radians
    worst = check_wave(rs, "v(a)", lambda t: .5 if t < 1e-3 else
                       .5 + 2*math.sin(TAU*2e3*(t-1e-3) + 3*math.sin(TAU*200*(t-1e-3) + r(30)) + r(45)), 2.5, 1e-7)
    tab = rs[0].info["tabulation"]["v1"]
    assert tab["order"] == 3 and tab["max_sampled_error"] <= 1e-10 * 2.5, tab
    return worst


def steady_sources():
    """Periodic sources in .steady: a 2/3-period SIN runs over the common orbit (nper 2), the PULSE delay only
    fixes the phase; an aperiodic PWL is refused unless '.steady HOLD' (held at its t = 0 value);
    incommensurate periods raise the core's QuasiPeriodicError."""
    worst = 0.
    rs = both("V1 i 0 SIN(0 1 150 1m)\nR1 i o 1k\nC1 o 0 1u\n.period 10m\n.steady", 200, "v(o)")
    H = 1/(1 + 1j*TAU*150*1e-3)
    for r in rs:
        assert abs(r.info["orbit_period"] - 20e-3) < 1e-15, r.info["orbit_period"]
        worst = max(worst, close(r.rms("v(o)"), abs(H)/math.sqrt(2)))
        t, y = r.samples("v(o)")
        worst = max(worst, close(y, (abs(H)*np.sin(TAU*150*(t - 1e-3) + np.angle(H))), scale=1.))
    rs = both("V1 i 0 PULSE(0 1 .3m 0 0 .5m 1m)\nR1 i 0 1\n.period 1m\n.steady", 100, "v(i)")
    for r in rs:
        t, y = r.samples("v(i)")
        u = (t - .3e-3) % 1e-3
        worst = max(worst, close(y, np.where(u < .5e-3, 1., 0.), scale=1.))
    hold = "V1 a 0 PWL(0 5 1m 8)\nR1 a b 1\nC1 b 0 1u\n.period 10u\n.steady"
    try:
        simulate(elaborate(parse(hold)))
    except ElaborationError as exc:
        assert "aperiodic" in exc.message and "HOLD" in exc.message, exc
    else:
        raise AssertionError("an aperiodic PWL must be refused without HOLD")
    for r in both(hold + " HOLD", 10):
        worst = max(worst, close(r.avg("v(b)"), 5.))
        assert r.info["held_sources"][0][:2] == ("v1", "aperiodic"), r.info["held_sources"]
    try:
        simulate(elaborate(parse("V1 i 0 SIN(0 1 {100*sqrt(2)})\nR1 i 0 1\n.period 10m\n.steady")))
    except P.QuasiPeriodicError:
        pass
    else:
        raise AssertionError("an incommensurate source period must be refused")
    return worst


def controlled_linear():
    """POLY(2) E = .5 + 2 v(a) - v(b); VALUE G = 1m (v(a) - v(b)) + 2 i(vs) - 1m; POLY(1) H = .25 + 3 i(vs);
    F = 2 i(vs): resistive closed forms. Nonlinear POLY terms are refused."""
    text = """Va a 0 3
Rab a b 1k
Rb b 0 2k
Vs s 0 1
Rs s 0 4
E1 e 0 POLY(2) a 0 b 0 .5 2 -1
Re e 0 1k
G1 0 g VALUE={1m*(v(a)-v(b)) + 2*i(vs) - 1m}
Rg g 0 100
H1 h 0 POLY(1) vs .25 3
Rh h 0 10
F1 0 f vs 2
Rf f 0 5
.tran 1m"""
    va, vb, ivs = 3., 2., -.25
    want = {"v(e)": .5 + 2*va - vb, "v(g)": 100*(1e-3*(va - vb) + 2*ivs - 1e-3), "v(h)": .25 + 3*ivs,
            "v(f)": 5*2*ivs}
    worst = 0.
    for r in both(text, 4):
        for k, v in want.items():
            worst = max(worst, close(r.value(k), v, scale=10.))
    try:
        elaborate(parse("Va a 0 1\nR1 a 0 1\nE1 o 0 POLY(1) a 0 0 1 .5\nR2 o 0 1\n.tran 1m"))
    except ElaborationError as exc:
        assert "not piecewise linear" in exc.message
    else:
        raise AssertionError("a quadratic POLY term must be refused")
    return worst


def controlled_blocks():
    """LAPLACE and INTEG cards driven by a 1 V source from rest: E = 1/(1 + s tau), G = s/(s + a) (direct term:
    the output jumps at t = 0), H = INTEG of the sensed current with IC, F = critically damped second order of
    the sensed current; partial-fraction closed forms."""
    text = """V1 a 0 1
R1 a 0 1
E1 e 0 LAPLACE a 0 (1) (1m 1)
Re e 0 1
G1 0 g LAPLACE a 0 (1 0) (1 2k)
Rg g 0 1
H1 h 0 INTEG v1 -3k IC=.5
Rh h 0 1
F1 0 f LAPLACE v1 (-1) (1u 2m 1)
Rf f 0 1
.tran 5m"""
    worst = 0.
    # the current through V1 from + to - is -1 A (it drives 1 Ohm)
    laws = {"v(e)": (lambda t: 1 - np.exp(-t/1e-3), 1.), "v(g)": (lambda t: np.exp(-2e3*t), 1.),
            "v(h)": (lambda t: .5 + 3e3*t, 16.), "v(f)": (lambda t: 1 - (1 + 1e3*t)*np.exp(-1e3*t), 1.)}
    for r in both(text, 400):
        for probe, (law, scale) in laws.items():
            t, y = r.samples(probe)
            worst = max(worst, close(y, law(t), scale=scale))
    return worst


def ac_cards():
    """Phasor analysis of VALUE, LAPLACE and INTEG cards: the controlled law at j w."""
    r = simulate(elaborate(parse("""V1 a 0 AC 1
R1 a 0 1k
E1 e 0 VALUE={2*v(a) + 1}
Re e 0 1
E2 l 0 LAPLACE a 0 (1) (1m 1)
Rl l 0 1
G3 0 n INTEG a 0 1k
Rn n 0 1
.ac LIST 10 100 1k""")))
    s = 1j*TAU*np.asarray(r.f)
    return max(close(r.v("e"), 2*np.ones_like(s)), close(r.v("l"), 1/(1 + s*1e-3)), close(r.v("n"), 1e3/s))


def canonical_round_trip():
    """The canonical writer keeps every new card: write -> parse -> elaborate gives the same devices."""
    from pwlx.netlist import write
    text = """V1 a 0 PWL(0 0 1m 1 2m -1) R=1m TD=.5m
V2 b 0 EXP(-1 2 .5m .4m 2m .3m)
V3 c 0 SFFM(.5 2 2k 3 200 1m 30 45)
V4 d 0 AM(.5 2 1.8 200 5k 1m 30 45)
R1 a b 1
R2 c d 1
R3 a 0 1
R4 c 0 1
E1 e 0 VALUE={2*v(a,b) - 3*i(v1) + .5}
Re e 0 1
G1 0 g LAPLACE a 0 (1 0) (1 2k)
Rg g 0 1
H1 h 0 INTEG v1 -3k IC=.5
Rh h 0 1
.tran 5m"""
    d = elaborate(parse(text))
    again = elaborate(parse(write(d)))
    for x, y in zip(d.elements, again.elements):
        assert (x.kind, x.name, x.nodes, x.values, x.refs, x.form, dict(x.params)) == \
               (y.kind, y.name, y.nodes, y.values, y.refs, y.form, dict(y.params)), (x, y)
    return 0


def writers_cover_cards():
    """Every new card has a deck on each tool that has the element; a tool without it says so (ExportError /
    UnsupportedModel 'not representable' with the reason), never a silent approximation."""
    from pwlx.netlist import ExportError, write_ngspice, write_simplis
    from tests.xval.plecs_model import build_model
    cards = {"pwl-repeat": "V1 a 0 PWL(0 0 1m 1 2m 0) R=0 TD=.5m", "exp": "V1 a 0 EXP(0 1 .2m .1m 1m .2m)",
             "am": "V1 a 0 AM(0 1 .5 1k 10k)", "sffm": "V1 a 0 SFFM(0 1 5k 2 1k)",
             "sin-delayed": "V1 a 0 SIN(0 1 1k .2m 10 30)", "pulse-slew": "V1 a 0 PULSE(0 1 0 .5m .5m 0 1m)",
             "value": "V1 a 0 1\nE1 b 0 VALUE={2*v(a) - i(v1)}", "poly": "V1 a 0 1\nG1 0 b POLY(1) a 0 .5 2",
             "laplace": "V1 a 0 1\nH1 b 0 LAPLACE v1 (1) (1m 1)", "integ": "V1 a 0 1\nF1 0 b INTEG v1 3 IC=1"}
    for name, card in cards.items():
        d = elaborate(parse(card + "\nRa a 0 1" + ("\nRb b 0 1" if " b " in card else "") + "\n.tran 2m"))
        assert write_ngspice(d)
        try:
            write_simplis(d)
            assert name != "sffm"
        except ExportError as exc:
            assert name == "sffm" and "not representable" in exc.message, exc
        text, _ = build_model(d, "m", ("v(a)",), duration=2e-3)
        assert "Plecs" in text
    return 0


TESTS = [writers_cover_cards, sin_delay_phase_damping, pulse_edges, pwl_delay_and_repeat, exp_source, am_source, sffm_source,
         steady_sources, controlled_linear, controlled_blocks, ac_cards, canonical_round_trip]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
