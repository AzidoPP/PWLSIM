"""Unilateral source laws, analytic source trajectories and independent integration."""
import math

import numpy as np

from .checks import close, run
from pwlx.netlist import elaborate, parse, simulate


def solve(text, nsamp=64):
    return simulate(elaborate(parse(text)), nsamp=nsamp)


def controlled_feedback():
    """KCL gives (in-out)/R = out/R + gm*out and no current at the control terminals."""
    r = solve("""V1 in 0 4
R1 in out 2
R2 out 0 2
G1 out 0 out 0 .5
E1 cp 0 out 0 -2
R3 cp 0 4
F1 fp 0 E1 3
R4 fp 0 1
H1 hp 0 V1 2
R5 hp 0 10
.tran 1m""")
    v = 4/3
    # E's output current is -Vcp/4. F copies it, H sees the current into V1.
    vals = {"v(out)": v, "v(cp)": -2*v, "e1.i": v/2, "v(fp)": -1.5*v, "v(hp)": -(4-v)}
    return max(close(r.value(s), value) for s, value in vals.items())


def ramp_rc():
    """A linear ramp v=at drives RC: vc=a(t-tau+tau exp(-t/tau)); endpoint hold decays exponentially."""
    tau, a, t1, end = .001, 2000., .002, .003
    r = solve("V1 in 0 PWL(0 0 2m 4)\nR1 in o 1k\nC1 o 0 1u\n.tran 3m")
    v1 = a * (t1 - tau + tau * math.exp(-t1/tau))
    vf = 4 + (v1 - 4)*math.exp(-(end-t1)/tau)
    t, y = r.samples("v(o)")
    ref = np.where(t <= t1, a*(t-tau+tau*np.exp(-t/tau)), 4+(v1-4)*np.exp(-(t-t1)/tau))
    return max(close(y, ref, scale=4.), close(r.value("v(o)", "end"), vf))


def pulse_charge():
    """Charge per trapezoid is I*(width+(tr+tf)/2); two periods give twice this per C."""
    r = solve("I1 0 out PULSE(0 2 1m 1m 2m 2m 10m)\nC1 out 0 1m\n.period 10m\n.tran 20m")
    return max(close(r.value("v(out)", "end"), 14.), close(r.integral("i1.i"), .014))


def damped_sine():
    """A current source into a resistor gives V=RI including a delay, damping and initial phase."""
    r = solve("I1 0 o SIN(.2 .5 100 2m 15 30)\nR1 o 0 2\n.tran 12m")
    t, y = r.samples("v(o)")
    u = np.maximum(0, t-.002)
    expected = 2*(.2+.5*np.exp(-15*u)*np.sin(2*np.pi*100*u+np.pi/6))
    return close(y, expected, scale=1.4)


def periodic_sine_rc():
    """The unique driven RC orbit has H=1/(1+jwRC), hence Vrms=|H|/sqrt(2)."""
    r = solve("V1 i 0 SIN(0 1 100)\nR1 i o 1k\nC1 o 0 1u\n.period 10m\n.steady")
    H = 1/(1+1j*math.tau*100*.001)
    return max(close(r.rms("v(o)"), abs(H)/math.sqrt(2)), close(r.value("v(o)"), H.imag),
               close(r.value("v(o)", "end"), H.imag))


def switched_comparators():
    """Rising 1 V/ms crosses 2.5 V at 2.5 ms; falling crosses 1.5 V at 6.5 ms.
    VS supplies the 1-ohm load, so its negative current senses the opposite polarity."""
    r = solve("""Vctrl c 0 PWL(0 0 4m 4 8m 0)
Vsense 0 a 0
Rctl c a 1
Vrail p 0 6
.model m SW(ron=1 roff=5 vt=2 vh=.5)
.model w CSW(ron=1 roff=5 it=2 ih=.5)
S1 p o c 0 m
W1 p b vsense w
R1 o 0 1
R2 b 0 1
.tran 8m""", 128)
    # Positive current through VS should flow from a to ground; the indicated
    # reference is ground to a, so the current-controlled switch remains off.
    return max(close(r.avg("v(o)"), 2.), close(r.avg("v(b)"), 1.))


def active_ac():
    """A transconductance in parallel with R changes the RC pole to (1/R+gm)/C.
    E/H/F expose signed port voltages and branch currents, including F's sense of E."""
    r = solve("""V1 a 0 AC 1
R1 a x 1k
C1 x 0 1u
G1 x 0 x 0 .001
E1 y 0 x 0 2
R2 y 0 2k
F1 z 0 E1 3
R3 z 0 1k
H1 h 0 V1 1k
R4 h 0 1k
.ac list 1 100 1k""")
    vx = 1/(2+1j*math.tau*r.f*.001)
    return max(close(r.v("x"), vx), close(r.v("y"), 2*vx), close(r.i("e1"), -vx/1000),
               close(r.v("z"), 3*vx), close(r.v("h"), vx-1))


def canonical_laws():
    import pwlsim as P
    from pwlx.netlist import write, to_circuit, ExportError
    for form, expected in (("SIN(0 10 50)", 10.), ("PWL(0 0 .01 4)", 2.),
                           ("PULSE(0 3 .001 .001 .001 .005 .01)", 3.)):
        circuit = to_circuit(elaborate(parse(f"V1 a 0 {form}\nR1 a 0 1\n.tran 5m")))
        r = solve(write(circuit, tran_stop=.005))
        close(r.value("v(a)", "end"), expected)
    c = P.Circuit()
    c.V("v1", "a", 0, P.Sine(10., 50.))
    c.R("r1", "a", 0, 2.)
    c.E("e1", "e", 0, "2*v(a) + 1")
    c.G("g1", "g", 0, "v(a)")
    c.F("f1", "f", 0, "v1", 3.)
    c.H("h1", "h", 0, "v1", 2.)
    for n in "egfh":
        c.R("r"+n, n, 0, 1.)
    r = solve(write(c, tran_stop=.005))
    result = [r.value("v("+n+")", "end") for n in "aegfh"]
    c.set("v1", P.Sine(1., 50.) + P.Sine(1., 100.))
    try:
        write(c)
    except ExportError as exc:
        assert "v1" in str(exc)
    else:
        raise AssertionError("unrepresentable source written")
    return close(result, [10., 21., -10., 15., -10.])


TESTS = [canonical_laws, controlled_feedback, ramp_rc, pulse_charge, damped_sine, periodic_sine_rc,
         switched_comparators, active_ac]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
