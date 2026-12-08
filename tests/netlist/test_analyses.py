"""Nested sweeps, exact integrals, switching edges and analytic event times."""
import math
from itertools import islice
from pathlib import Path

from .checks import close, run as check
import pwlsim as P
from pwlx.netlist import ElaborationError, elaborate, load, measurements, parse, run, simulate, sweep_points

HERE = Path(__file__).resolve().parent


def measured(text, nsamp=16):
    d = elaborate(parse(text))
    return measurements(d, simulate(d, nsamp=nsamp))


def nested_parameter_sweep():
    """Three nested grids include their endpoints. KCL gives output=source*load/(upper+load)."""
    doc = parse(""".param drive=1 upper=1 load=1
V1 in 0 drive
R1 in out upper
R2 out 0 load
.tran 1m
.step PARAM drive LIST 1 3
.step PARAM upper LIN 3 {drive} {drive*3}
.step PARAM load LOG 3 1 100
.measure v AVG V(out)
.measure rms RMS V(out,0)
.measure e EFFICIENCY r2 v1""")
    expected = [(v,r,l) for v in (1.,3.) for r in (v,v*2,v*3) for l in (1.,10.,100.)]
    pts = run(doc)
    assert len(pts) == len(expected)
    err = 0.
    for row, (v,r,l) in zip(pts,expected):
        assert row.parameters == dict(drive=v, upper=r, load=l), row
        out = v*l/(r+l)
        err = max(err,close(row.measures["v"],out),close(row.measures["rms"],out),
                  close(row.measures["e"],l/(r+l)))
    return err


def failure_isolation():
    """The middle sweep point is an invalid resistor. Neighboring valid points retain their voltages."""
    doc = parse(".param r=1\nI1 0 o 1\nR1 o 0 r\n.tran 1m\n.step param r LIST 2 -1 3\n.measure v AVG V(o)")
    a,b,c = run(doc)
    assert isinstance(b, P.SweepFailure) and b.index == 1 and b.point == {"r":-1.}
    assert "R = -1.0 must be >= 0" in b.message, b.message
    return max(close(a.measures["v"],2.),close(c.measures["v"],3.))


def exact_rc_measurements():
    """For a unit RC step, integrate (1-e^-t) and its square on [0,2]; t(v=.5)=ln 2."""
    m = measured("""V1 in 0 1
R1 in o 1
C1 o 0 1
.tran 2
.measure mean AVG V(o)
.measure rms RMS VC(c1)
.measure peak PEAK V(o)
.measure half CROSS V(o) .5 RISE""",2)
    expected = {"mean":1+(math.exp(-2)-1)/2, "rms":math.sqrt(1+math.exp(-2)-1+(1-math.exp(-4))/4),
                "peak":1-math.exp(-2), "half":math.log(2)}
    return max(close(m[k],v) for k,v in expected.items())


def exact_jump_measurements():
    """A 1/4 duty square at 3 V low / 7 V high has known integrals and geometric edge times."""
    m = measured("""V1 o 0 PULSE(3 7 1m 0 0 1m 4m)
R1 o 0 1
.period 4m
.tran 12m
.measure mean AVG V(o)
.measure rms RMS I(r1)
.measure max PEAK V(o)
.measure second CROSS V(o) 5 RISE 2
.measure low CROSS V(o) 5 FALL
.measure cycle PERIOD V(o) 5 RISE
.measure eff EFFICIENCY r1 v1""",1)
    expected = dict(mean=4., rms=math.sqrt(19.), max=7., second=.005, low=.002, cycle=.004, eff=1.)
    return max(close(m[k],v) for k,v in expected.items())


def crossings_between_samples():
    """sin(wt) crosses 0.9999 on both sides of its interior crest; no output sample sees it."""
    f, level = 1000., .9999
    m = measured("""V1 o 0 SIN(0 1 1k)
R1 o 0 4
.period 4m
.tran 4m
.measure up CROSS V(o) .9999 RISE
.measure down CROSS V(o) .9999 FALL 2
.measure cycle PERIOD V(o) .9999 RISE
.measure crest PEAK V(o)""",1)
    u = math.asin(level)/(math.tau*f)
    return max(close(m["up"],u),close(m["down"],1.5/f-u),close(m["cycle"],1/f),close(m["crest"],1.))


def strict_crossings():
    """Equality during a plateau counts only if the waveform subsequently changes side."""
    prefix = "V1 p 0 PWL(0 -1 1 0 2 0 3 1 4 0 5 1)\nR1 p 0 1\n.tran 5\n"
    m = measured(prefix+".measure hit CROSS V(p) 0 RISE")
    for expression in [".measure x CROSS V(p) 0 RISE 2", ".measure x CROSS V(p) 0 FALL"]:
        try:
            measured(prefix+expression)
        except ElaborationError as exc:
            assert "insufficient" in exc.message, exc
        else:
            raise AssertionError(expression)
    return close(m["hit"],1.)


def buck_duty_sweep():
    """Volt-second and charge balance give <Vo>=Vin*D*R/(R+Ron) at every duty."""
    points = run(load(HERE/"corpus/stepped_buck.cir"))
    assert len(points)==3
    return max(close(p.measures["vout"],12*duty*4/4.125) for p,duty in zip(points,(.25,.375,.5)))


def two_exponential_crossings():
    """y=e^-t-e^-2t peaks at ln(2). At level L the two values of e^-t are
    (1 +/- sqrt(1-4L))/2, even when both roots lie between output samples."""
    level=.2499999
    m=measured(f"R1 a 0 1\nC1 a 0 1 IC=1\nR2 b 0 1\nC2 b 0 .5 IC=1\n.tran 4\n"
               f".measure first CROSS V(a,b) {level} RISE\n.measure second CROSS V(a,b) {level} FALL\n"
               ".measure crest PEAK V(a,b)",1)
    q=math.sqrt(1-4*level)
    worst=close(m["crest"],.25)
    for name,z in [("first",(1+q)/2),("second",(1-q)/2)]:
        target=-math.log(z)
        # A voltage error of a few ulps becomes a time error divided by
        # |y'|=z*|2z-1| near the crest. Check both the time and voltage residual.
        conditioning=(z+z*z+level)/(target*z*abs(2*z-1))
        time_error=close(m[name],target,tol=8*math.ulp(1.)*conditioning)
        residual=math.exp(-m[name])*(-math.expm1(-m[name]))-level
        assert abs(residual) <= 8*math.ulp(1.)*(z+z*z+level)
        worst=max(worst,time_error)
    return worst


def biased_relaxation_measure():
    """Two stable RC branches relax toward the same 1 V rail from opposite sides.
    The differential voltage remains positive and takes its maximum at the start."""
    prefix=("V1 in 0 1\nR1 in a 1\nC1 a 0 1m IC=1.000000000001\nR2 in b 1\n"
            "C2 b 0 1 IC=.999999999999\n.tran 10\n")
    got=measured(prefix+".measure pk PEAK V(a,b)",1)
    try:
        measured(prefix+".measure x CROSS V(a,b) 0 FALL",1)
    except ElaborationError as exc:
        assert "insufficient" in exc.message,exc
    else:
        raise AssertionError("a relaxation stopping at equality has no strict falling crossing")
    return close(got["pk"],1.000000000001-.999999999999,scale=1.)


def lazy_and_nested_grid_limits():
    """A descending billion-point grid can be inspected one point at a time; the inner
    logarithmic sweep follows each outer load value. Opposite large endpoints have a finite midpoint."""
    doc=parse(".param x=0 y=1\n.step param x LIN 1000000001 10 0\n.step param y LOG 2 1 {x}")
    head=list(islice(sweep_points(doc),4))
    assert head[:2]==[{"x":10.,"y":1.},{"x":10.,"y":10.}]
    assert head[2]["x"]==head[3]["y"]==10.-1e-8
    broad=parse(".param x=0\n.step param x LIN 3 -1e308 1e308")
    assert [p["x"] for p in sweep_points(broad)] == [-1e308,0.,1e308]
    return 0


def corpus_analysis_cards():
    """Use the checked-in analysis cards. The nested divider has equivalent bottom resistance 2 kΩ.
    Integrating the square of a 4 V RC step over two time constants gives the stated RMS."""
    doc=load(HERE/"corpus/series_parallel.cir")
    rows=run(doc,nsamp=3)
    assert len(rows)==9
    worst=max(close(row.measures["voltage"],row.parameters["drive"]/(1+row.parameters["ratio"]))
              for row in rows)
    rc=run(load(HERE/"corpus/rc_charge.cir"),nsamp=1)[0].measures
    square=16*(math.exp(-2)+(1-math.exp(-4))/4)
    clk=run(load(HERE/"corpus/clocked_switch.cir"),nsamp=1)[0].measures
    return max(worst,close(rc["half"],.001*math.log(2)),close(rc["effective"],math.sqrt(square)),
               close(rc["maximum"],4*(1-math.exp(-2))),close(clk["pulse_period"],.001),
               close(clk["low"],.00025))


TESTS = [nested_parameter_sweep, failure_isolation, exact_rc_measurements, exact_jump_measurements,
         crossings_between_samples, strict_crossings, buck_duty_sweep, two_exponential_crossings,
         biased_relaxation_measure, lazy_and_nested_grid_limits, corpus_analysis_cards]

if __name__ == "__main__":
    raise SystemExit(check(TESTS))
