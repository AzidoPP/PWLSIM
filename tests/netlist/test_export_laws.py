"""Reconstruct target device laws, source shapes and connections from the emitted text."""
import math
import re
from pathlib import Path

import numpy as np

from .checks import close, run
import pwlsim as P
from pwlx.netlist import ExportError, elaborate, load, parse, write_ngspice, write_simplis
from .target_laws import logical, ng_behavior, simplis_source


def _pulse(t, low, high, delay, rise, fall, width, period):
    if t < delay:
        return low
    u = (t-delay) % period
    if u < rise:
        return low+(high-low)*u/rise
    if u < rise+width:
        return high
    if u < rise+width+fall:
        return high+(low-high)*(u-rise-width)/fall
    return low


def foreign_pulse_shapes():
    """Check the two plateau values and both slopes, initial hold, second cycle and signed orientation."""
    worst = 0.
    times = np.linspace(0.,.0317,137)+1.11e-7
    for kind in ("V","I"):
        for rise,fall,width in [(0,0,.003),(0,.002,.003),(.001,0,.003),(.001,.002,.003),
                                (.001,0,0),(0,.002,0),(0,0,0),(0,0,.01)]:
            low,high,delay,period = 4.,-2.,.004,.01
            src = f"{kind}drive"
            vals = (low,high,delay,rise,fall,width,period)
            d=elaborate(parse(f"{src} o 0 PULSE({' '.join(map(str,vals))})\nRload o 0 1\n.tran .032"))
            expected=np.array([_pulse(t,*vals) for t in times])
            si=np.array(simplis_source(write_simplis(d),src.lower(),times))
            worst=max(worst,close(si,expected,scale=6.))
            if not rise or not fall:
                # ngspice: a repeating PWL (r=) whose instantaneous edges are ramps of width 2e-5 T centred on
                # them (the edge the xval ladder refines); away from the ramps it is the pulse itself
                ng=write_ngspice(d)
                line=next(l for l in logical(ng) if " PWL(" in l)
                xy=list(map(float,re.search(r"PWL\(([^)]+)\)",line)[1].split()))
                r=float(re.search(r"r=(\S+)",line)[1])
                tt,yy=np.array(xy[::2]),np.array(xy[1::2])
                assert r in tt[:-1]
                span=tt[-1]-r
                edges=[delay+k*period+e for k in range(-1,5) for e in (0.,rise,rise+width,rise+width+fall)]
                keep=np.array([min(abs(t-e) for e in edges)>2e-5*period for t in times])
                local=np.where(times<=tt[-1],times,r+(times-r)%span)
                got=np.interp(local,tt,yy)
                worst=max(worst,close(got[keep],expected[keep],scale=6.))
                jumps=np.diff(tt)[np.abs(np.diff(yy))>0]
                assert not (0<width<period) or min(jumps)<=2e-5*period*(1+1e-12), jumps
    return worst


def foreign_sine_and_pwl():
    """Both signs of phase and amplitude preserve delayed SIN's held initial value and exponential envelope."""
    worst=0.
    times=np.linspace(0.,.0217,39)
    for kind in ("V","I"):
        for amp,phase in [(.4,0.),(-.7,30.),(2.,-80.),(.3,90.)]:
            d=elaborate(parse(f"{kind}src n 0 SIN(.2 {amp} 210 3m 12 {phase})\nRload n 0 1\n.tran .03"))
            val=np.array(simplis_source(write_simplis(d),kind.lower()+"src",times))
            u=np.maximum(0.,times-.003)
            reference=.2+amp*np.exp(-12*u)*np.sin(math.tau*210*u+math.radians(phase))
            worst=max(worst,close(val,reference))
        d=elaborate(parse(f"{kind}src n 0 PWL(2m 1 7m 6)\nRload n 0 1\n.tran .03"))
        val=np.array(simplis_source(write_simplis(d),kind.lower()+"src",times))
        worst=max(worst,close(val,np.interp(times,[.002,.007],[1.,6.])))
    return worst


def ngspice_recovery_law():
    """v(q)=Q/tau and KCL imply dQ/dt=i_on-Q/tau on, -Q/tau off.
    The forward line is (v-.6)/.2 and the off line is v/1000."""
    d=elaborate(parse("V1 a 0 0\nD1 a 0 m ic=1u\n.model m D(vf=.6 ron=.2 roff=1k tau=2u)\n.tran 1m"))
    lines=logical(write_ngspice(d))
    cap=next(l.split() for l in lines if l[0].lower()=="c")
    q=cap[1]
    assert float(cap[3])==2e-6 and float(cap[4].split("=")[1])==.5
    assert any(l.split()[1:]==[q,"0","1"] for l in lines if l[0].lower()=="r")
    terminal=next(l.split(" I = ")[1] for l in lines if " a 0 I = " in l)
    charge=next(l.split(" I = ")[1] for l in lines if f" 0 {q} I = " in l)
    par=next(l.split()[1] for l in lines if l.startswith(".param "))
    pname,pval=par.split("=")
    terminal=terminal.replace(pname,pval)
    charge=charge.replace(pname,pval)
    worst=0.
    for v in (-2.,.3,1.8):
        for iq in (-.1,0.,.4):
            conducting = (v>.6 or iq>0)
            expected=(v-.6)/.2 if conducting else v/1e3
            out=ng_behavior(terminal,{"a":v,q:iq})
            feed=ng_behavior(charge,{"a":v,q:iq})
            worst=max(worst,close(out,expected,scale=10.),close(feed-iq,(expected if conducting else 0.)-iq,scale=10.))
    return worst


def ngspice_ideal_contacts():
    """Read the target's linear branch residual. A short constrains voltage, an open constrains current."""
    worst=0.
    for ron,roff in [("0","inf"),("inf","0"),("0","4"),("1","inf")]:
        c=P.Circuit()
        c.SW("contact","a",0,float(ron),float(roff),"g")
        ng=write_ngspice(c,gates={"g":1})
        branch=next(l for l in logical(ng) if l.lower().startswith("b") and " = " in l)
        lhs,rhs=branch.split(" = ")
        typ=lhs.split()[-1]
        a,b=lhs.split()[1:3]
        gate=next(l.split()[1] for l in logical(ng) if l.lower().startswith("v") and l.endswith(" DC 1"))
        sensor=re.search(r"i\((\w+)\)",rhs)
        for status,rtext in enumerate((roff,ron)):
            R=float(rtext)
            for v,i in [(.3,0.),(0.,2.),(.4,2.)]:
                value=ng_behavior(rhs,{a:v,b:0.,gate:float(status)}, {sensor[1]:i} if sensor else {})
                observed=v-value if typ=="V" else i-value
                if typ=="V":
                    expected=-i if math.isinf(R) else v-R*i
                else:
                    expected=i if math.isinf(R) else i-v/R
                worst=max(worst,close(observed,expected,scale=10.))
    d=elaborate(load(Path(__file__).parent/"corpus/stepped_buck.cir"))
    assert " I = " in write_ngspice(d,tran_stop=.001)
    return worst


def reserved_node_and_control_sensor():
    """The power supply, logic supply and differential sense nodes represent distinct terminals."""
    c=P.Circuit()
    c.V("Vrail","~gate_g",0,8)
    c.SW("Sload","~gate_g","o",1,9,"g")
    c.R("Rload","o",0,3)
    si=logical(write_simplis(c,gates={"g":1}))
    rail=next(l.split()[1] for l in si if l.startswith("Vrail "))
    sw=next(l.split() for l in si if l.startswith("Sload "))
    assert sw[1]==rail and sw[3]!=rail
    d=elaborate(parse("V1 in 0 PULSE(0 2 0 0 0 .5 1)\nR1 in 0 1\nF1 x 0 v1 2\nR2 x 0 1\n.tran 1"))
    ng=logical(write_ngspice(d))
    f=next(l.split() for l in ng if l.lower().startswith("f1 "))
    # the pulse is the voltage source itself (a repeating PWL), so F1 senses it directly
    sense=next(l.split() for l in ng if l.split()[0]==f[3])
    assert sense[0]=="v1" and sense[1:3]==["in","0"] and sense[3].startswith("PWL(")
    return 0


def differential_charge_ic():
    """The .ic cards must impose Va-Vbias=2 and Vb-Va=-1 at a 5 V common-mode reference."""
    c=P.Circuit()
    c.V("vref","bias",0,5.)
    curve=[(-3.,-6e-6),(0.,0.),(3.,3e-6)]
    c.CQ("first","a","bias",curve,v0=2.)
    c.CQ("next","b","a",curve,v0=-1.)
    c.R("load","b",0,3.)
    ng=write_ngspice(c,tran_stop=1e-4)
    initial={n:float(v) for n,v in re.findall(r"(?im)^\.ic V\((\w+)\)=(\S+)",ng)}
    assert initial=={"bias":5.,"a":7.,"b":6.}
    c.CQ("inconsistent","b","bias",curve,v0=3.)
    try:
        write_ngspice(c,tran_stop=1e-4)
    except ExportError as exc:
        assert "inconsistent initial voltage loop" in str(exc)
    else:
        raise AssertionError("inconsistent terminal voltages in target deck")
    return 0


def target_diagnostics():
    """A target restriction identifies the device/card instead of emitting a materially different deck."""
    checks=[
        (write_ngspice,"V1 a 0 1\n.period 1\n.steady", "POP"),
        (write_ngspice,"D1 a 0 m\nR1 a 0 1\n.model m D(vf=.6 ron=0 roff=1meg tau=1u)\n.tran 1", "positive ron"),
        (write_simplis,"D1 a 0 m\nR1 a 0 1\n.model m D(vf=-.2 ron=1 roff=1meg tau=1u)\n.tran 1",
         "nonnegative vf"),
        (write_simplis,"R1 a 0 1e-101\n.tran 1","numeric range"),
    ]
    for writer,text,fragment in checks:
        try:
            writer(elaborate(parse(text,"unsupported.cir")))
        except ExportError as exc:
            assert exc.pos.file=="unsupported.cir" and fragment in exc.message,exc
        else:
            raise AssertionError(text)
    # Rendering a frequency card only needs its count and endpoints.
    d=elaborate(parse("V1 a 0 AC 1\nR1 a 0 1\n.ac LIN 100000001 1 1000"))
    assert ".ac lin 100000001 1.0 1000.0" in write_ngspice(d)
    assert ".AC LIN 100000000 1 1000" in write_simplis(d)
    d=elaborate(parse("V1 n 0 AC 1\n.ac LIST 50 120 2k"))
    assert ".AC LIN 195 50 2000" in write_simplis(d)
    assert ".ac lin 197 50.0 2010.0" in write_ngspice(d)
    from pwlx.netlist import write_frequency_decks
    d=elaborate(parse("V1 n 0 AC 1\n.ac LIST 1 {sqrt(2)} 1"))
    assert [f for f,_ in write_frequency_decks(d,write_simplis)]==[1.,math.sqrt(2),1.]
    return 0


def ngspice_explicit_repeats():
    """explicit_until writes every repeating PWL (a sawtooth source table repeated from mid-cycle, a clock) as its
    explicit table: no r= left, the same waveform as the repeating law up to that time"""
    text=("Vr s 0 PWL(0 0 10u 1) R=0\nRload s 0 1\nAck CLOCK 10u 0 0.5\nAq LATCH ack apk\n"
          "Apk COMP s 0 VT=0.5 VH=0.01\nS1 s 0 aq msw\n.model msw SW(ron=1 roff=1meg)\n.period 10u\n.tran 2.2m")
    d=elaborate(parse(text))
    until=2.2e-3
    rep,exp=logical(write_ngspice(d)),logical(write_ngspice(d,explicit_until=until))
    assert not any(" r=" in l for l in exp), [l for l in exp if " r=" in l]
    laws=[(a,b) for a,b in zip(rep,exp) if " r=" in a]
    assert len(laws)>=2 and len(rep)==len(exp), (len(laws),len(rep),len(exp))
    times=np.linspace(0.,until,20011)
    worst=0.
    for a,b in laws:
        xy=list(map(float,re.search(r"PWL\(([^)]+)\)",a)[1].split()))
        r=float(re.search(r"r=(\S+)",a)[1])
        tt,yy=np.array(xy[::2]),np.array(xy[1::2])
        local=np.where(times<=tt[-1],times,r+(times-r)%(tt[-1]-r))
        xe=list(map(float,re.search(r"PWL\(([^)]+)\)",b)[1].split()))
        te,ye=np.array(xe[::2]),np.array(xe[1::2])
        assert te[-1]>=until and np.all(np.diff(te)>0)
        # equal up to the rounding of the times (a few ulp of `until`) on the steepest ramp of the law
        slope=np.max(np.abs(np.diff(yy)/np.diff(tt)))
        tol=slope*8*np.finfo(float).eps*until
        worst=max(worst,close(np.interp(times,te,ye),np.interp(local,tt,yy),scale=1.,tol=tol))
    return worst


def ngspice_gate_centres():
    """A gate wrapping at zero crosses its threshold inside a ramp on every cycle."""
    text = ("V1 i 0 1\nS1 i 0 g msw\n.model msw SW(ron=1 roff=1meg)\n"
            ".period 1m\n.pwl_gates g (0 0.5m)\n.tran 84m")
    lines = logical(write_ngspice(elaborate(parse(text)), explicit_until=.084))
    gate, = [line for line in lines if 'PWL(' in line]
    xy = np.fromstring(re.search(r"PWL\(([^)]+)\)", gate)[1], sep=' ').reshape(-1, 2)
    assert np.all(np.diff(xy[:, 0]) > 0.) and xy[-1, 0] >= .084
    assert xy[0, 1] == .5 and np.all(np.isin(xy[1:, 1], [0., 1.]))
    crossings = np.flatnonzero(abs(np.diff(xy[:, 1])) == 1.)
    t = .5*(xy[crossings, 0] + xy[crossings+1, 0])
    expected = np.arange(1, 169)*.0005
    # An edge just before the origin finishes its ramp in the measured interval.
    from pwlx.netlist.ngspice import _gate_wave
    law, _ = _gate_wave([(.0001, .000999998)], .001, explicit_until=.002)
    start = np.fromstring(law[4:-1], sep=' ').reshape(-1, 2)
    assert 0. < start[0, 1] < .5 and start[1, 1] == 0. and 0. < start[1, 0] < 1e-8
    return close(t[:len(expected)], expected, scale=.084, tol=4*np.finfo(float).eps)


TESTS=[ngspice_gate_centres,foreign_pulse_shapes,foreign_sine_and_pwl,ngspice_recovery_law,ngspice_ideal_contacts,
       reserved_node_and_control_sensor,differential_charge_ic,target_diagnostics,ngspice_explicit_repeats]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
