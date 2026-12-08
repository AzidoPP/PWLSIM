"""Independently wired API circuits and closed forms for the checked-in decks.

For two resistive legs V=Vs Rb/(Ra+Rb). RC and RL step responses are
xf+(x0-xf) exp(-t/tau); tau=Rth C or L/R. For the series RLC, poles are
-alpha +/- sqrt(alpha²-omega0²), alpha=R/(2L) and omega0²=1/(LC).
For constant winding voltages, i(t)=t inv(L) v. For a symmetric bridge the
two rail potentials are (U +/- Vo)/2 during either half of the source cycle.
At the positive output terminal (U-Vo-2Vf)/Ron = 2Vo/Rload+(U+Vo)/Roff.
The buck has <VL>=0 and <IC>=0, hence Vo=D Vin Rload/(Rload+Ron).
All time-domain references use SI units; current is positive into terminal one.
"""
import cmath
import math
from dataclasses import dataclass, field

import numpy as np
import pwlsim as P


@dataclass
class Case:
    circuit: P.Circuit
    period: float
    kind: str
    stop: float
    probe: str
    expected: object
    metric: str = "end"
    gates: dict = field(default_factory=dict)
    drive: dict = field(default_factory=dict)
    frequency: tuple = ()
    segments: tuple = ()
    source: str = ""
    ref_probe: str = ""


def net(*calls):
    c = P.Circuit()
    for kind, *args in calls:
        getattr(c, kind)(*args)
    return c


def reference_cases():
    cases = {}
    def add(key, c, T, probe, expected, metric="end", *, kind="tran", stop=None, **kwargs):
        cases[key] = Case(c, T, kind, stop or T, probe, expected, metric, **kwargs)

    for key, top, bot, r1, r2, v in [
        ("library_divider", "xupper:rfilm", "xlower:rfilm", 2000, 4000, 12),
        ("resistor_divider", "r1", "r2", 2000, 4000, 12),
        ("expression_values", "r1", "r2", 1000, 2000, 8),
        ("forward_defaults", "xtop:rin", "xbot:rin", 4000, 2000, 8),
    ]:
        c = P.Circuit()
        c.V("vdrive" if key == "library_divider" else "v1", "in", 0, v)
        c.R(top, "in", "out", r1)
        c.R(bot, "out", 0, r2)
        add(key, c, .001, "v(out)", v*r2/(r1+r2))
    c = net(("V","v1","in",0,12), ("R","r1","in","out",2000), ("R","r2","out",0,4000),
            ("R","r3","out",0,4000))
    add("series_parallel", c, .001, "v(out)", 6.)
    add("current_sign", net(("I","i1",0,"out",.002), ("R","r1","out",0,3000)), .001, "v(out)", 6.)
    add("opposing_sources", net(("I","ione",0,"out",.003), ("I","itwo","out",0,.001),
                                ("R","rload","out",0,2000)), .001, "v(out)", 4.)

    for key, vin, R, x0, t in [("rc_charge",4,1000,0,.002), ("rc_discharge",0,1000,4,.002),
                               ("rc_node_ic",8,2000,2,.001)]:
        c = P.Circuit()
        if vin:
            c.V("v1","in",0,vin)
            c.R("r1","in","out",R)
        else:
            c.R("r1","out",0,R)
        c.C("c1","out",0,1e-6,v0=x0)
        add(key, c, t, "c1.v", vin+(x0-vin)*math.exp(-t/(R*1e-6)))
    c = net(("V","v1","b",0,2), ("R","r1","a","b",1e3), ("C","c1","a","b",1e-6,4))
    add("rc_differential_ic", c, .001, "c1.v", 4/math.e)
    c = net(("V","v1","in",0,6), ("R","r1","in","out",1000), ("R","r2","out",0,2000),
            ("C","c1","out",0,3e-6))
    add("rc_thevenin", c, .002, "c1.v", 4*(1-1/math.e))
    c = net(("V","v1","in",0,4), ("R","r1","in","out",2), ("L","l1","out",0,.002))
    add("rl_step", c, .002, "l1.i", 2*(1-math.exp(-2)))
    c = net(("R","r1","out",0,2), ("L","l1","out",0,.002,3))
    add("rl_decay", c, .002, "l1.i", 3*math.exp(-2))
    for key,R,C,t in [("rlc_underdamped",20,1e-6,1e-4), ("rlc_critical",2,.001,.002),
                      ("rlc_overdamped",3,.001,.002)]:
        c = net(("V","v1","in",0,1), ("R","r1","in","a",R), ("L","l1","a","out",.001),
                ("C","c1","out",0,C))
        alpha = R/.002
        delta = cmath.sqrt(alpha**2-1/(.001*C))
        a,b = -alpha+delta, -alpha-delta
        y = (1-(1+alpha*t)*math.exp(-alpha*t) if not delta else
             (1+(b*cmath.exp(a*t)-a*cmath.exp(b*t))/(a-b)).real)
        add(key, c, t, "c1.v", y)
    c = net(("I","i1",0,"out",.002), ("C","c1","out",0,1e-6), ("C","c2","out",0,3e-6))
    add("parallel_caps", c, .002, "v(out)", .002*.002/4e-6)
    c = net(("V","v1","out",0,2), ("L","l1","out",0,.001), ("L","l2","out",0,.004))
    add("parallel_inductors", c, .002, "l2.i", 1.)
    for key, M in [("coupled_positive",.001), ("coupled_negative",-.001), ("matrix_windings",-.001)]:
        c = net(("V","v1","a",0,2), ("V","v2","b",0,0),
                ("L","l1","a",0,.002 if key == "matrix_windings" else .001),
                ("L","l2","b",0,.006 if key == "matrix_windings" else .004))
        c.K("Group" if key == "matrix_windings" else "kpair", ["l1","l2"], [[.001,M],[M,.004]])
        add(key, c, .001, "l2.i", -.001*2*M/(.001*.004-M*M))
    c = net(("V","v1","pri",0,8), ("XF","Tideal",[("pri",0,2),("sec",0,-3)]), ("R","r1","sec",0,4))
    add("ideal_transformer", c, .001, "v(sec)", -12.)
    c = net(("I","i1",0,"out",.002), ("CQ","Cq","out",0,[(-1,-1e-6),(0,0),(1,1e-6),(2,3e-6)]))
    add("charge_capacitor", c, .001, "Cq.v", 1.5)
    for key, vin, tau in [("diode_forward",3,None),("diode_reverse",-3,None),("charge_diode",3,.001)]:
        c = net(("V","v1","a",0,vin), ("R","r1","a","out",2), ("D","d1","out",0,.5,.5,1000,tau))
        if tau:
            add(key, c, .002, "d1.q", .001*(1-math.exp(-2)))
        else:
            add(key, c, .001, "d1.i", 1. if vin > 0 else -3/1002)
    for key, schedule, duty, stop in [
        ("constant_switch", 1, 1.,.001),
        ("clocked_switch", [(.00075,.00125)],.5,.002),
        ("multi_interval", [(0,.000125),(.0005,.000625)],.25,.002)]:
        c = net(("V","v1","in",0,8), ("SW","s1","in","out",1,9,"g"), ("R","r1","out",0,3))
        add(key, c, .001, "v(out)", 6*duty+2*(1-duty), "avg", stop=stop, gates={"g":schedule})

    c = net(("V","vin","in",0,12), ("SW","xleg:supper","in","sw",.125,math.inf,"high"),
            ("SW","xleg:slower","sw",0,.125,math.inf,"low"), ("L","l1","sw","out",1e-4),
            ("C","c1","out",0,1e-5), ("R","rload","out",0,4))
    T = 20e-6
    t = T*.375
    add("stepped_buck", c, T, "v(out)", 12*.375*4/4.125, "avg", kind="steady",
        gates={"high":[(0,t)],"low":[(t,T)]})
    c = net(("V","vp","p",0,8), ("V","vn","n",0,-8),
            ("SW","sp","p","a",0,math.inf,"gp"), ("SW","sn","n","a",0,math.inf,"gn"))
    for name,u,v in [("dap","a","plus"),("dbp",0,"plus"),("dma","minus","a"),("dmb","minus",0)]:
        c.D(name,u,v,.5,.25,1024)
    c.R("rload","plus","minus",3.5)
    vo = ((8-1)/.25-8/1024)/(1/.25+2/3.5+1/1024)
    add("fullbridge_rectifier", c, .001, "rload.v", vo, "avg", stop=.002,
        gates={"gp":[(0,.0005)],"gn":[(.0005,.001)]})

    c = net(("V","v1","in",0,9),("R","xchain:xupper:r1","in","xchain:mid",1000),
            ("R","xchain:xlower:r1","xchain:mid",0,2000))
    add("nested_hierarchy", c, .001, "v(xchain:mid)", 6.)
    c = net(("V","force.v","N",0,8),("R","R A","N","n",1000),("R","r a","n",0,3000))
    add("quoted_names", c, .001, "v(n)", 6.)
    c = net(("V","v1","in",0,0), ("R","r1","in","out",1000), ("C","c1","out",0,1e-6))
    f = (10.,10**1.5,100.,10**2.5,1000.)
    add("ac_lowpass", c, 1., "v(out)", 1/(1+1j*math.tau*np.array(f)*.001), kind="ac",
        drive={"v1":1.}, frequency=f)
    c = net(("I","i1",0,"out",0), ("R","r1","out",0,2000))
    add("ac_current", c, 1., "v(out)", np.full(3,4j), kind="ac",
        drive={"i1":cmath.rect(.002, math.pi/2)}, frequency=(100.,200.,300.))

    # Pulse references change the scalar public source at manually enumerated edges.
    for key,kind,low,high,R,node in [("pulse_voltage","V",-2,4,2,"src"),("pulse_current","I",0,.002,1000,"out")]:
        source = "v1" if kind == "V" else "i1"
        c = net((kind,source,node,0,low) if kind=="V" else (kind,source,0,node,low), ("R","r1",node,0,R))
        edges = (0.,.0005,.001,.0015,.002)
        spans = tuple((a,b,h) for a,b,h in zip(edges,edges[1:],(high,low,high,low)))
        add(key,c,.001,f"v({node})",1., "avg", stop=.002, segments=spans, source=source)
    # An unloaded 1 F capacitor with a 1 A bias is a unit voltage ramp.
    add("pwl_voltage", net(("C","cap","p",0,1.), ("I","bias",0,"p",1.)), 1., "v(p)", 1.)
    # An undamped 1 H/1 F tank with i_L(0)=-1 has v(t)=sin(t).
    c = net(("C","cap","o",0,1.,0.), ("L","coil","o",0,1.,-1.))
    add("sine_current", c, 1., "v(o)", math.sin(1.))
    for key in ("sensed_voltage","sensed_current"):
        c = P.Circuit()
        if key == "sensed_voltage":
            c.V("vctrl","c",0,2)
        else:
            c.V("vsen","ctrl",0,0)
            c.I("ictrl",0,"ctrl",2)
        c.V("v1","bus",0,8)
        c.SW("s1" if key=="sensed_voltage" else "w1","bus","out",1,9,gate="g")
        c.R("r1","out",0,3)
        add(key,c,.001,"v(out)",6.,gates={"g":1})
    # For these independently clamped controls the unilateral source has a known
    # DC value. The public API oracle uses that scalar voltage or current directly.
    for key, kind, magnitude, u, v, value in [("vcvs","V",-6,"out",0,-6.),("vccs","I",3,0,"out",6.),
                                              ("cccs","I",-3,"out",0,6.),("ccvs","V",6,"out",0,6.)]:
        c = P.Circuit()
        c.V("v1","in",0,2)
        if key[:2] == "cc":
            c.R("rin","in",0,1)
        getattr(c,kind)("equivalent",u,v,magnitude)
        c.R("r1","out",0,2)
        add(key,c,.001,"v(out)",value)
    # At periodic steady state an inductor's average voltage vanishes.
    c = net(("V","vin","bus",0,12),("SW","sh","bus","sw",.125,1e6,"hi"),
            ("SW","sl","sw",0,.125,1e6,"lo"),("C","cseries","sw","a",4e-6),
            ("L","lprimary","a",0,100e-6),("L","lsecondary","b",0,25e-6),
            ("K","kpair",["lprimary","lsecondary"],[[100e-6,25e-6],[25e-6,25e-6]]),("R","rload","b",0,4))
    add("resonant_halfbridge",c,T,"v(b)",0.,"avg",kind="steady",gates={"hi":[(0,T/2)],"lo":[(T/2,T)]})
    c = net(("V","v1","in",0,0),("R","r1","in","out",1000),("C","c1","out",0,1e-6))
    f = (50.,120.,2000.)
    amplitude = cmath.rect(2.,math.pi/6)
    add("ac_list_rc",c,1.,"v(out)",amplitude/(1+1j*math.tau*np.array(f)*.001),kind="ac",
        drive={"v1":amplitude},frequency=f)
    add("pwl_current",net(("C","cap","out",0,1.),("I","bias",0,"out",2.)),1.,"v(out)",2.)
    add("sine_voltage",net(("C","cap","out",0,1.),("L","tank","out",0,1.,-1.)),1.,"v(out)",math.sin(1.))
    c = net(("V","v1","a",0,1),("V","v2","b",0,0),("V","v3","c",0,0),
            ("L","l1","a",0,1),("L","l2","b",0,4),("L","l3","c",0,16))
    c.K("k12",["l1","l2","l3"],[[1,1,0],[1,4,-2],[0,-2,16]])
    add("coupled_three",c,1.,"l3.i",-1/22)
    return cases
