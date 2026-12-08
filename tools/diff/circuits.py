"""Seeded small networks in SI units. Gate endpoints are fractions of a period."""
import math
import random

MIXES = ("RC", "RL", "RLC", "coupled", "diode", "two_diodes", "CQ", "recovery", "mixed")


def element(kind, name, a, b, **values):
    return dict(kind=kind, name=name, a=a, b=b, **values)


def generate(seed):
    rng = random.Random(seed)
    mix = MIXES[seed % len(MIXES)]
    t = rng.uniform(.35, 1.5)
    r = rng.uniform(.7, 3.)
    v = rng.uniform(.4, 2.4)
    elements = []
    gates = {}

    def add(k, name, a, b, **kw):
        elements.append(element(k, name, a, b, **kw))

    def resistance(name, a, b, factor):
        add("R", name, a, b, value=factor*r)

    def capacitor(name, a, b, nonlinear=False):
        c = rng.uniform(.08, .32)*t/r
        initial = rng.uniform(-.06, .06)*v
        if nonlinear:
            knees = [0., rng.uniform(.05, .13)*v, rng.uniform(.24, .38)*v, .8*v]
            slopes = [c*rng.uniform(.8, 1.6), c*rng.uniform(.55, .85), c*rng.uniform(.35, .55)]
            charge = [0.]
            for x, y, slope in zip(knees, knees[1:], slopes):
                charge.append(charge[-1]+(y-x)*slope)
            add("CQ", name, a, b, curve=list(map(list, zip(knees, charge))), initial=initial)
        else:
            add("C", name, a, b, value=c, initial=initial)

    def winding(name, a, b):
        val = rng.uniform(.06, .25)*t*r
        add("L", name, a, b, value=val, initial=rng.uniform(-.04,.04)*v/r)
        return val

    def clamp(name, a, b, recovery=False):
        # The series resistor keeps the capacitor independent when the ideal diode conducts.
        k = name + "_k"
        resistance(name+"_r", k, b, rng.uniform(.3, .8))
        add("D", name, a, k, vf=rng.uniform(.04, .12)*v,
            on=rng.choice([0., rng.uniform(.05, .25)*r]), off=None,
            tau=rng.uniform(.025, .075)*t if recovery else None)

    add("V", "Vp", "p", "0", value=v)
    add("V", "Vn", "n", "0", value=-rng.uniform(.45, 1.)*v)
    resistance("Rpull", "h", "n", rng.uniform(.6, 1.3))
    gates["g"] = [[rng.uniform(.015, .095), rng.uniform(.48, .7)]]
    ideal = rng.random() < .5
    add("SW", "S1", "p", "h", on=0. if ideal else rng.uniform(.05,.25)*r,
        off=None if ideal else rng.uniform(20.,90.)*r, gate="g")
    resistance("Rs", "h", "u", rng.uniform(.35,.85))
    has_l = mix in ("RL","RLC","coupled","mixed")
    if has_l:
        lp = winding("L1", "u", "y")
    else:
        resistance("Ra", "u", "y", rng.uniform(.1,.4))
    resistance("Rl", "y", "0", rng.uniform(1.1,2.8))
    if mix != "RL":
        capacitor("C1", "y", "0", mix in ("CQ","mixed"))
    if mix in ("coupled","mixed"):
        ls = winding("L2","s","0")
        resistance("Rd","s","0",rng.uniform(.6,1.4))
        mutual = rng.uniform(-.6,.6)*math.sqrt(lp*ls)
        elements.append(dict(kind="K", name="K1", members=["L1","L2"],
                             matrix=[[lp,mutual],[mutual,ls]]))
    if mix in ("diode","two_diodes","recovery","mixed"):
        clamp("D1", "y", "0", recovery=mix in ("recovery","mixed"))
    if mix == "two_diodes":
        clamp("D2","0","y")
    # Change topology as well as values, while retaining a passive path at every port.
    if rng.random() < .40:
        resistance("Rside","y","z",rng.uniform(.7,1.5))
        capacitor("C2","z","0")
        resistance("Rz","z","0",rng.uniform(1.,3.))
    if rng.random() < .50:
        add("I","Ib","0","y",value=rng.uniform(-.12,.12)*v/r)
    if rng.random() < .35:
        gates["g2"] = [[rng.uniform(.18,.34), rng.uniform(.72,.9)]]
        resistance("Raux","y","aux",rng.uniform(.5,1.))
        add("SW","S2","aux","0",on=rng.uniform(.03,.22)*r,off=rng.uniform(8.,35.)*r,gate="g2")
    return dict(seed=seed, mix=mix, period=t, gates=gates, elements=elements)


def public_circuit(p, spec, steps=24):
    c = p.Circuit("seed " + str(spec["seed"]))
    for e in spec["elements"]:
        kind, name = e["kind"], e["name"]
        if kind == "K":
            c.K(name, e["members"], e["matrix"])
            continue
        ab = (name, e["a"], e["b"])
        if kind == "SW":
            c.SW(*ab, e["on"], math.inf if e["off"] is None else e["off"], e["gate"])
        elif kind == "D":
            c.D(*ab, e["vf"], e["on"], math.inf if e["off"] is None else e["off"], tau=e["tau"],
                q0=e.get("initial",0.))
        elif kind in ("C","L","CQ"):
            getattr(c,kind)(*ab, e["curve"] if kind == "CQ" else e["value"], e.get("initial",0.))
        else:
            getattr(c,kind)(*ab, e["value"])
    t = spec["period"]
    gates = {g: [(a*t,b*t) for a,b in intervals] for g,intervals in spec["gates"].items()}
    return p.Simulator(c, t, gates, steps=steps, tol_event=8e-15*t)


def commutation(seed):
    """A continuously conducting inductive port whose open-switch state needs a freewheel diode."""
    rng = random.Random(seed)
    t = rng.uniform(.1,.5)
    r = rng.uniform(.5,1.5)
    source = rng.uniform(2.,5.)
    duty = rng.uniform(.44,.64)
    sink = rng.uniform(.08,.13)*source
    strict = seed % 4 == 0
    on_resistance = rng.choice((0.,.08*r))
    elements = [
        element("V","Vs","p","0",value=source),
        element("SW","S","p","h",on=on_resistance,off=None if strict else rng.uniform(12.,45.)*r,gate="g"),
        element("D","D","0","h",vf=.025*source,on=rng.choice((0.,.06*r)),off=None,tau=None),
        element("L","L","h","x",value=r*t*rng.uniform(1.,2.),initial=.8*(duty*source-sink)/r),
        element("R","R","x","o",value=r),
        element("V","Vo","o","0",value=sink),
    ]
    return dict(seed=seed,mix="ideal-commutation" if strict else "finite-commutation",period=t,
                gates={"g":[[0.,duty]]},elements=elements)


def mesh(seed):
    """Random dissipative resistor graph with multiple storage coordinates and independent controls."""
    rng=random.Random(seed)
    t=rng.uniform(.3,1.2)
    v=rng.uniform(.7,2.2)
    nodes=[f"x{i}" for i in range(rng.randint(3,6))]
    elements=[element("V","V","p","0",value=v),element("V","N","n","0",value=-.6*v),
              element("R","Rp","h","n",value=rng.uniform(.7,1.5)),
              element("SW","S","p","h",on=rng.choice((0.,.07,.2)),off=None,gate="g")]
    coils=[]
    for i,n in enumerate(nodes):
        parent=rng.choice(["h",*nodes[:i]])
        elements.append(element("R",f"Rt{i}",parent,n,value=rng.uniform(.3,1.6)))
        elements.append(element("R",f"Rg{i}",n,"0",value=rng.uniform(.8,2.8)))
        typ=rng.choice(("C","C","CQ","L"))
        value=rng.uniform(.06,.28)*t
        if typ=="CQ":
            v1=rng.uniform(.04,.2)*v
            elements.append(element(typ,f"X{i}",n,"0",curve=[[0.,0.],[v1,value*v1],
                [v1+v,value*(v1+.6*v)]],initial=rng.uniform(-.03,.03)*v))
        else:
            elements.append(element(typ,f"X{i}",n,"0",value=value,initial=rng.uniform(-.03,.03)*v))
        if typ=="L":
            coils.append((f"X{i}",value))
    for i in range(rng.randint(1,3)):
        a,b=rng.sample(nodes,2)
        elements.append(element("R",f"Rm{i}",a,b,value=rng.uniform(.5,2.)))
    if len(coils)>=2:
        (n1,l1),(n2,l2)=rng.sample(coils,2)
        mutual=rng.uniform(-.5,.5)*math.sqrt(l1*l2)
        elements.append(dict(kind="K",name="K",members=[n1,n2],matrix=[[l1,mutual],[mutual,l2]]))
    for i in range(rng.randint(1,2)):
        a,b=rng.sample(nodes+["0"],2)
        k=f"d{i}"
        elements.append(element("D",f"D{i}",a,k,vf=.025*v,on=rng.choice((0.,.12)),
                                off=None if seed%2==0 else rng.uniform(45.,180.),
                                tau=rng.uniform(.025,.12)*t if seed%3==0 else None))
        elements.append(element("R",f"Rs{i}",k,b,value=rng.uniform(.4,1.)))
    switch_node=rng.choice(nodes)
    elements.append(element("SW","S2",switch_node,"aux",on=.09,off=25.,gate="g2"))
    elements.append(element("R","Raux","aux","p",value=rng.uniform(.4,1.)))
    elements.append(element("I","Ib","0",rng.choice(nodes),value=rng.uniform(-.12,.12)*v))
    rng.shuffle(elements)
    gates={"g":[[rng.uniform(.03,.15),rng.uniform(.45,.65)]],"g2":[[rng.uniform(.19,.32),rng.uniform(.7,.93)]]}
    return dict(seed=seed,mix="mesh"+str(len(nodes)),period=t,gates=gates,elements=elements)
