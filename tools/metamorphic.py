"""Check physical equivalences and solver invariants using only the candidate engine."""
import argparse
import copy
import csv
import math
import random
from pathlib import Path

from ._runtime import REPO as CLONE, TMP, environment, restrict_writes, select
from .diff.circuits import element, generate, public_circuit

TOL = 2e-11


def scaled(spec,z,t,v):
    """Resistance, time and voltage multipliers determine every device parameter."""
    s = copy.deepcopy(spec)
    s["period"] *= t
    for e in s["elements"]:
        k = e["kind"]
        if k == "K":
            e["matrix"] = [[x*z*t for x in row] for row in e["matrix"]]
            continue
        factors = dict(R=z,L=z*t,C=t/z,V=v,I=v/z)
        if k in factors:
            e["value"] *= factors[k]
        if k == "CQ":
            e["curve"] = [[vx*v,q*v*t/z] for vx,q in e["curve"]]
        if k in ("D","SW"):
            e["on"] *= z
            if e["off"] is not None:
                e["off"] *= z
        if k == "D":
            e["vf"] *= v
            if e.get("tau"):
                e["tau"] *= t
        if "initial" in e:
            e["initial"] *= v/z if k=="L" else (v*t/z if k=="D" else v)
    return s


def capture(r, signals, period, scales=(1.,1.,1.)):
    import numpy as np
    z,t,v = scales
    values = {}
    for name in signals:
        factor = v/z if name.endswith(".i") else (v*t/z if name.endswith(".q") else v)
        ts,y = r.samples(name)
        values[name+"/samples"] = y/factor
        values[name+"/integral"] = r.integral(name)/(t*factor)
        values[name+"/integral_sq"] = r.integral_sq(name)/(t*factor*factor)
        values[name+"/fourier"] = r.fourier(name,3)/factor
        values[name+"/start"] = r.value(name,"start")/factor
        values[name+"/end"] = r.value(name,"end")/factor
    seq, times = [],[]
    for e in r.events:
        time = (e["t"]-r.t0)/period
        if not 2e-13 < time < 1.-2e-13:
            continue
        times.append(time)
        seq.append((e["kind"],tuple(sorted(map(tuple,e["changes"]))),tuple(sorted(map(tuple,e["triggered"])))))
    values["event_times/T"] = np.array(times)
    values["sample_times/T"] = (ts-r.t0)/period
    return seq,values


def difference(label, baseline, candidate, strict=False):
    import numpy as np
    sequence = baseline[0] == candidate[0]
    worst,where,bit_misses = 0.,"",0
    for field,a in baseline[1].items():
        x,y = np.asarray(a),np.asarray(candidate[1][field])
        if x.shape != y.shape:
            worst,where = math.inf,field
            break
        same = x.dtype==y.dtype and x.tobytes()==y.tobytes()
        bit_misses += not same
        norm = max(1.,np.max(abs(x),initial=0.))
        error = float(np.max(abs(x-y),initial=0.)/norm)
        if not np.isfinite(y).all():
            error = math.inf
        if error > worst:
            worst,where = error,field
    ok = sequence and worst <= TOL and (not strict or not bit_misses)
    return dict(property=label,status="pass" if ok else "FAIL",contract="bitwise" if strict else "roundoff",
                sequence=int(sequence),fields=len(baseline[1]),bit_misses=bit_misses,worst=worst,where=where)


def transient(p,s,signals,shift=0,scales=(1.,1.,1.)):
    sim = public_circuit(p,s)
    t = s["period"]
    r = sim.transient((shift+1)*t,t0=shift*t,nsamp=16)
    return capture(r,signals,t,scales)


def generated(p,seed):
    s = generate(seed)
    sig = ["Vp.i","C1.v" if s["mix"]!="RL" else "L1.i"]
    base = transient(p,s,sig)
    for label,scale in [("power2-impedance",(4.,1.,1.)),("power2-time",(1.,2.,1.)),
                        ("power2-voltage",(1.,1.,.5)),("arbitrary-scales",(1.7,1.31,.81))]:
        yield difference(label,base,transient(p,scaled(s,*scale),sig,scales=scale))
    renamed = copy.deepcopy(s)
    nodes = sorted({e[k] for e in s["elements"] if e["kind"]!="K" for k in ("a","b") if e[k]!="0"})
    remap = {n:"node"+str(len(nodes)-i) for i,n in enumerate(nodes)}
    for e in renamed["elements"]:
        if e["kind"]!="K":
            e["a"],e["b"] = remap.get(e["a"],"0"),remap.get(e["b"],"0")
    yield difference("rename-nodes",base,transient(p,renamed,sig))
    ordered = copy.deepcopy(s)
    random.Random(901+seed).shuffle(ordered["elements"])
    yield difference("permute-elements",base,transient(p,ordered,sig))
    for kind in ("series","parallel","zero-voltage","zero-current"):
        changed = copy.deepcopy(s)
        e = next(x for x in changed["elements"] if x["name"]=="Rs")
        if kind=="series":
            b=e["b"]
            e["b"]="mid"
            e["value"]/=2.
            changed["elements"].append(element("R","Rs2","mid",b,value=e["value"]))
        elif kind=="parallel":
            e["value"]*=2.
            changed["elements"].append(dict(e,name="Rs2"))
        elif kind=="zero-voltage":
            b=e["b"]
            e["b"]="mid"
            changed["elements"].append(element("V","Vzero","mid",b,value=0.))
        else:
            changed["elements"].append(element("I","Izero","y","0",value=0.))
        yield difference(kind,base,transient(p,changed,sig))
    yield difference("integer-period-shift",base,transient(p,s,sig,shift=3))


def fixed(p):
    # A one-pole circuit has the identical modal matrix on a binary voltage rescaling.
    s = dict(seed=-1,period=1.,gates={},elements=[
        element("V","Vin","p","0",value=2.),element("R","R","p","a",value=2.),
        element("C","C","a","0",value=.25,initial=.125)])
    base = transient(p,s,["C.v","R.i"])
    yield difference("repeat-identical",base,transient(p,s,["C.v","R.i"]),True)
    factor=(1.,1.,4.)
    yield difference("binary-driven-RC",base,transient(p,scaled(s,*factor),["C.v","R.i"],scales=factor),True)
    for kind in ("C","L"):
        original=copy.deepcopy(s)
        original["elements"][-1]=element(kind,"X","a","0",value=.25,initial=.125)
        signals=["v(a)","R.i"]
        uncut=transient(p,original,signals)
        for form in ("series","parallel"):
            split=copy.deepcopy(original)
            first=split["elements"][-1]
            first["value"] *= 2. if (kind=="C") == (form=="series") else .5
            if (kind=="C") == (form=="series"):
                first["initial"] *= .5
            second=dict(first,name="X2")
            if form=="series":
                first["b"]=second["a"]="mid"
            split["elements"].append(second)
            yield difference(kind+"-"+form,uncut,transient(p,split,signals))

    def bridge():
        c=p.Circuit("symmetric four-switch bridge")
        c.V("Vin","p","0",2.)
        for name,a,b,g in (("S1","p","a","g1"),("S2","a","0","g2"),
                           ("S3","p","b","g2"),("S4","b","0","g1")):
            c.SW(name,a,b,.5,50.,g)
        c.C("C","a","b",.4)
        c.R("R","a","b",2.)
        return p.Simulator(c,1.,p.halfbridge(1.,dead=.02),steps=32,tol_event=1e-14)
    sim=bridge()
    full = capture(sim.steady_state(nsamp=24,tol=2e-13),["C.v","Vin.i"],1.)
    sim=bridge()
    sim.set_symmetry(pairs=[("S1","S3"),("S2","S4")],nodes=[("a","b")])
    reduced=sim.steady_state(symmetry=True,nsamp=24,tol=2e-13)
    yield difference("half-wave-versus-full",full,capture(reduced,["C.v","Vin.i"],1.))
    sim=bridge()
    via=p.continuation(sim,"R",2.,start=1.,steps=3,nsamp=24,tol=2e-13)
    yield difference("continuation-versus-cold",full,capture(via,["C.v","Vin.i"],1.))
    sim=bridge()
    x=None
    for k in range(80):
        nxt=sim.transient(1.,x0=x,record=False)["x"]
        if x is not None and max(abs(nxt-x))<2e-14:
            break
        x=nxt
    else:
        raise ValueError("physical settling did not converge")
    physical=sim.transient(1.,x0=nxt,nsamp=24)
    yield difference("settling-versus-cold",full,capture(physical,["C.v","Vin.i"],1.))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--count",type=int,default=18)
    ap.add_argument("--out",type=Path,default=CLONE/"out/metamorphic.csv")
    args=ap.parse_args()
    code=select("tools.metamorphic",args.engine)
    if code is not None:
        return code
    environment(TMP)
    restrict_writes(CLONE)
    rows=[]
    import pwlsim as p
    rows.extend(dict(seed="fixed",**row) for row in fixed(p))
    for seed in range(args.start,args.start+args.count):
        rows.extend(dict(seed=seed,**row) for row in generated(p,seed))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bad=[r for r in rows if r["status"]!="pass"]
    print(f"{len(rows)-len(bad)}/{len(rows)} metamorphic checks passed")
    for r in bad[:10]:
        print(r)
    return int(bool(bad))


if __name__=="__main__":
    raise SystemExit(main())
