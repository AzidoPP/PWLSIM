"""Coincident events, grazing, ideal constraints and impulse accounting."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("events"))

import math
from functools import partial

import numpy as np
import pwlsim as P

from pwlx.analytic.checks import Case
from pwlx.analytic.oscillators import shunt_relay
from pwlx.analytic.reference import bisect_zero


def simultaneous(check):
    c = P.Circuit()
    c.V("E", "p", "0", 5.)
    for name, n1, n2 in (("Ah", "p", "a"), ("Al", "a", "0"), ("Bh", "p", "b"), ("Bl", "b", "0")):
        c.SW(name, n1, n2, 0., np.inf, gate=name)
    c.R("load", "a", "b", 2.)
    res = P.Simulator(c, 1., P.fullbridge(1., names=("Ah", "Al", "Bh", "Bl"))).transient(1., nsamp=17)
    events = res.event_table(kinds=["gate"])
    check("one interior clock edge", len(events), 1)
    for t, _, changes, values in events:
        check("bridge reversal time", t, 0.5)
        switched = sorted(name for name, _, _ in changes if name in values)
        check("four simultaneous pole changes", int(switched == ["Ah", "Al", "Bh", "Bl"]), 1)
    check("load mean voltage", res.avg("load.v"), 0., scale=5.)
    check("load heating", res.power("load"), 25./2)


def edge_coincidence(offset, check):
    c = P.Circuit()
    edge = 0.5 + offset
    c.V("E", "p", "0", 3.)
    c.V("bias", "b", "0", 1.)
    c.L("L", "s", "b", 1., i0=0.5)
    c.SW("Q", "p", "s", 0., np.inf, gate="g")
    c.D("D", "0", "s", 0., 0., 100.)
    res = P.Simulator(c, 1., {"g": [(edge, 1.)]}, steps=16).transient(0.8, nsamp=71)
    stop = min(edge, 0.5)
    off_events = [e for e in res.switching("D") if e["new"] == 0]
    check("diode releases once", len(off_events), 1)
    if off_events:
        check("turn-off time", off_events[0]["t"], stop)
    check("conduction duration", res.split("D")["on"]["t"], stop)
    t, i = res.wave("L.i")
    idle = max(0., edge-0.5)
    i_edge = 0.5-edge if edge <= 0.5 else 0.01*math.expm1(-100*idle)
    ref = np.where(t <= stop, 0.5-t, 0.01*np.expm1(-100*np.maximum(t-0.5, 0)))
    ref = np.where(t > edge, i_edge+2*(t-edge), ref)
    check("winding current", i, ref)


def grazing(bias, diode, check):
    c = P.Circuit()
    c.I("J", "0", "x", bias)
    c.C("C", "x", "0", 1.)
    c.L("L", "x", "y" if diode else "0", 1., i0=bias+1)
    if diode:
        c.D("D", "y", "0", 0., 0., 100.)
    else:
        c.V("E", "p", "0", 1.)
        c.SW("S", "p", "r", 0., np.inf, gate="g")
        c.R("R", "r", "0", 1.)
    span = 6.13
    sim = P.Simulator(c, span, None if diode else {"g": 0}, steps=5)
    if not diode:
        sim.add_trigger("fall", "L.i", "g", 1, direction=-1)
    res = sim.transient(span, nsamp=31)
    events = res.switching("D" if diode else "S")
    crosses = bias < 1
    check("zero crossing count", len(events), int(crosses), scale=1)
    if crosses and events:
        check("first crossing time", events[0]["t"], math.acos(-bias))
    t, i = res.wave("L.i")
    check("current near tangency", i, bias+np.cos(t))


def sliding(check):
    sim = shunt_relay(2., 2.)
    sim.max_events_period = 32
    res = sim.transient(1., nsamp=67)               # a Filippov sliding segment holds v at the threshold
    check("sliding segment", sum(1 for e in res.events if e.get("kind") == "sliding"), 1, scale=1)
    t, v = res.wave("C.v")
    check("sliding voltage", v, np.minimum(1.8+t, 2.))


def density_guard(check):
    sim = shunt_relay(1.99, 2.01, initial=1.98)
    sim.max_events_period = 12
    full_period = 0.02 + math.log(1.01/0.99)
    expected_min = 2 * math.floor((1-0.03)/full_period)
    try:
        sim.transient(1., nsamp=23)
    except P.EventDensityError as exc:
        check("configured limit", exc.limit, 12)
        check("events above limit", int(exc.limit < exc.events <= expected_min+2), 1)
        return
    check("event-density exception", 0, 1)


def sharing(mode, check):
    ca, cb, va, vb = 0.2, 0.3, 3., -1.
    start = 0.25 if mode != "initial" else 0.
    resistance = 0.17 if mode == "resistive" else 0.
    c = P.Circuit()
    c.C("A", "a", "0", ca, v0=va)
    c.C("B", "b", "0", cb, v0=vb)
    c.SW("S", "a", "b", resistance, np.inf, gate="g")
    gates = {"g": [(start, 1.)]} if start else {"g": 1}
    common = (ca*va+cb*vb)/(ca+cb)
    reduced = ca*cb/(ca+cb)
    loss = reduced*(va-vb)**2/2
    sim = P.Simulator(c, 1., gates, steps=24)
    try:
        res = sim.transient(0.75, nsamp=73)
    except P.SingularConfigError as exc:
        if mode != "scheduled" or "capacitor-loop" not in str(exc):
            raise
        import re
        match = re.search(r"jump energy ([\d.eE+-]+) J",str(exc))
        if not match:
            raise
        check("diagnosed physical impulse energy",float(match[1]),loss)
        before = sim.transient(start)
        check("pre-contact differential voltage",before.value("A.v","end")-before.value("B.v","end"),va-vb)
        return
    if resistance:
        t, a = res.wave("A.v")
        decay = np.exp(-np.maximum(t-start, 0.)/(resistance*reduced))
        check("finite-R upper waveform", a, common + cb/(ca+cb)*(va-vb)*decay)
        check("finite-R lower waveform", res.wave("B.v")[1], common - ca/(ca+cb)*(va-vb)*decay)
        check("Joule loss", res.energy("S"), loss*(1-decay[-1]**2))
    else:
        check("common voltage A", res.value("A.v", "end"), common)
        check("common voltage B", res.value("B.v", "end"), common)
        totals = [row[-1] for row in res.info["start_jump_energy"]]
        check("booked impulse energy", sum(totals), loss)
    check("total charge", ca*res.value("A.v", "end")+cb*res.value("B.v", "end"), ca*va+cb*vb)


def cutset(ia, ib, check):
    la, lb, resistance = 0.4, 0.7, 0.8
    c = P.Circuit()
    c.L("A", "0", "x", la, i0=ia)
    c.L("B", "x", "r", lb, i0=ib)
    c.R("R", "r", "0", resistance)
    res = P.Simulator(c, 1., steps=22).transient(1., nsamp=53)
    common = (la*ia+lb*ib)/(la+lb)
    t, actual = res.wave("A.i")
    trace = common*np.exp(-resistance*t/(la+lb))
    check("projected series current A", actual, trace)
    check("projected series current B", res.wave("B.i")[1], trace)
    loss = la*lb*(ia-ib)**2/(2*(la+lb))
    check("booked flux jump", sum(row[-1] for row in res.info["start_jump_energy"]), loss)


def transformer(turns, check):
    voltage, loads = 4., (2.5, 7.)
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    c.XF("X", [("p", "0", 1.), ("a", "0", turns[0]), ("b", "0", turns[1])])
    c.R("Ra", "a", "0", loads[0])
    c.R("Rb", "b", "0", loads[1])
    res = P.Simulator(c, 1.).transient(1., nsamp=5)
    primary = 0.
    for j, (ratio, r) in enumerate(zip(turns, loads), start=1):
        check(f"winding {j} voltage", res.avg(f"X.w{j}.v"), ratio*voltage)
        check(f"winding {j} current", res.avg(f"X.w{j}.i"), -ratio*voltage/r)
        primary += ratio**2*voltage/r
    check("primary ampere-turns", res.avg("X.w0.i"), primary)
    check("transformer power", res.power("X"), 0., scale=voltage*primary)


def floating(check):
    c = P.Circuit()
    c.V("E", "p", "0", 3.)
    c.R("R", "p", "0", 2.)
    c.C("Cf", "fa", "fb", 0.2, v0=1.)
    c.R("Rf", "fa", "fb", 0.7)
    try:
        P.Simulator(c, 1.).transient(1.)
    except P.SingularConfigError as exc:
        check("diagnosed common-mode nullspace", int("floating" in str(exc).lower()), 1)
        return
    check("floating island singularity", 0, 1)


def charge_table(sign, check):
    volts = np.array([-2., -0.5, 0., 0.75, 2.0])
    charges = np.array([-0.6, -0.2, 0., 0.15, 0.52])
    initial, last = ((-0.4, 0.4) if sign > 0 else (0.4, -0.4))
    drive = sign*0.7
    span = (last-initial)/drive
    c = P.Circuit()
    c.I("J", "0", "x", drive)
    c.CQ("C", "x", "0", list(zip(volts, charges)), v0=np.interp(initial, charges, volts))
    res = P.Simulator(c, span, steps=9).transient(span, nsamp=47)
    t, wave = res.wave("C.v")
    check("inverse q-v characteristic", wave, np.interp(initial+drive*t, charges, volts))
    times = [row[0] for row in res.event_table() if any(name == "C" for name, _, _ in row[2])]
    knots = charges[1:-1] if sign > 0 else charges[1:-1][::-1]
    check("breakpoint times", times, (knots-initial)/drive)
    qs = np.r_[initial, knots, last]
    vs = np.interp(qs, charges, volts)
    work = np.sum(np.diff(qs)*(vs[:-1]+vs[1:])/2)
    check("trapezoidal energy in charge space", res.energy("C"), work)


def recovery(check):
    tau, resistance, forward, reverse, drop = 0.06, 2., 3., 1., 0.25
    rd = 0.1
    pos, neg = (forward-drop)/(resistance+rd), (reverse+drop)/(resistance+rd)
    c = P.Circuit()
    c.V("E", "p", "0", forward)
    c.V("N", "0", "m", reverse)
    c.SW("H", "p", "s", 0, np.inf, gate="g1")
    c.SW("B", "m", "s", 0, np.inf, gate="g2")
    c.R("R", "s", "d", resistance)
    c.D("D", "d", "0", drop, rd, 100., tau=tau, q0=tau*pos)
    edge = 0.25
    res = P.Simulator(c, 1., P.pwm(1., edge), steps=32).transient(0.8, nsamp=63)
    width = tau*math.log1p(pos/neg)
    end = [event for event in res.switching("D") if event["new"] == 0]
    check("one stored-charge turn-off", len(end), 1)
    if end:
        check("recovery time from edge", end[0]["t"]-edge, width)
        check("booked recovery charge", end[0]["Qrr"], neg*width)
        check("booked recovery duration", end[0]["t_rr"], width)
    t, q = res.wave("D.q")
    after = tau*((pos+neg)*np.exp(-np.maximum(t-edge, 0)/tau)-neg)
    check("stored charge law", q, np.where(t < edge, tau*pos, np.maximum(after, 0)))


def continuous_recovery(prefill, check):
    tau, current, inductance, reverse, drop, edge = 0.055,0.8,0.3,1.2,0.24,0.15
    slope = (reverse+drop)/inductance
    c = P.Circuit()
    c.V("F","p","0",drop)
    c.V("N","0","n",reverse)
    c.SW("P","p","s",0.,np.inf,gate="g1")
    c.SW("B","n","s",0.,np.inf,gate="g2")
    c.L("L","s","x",inductance,i0=current)
    c.D("D","x","0",drop,0.,60.,tau=tau,q0=prefill*tau*current)
    sim = P.Simulator(c,1.,P.pwm(1.,edge),steps=37)
    res = sim.transient(0.7,nsamp=113)
    q0 = tau*current*(1+(prefill-1)*math.exp(-edge/tau))
    def charge(dt):
        return (tau*(current-slope*dt+slope*tau) +
                (q0-tau*(current+slope*tau))*np.exp(-dt/tau))
    zero = current/slope
    release = bisect_zero(charge,zero,zero+2*tau)
    irr = slope*(release-zero)
    end = [e for e in res.switching("D") if e["new"] == 0][0]
    check("zero stored charge time",end["t"],edge+release)
    check("continuous reverse time",end["t_rr"],release-zero)
    check("triangular reverse charge",end["Qrr"],irr*(release-zero)/2)
    t,q = res.wave("D.q")
    prior = tau*current*(1+(prefill-1)*np.exp(-t/tau))
    check("full charge trajectory",q,np.where(t<edge,prior,np.maximum(0.,charge(np.maximum(t-edge,0.)))))


def simultaneous_triggers(separation,check):
    c = P.Circuit()
    c.V("E","p","0",2.)
    for tag in ("a","b"):
        c.R("R"+tag,"p",tag,1.)
        c.C("C"+tag,tag,"0",0.25)
        c.SW("Q"+tag,"p","y"+tag,0.,np.inf,gate=tag)
        c.R("load"+tag,"y"+tag,"0",2.)
    sim = P.Simulator(c,1.,{"a":0,"b":0},steps=19)
    cut = 0.31
    expected = [cut,cut+separation]
    for tag,time in zip(("a","b"),expected):
        level = -2*math.expm1(-time/0.25)
        sim.add_trigger(tag,"C"+tag+".v",tag,1,direction=1,const=-level)
    res = sim.transient(0.7,nsamp=41)
    times = []
    for tag,time in zip(("a","b"),expected):
        changes = res.switching("Q"+tag)
        check("one threshold action "+tag,len(changes),1)
        if changes:
            times.append(changes[0]["t"])
            check("threshold time "+tag,changes[0]["t"],time)
            check("resistive output energy "+tag,res.energy("load"+tag),2*(0.7-time))
    if len(times)==2:
        check("signed separation",times[1]-times[0],separation,scale=1.)
        # Two guard hits may be grouped inside the coincidence tolerance in volts.
        guard_distance = 2*math.exp(-cut/.25)*(-math.expm1(-separation/.25))
        level_at_cut = -2*math.expm1(-cut/.25)
        coincidence_band = 1e-9*(2*level_at_cut+guard_distance) + 10*1e-12*2
        if guard_distance > coincidence_band:
            check("distinct threshold order",int(times[1] > times[0]),1)


def threshold_sharing(source,check):
    ca,cb,va,vb,drop = 0.22,0.31,2.7,-0.4,0.35
    c = P.Circuit()
    if source:
        c.V("A","a","0",va)
        equivalent = cb
    else:
        c.C("A","a","0",ca,v0=va)
        equivalent = ca*cb/(ca+cb)
    c.C("B","b","0",cb,v0=vb)
    c.D("D","a","b",drop,0.,np.inf)
    res = P.Simulator(c,1.,steps=9).transient(0.25,nsamp=17)
    charge = equivalent*(va-vb-drop)
    check("post-impulse B voltage",res.value("B.v"),vb+charge/cb)
    check("post-impulse A voltage",res.value("A.v"),va if source else va-charge/ca)
    info = res.info["start_jump_energy"]
    for index,ref,name in ((1,charge**2/(2*equivalent),"resistive"),(2,drop*charge,"threshold"),
                           (3,charge**2/(2*equivalent)+drop*charge,"total")):
        check("booked "+name+" impulse loss",sum(item[index] for item in info),ref)


def coupled_cutset(k,check):
    la,lb,r = 0.4,0.75,0.8
    mutual = k*math.sqrt(la*lb)
    ia,ib = 1.2,-0.45
    c = P.Circuit()
    c.L("A","0","x",la,i0=ia)
    c.L("B","x","r",lb,i0=ib)
    c.K("M",["A","B"],[[la,mutual],[mutual,lb]])
    c.R("R","r","0",r)
    res = P.Simulator(c,1.,steps=21).transient(1.,nsamp=43)
    total = la+lb+2*mutual
    final = ((la+mutual)*ia+(lb+mutual)*ib)/total
    t,trace = res.wave("A.i")
    check("coupled flux projection",trace,final*np.exp(-r*t/total))
    check("common secondary current",res.wave("B.i")[1],final*np.exp(-r*t/total))
    work = 0.5*(la*lb-mutual**2)/total*(ia-ib)**2
    check("mutual-metric impulse energy",sum(x[-1] for x in res.info["start_jump_energy"]),work)


def three_capacitors(check):
    values,initial = np.array([0.13,0.27,0.41]), np.array([2.3,-0.8,1.7])
    c = P.Circuit()
    for j,(cap,v) in enumerate(zip(values,initial)):
        c.C(f"C{j}",f"x{j}","0",cap,v0=v)
    c.SW("A","x0","x1",0.,np.inf,gate="g")
    c.SW("B","x1","x2",0.,np.inf,gate="g")
    res = P.Simulator(c,1.,{"g":1},steps=8).transient(0.5,nsamp=9)
    v = values@initial/sum(values)
    check("all connected plate voltages",[res.value(f"C{j}.v") for j in range(3)],np.full(3,v))
    loss = values@(initial-v)**2/2
    check("sum of two simultaneous impulse losses",sum(x[-1] for x in res.info["start_jump_energy"]),loss)


def zero_voltage_closure(bits,check):
    ca,cb,ia,ib,edge = 0.25,0.5,0.5,0.25,0.5
    gap = 0. if bits is None else 2.**(-bits)
    va,vb = gap,0.75
    c = P.Circuit()
    c.I("Ia","0","a",ia)
    c.I("Ib","0","b",ib)
    c.C("A","a","0",ca,v0=va)
    c.C("B","b","0",cb,v0=vb)
    c.SW("S","a","b",0.,np.inf,gate="g")
    res = P.Simulator(c,1.,{"g":[(edge,1.)]},steps=16).transient(0.9,nsamp=71)
    common = (ca*(va+ia*edge/ca)+cb*(vb+ib*edge/cb))/(ca+cb)
    slope = (ia+ib)/(ca+cb)
    for name,v0,rate in (("A",va,ia/ca),("B",vb,ib/cb)):
        t,v = res.samples(name+".v")
        check(name+" at equalization",v,np.where(t<edge,v0+rate*t,common+slope*(t-edge)))
    charge = ca*cb/(ca+cb)*gap
    energy = 0.5*charge*gap
    booked = res.energy("S")+sum(row[-1] for row in res.info["start_jump_energy"])
    # A sub-band midrun projection permits either zero booked impulse or its physical energy.
    # Preserve the physical energy difference and check it on the stored-energy scale.
    check("closure energy on stored-energy scale",booked,energy,scale=(ca+cb)*common**2/2)
    check("charge after scheduled contact",(ca+cb)*res.value("A.v","end"),
          ca*va+cb*vb+(ia+ib)*.9)
    check("regular switch current",res.value("S.i","end"),ia-ca*slope)


def opened_winding(admissible,check):
    edge = 0.5 if admissible else 0.4
    c = P.Circuit()
    c.V("E","0","n",1.)
    c.SW("S","n","a",0.,np.inf,gate="g")
    c.L("L","a","0",1.,i0=0.5)
    sim = P.Simulator(c,1.,{"g":[(0.,edge)]},steps=20)
    pre = sim.transient(edge,nsamp=21)
    check("winding current before opening",pre.value("L.i","end"),0.5-edge,scale=0.5)
    if not admissible:
        try:
            sim.transient(0.8,nsamp=31)
        except P.SingularConfigError as exc:
            check("true interrupted-current diagnosis",int("cut-set" in str(exc)),1)
            return
        check("true interrupted-current diagnosis",0,1)
        return
    res = sim.transient(0.8,nsamp=51)
    t,i = res.wave("L.i")
    check("flux-continuous opening",i,np.maximum(0.,0.5-t))
    check("initial energy returned to source",res.energy("E"),0.5*0.5**2)


def ideal_freewheel(gated,reduce,check):
    c = P.Circuit()
    c.L("L","x","0",1.,i0=0.5)
    c.D("D","0","x",0.,0.,np.inf)
    gates = None
    if gated:
        c.V("E","p","0",1.)
        c.SW("Q","p","x",0.,np.inf,gate="g")
        gates = {"g":[(0.,0.5)]}
    res = P.Simulator(c,1.,gates,reduce=reduce).transient(0.6)
    t,i = res.wave("L.i")
    ref = 0.5+np.minimum(t,0.5) if gated else np.full_like(t,0.5)
    check("physically continuous winding current",i,ref)
    check("feasible start has zero impulse",sum(x[-1] for x in res.info["start_jump_energy"]),0.,scale=0.125)
    check("retained magnetic energy",res.stored_energy(),ref[-1]**2/2)
    check("freewheel diode carries the magnetic current",res.value("D.i","end"),ref[-1])


def cases():
    yield Case("simultaneous-full-bridge", "four simultaneous commutations, dissipated power E²/R", simultaneous)
    for tag, offset in (("early", -1e-4), ("coincident", 0.), ("late", 1e-4)):
        yield Case("diode-gate-"+tag, "linear current zero at 0.5 s and independently scheduled gate",
                   partial(edge_coincidence, offset), 1e-9)
    for tag, bias, diode in (("diode-touch", 1., True), ("trigger-touch", 1., False),
                             ("near-miss", 1.00002, False), ("shallow-crossing", 0.99998, False)):
        yield Case("grazing-"+tag, "i(t)=b+cos(t), sign and zero multiplicity", partial(grazing, bias, diode), 1e-9)
    yield Case("zero-hysteresis-sliding", "opposed vector fields at v=2: a Filippov sliding segment, v = min(1.8 + t, 2)", sliding)
    yield Case("finite-hysteresis-event-density", "Tosc=CΔv+RC log[(Vhi−1)/(Vlo−1)]", density_guard)
    for mode in ("initial", "scheduled", "resistive"):
        yield Case("capacitor-sharing-"+mode, "charge conservation and lost energy Ceq(ΔV)²/2",
                   partial(sharing, mode), 1e-10)
    for tag, currents in (("same-direction", (1., 2.)), ("opposed", (1.2, -0.5))):
        yield Case("inductor-cutset-"+tag, "common current ΣLi/ΣL and lost energy Leq(Δi)²/2",
                   partial(cutset, *currents))
    for tag, turns in (("unequal", (0.4, 3.)), ("reversed", (-0.75, 1.2))):
        yield Case("transformer-"+tag, "vⱼ=Nⱼ vp/Np, ΣNⱼiⱼ=0", partial(transformer, turns))
    yield Case("floating-rc-island", "common-mode translation gives a null vector and singular diagnosis", floating)
    for sign, tag in ((1, "up"), (-1, "down")):
        yield Case("charge-table-"+tag, "q=q₀+It, v=q⁻¹(q), W=∫v dq", partial(charge_table, sign), 1e-9)
    yield Case("diode-rectangular-recovery", "trr=τ log(1+IF/IR), Qrr=IR trr", recovery, 1e-9)
    for prefill in (1.,0.3):
        yield Case(f"diode-ramp-recovery-fill-{prefill:g}","q follows a ramp-driven first-order ODE, Qrr=a trr²/2",
                   partial(continuous_recovery,prefill),1e-9)
    for tag,delta in (("simultaneous",0.),("separated",2e-7),("near",2e-11)):
        yield Case("paired-thresholds-"+tag,"two independent RC threshold times from logarithms",
                   partial(simultaneous_triggers,delta),1e-9)
    for source in (False,True):
        yield Case("diode-jump-"+("source" if source else "capacitors"),"Q=Ceq(ΔV−Vf), W=Q²/(2Ceq)+Vf Q",
                   partial(threshold_sharing,source),1e-10)
    for k in (0.72,-0.83):
        yield Case(f"coupled-cutset-k{k:g}","conserved total linkage and lost energy det(L)(Δi)²/(2Lseries)",
                   partial(coupled_cutset,k),1e-10)
    yield Case("three-capacitor-jump","common weighted voltage and ΣCⱼ(vⱼ−vfinal)²/2",three_capacitors)
    for tag,bits in (("equal",None),("near-2pow24",24),("near-2pow36",36)):
        yield Case("gate-capacitor-contact-"+tag,"two independently charged capacitors meet at the clock, Wjump=Ceq ΔV²/2",
                   partial(zero_voltage_closure,bits),1e-9)
    for allowed in (False,True):
        yield Case("open-winding-"+("at-zero" if allowed else "nonzero"),"i=0.5−t at the opening, zero current permits flux continuity",
                   partial(opened_winding,allowed),1e-9)
    for gated in (False,True):
        for reduce in (True,False):
            tag = ("clocked" if gated else "two-element")+("-reduced" if reduce else "-unreduced")
            yield Case("ideal-freewheel-"+tag,"vL=0 on the ideal return path, winding current and Li²/2 persist",
                       partial(ideal_freewheel,gated,reduce),1e-10)
