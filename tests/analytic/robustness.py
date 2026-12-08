"""Dimensional scaling, ordering invariance and long clocked settling runs."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("robustness"))

import math
from decimal import Decimal,localcontext
from functools import partial

import numpy as np
import pwlsim as P
from scipy.optimize import root

from pwlx.analytic.checks import Case
from pwlx.analytic import transfer_stage
from pwlx.analytic.converters import OperatingPoint, ccm_intervals, ccm_simulator
from pwlx.analytic.discontinuous import discontinuous_orbit
from pwlx.analytic.filtered_dcm import filtered_orbit, transfer_orbit, transfer_stages
from pwlx.analytic.rectification import multiplier, packet_levels
from pwlx.analytic.oscillators import shunt_relay
from pwlx.analytic.nonlinear_storage import charge_energy, discharge_arcs, storage_wave
from pwlx.analytic.reference import affine_map, fixed_point, interval_moments, modal_moments, real_pole_moments, scalar_response
from pwlx.analytic.validation_quadrature import pade_map, quadrature_moments


def scaled_rlc(vscale, zscale, tscale, check):
    r, inductance, cap, drive, v0, i0, span = 1.25, 0.36, 0.18, 2.8, -0.42, 0.26, 1.13
    c = P.Circuit()
    c.V("E", "p", "0", drive*vscale)
    c.R("R", "p", "a", r*zscale)
    c.L("L", "a", "o", inductance*zscale*tscale, i0=i0*vscale/zscale)
    c.C("C", "o", "0", cap*tscale/zscale, v0=v0*vscale)
    res = P.Simulator(c, span*tscale, steps=19).transient(span*tscale, nsamp=59)
    t, v = res.wave("C.v")
    vc, dv = scalar_response(r/(2*inductance), 1/(inductance*cap), v0-drive, i0/cap, t/tscale)
    vc += drive
    current = cap*dv
    check("normalized capacitor voltage", v/vscale, vc)
    check("normalized winding current", res.wave("L.i")[1]/(vscale/zscale), current)
    source_work = drive*cap*(vc[-1]-v0)
    delta = (cap*(vc[-1]**2-v0**2)+inductance*(current[-1]**2-i0**2))/2
    check("normalized energy dissipation", res.energy("R")/(vscale**2*tscale/zscale), source_work-delta)


def ladder_order(order):
    """Return recorded named tap voltages plus the sinusoidal modal reference."""
    n, tau, drive, span = 7, 0.13, 2.3, 0.47
    labels = ([f"n{j:02d}" for j in range(n)] if order in ("natural","elements")
              else [f"k{(13-3*j)%17:02d}" for j in range(n)])
    entries = [("V", ("exc", "in", "0", drive))]
    initial = 0.3*np.cos(np.arange(n))
    for j in range(n):
        entries.append(("R", (f"R{j}", "in" if j == 0 else labels[j-1], labels[j], 1.3)))
        entries.append(("C", (f"C{j}", labels[j], "0", 0.1, initial[j])))
    if order in ("both","elements"):
        entries = entries[::-1]
    c = P.Circuit()
    for kind, args in entries:
        getattr(c, kind)(*args)
    res = P.Simulator(c, span, steps=27).transient(span, nsamp=61)
    t = res.samples("C0.v")[0]
    angle = (2*np.arange(n)+1)*np.pi/(2*n+1)
    modes = np.sin(np.arange(1,n+1)[:,None]*angle)
    amplitudes = 4/(2*n+1)*modes.T@(initial-drive)
    reference = drive + modes@(amplitudes[:,None]*np.exp(-4*np.sin(angle[:,None]/2)**2*t/tau))
    actual = np.array([res.samples(f"C{j}.v")[1] for j in range(n)])
    return actual, reference


def permutation(order, check):
    original, ref = ladder_order("natural")
    permuted, _ = ladder_order(order)
    check("independent modal trace", original, ref)
    check("reordered modal trace", permuted, ref)
    check("change on renumbering", permuted, original)


def settling(periods, switched, tau, check):
    c = P.Circuit()
    c.V("E", "p", "0", 2.)
    gates = None
    if switched:
        c.SW("high", "p", "s", 0., np.inf, gate="g")
        c.SW("low", "0", "s", np.inf, 0., gate="g")
        gates = {"g": [(0., 0.5)]}
    c.R("R", "s" if switched else "p", "o", 1.)
    c.C("C", "o", "0", tau, v0=-0.3)
    sim = P.Simulator(c, 1., gates, steps=2)
    result = sim.transient(float(periods), record=False)
    a = math.exp(-0.5/tau)
    fixed = 2*a/(1+a) if switched else 2.
    exact = -0.3 + (fixed+0.3)*(-math.expm1(-periods/tau))
    check("actual propagated ending voltage", result["x"][0], exact)


def tangent_trials(clearance, *, steps_list=(7,29,53), span=5.98):
    """Use axis initial conditions so the oscillation amplitude is exactly one in binary64."""
    bias = 1.+clearance
    trials = []
    for offset,derivative in ((1.,0.),(0.,-1.),(0.,1.)):
        phase = math.atan2(-derivative,offset)
        for steps in steps_list:
            c = P.Circuit()
            c.I("J","0","x",bias)
            c.C("C","x","0",1.,v0=derivative)
            c.L("L","x","0",1.,i0=bias+offset)
            c.V("E","p","0",1.)
            c.SW("S","p","r",0.,np.inf,gate="g")
            c.R("R","r","0",1.)
            sim = P.Simulator(c,span,{"g":0}) if steps is None else P.Simulator(c,span,{"g":0},steps=steps)
            sim.add_trigger("fall","L.i","g",1,direction=-1)
            res = sim.transient(span) if steps is None else sim.transient(span,nsamp=19)
            predictions = [math.acos(-bias)-phase] if bias < 1 else []
            trials.append(([e["t"] for e in res.switching("S")],predictions))
    return trials


def tangent_resolution(clearance,check):
    trials = tangent_trials(clearance)
    counts = [len(measured) for measured,_ in trials]
    expected = [len(roots) for _,roots in trials]
    check("root counts over phases and grids",counts,expected,scale=1.)
    for j,(actual,roots) in enumerate(trials):
        if roots and len(actual)==1:
            bias = 1.+clearance
            slope = math.sqrt((1-bias)*(1+bias))
            # The engine places the root where its computed guard L.i - bias crosses zero, so the exact guard there is
            # the rounding error of the computed state.  Each exact step z <- z + E z of the rotation (|z| <= 2,
            # |Phi| = 1, errors neither grow nor decay) rounds the current by about one ulp; over the K grid steps to
            # the root these accumulate like a random walk: 8 eps (the two-term guard itself) + 2 eps sqrt(K).
            # Measured on 75 grids (steps 7..79, three phases): at most 10 eps at K = 57 (OpenBLAS and inline
            # kernels, and the Python engine alike); the fixed 8 eps used before sat exactly on grid 8's value.
            time_resolution = 1e-12
            steps = (7,29,53)[j % 3]
            K = actual[0]/(5.98/steps)
            residual_floor = (8+2*math.sqrt(K))*np.finfo(float).eps + slope*time_resolution
            angle = math.acos(-bias) + (actual[0]-roots[0])
            check(f"guard residual on grid {j}",bias+math.cos(angle),0.,scale=1.)
            check(f"falling root within guard roundoff on grid {j}",
                  int(math.sin(angle)>0 and abs(bias+math.cos(angle))<=residual_floor),1)
            check(f"first crossing on grid {j}",actual[0],roots[0],scale=2*math.pi,
                  atol_floor=residual_floor/slope)


def default_tangent(span,check):
    trials = tangent_trials(0.,steps_list=(None,),span=span)
    check("default-resolution tangent event counts",[len(events) for events,_ in trials],[0,0,0],scale=1.)


def gauge_offset(common,check):
    c = P.Circuit()
    c.V("reference","local","0",common)
    c.V("drive","p","local",1.75)
    c.R("R","p","x",2.)
    c.C("C","x","local",0.19,v0=-0.35)
    span,tau = 0.9,0.38
    result = P.Simulator(c,span,steps=29).transient(span,nsamp=53)
    t,relative = result.wave("C.v")
    target = 1.75-2.10*np.exp(-t/tau)
    check("branch differential under gauge shift",relative,target)
    check("named-node difference under gauge shift",result.wave("v(x) - v(local)")[1],target)
    check("differential branch current",result.wave("R.i")[1],1.05*np.exp(-t/tau))
    check("gauge-independent heat",result.energy("R"),2*1.05**2*(-tau/2*math.expm1(-2*span/tau)))
    check("zero reference-source current",result.rms("reference.i"),0.,scale=1.05)


def decade_sweep(axis,switched,check):
    """Every integer decade with the same dimensionless physical solution."""
    for exponent in range(-6,7):
        factors = [1.,1.,1.]
        factors[axis] = 10.**exponent
        def observe(name,actual,reference,scale=None):
            check(f"10^{exponent} "+name,actual,reference,scale)
        if switched:
            scaled_conversion(*factors,observe)
        else:
            scaled_rlc(*factors,observe)


def scaled_conversion(vscale,zscale,tscale,check):
    voltage,period,duty,load,cap,reverse_r = 6.,0.16,0.36,3.1,0.11,150.
    le = discontinuous_orbit("buck",0.45,voltage,period,load,duty,reverse_r).inductance
    ref = filtered_orbit("buck",voltage,load,le,cap,period,duty,reverse_r)
    p = OperatingPoint(voltage=vscale*voltage,period=tscale*period,duty=duty,load=zscale*load,
                       capacitance=tscale*cap/zscale,inductance=le*zscale*tscale)
    sim = ccm_simulator("buck",p,reverse_r=zscale*reverse_r)
    res = sim.steady_state(origin=0,tol=1e-11,nsamp=79,max_iter=50,max_transient=80)
    time,current = res.samples("L.i")
    t = time/tscale
    trace = np.zeros((len(t),2))
    watts = start = 0.
    for j,((a,b),x,h) in enumerate(zip(ref.stages,ref.starts,ref.durations)):
        for k in np.flatnonzero((t >= start) & (t < start+h)):
            phi,offset = affine_map(a,b,t[k]-start)
            trace[k] = phi@x+offset
        moments = real_pole_moments if j==2 else interval_moments
        _,square = moments(a,b,h,x)
        watts += square[1,1]/(period*load)
        start += h
    check("normalized DCM current",current*zscale/vscale,trace[:,0])
    check("normalized DCM capacitor voltage",res.samples("C.v")[1]/vscale,trace[:,1])
    check("normalized diode charge window",res.split("D")["on"]["t"]/tscale,ref.durations[1])
    check("normalized load power",res.power("load")*zscale/vscale**2,watts)


def clock_origin(periods, check):
    drive, tau, duty = 3.,0.37,0.375
    c = P.Circuit()
    c.V("E","p","0",drive)
    c.SW("H","p","s",0.,np.inf,gate="g")
    c.SW("B","s","0",np.inf,0.,gate="g")
    c.R("R","s","o",1.)
    c.C("C","o","0",tau)
    sim = P.Simulator(c,1.,{"g":[(0.,duty)]},steps=16)
    lo = drive*math.exp(-(1-duty)/tau)*(-math.expm1(-duty/tau))/(-math.expm1(-1/tau))
    hi = drive+(lo-drive)*math.exp(-duty/tau)
    res = sim.transient(periods+1.,t0=float(periods),x0={"C":lo},nsamp=32)
    t,v = res.samples("C.v")
    dt = t-periods
    check("offset sample grid",dt,np.arange(32)/32,scale=1.)
    check("absolute-time waveform",v,np.where(dt<duty,drive+(lo-drive)*np.exp(-dt/tau),hi*np.exp(-(dt-duty)/tau)))
    check("gate instant relative to origin",res.switching("H")[0]["t"]-periods,duty)
    check("closing charge",res.value("C.v","end"),lo)


def rotation_drift(cycles,resolution,chunk,check,*,step=None):
    c = P.Circuit()
    c.L("L","x","0",1.)
    c.C("C","x","0",1.,v0=1.)
    span = 2*math.pi*(cycles+0.125)
    sim = P.Simulator(c,span,steps=16,h=step,n_osc=resolution,chunk=chunk)
    output = sim.transient(span,record=False)
    i,v = output["x"]
    floor = 4*np.finfo(float).eps*span
    check("energy after rotation",v*v+i*i,1.,rtol_floor=2*floor)
    check("phase at supplied time",math.atan2(i,v),math.atan2(math.sin(span),math.cos(span)),scale=1.,atol_floor=floor)


def weakly_damped_long_run(cycles,check):
    span = (cycles+0.125)*2*math.pi
    alpha = 0.10/span
    resistance = 1/(2*alpha)
    c = P.Circuit()
    c.R("R","x","0",resistance)
    c.L("L","x","0",1.)
    c.C("C","x","0",1.,v0=1.)
    sim = P.Simulator(c,span,steps=16)
    end = sim.transient(span,record=False)["x"]
    omega = math.sqrt(1-alpha**2)
    # Resolve the sub-ulp frequency shift without adding a tiny phase to a million-turn angle.
    correction = -alpha**2*span/(1+omega)
    st,ct = math.sin(span),math.cos(span)
    sd,cd = math.sin(correction),math.cos(correction)
    s,co = st*cd+ct*sd,ct*cd-st*sd
    decay = math.exp(-alpha*span)
    reference = np.array([decay*s/omega,decay*(co-alpha*s/omega)])
    floor = 4*np.finfo(float).eps*span
    check("weakly damped current and voltage",end,reference,atol_floor=floor)
    check("weakly damped remaining energy",end@end,reference@reference,rtol_floor=2*floor)
    check("damped phase drift",math.atan2(end[0],end[1]),math.atan2(reference[0],reference[1]),scale=1.,atol_floor=floor)


def pump_permutation(ratio,check,*,plain_default=False):
    n,amplitude,cap,packet = 3,2.,0.1,0.001
    crests = []
    for reverse in (False,True):
        tag = "top-first" if reverse else "bottom-first"
        sim = multiplier(n,amplitude,cap,packet,"early",source_ratio=ratio,reverse_stages=reverse)
        seed = {f"{kind}{j}":0.9*(amplitude if kind=="P" and j==1 else 2*amplitude)
                for kind in ("P","S") for j in range(1,n+1)}
        if plain_default:
            res = sim.steady_state(x0=seed)
        else:
            res = sim.steady_state(x0=seed,origin=0,tol=1e-10,nsamp=160,max_iter=40,max_transient=60)
        for j in range(1,n+1):
            for prefix in ("transfer","clamp"):
                check(f"{tag} {prefix}{j} charge",res.integral(f"{prefix}{j}.i"),packet)
        lo,hi = res.extrema(f"v(s{n})")
        check(tag+" output ripple",hi-lo,n*(n+1)*packet/(2*cap))
        crests.append(hi)
    check("named crest under stage-order reversal",crests[1],crests[0],scale=2*n*amplitude)


def pump_kcl(res,n,cap,packet,check,label):
    # At pump node j only the transfer diode conducts in the first half and only
    # the clamp in the second. Capacitor charge changes determine each diode integral.
    halves = []
    for j in range(1,n+1):
        t, v = res.wave(f"P{j}.v")
        halves.append(cap*np.diff(np.interp([0.,.5,1.],t,v)))
    currents = np.array(halves)-np.array(halves[1:]+[(0.,0.)])
    for j,(high,low) in enumerate(currents,1):
        inferred = np.array([-high,low])
        observed = [res.integral(f"{kind}{j}.i") for kind in ("transfer","clamp")]
        check(f"{label} P{j} charge from states",inferred,np.full(2,packet))
        check(f"{label} P{j} integrated KCL",observed,inferred,scale=packet)


def small_pump_sweep(n,reverse,check):
    amplitude,cap,packet = 2.,0.1,0.001
    seed = {f"{kind}{j}":0.9*(amplitude if kind=="P" and j==1 else 2*amplitude)
            for kind in ("P","S") for j in range(1,n+1)}
    for ratio in (10,30,50,75,100,150,200,300,500,800,1500):
        sim = multiplier(n,amplitude,cap,packet,"early",source_ratio=ratio,reverse_stages=reverse)
        res = sim.steady_state(x0=seed,origin=0,tol=1e-10,nsamp=81,max_iter=40,max_transient=60)
        charges = [res.integral(f"{k}{j}.i") for j in range(1,n+1) for k in ("transfer","clamp")]
        pump_kcl(res,n,cap,packet,check,f"Rs/rd={ratio}")
        check(f"Rs/rd={ratio} diode charge",charges,np.full(2*n,packet))
        lo,hi = res.extrema(f"v(s{n})")
        check(f"Rs/rd={ratio} ripple",hi-lo,n*(n+1)*packet/(2*cap))


def pump_start(ratio,reverse,kind,check):
    n,amplitude,cap,packet = 3,2.,0.1,0.001
    sim = multiplier(n,amplitude,cap,packet,"early",source_ratio=ratio,reverse_stages=reverse)
    if kind=="cold":
        seed = None
    elif kind=="packet":
        _,pre = packet_levels(n,amplitude,packet/cap,1.)
        seed = {**{f"P{j}":v for j,v in enumerate(np.r_[amplitude,pre[:-1]],start=1)},
                **{f"S{j}":v for j,v in enumerate(pre,start=1)}}
    else:
        seed = {f"{k}{j}":0.75*(amplitude if k=="P" and j==1 else 2*amplitude)
                for k in ("P","S") for j in range(1,n+1)}
    res = sim.steady_state(x0=seed,origin=0,tol=1e-10,nsamp=160,max_iter=40,max_transient=60)
    pump_kcl(res,n,cap,packet,check,"periodic")
    for j in range(1,n+1):
        for prefix in ("transfer","clamp"):
            check(f"{prefix}{j} periodic charge",res.integral(f"{prefix}{j}.i"),packet)
    check("absolute capacitor closure",res.x1-res.x0,np.zeros_like(res.x0),scale=2*amplitude)
    low,high = res.extrema(f"v(s{n})")
    check("delivered ripple",high-low,n*(n+1)*packet/(2*cap))


def two_state_reference_audit(check):
    p = OperatingPoint(switch_r=0.09,winding_r=0.08,diode_r=0.035,drop=0.32,esr=0.16)
    stages,outputs = ccm_intervals("boost",p)
    primary,jac = fixed_point(stages)
    independent,other = fixed_point(stages,pade_map)
    check("closed-form vs Padé fixed point",primary,independent)
    check("closed-form vs Padé derivatives",jac,other)
    result = ccm_simulator("boost",p,reduce=False).steady_state(origin=0,tol=1e-12,nsamp=69)
    input_work = load_work = 0.
    for j,((a,b,h),rows) in enumerate(zip(stages,outputs)):
        first,second = quadrature_moments(a,b,h,independent,20)
        analytic,product = interval_moments(a,b,h,primary)
        check(f"interval {j} linear moments",analytic,first)
        check(f"interval {j} quadratic moments",product,second)
        input_work -= p.voltage*rows["E.i"]@first
        load_work += p.load*rows["load.i"]@second@rows["load.i"]
        f,d = affine_map(a,b,h)
        primary = f@primary+d
        f,d = pade_map(a,b,h)
        independent = f@independent+d
    check("native vs independent load energy",result.energy("load"),load_work)
    check("native vs independent delivered energy",-result.energy("E"),input_work)


def four_state_reference_audit(cuk,check):
    load,duty,period,rb = 3.,0.38,0.14,150.
    coarse = discontinuous_orbit("inverting",0.45,6.,period,load,duty,rb)
    p = transfer_stage.TransferParts(load=load,duty=duty,period=period,l1=coarse.inductance/0.6,l2=coarse.inductance/0.4,
                                     r1=0.,r2=0.,transfer_esr=0.,output_esr=0.,switch_r=0.,diode_r=0.,diode_drop=0.)
    stages,_ = transfer_stages(cuk,p,rb)
    primary = transfer_orbit(cuk,p,rb)
    on = duty*period
    def residual(control):
        start,cut = control[:4],control[4]
        x = start
        knee = 0.
        for j,(stage,h) in enumerate(zip(stages,(on,cut,period-on-cut))):
            f,d = pade_map(*stage,h)
            x = f@x+d
            if j==1:
                knee = x[0]+x[1]
        return np.r_[x-start,knee]
    qon,qoff,_,_ = coarse.moments()
    bias = duty*coarse.leakage+(0.4*qon-0.6*qoff)/period
    guess = [bias+0.6*coarse.valley,-bias+0.4*coarse.valley,
             p.supply+coarse.output if cuk else p.supply,coarse.output,coarse.conducting]
    solution = root(residual,guess,tol=1e-12)
    if max(abs(residual(solution.x)))>1e-11:
        raise ArithmeticError("independent five-unknown charge-flow orbit did not close")
    x,cut = solution.x[:4],solution.x[4]
    check("bracket vs joint five-unknown release",primary.durations[1],cut)
    check("modal vs Padé periodic state",primary.starts[0],x)
    names = ("A.i","B.i","Ct.v","Co.v")
    sim = transfer_stage.simulator(cuk,p,reverse_r=rb,reduce=True)
    res = sim.transient(period,x0=dict(zip(names,x)),nsamp=81)
    load_energy = 0.
    for j,(stage,h) in enumerate(zip(stages,(on,cut,period-on-cut))):
        first,second = quadrature_moments(*stage,h,x,22)
        coarse_first,coarse_second = quadrature_moments(*stage,h,x,13)
        check(f"interval {j} quadrature refinement",coarse_second,second)
        check(f"interval {j} first-moment refinement",coarse_first,first)
        method = modal_moments if j==2 else interval_moments
        analytic,product = method(*stage,primary.durations[j],primary.starts[j])
        check(f"interval {j} separate linear oracle",analytic,first)
        check(f"interval {j} separate quadratic oracle",product,second)
        load_energy += second[3,3]/load
        f,d = pade_map(*stage,h)
        x = f@x+d
    check("independent DCM load energy",res.energy("load"),load_energy)
    check("physical rectifier time",res.split("D")["on"]["t"],cut)


def restarted_relay(cuts,check):
    cap,initial,threshold,delay = 0.5,1.25,2.,0.125
    crossing = (threshold-initial)*cap
    action = crossing+delay
    high = threshold+delay/cap
    sim = shunt_relay(1.1,threshold,capacitance=cap,initial=initial,period=1.,delay=delay)
    def voltage(t):
        return np.where(t<=action,initial+t/cap,1+(high-1)*np.exp(-(t-action)/cap))
    def moments(lo,hi):
        first = heat = 0.
        if lo < action:
            upper = min(hi,action)
            first += (upper-lo)*(voltage(lo)+voltage(upper))/2
        if hi > action:
            lower = max(lo,action)
            h,d = hi-lower,voltage(lower)-1
            j1,j2 = -cap*math.expm1(-h/cap),-cap/2*math.expm1(-2*h/cap)
            first += h+d*j1
            heat = h+2*d*j1+d*d*j2
        return first,heat
    start,handoff = 0.,{}
    source = heat = 0.
    for stop in (*cuts,0.875):
        res = sim.transient(stop,t0=start,nsamp=71,**handoff)
        t,v = res.wave("C.v")
        check(f"segment ending {stop:g} voltage",v,voltage(t))
        q,w = moments(start,stop)
        check(f"segment ending {stop:g} source energy",-res.energy("J"),q)
        check(f"segment ending {stop:g} resistor energy",res.energy("R"),w,scale=high**2*0.875)
        if crossing < stop < action:
            check("pending delayed gate count",len(res.final_pending),1)
            check("remaining time until physical action",res.final_pending[0][0],action-stop)
        source -= res.energy("J")
        heat += res.energy("R")
        handoff = dict(x0=res.x1,key0=res.final_key,gv0=res.final_gv,pending0=res.final_pending,
                       suppress0=res.final_suppress)
        start = stop
    q,w = moments(0.,start)
    check("summed source work after continuation",source,q)
    check("summed dissipated work after continuation",heat,w)


def many_charge_crossings(periods,check):
    inductance,peak = 0.37,1.9
    table = [(-2.5,-0.58),(-1.,-0.28),(0.,0.),(0.6,0.06),(1.4,0.30),(2.8,0.51)]
    arcs = discharge_arcs(table,inductance,peak)
    period = 2*arcs[-1].stop
    c = P.Circuit()
    c.CQ("C","x","0",table,v0=peak)
    c.L("L","x","0",inductance)
    sim = P.Simulator(c,period,steps=25)
    span = (periods+0.125)*period
    end = sim.transient(span,record=False)["x"]
    _,current,charge = storage_wave(table,arcs,np.array([span]))
    check("charge after repeated segment crossings",end[0],charge[0])
    check("current after repeated segment crossings",end[1],current[0])
    knots = np.array(table)
    v = np.interp(end[0],knots[:,1],knots[:,0])
    check("nonlinear orbit energy",charge_energy(table,v)+inductance*end[1]**2/2,charge_energy(table,peak))


def branch_energy_grid(bits,check):
    delta = 2.**-bits
    c = P.Circuit()
    c.V("E","p","0",1.)
    c.R("R","p","x",1.)
    c.C("C","x","0",0.5,v0=1.-delta)
    reference = -delta**2*math.expm1(-4.)/4
    for steps in (1,4,17,64,200,512):
        sim = P.Simulator(c,1.,steps=steps)
        res = sim.transient(1.)
        check(f"steps={steps} positive branch loss",res.energy("R"),reference)
        check(f"steps={steps} physical squared current",res.integral_sq("R.i"),reference)
        if steps==200:
            sparse = sim.transient(1.,nsamp=1)
            check("exact loss invariant to recording density",sparse.energy("R"),res.energy("R"),scale=reference)


def magnetic_representations(coupling,check):
    lp,ls,rp,rs = 0.24,0.51,1.3,2.4
    mutual = coupling*math.sqrt(lp*ls)
    high,low,period,duty = 3.2,-1.1,0.16,0.375
    with localcontext() as context:
        context.prec = 55
        p,s,m = [Decimal.from_float(v) for v in (lp,ls,mutual)]
        determinant = float(p*s-m*m)
        leakage,magnetizing,turns = float((p*s-m*m)/s),float(m*m/s),float(s/m)
    linear = lp*rs+ls*rp
    radical = math.sqrt(linear**2-4*determinant*rp*rs)
    fast,slow = (linear+radical)/(2*determinant),2*rp*rs/(linear+radical)
    rates = np.array([[ls*rp,-mutual*rs],[-mutual*rp,lp*rs]])/determinant
    fast_projector = (rates-slow*np.eye(2))/(fast-slow)
    slow_projector = np.eye(2)-fast_projector
    def arc(t,drive):
        phi = math.exp(-fast*t)*fast_projector+math.exp(-slow*t)*slow_projector
        decay = -math.expm1(-fast*t)*fast_projector-math.expm1(-slow*t)*slow_projector
        return phi,decay@np.array([drive/rp,0.])
    h1,h2 = duty*period,(1-duty)*period
    a,p1 = arc(h1,high)
    b,p2 = arc(h2,low)
    x0 = np.linalg.solve(np.eye(2)-b@a,b@p1+p2)
    mid = a@x0+p1
    frequency = np.geomspace(0.03,100.,17)
    jw = 2j*np.pi*frequency
    det_z = rp*rs + jw*linear + jw**2*determinant
    ac_reference = np.array([(rs+jw*ls)/det_z,-jw*mutual/det_z])
    waves = []
    for ideal in (False,True):
        c = P.Circuit()
        c.V("E","p","0",high)
        c.V("N","n","0",low)
        c.SW("H","p","d",0.,np.inf,gate="g1")
        c.SW("B","n","d",0.,np.inf,gate="g2")
        c.R("Rp","d","a",rp)
        c.R("Rs","b","0",rs)
        if ideal:
            c.L("L","a","m",leakage)
            c.L("M","m","0",magnetizing)
            c.XF("X",[("m","0",1.),("b","0",turns)])
            secondary = "X.w1.i"
        else:
            c.L("L","a","0",lp)
            c.L("S","b","0",ls)
            c.K("K",["L","S"],[[lp,mutual],[mutual,ls]])
            secondary = "S.i"
        tag = "XF" if ideal else "K"
        sim = P.Simulator(c,period,P.pwm(period,duty),steps=31)
        result = sim.steady_state(origin=0,tol=1e-11,nsamp=73,max_iter=40,max_transient=80)
        t,pri = result.samples("L.i")
        actual = np.stack((pri,result.samples(secondary)[1]))
        ref = np.empty_like(actual)
        for j,time in enumerate(t):
            first = time<h1
            phi,offset = arc(time if first else time-h1,high if first else low)
            ref[:,j] = phi@(x0 if first else mid)+offset
        for j in range(2):
            check(tag+f" winding trajectory {j}",actual[j],ref[j])
        flux_current = x0[0]+turns*x0[1]
        energy = (leakage*x0[0]**2 + magnetizing*flux_current**2)/2
        ip,isec = result.value("L.i","end"),result.value(secondary,"end")
        check(tag+" energy on measured currents",result.stored_energy(),
              (leakage*ip**2 + magnetizing*(ip+turns*isec)**2)/2)
        matrix = np.array([[lp,mutual],[mutual,ls]])
        di = 1e-9*np.max(abs(ref),axis=1)
        allowance = abs(matrix@x0)@di + di@abs(matrix)@di/2
        check(tag+" decomposed magnetic energy",result.stored_energy(),energy,
              atol_floor=allowance if coupling > .999 else 0.)
        response = P.ac_analysis(c,frequency,drive={"E":1.},states={"H":1,"B":0})
        for j,name in enumerate(("L.i",secondary)):
            check(tag+f" AC current {j}",response.value(name),ac_reference[j])
        waves.append(actual)
    check("equivalent winding realizations",waves[1],waves[0])


def cases():
    for tag, values in (("small-voltage", (1e-6,1.,1.)), ("large-voltage", (1e6,1.,1.)),
                        ("small-impedance", (1.,1e-6,1.)), ("large-impedance", (1.,1e6,1.)),
                        ("fast-clock", (1.,1.,1e-6)), ("slow-clock", (1.,1.,1e6)),
                        ("combined-low", (1e-6,1e6,1e-6)), ("combined-high", (1e6,1e-6,1e6))):
        yield Case("scale-"+tag, "R→zR, L→ztL, C→tC/z, v→av, i→ai/z, energy→a²t/z",
                   partial(scaled_rlc, *values), 1e-9)
    for order in ("elements","nodes","both"):
        yield Case("permutation-"+order, "named ladder taps from sine eigenvectors after reordering",
                   partial(permutation, order), 1e-10)
    for periods in (1, 100000):
        for switched, tau in ((False, 40000.), (True, 40000.)):
            tag = "clocked" if switched else "dc"
            yield Case(f"settling-{tag}-{periods}", "vN=v*+(v₀−v*) exp(−NT/RC) across all native periods",
                       partial(settling, periods, switched, tau), 1e-9)
    for tag,gap in (("miss-2pow14",2.**-14),("miss-2pow38",2.**-38),("touch",0.),
                    ("cross-2pow14",-2.**-14),("cross-2pow26",-2.**-26),("cross-2pow38",-2.**-38),
                    ("cross-2pow46",-2.**-46)):
        yield Case("tangent-resolution-"+tag,"exact unit amplitude, independent falling root acos(−b)−φ on nine grids",
                   partial(tangent_resolution,gap),1e-9)
    for tag,scale in (("small-voltage",(1e-6,1.,1.)),("large-voltage",(1e6,1.,1.)),
                      ("small-impedance",(1.,1e-6,1.)),("large-impedance",(1.,1e6,1.)),
                      ("fast-clock",(1.,1.,1e-6)),("slow-clock",(1.,1.,1e6))):
        yield Case("scaled-dcm-"+tag,"similarity of true loaded DCM including current-zero time and power",
                   partial(scaled_conversion,*scale),1e-9)
    for periods in (100000,10000000000):
        yield Case(f"absolute-clock-{periods}","dyadic duty/grid at an absolute integer-period origin",
                   partial(clock_origin,periods))
    for resolution,chunk in ((8,64),(12,24),(12,64),(12,73),(24,96)):
        yield Case(f"lc-drift-grid{resolution}-chunk{chunk}", "100000⅛ physical turns, v²+i²=1 with analytic phase",
                   partial(rotation_drift,100000,resolution,chunk),1e-9)
    for ratio in (10,50,200):
        yield Case(f"pump-stage-order-{ratio}","identical charge-pump topology, Q in every diode and N(N+1)Q/(2C) ripple",
                   partial(pump_permutation,ratio),1e-9)
        if ratio!=10:
            yield Case(f"pump-default-call-{ratio}","ordinary steady_state(x0=seed) with the same per-diode Q and ripple",
                       partial(pump_permutation,ratio,plain_default=True),1e-9)
    for n,reverse in ((1,False),(2,False),(2,True)):
        side = "top" if reverse else "bottom"
        yield Case(f"pump-smaller-{n}-{side}-first","eleven impedance ratios, each diode must transfer the same load packet",
                   partial(small_pump_sweep,n,reverse),1e-9)
    for ratio,reverse in ((50,True),(200,False)):
        for kind in ("cold","three-quarter","packet"):
            yield Case(f"pump-start-{ratio}-{kind}","periodic charge and absolute capacitor closure for an independent seed",
                       partial(pump_start,ratio,reverse,kind),1e-9)
    yield Case("boost-two-oracles","Cayley–Hamilton and power-series moments vs Padé and Gaussian quadrature",
               two_state_reference_audit,1e-10)
    for cuk in (False,True):
        yield Case(("cuk" if cuk else "sepic")+"-dcm-two-oracles","scalar modal release vs five-equation Padé shooting and positive-weight quadrature",
                   partial(four_state_reference_audit,cuk),1e-9)
    for tag,cycles,step,chunk in (("binary-step",1000000,0.25,64),("period-chunk",1000000,None,96)):
        yield Case("million-turn-"+tag,"unit circular motion at the supplied time on another physical integration grid",
                   partial(rotation_drift,cycles,12,chunk,step=step),1e-9)
    for count in (100000,1000000):
        yield Case(f"weak-damping-{count}","parallel RLC with αT=0.1 and a rationalized sub-ulp frequency shift",
                   partial(weakly_damped_long_run,count),1e-9)
    for tag,cuts in (("crossing",(0.375,)),("pending",(0.4375,)),("action",(0.5,)),
                     ("all-boundaries",(0.25,0.375,0.4375,0.5,0.625))):
        yield Case("restart-"+tag,"exact segment work across a continued gate, pending delay or suppression",
                   partial(restarted_relay,cuts),1e-9)
    for periods in (1,128):
        yield Case(f"nonlinear-tank-{periods}-periods","repeated exact PWL storage arcs with conserved electrical and magnetic energy",
                   partial(many_charge_crossings,periods),1e-9)
    for bits in (16,28,32,40):
        yield Case(f"branch-energy-grid-{bits}","W=2⁻²ᵏ(1−exp(−4))/4 across six integration grids including the default",
                   partial(branch_energy_grid,bits),1e-9)
    for tag,k in (("loose",0.24),("tight",0.92),("reversed",-0.68),("near-perfect",1-2**-19)):
        yield Case("equivalent-magnetics-"+tag,"K and XF+Lσ+Lm represent the same two-winding impedance and stored energy",
                   partial(magnetic_representations,k),1e-9)
    for tag,span in (("aligned",2*math.pi),("offset",6.13)):
        yield Case("default-tangent-"+tag,"three axis starts on an exact unit circle with default step and sample settings",
                   partial(default_tangent,span),1e-9)
    for common in (0.,1e6,-1e6):
        yield Case(f"gauge-offset-{common:g}","vC=E+(v₀−E)exp(−t/RC) for a locally referenced circuit",
                   partial(gauge_offset,common),1e-9)
    for axis,name in enumerate(("voltage","impedance","time")):
        for switched in (False,True):
            kind = "dcm" if switched else "rlc"
            yield Case(f"decades-{kind}-{name}","thirteen integer decades of dimensional similarity against the closed trajectory",
                       partial(decade_sweep,axis,switched),1e-9)
