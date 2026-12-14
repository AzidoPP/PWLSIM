"""Recovery, commutation heat and series-rectifier sharing references."""

from tests.support.numeric import finite_max
from .checks import error, run
import math

import mpmath as mp
import numpy as np
from scipy.optimize import brentq
import pwlsim as P
from pwlx.devices import (Channel, ChargeCurve, DiodeLaw, ForwardRecovery, MosfetCaps, StackSection,
                          add_diode, add_mosfet, add_stack,
                          capacitive_sharing, dc_sharing, diode_energy, fit_recovery, reverse_charge_sharing,
                          snap_recovery, step_recovery)


def reference(tau, forward, slew, dwell=None):
    """With t measured from current zero and q(early)=tau*IF, the first zero
    of q/tau=-S*t+S*tau*(1-exp(-(t+IF/S)/tau)) is the principal Lambert-W root.
    Reverse current is triangular with peak S*trr and area S*trr²/2.
    """
    with mp.workdps(70):
        a = mp.mpf(forward)/(mp.mpf(slew)*tau)
        deficit = 0 if dwell is None else a*mp.exp(-mp.mpf(dwell)/tau)
        trr = float(tau*(1+mp.lambertw(-(1+deficit)*mp.exp(-1-a))))
    return trr, slew*trr, slew*trr*trr/2


def test_lifetime_calibration():
    """High-precision W over twelve decades of IF/(S*tau), fitted from each observable."""
    tau, slew = 50e-9, 60e6
    worst = 0.
    for a in np.geomspace(1e-10, 100, 17):
        forward = a*slew*tau
        trr, irrm, qrr = reference(tau, forward, slew)
        p = snap_recovery(tau, forward, slew)
        worst = finite_max(worst, error([p.trr, p.irrm, p.qrr], [trr, irrm, qrr], [trr, irrm, qrr]))
        for data in (dict(trr=trr), dict(irrm=irrm), dict(qrr=qrr), dict(trr=trr, irrm=irrm, qrr=qrr)):
            fit = fit_recovery(forward, slew, **data)
            worst = finite_max(worst, error(fit.tau, tau))
    return worst, 1e-11


def test_lifetime_identifiability():
    """Differentiate the high-precision W solution at fixed IF, S and dwell.
    κ=|d log τ/d log trr| is the amplification of relative timing error. Close
    to the finite-delivery limit compare lifetime and κ using the attainable
    scale 16κ*machine_epsilon, including rounding of the one input duration.
    """
    tau, slew = 50e-9, 2e7
    worst = 0.
    with mp.workdps(85):
        for a in (1e-7, .002, .1, 1., 12.):
            i = a*slew*tau
            for dwell in (0., .4*tau, None):
                def duration(z):
                    ratio = mp.mpf(i)/(slew*z)
                    deficit = 0 if dwell is None else ratio*mp.exp(-mp.mpf(dwell)/z)
                    return z*(1+mp.lambertw(-(1+deficit)*mp.exp(-1-ratio)))
                t = duration(mp.mpf(tau))
                cond = float(t/(tau*mp.diff(duration,mp.mpf(tau))))
                fit = fit_recovery(i,slew,trr=float(t),forward_dwell=dwell)
                # Algebraic work in the root and sensitivity evaluations also
                # contributes a small absolute floating error at regular points.
                attainable = finite_max(128*np.finfo(float).eps, 16*cond*np.finfo(float).eps)
                worst = finite_max(worst, abs(fit.tau/tau-1)/attainable, abs(fit.time_condition/cond-1)/attainable)
    return worst, 1.


def test_inconsistent_recovery_observations():
    """For log least squares, residuals obey r_t + r_I + 2*r_Q=0. This example
    has an excess reported charge of 50%, as a tail beyond snap could produce.
    """
    tf, current, slew = 40e-9, 2., 30e6
    fit = fit_recovery(current, slew, trr=tf, irrm=slew*tf, qrr=.75*slew*tf**2)
    r = fit.relative_errors
    assert r["qrr"] < 0 < r["trr"] and r["irrm"] > 0
    return abs(math.log1p(r["trr"]) + math.log1p(r["irrm"]) + 2*math.log1p(r["qrr"])), 1e-12


def commutation(forward, slew, tau, dwell=None):
    """A reversed supply drives L; a catch diode and R absorb L's energy after snap.
    The catch's off current delta=Vr/(Roff+R) is supplied by the initial winding
    current. Thus i_D starts at IF and falls at exactly Vr/L until snap.
    """
    vr, resistance, off = 20., 10., 1e4
    inductance = vr/slew
    delta = vr/(off+resistance)
    trr, peak, charge = reference(tau, forward, slew, dwell)
    snap = forward/slew + trr
    tail = 18*inductance/resistance
    c = P.Circuit()
    c.V("bias", "n", 0, -vr)
    c.L("comm", "n", "a", inductance, i0=forward+delta)
    q0 = tau*forward*(1 if dwell is None else -math.expm1(-dwell/tau))
    add_diode(c, "dut", "a", 0, DiodeLaw(tau=tau), stored_charge=q0)
    add_diode(c, "catch", "n", "k", DiodeLaw(roff=off))
    c.R("dump", "k", "a", resistance)
    r = P.Simulator(c, snap+tail, steps=128, tol_event=1e-20).transient(snap+tail)
    assert not r.info["start_jumps"]
    snap_events = [e for e in r.switching("dut") if not e["new"]]
    assert len(snap_events) == 1
    event = snap_events[0]
    # Ideal loss without catch leakage would be Vr*Qrr = L*Irrm²/2.
    heat = resistance*delta**2*snap + .5*inductance*(peak-delta)**2*(-math.expm1(-36))
    return (error([event["t_rr"], -event["i_before"], event["Qrr"]], [trr, peak, charge], [trr, peak, charge]),
            error(r.energy("dump"), heat), r.balance()["rel"])


def test_commutated_diode():
    """Cross IF=1,3,7 A with S=10,60,200 A/µs. Compare Qrr, Irrm, trr, load heat and work."""
    worst = finite_max(finite_max(commutation(i, s, 50e-9)) for i in (1., 3., 7.) for s in (10e6, 60e6, 200e6))
    return worst, 1e-9


def test_finite_forward_dwell():
    """A finite dwell charges the diode to τIF(1−exp(−d/τ)). The ramp solution
    gives trr=τ[1+W0(−(1+a*exp(−d/τ))*exp(−1−a))], with a=IF/(Sτ).
    As τ tends to infinity, trr² <= (IF/S)²+2*IF*d/S by forward-charge delivery.
    """
    tau, slew = 45e-9, 25e6
    worst = 0.
    for a in (.002, .08, 1., 14.):
        i = a*slew*tau
        for d in (0., .05*tau, 3*tau):
            trr, peak, charge = reference(tau, i, slew, d)
            ans = snap_recovery(tau, i, slew, forward_dwell=d)
            inv = fit_recovery(i, slew, qrr=charge, trr=trr, irrm=peak, forward_dwell=d)
            worst = finite_max(worst, error(ans.qrr, charge), error(inv.tau, tau))
    for d in (0., .1*tau, 2*tau):
        worst = finite_max(worst, *commutation(2.5, slew, tau, d))
    try:
        fit_recovery(1., 1e7, trr=1.2e-7, forward_dwell=0.)
    except ValueError:
        pass
    else:
        raise AssertionError("finite forward charge cannot support that recovery time")
    return worst, 1e-9


def test_capacitive_diode():
    """Reverse voltage integrates a positive current into cathode-to-anode capacitance.
    A capacitive-only rectifier blocks DC and returns Qj displacement charge.
    """
    c = P.Circuit()
    cap = ChargeCurve([0, 6, 20], [0, 3e-9, 6.5e-9])
    add_diode(c, "d", 0, "k", DiodeLaw(.75, .2), junction=cap)
    c.I("i", 0, "k", .025)
    end = 8e-9/.025
    r = P.Simulator(c, end, tol_event=1e-20).transient(end)
    t, v = r.samples("d.cj.v")
    charge = t*.025
    expected = np.where(charge < 3e-9, charge/.5e-9, 6+(charge-3e-9)/.25e-9)
    return finite_max(error(v, expected), error(r.integral("d.cj.i"), 8e-9),
               error(r.integral("d.i"), 0, 8e-9)), 1e-11


def test_recovery_heat_partition():
    """During a reverse pulse before snap, q=(Q0+Ir τ)exp(−t/τ)−Ir τ.
    Vf Δq is released carrier energy. Ron Ir² t and Vf ∫q/τ dt are heat.
    Port work is negative when the device still has positive terminal voltage.
    """
    vf, rd, tau, fwd, rev, dt = .8, .05, 50e-9, 4., 2., 20e-9
    c = P.Circuit()
    c.I("src",0,"a",fwd)
    law = DiodeLaw(vf,rd,1e6,tau)
    add_diode(c,"D","a",0,law,stored_charge=tau*fwd)
    sim = P.Simulator(c,100e-9,steps=120)
    bias = sim.transient(dt)
    c.set("src",-rev)
    r = sim.transient(2*dt,t0=dt,x0=bias.x1,key0=bias.final_key,gv0=bias.final_gv)
    e = diode_energy(r,"D",law)
    released_charge = (fwd+rev)*tau*(-math.expm1(-dt/tau))
    heat = rd*rev*rev*dt + vf*(released_charge-rev*dt)
    work = (vf-rd*rev)*(-rev)*dt
    assert e.heat > 0 > e.port_work
    return finite_max(error(e.heat,heat),error(e.carrier_change,-vf*released_charge),
               error(e.port_work,work),error(e.heat+e.stored_change,work)), 1e-11


def test_rectifier_port_work():
    """For a current-driven complete model the only external work is minus
    the current-source integral. Include the forward-relaxation L and junction
    energy, forward loss, recombination, on slope and reverse leakage.
    """
    worst = 0.
    cap = ChargeCurve([0.,2.,10.],[0.,2.4e-9,5.6e-9])
    for tau in (None,35e-9):
        law = DiodeLaw(.65,.12,2e5,tau,ForwardRecovery(.16,15e-9))
        c = P.Circuit()
        c.I("src",0,"a",1.4)
        add_diode(c,"D","a",0,law,junction=cap)
        sim = P.Simulator(c,150e-9,steps=120,tol_event=1e-20)
        r = sim.transient(150e-9)
        e = diode_energy(r,"D",law,junction=cap)
        work = -r.energy("src")
        worst = finite_max(worst,error(e.port_work,work),error(e.heat+e.stored_change,work))
        c.set("src",-.04)
        r = sim.transient(500e-9,t0=150e-9,x0=r.x1,key0=r.final_key,gv0=r.final_gv)
        e = diode_energy(r,"D",law,junction=cap)
        work = -r.energy("src")
        worst = finite_max(worst,error(e.port_work,work),error(e.heat+e.stored_change,work))
    return worst, 1e-9


def test_forward_recovery_step():
    """At a current step conductive voltage is Vf+rd*I+Rf*(I−I0)exp(−t/τf).
    Additional heat is Rf*(I-I0)² τf(1-exp(−2t/τf))/2.
    """
    model = ForwardRecovery.from_step(4., .55, 35e-9, .1)
    rf, tau = .55/4., 35e-9/math.log(10)
    worst = 0.
    for i, old in ((1., 0.), (4., 0.), (2.5, 1.2)):
        c = P.Circuit()
        c.I("i", 0, "a", i)
        add_diode(c, "d", "a", 0, DiodeLaw(.8, .065, 1e7, forward=model), forward_current0=old)
        end = 80e-9
        r = P.Simulator(c, end).transient(end)
        t, voltage = r.samples("v(a)")
        ref = .8+.065*i+rf*(i-old)*np.exp(-t/tau)
        heat = rf*(i-old)**2*tau*(-math.expm1(-2*end/tau))/2
        worst = finite_max(worst, error(voltage, ref), error(r.energy("d.fr"), heat), r.balance()["rel"])
    return worst, 1e-11


def test_forward_recovery_inductive_rise():
    """A bias step through commutating Lc gives a two-pole current response.
    Pole magnitudes solve s²−[(rd+Rf)/Lc+1/τ]s+rd/(Lc τ)=0.
    i(0), di/dt(0) determine the two exponential coefficients independently.
    """
    bus, vf, rd, rf, tau, lc, i0 = 5., .71, .15, .3, 40e-9, 90e-9, .5
    c = P.Circuit()
    c.V("v", "p", 0, bus)
    c.L("comm", "p", "a", lc, i0=i0)
    add_diode(c, "d", "a", 0, DiodeLaw(vf, rd, 1e6, forward=ForwardRecovery(rf, tau)), forward_current0=i0)
    end = 450e-9
    r = P.Simulator(c, end).transient(end)
    t, i = r.samples("comm.i")
    total, product = (rd+rf)/lc+1/tau, rd/(lc*tau)
    fast = (total+math.sqrt(total**2-4*product))/2
    slow = product/fast
    final = (bus-vf)/rd
    initial_slope = (bus-vf-rd*i0)/lc
    z = (-initial_slope-slow*(i0-final))/(fast-slow)
    a = i0-final-z
    i_ref = final+a*np.exp(-slow*t)+z*np.exp(-fast*t)
    v_ref = bus+lc*(slow*a*np.exp(-slow*t)+fast*z*np.exp(-fast*t))
    return finite_max(error(i, i_ref), error(r.samples("v(a)")[1], v_ref), r.balance()["rel"]), 1e-11


def test_stack_resistive_division():
    """All reverse-biased series sections carry the same leakage current.
    Their DC voltages are in proportion to Roff || Rshare, including an ungraded diode.
    """
    sections = [StackSection(DiodeLaw(roff=a), sharing_r=b) for a, b in
                [(32e6, 1e6), (55e6, 2.2e6), (2.8e6, math.inf)]]
    rr = np.array([32e6/33, 55e6*2.2/(55+2.2), 2.8e6])
    expected = 96*rr/rr.sum()
    c = P.Circuit()
    names = add_stack(c, "stack", 0, "bus", sections)
    c.V("supply", "bus", 0, 96.)
    r = P.Simulator(c, 1e-3).transient(1e-3)
    return finite_max(error([-r.avg(n+".v") for n in names], expected), error(dc_sharing(sections, 96), expected)), 1e-12


def test_stack_charge_division():
    """After a 0.1 A pulse, each section holds 10 nC. Invert its measured junction
    charge plus Cshare*V. With linear caps the voltage fractions are proportional to 1/C.
    """
    sections = [StackSection(DiodeLaw(), ChargeCurve([0, 3, 24], [0, 3e-9, 9.3e-9]), sharing_c=.2e-9),
                StackSection(DiodeLaw(), sharing_c=.7e-9),
                StackSection(DiodeLaw(), ChargeCurve([0, 5, 26], [0, 4e-9, 14.5e-9]), sharing_c=.4e-9)]
    expected = np.array([3 + (10-3.6)/.5, 10/.7, 5+(10-6)/.9])
    c = P.Circuit()
    names = add_stack(c, "stack", 0, "bus", sections)
    c.I("pulse", 0, "bus", .1)
    r = P.Simulator(c, 100e-9, steps=64, tol_event=1e-21).transient(100e-9)
    pure = [StackSection(DiodeLaw(), sharing_c=v*1e-9) for v in (1, 2, 4)]
    return finite_max(error([-r.value(n+".v", "end") for n in names], expected),
               error(capacitive_sharing(sections, sum(expected)), expected),
               error(capacitive_sharing(pure, 70), [40, 20, 10])), 1e-10


def test_stack_recovery_imbalance():
    """A constant reverse current Ir snaps each diode at τ log(1+q0/(τIr)).
    A section's capacitor then receives Ir*(t−tsnap) for t>tsnap. Compare
    individual voltages and the terminal charge at partial and complete recovery.
    """
    hold, forward, reverse = 400e-9, 2., 1.3
    taus = np.array([15., 40., 70.])*1e-9
    cs = np.array([1.5, 2., 1.2])*1e-9
    sections = [StackSection(DiodeLaw(tau=t), sharing_c=c) for t, c in zip(taus, cs)]
    c = P.Circuit()
    ds = add_stack(c, "s", 0, "b", sections)
    c.I("i", "b", 0, forward)
    sim = P.Simulator(c, hold, steps=100, tol_event=1e-20)
    charged = sim.transient(hold)
    c.set("i", -reverse)
    snaps = taus*np.log1p(forward*(-np.expm1(-hold/taus))/reverse)
    recovered = np.array([step_recovery(t, t*forward*(-math.expm1(-hold/t)), reverse).qrr for t in taus])
    worst = error(recovered, reverse*snaps)
    for dt in (20e-9, 50e-9, 75e-9):
        r = sim.transient(hold+dt, t0=hold, x0=charged.x1, key0=charged.final_key, gv0=charged.final_gv)
        expected = reverse*np.maximum(dt-snaps, 0)/cs
        pred = reverse_charge_sharing(sections, sum(expected), recovered_charges=recovered)
        worst = finite_max(worst, error(pred.voltages, expected), error(pred.transferred_charge, dt*reverse),
                    error([-r.value(d+".v", "end") for d in ds], expected),
                    error([-r.integral(d+".i") for d in ds], reverse*np.minimum(dt, snaps)))
    pre = [StackSection(DiodeLaw(), sharing_c=k*1e-9) for k in (2., 1., 3.)]
    step = reverse_charge_sharing(pre, 27., initial_voltages=[0, 5, 10], recovered_charges=[12e-9, 0, 0])
    return finite_max(worst, error(step.voltages, [0, 14, 13]), error(step.transferred_charge, 9e-9)), 1e-9


def test_loaded_hard_commutation():
    """An upper channel of R drives a lower recovering rectifier and current load IF.
    While the diode stores charge, node=0, channel current=B/R, reverse current=B/R−IF.
    After snap, Csum dv/dt=(B−R IF−v)/R. Subtracting DC conduction from Ri_ch² gives
    excess heating ∫(B+R IF−v) Csum dv plus R*((B/R)²−IF²)*tsnap during storage.
    """
    bus, ron, pre, window = 24., 2., 23e-9, 48e-9
    v = np.array([0., 2., 8., 17., 24.])
    cl = np.array([2.4, 1.55, .75, .48])*1e-9
    ch = np.array([1.4, 1.1, .6, .36])*1e-9
    low = ChargeCurve(v, np.r_[0., np.cumsum(np.diff(v)*cl)])
    half = ChargeCurve(v, np.r_[0., np.cumsum(np.diff(v)*ch/2)])
    high = MosfetCaps(half, half, ChargeCurve.linear(1e-9))
    worst = 0.
    for forward, tau in ((1.5, None), (1.5, 40e-9), (3.5, 60e-9)):
        reverse = bus/ron-forward
        ts = tau*math.log1p(forward/reverse) if tau else 0.
        target = bus-ron*forward
        def integrals(stop):
            if stop == target:
                return math.inf, 0.
            points = np.unique(np.r_[0., stop, v[(v>0)&(v<stop)], (bus-v)[(bus-v>0)&(bus-v<stop)]])
            time = extra = 0.
            for a, b in zip(points[:-1], points[1:]):
                mid = (a+b)/2
                cap = cl[np.searchsorted(v[1:-1],mid)]+ch[np.searchsorted(v[1:-1],bus-mid)]
                time += ron*cap*math.log1p((b-a)/(target-b))
                extra += (bus+ron*forward-mid)*cap*(b-a)
            return time, extra
        stop = brentq(lambda x: integrals(x)[0]-(window-ts), 0., target, xtol=1e-14)
        heat = ron*forward**2*window + ron*((bus/ron)**2-forward**2)*ts + integrals(stop)[1]
        c = P.Circuit()
        c.V("bus", "b", 0, bus)
        c.I("load", "x", 0, forward)
        add_mosfet(c, "upper", "b", "x", level=2, gate="g", channel=Channel(ron), caps=high, vds0=bus)
        add_diode(c, "rect", 0, "x", DiodeLaw(tau=tau), junction=low, stored_charge=(tau or 0.)*forward)
        period = 120e-9
        sim = P.Simulator(c, period, {"g":[(pre, period)]}, steps=72, tol_event=1e-20)
        sim.rec_steps_max = 1
        first = sim.transient(pre)
        r = sim.transient(pre+window, t0=pre, x0=first.x1, key0=first.final_key, gv0=first.final_gv)
        assert not first.info["start_jumps"] and not r.info["start_jumps"]
        worst = finite_max(worst, error(r.energy("upper"), heat), error(r.value("v(x)", "end"), stop),
                    error(-r.integral("rect.i"), reverse*ts, reverse*window), r.balance()["rel"])
    return worst, 1e-9


def test_grading_redistribution():
    """After a fast bus step, equal series currents impose
    (C1(v)+C2(B−v))*dv/dt = G2*B−(G1+G2)*v on the first reverse voltage.
    It moves exponentially toward its resistive division on each CQ interval.
    Start at independently solved equal charge and follow both changing stresses.
    """
    bus = 120.
    v1, v2 = np.array([0.,30.,60.,120.]), np.array([0.,20.,60.,120.])
    cj1, cj2 = np.array([1.,.6,.3])*1e-9, np.array([3.,1.8,1.])*1e-9
    c1, c2 = cj1+.1e-9, cj2+.25e-9
    q_table = lambda v, c: np.r_[0., np.cumsum(np.diff(v)*c)]
    sections = [StackSection(DiodeLaw(roff=12e6),ChargeCurve(v1,q_table(v1,cj1)),.6e6,.1e-9),
                StackSection(DiodeLaw(roff=24e6),ChargeCurve(v2,q_table(v2,cj2)),2.4e6,.25e-9)]
    initial = brentq(lambda x: np.interp(x,v1,q_table(v1,c1))-np.interp(bus-x,v2,q_table(v2,c2)),0.,bus)
    g1, g2 = 1/.6e6+1/12e6, 1/2.4e6+1/24e6
    target = bus*g2/(g1+g2)
    knots = np.unique(np.r_[v1, bus-v2])
    ends = [*knots[(target < knots)&(knots < initial)][::-1], target]
    def expected(t):
        a = initial
        for b in ends:
            half = (a+b)/2
            cap = c1[np.searchsorted(v1[1:-1],half)]+c2[np.searchsorted(v2[1:-1],bus-half)]
            tau = cap/(g1+g2)
            duration = math.inf if b == target else tau*math.log((a-target)/(b-target))
            if t <= duration:
                return target+(a-target)*math.exp(-t/tau)
            t -= duration
            a = b
    c = P.Circuit()
    diodes = add_stack(c,"s",0,"bus",sections,reverse_voltages=[initial,bus-initial])
    c.V("rail","bus",0,bus)
    end = .006
    r = P.Simulator(c,end,steps=120,tol_event=1e-16).transient(end)
    t, first = r.samples(diodes[0]+".v")
    ref = np.array([expected(i) for i in t])
    assert not r.info["start_jumps"]
    return finite_max(error(-first,ref,bus), error(-r.samples(diodes[1]+".v")[1],bus-ref,bus),
               error(dc_sharing(sections,bus)[0],target)), 1e-9


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
