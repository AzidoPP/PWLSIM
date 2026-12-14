"""Independent channel, charge, work and gate-drive checks on stamped MOSFETs."""

from tests.support.numeric import finite_max
from .checks import error, run
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import pwlsim as P
from pwlx.devices import (Channel, ChargeCurve, DiodeLaw, MillerGate, MosfetCaps, add_mosfet,
                          hard_edge_loss, zvs_energy)


def caps(scale):
    return MosfetCaps(ChargeCurve([0, 4, 16, 40], scale*1e-9*np.array([0, 8, 18, 30])),
                      ChargeCurve([0, 3, 40], scale*1e-9*np.array([0, 1, 5])),
                      ChargeCurve.linear(scale*1e-9))


def table_work(cap, v):
    """Independent ∫v dQ by trapezoids in charge over each measured subinterval."""
    knots = [0., *[x for x in cap.voltage if 0 < x < v], v]
    q = np.interp(knots, cap.voltage, cap.charge)
    return np.trapz(knots, q)


def test_scheduled_channel_and_body():
    """Ohm's law on the two clock intervals. The reverse-polarity load sees the body drop."""
    worst = 0.
    for level in (0, 1):
        for temp in (-10., 25., 100.):
            c = P.Circuit()
            c.V("supply", "p", 0, 10.)
            c.R("load", "n", 0, 4.)
            add_mosfet(c, "Q", "p", "n", level=level, gate="g", channel=Channel(.5, tempco=.004),
                       body=DiodeLaw(.75, .25), temperature_c=temp)
            on = (1+.004*(temp-25))*.5 if level else 0.
            r = P.Simulator(c, 1e-3, {"g": [(0, .4e-3)]}).transient(1e-3)
            current = 10/(4+on)
            worst = finite_max(worst, error(r.avg("Q.i"), .4*current),
                        error(r.power("Q"), .4*current**2*on, 10*current),
                        r.balance()["rel"])
            if level:
                c.set("supply", -10.)
                reverse = P.Simulator(c, 1e-3, {"g": 0}).transient(1e-3)
                worst = finite_max(worst, error(reverse.avg("Q.body.i"), (10-.75)/(4+.25)))
    return worst, 1e-12


def test_terminal_capacitance_extraction():
    """At Vgs=0, grounded gate gives Coss=Cds+Cgd. Grounded drain gives Ciss=Cgs+Cgd.
    The off-diagonal admittance is -jw Crss. Each voltage interval uses its mean C.
    """
    v = np.array([0., 2., 8., 32.])
    cr = np.array([.6, .4, .20, .12])*1e-9
    co = np.array([3.3, 2.6, 1.80, 1.30])*1e-9
    ci = 2.2e-9 + cr
    cs = MosfetCaps.from_terminal_cv(v, co, cr, ci, 3, gate_bias_vds=8.)
    f = 2e5
    jw = 2j*np.pi*f
    c = P.Circuit()
    c.V("dv", "d", 0, 0)
    c.V("gv", "g", 0, 0)
    add_mosfet(c, "Q", "d", 0, level=2, gate="clk", gate_pin="g", caps=cs, channel=Channel(.1))
    tied = P.Circuit()
    tied.V("v","d",0,0)
    add_mosfet(tied, "Q", "d", 0, level=2, gate="clk", caps=cs, channel=Channel(.1))
    worst = 0.
    for j in range(3):
        bias = {"Q.ds": (v[j]+v[j+1])/2, "Q.gd": (v[j]+v[j+1])/2}
        a = P.ac_analysis(c, f, {"dv": 1}, bias=bias)
        b = P.ac_analysis(c, f, {"gv": 1}, bias=bias)
        port = P.ac_analysis(tied, f, {"v":1}, bias=cs.biases("Q", (v[j]+v[j+1])/2))
        worst = finite_max(worst, error(-port.i("v")/jw,np.mean(co[j:j+2])),
                    error(-a.i("dv")/jw, np.mean(co[j:j+2])),
                    error(a.i("gv")/jw, np.mean(cr[j:j+2])),
                    error(-b.i("gv")/jw, np.mean(ci[j:j+2])))
    return worst, 1e-12


def bridge(bus, low, high, *, vf=.5):
    c = P.Circuit()
    c.V("bus", "b", 0, bus)
    for name, d, s, g, cs, v in (("H", "b", "n", "h", high, bus), ("L", "n", 0, "l", low, 0)):
        add_mosfet(c, name, d, s, level=2, gate=g, channel=Channel(1.5),
                   body=DiodeLaw(vf, .25), caps=cs, vds0=v)
    return c


def test_hard_edges_and_frequency():
    """Turning on one channel discharges its own E. Charging its partner dissipates
    V*Q_partner-E_partner. Each edge fully settles, so P=f*(E_rise+E_fall).
    """
    bus = 36.
    low, high = caps(.9), caps(1.3)
    qlo, qhi = (sum(np.interp(bus, c.voltage, c.charge) for c in (cs.ds, cs.gd)) for cs in (low, high))
    elo, ehi = (sum(table_work(c, bus) for c in (cs.ds, cs.gd)) for cs in (low, high))
    rise, fall = ehi + bus*qlo-elo, elo + bus*qhi-ehi
    worst = 0.
    for f in (1e5, 5e5, 1e6):
        period = 1/f
        c = bridge(bus, low, high)
        sim = P.Simulator(c, period, P.halfbridge(period, names=("h", "l")), steps=128, tol_event=1e-20)
        # Each recorded step gets its own work integral. This limits cancellation of DC
        # terms in settled charge states. reproduce_recording.py isolates the recorder effect.
        sim.rec_steps_max = 1
        r = sim.transient(period)
        worst = finite_max(worst, error(r.energy("H"), rise), error(r.energy("L"), fall),
                    error(-r.power("bus"), f*(rise+fall)), r.balance()["rel"])
    worst = finite_max(worst, error(hard_edge_loss(high.output_curve(), low.output_curve(), bus), rise))
    return worst, 1e-9


def test_resonant_zvs_boundary():
    """For L between ground and node, integrate d(L i²/2)=-v(Clo+C_hi)dv.
    U(v)=Elo(v)+Ehi(B-v)-Ehi(B)+B[Qhi(B)-Qhi(B-v)]. Below threshold
    U(vmax)=Li0²/2. Above threshold the rest is kinetic energy at rail arrival.
    """
    bus, inductance = 36., 3e-6
    low, high = caps(.9), caps(1.3)
    def potential(v):
        total = sum(table_work(c, v) for c in (low.ds, low.gd))
        for c in (high.ds, high.gd):
            total += table_work(c, bus-v)-table_work(c, bus)
            total += bus*(np.interp(bus, c.voltage, c.charge)-np.interp(bus-v, c.voltage, c.charge))
        return total
    threshold = potential(bus)
    worst = error(zvs_energy(low.output_curve(), high.output_curve(), bus, 0., bus), threshold)
    for factor in (.82, 1.18):
        initial = factor * math.sqrt(2*threshold/inductance)
        c = bridge(bus, low, high, vf=0.)
        c.L("comm", 0, "n", inductance, i0=initial)
        r = P.Simulator(c, 280e-9, {"h": 0, "l": 0}, steps=180, tol_event=1e-20).transient(280e-9)
        hits = [e["t"] for e in r.switching("H.body") if e["new"]]
        if factor < 1:
            assert not hits
            peak = brentq(lambda v: potential(v)-inductance*initial**2/2, 0, bus)
            worst = finite_max(worst, error(r.peak("v(n)")["max"], peak))
        else:
            assert hits
            t, i = r.wave("comm.i")
            at_rail = np.interp(hits[0], t, i)
            worst = finite_max(worst, error(at_rail, math.sqrt(initial**2-2*threshold/inductance)))
    return worst, 1e-9


def miller_cycle(band=.15, ls=0., capacitances=None, rg=20., load_current=2.):
    bus, period = 36., 600e-9
    c = P.Circuit()
    c.V("bus", "b", 0, bus)
    c.I("load", "b", "d", load_current)
    c.D("free", "d", "b", 0, .05, math.inf)
    c.V("logic", "u", 0, 10.)
    c.SW("pullup", "u", "gp", 0, math.inf, "on")
    c.SW("pulldown", "gp", 0, 0, math.inf, "off")
    cs = capacitances or MosfetCaps(*(ChargeCurve.linear(k*1e-9) for k in (.5, .3, 1.)))
    ctl = add_mosfet(c, "Q", "d", 0, level=3, gate_pin="gp", channel=Channel(.15),
                     body=DiodeLaw(.75, .2), caps=cs, driver=MillerGate(rg, 2., 4., band, 40.),
                     source_inductance=ls, vds0=bus)
    # Isolated detectors register the first crossing of each drain-voltage limit.
    for name in ("hi", "lo"):
        c.SW(name, "u", "mark"+name, 0, math.inf, name)
        c.R("read"+name, "mark"+name, 0, 1e9)
    gates = P.halfbridge(period, names=("on", "off"))
    sim = P.Simulator(c, period, {**gates, **ctl.initial}, steps=160, tol_event=1e-18)
    ctl.attach(sim)
    for name, v in (("hi", bus*.9), ("lo", bus*.1)):
        for rising, val in ((-1, 1), (1, 0)):
            sim.add_trigger(name+str(val), "v(d)", name, val, direction=rising, const=-v)
    return sim.transient(period, nsamp=100)


def slew_durations(result):
    """Measured drain 90–10% and 10–90% times from the two isolated detectors."""
    intervals = []
    for value, first, last in ((1, "hi", "lo"), (0, "lo", "hi")):
        after = 0 if value else result.T/2
        a = next(e["t"] for e in result.switching(first) if e["new"] == value and e["t"] > after)
        b = next(e["t"] for e in result.switching(last) if e["new"] == value and e["t"] > a)
        intervals.append(b-a)
    return intervals


def test_miller_plateau_time():
    """Gate KCL at constant plateau gives Δt=Rg*Cgd*ΔVd/|Vdrive-Vp|.
    A finite band b adds ≤(Cgs+Cgd)*b endpoint charge and b/2 gate-drive error.
    Check both edge polarities using the resulting a priori time bounds.
    """
    b = .15
    r = miller_cycle(b)
    worst = 0.
    for duration, headroom in zip(slew_durations(r), (6.,4.)):
        ideal = 20*.3e-9*28.8/headroom
        bound = ((1+1.3e-9*b/(.3e-9*28.8))/(1-b/(2*headroom)) - 1)*ideal
        worst = finite_max(worst, error(duration, ideal, bound))
    return worst, 1.


def test_miller_cycle_work():
    """Integrated terminal work equals dissipation plus endpoint E_C and E_L.
    Exercise both gate edges with a shared source inductance and a separate driver supply.
    """
    r = miller_cycle(band=.24, ls=.8e-9)
    assert len(r.switching("Q")) > 2 and r.energy("Q.rg") > 0 and r.energy("Q") > 0
    return finite_max(r.balance()["rel"], r.balance()["storage_check"]), 1e-10


def test_miller_parameter_range():
    """For each load, drive resistance and band, gate KCL bounds the time by
    Rg*(Qgd ± Ciss*band)/(headroom ∓ band/2). This tests the model over a
    fourfold band range and two load levels in both switching directions.
    """
    qgd, cin = 28.8*.3e-9, 1.3e-9
    worst = 0.
    for band, rg, load in ((.36,20.,2.),(.18,20.,2.),(.09,20.,2.),(.18,35.,3.6)):
        r = miller_cycle(band=band,rg=rg,load_current=load)
        for time, head in zip(slew_durations(r),(6.,4.)):
            centre = rg*qgd/head
            lower = rg*(qgd-cin*band)/(head+band/2)
            upper = rg*(qgd+cin*band)/(head-band/2)
            bound = centre-lower if time < centre else upper-centre
            worst = finite_max(worst, abs(time-centre)/bound)
    return worst, 1.


def test_load_limited_gate():
    """When IL−vd/Rweak is too small for (Cds+Cgd)*Vp/(Rg*Cgd), the strong
    channel releases and the gate falls below the plateau. During this segment
    the two physical node KCLs form an independent affine 2×2 ODE.
    """
    band, rg, load, weak = .18, 10., 1.5, 40.
    cds, cgd, cgs = .5e-9, .3e-9, 1e-9
    hi = 32.4
    assert load-hi/weak < (cds+cgd)*4/(rg*cgd)
    r = miller_cycle(band=band, rg=rg, load_current=load)
    end = next(e["t"] for e in r.switching("hi") if e["t"] > r.T/2 and not e["new"])
    released = [e for e in r.switching("Q") if r.T/2 < e["t"] < end][-1]
    assert not released["new"]
    assert not any(released["t"] < e["t"] < end for e in r.switching("Q.weak"))
    cmat = np.array([[cds+cgd,-cgd],[-cgd,cgd+cgs]])
    def derivative(t, state):
        return np.linalg.solve(cmat, [load-state[0]/weak, -state[1]/rg])
    def high_voltage(t, state):
        return state[0]-hi
    high_voltage.terminal = True
    high_voltage.direction = 1
    sol = solve_ivp(derivative, (0.,100e-9), [released["v_before"],4-band/2], events=high_voltage,
                    method="DOP853", rtol=1e-12, atol=1e-13)
    time = sol.t_events[0][0]
    vg = np.interp(end, *r.wave("Q.gs.v"))
    assert vg < 4-band/2
    return finite_max(error(end-released["t"],time), error(vg,sol.y_events[0][0,1])), 1e-9


def test_gate_threshold_delays():
    """With drain voltage fixed, exact gate charge has slope Cgs(vg)+Cgd(Vd−vg).
    Each interval takes Rg*Ceff*log[(Vdrv−va)/(Vdrv−vb)]. Check both threshold
    crossings as well as the fully enhanced and blocked terminal currents.
    """
    vg = np.array([-3., 0., 3., 6., 12.])
    vd = np.array([0., 2., 6., 16.])
    cg = np.array([1.2, 1.7, 2.3, 1.4])*1e-9
    cm = np.array([.6, .35, .12])*1e-9
    qg = np.r_[0., np.cumsum(cg*np.diff(vg))]
    cs = MosfetCaps(ChargeCurve.linear(.7e-9), ChargeCurve(vd, np.r_[0., np.cumsum(cm*np.diff(vd))]),
                    ChargeCurve(vg, qg-qg[1]))
    gate = MillerGate(17., 2.2, 4.3, .16, 80.)
    drain = 7.
    worst = 0.
    for initial, drive, sign in ((0.,12.,1), (10.,-1.,-1)):
        c = P.Circuit()
        c.V("drain", "d", 0, drain)
        c.V("drive", "g", 0, drive)
        ctl = add_mosfet(c, "Q", "d", 0, level=3, gate_pin="g", driver=gate,
                         channel=Channel(.3), caps=cs, vds0=drain, vgs0=initial)
        sim = P.Simulator(c, 500e-9, ctl.initial, tol_event=1e-20)
        ctl.attach(sim)
        r = sim.transient(500e-9)
        for name, level in (("Q.weak", gate.threshold), ("Q", gate.plateau)):
            stop = level+sign*gate.band/2
            knots = np.unique(np.r_[vg[1:-1], drain-vd[1:-1]])
            a, b = sorted((initial, stop))
            pts = np.r_[a, knots[(a < knots)&(knots < b)], b]
            expected = 0.
            for left, right in zip(pts[:-1], pts[1:]):
                m = (left+right)/2
                cap = cg[np.searchsorted(vg[1:-1],m)] + cm[np.searchsorted(vd[1:-1],drain-m)]
                expected += gate.resistance*cap*abs(math.log((drive-left)/(drive-right)))
            event, = r.switching(name)
            worst = finite_max(worst, error(event["t"], expected))
        want = drain/.3 if sign > 0 else 0.
        worst = finite_max(worst, error(r.value("Q.i + Q.weak.i", "end"), want, drain/.3))
    return worst, 1e-9


def test_common_source_gate_impedance():
    """With the drain grounded, intrinsic source sees Ls||Cds. The gate sees
    Cgd directly to ground in parallel with Cgs in series with that source load.
    The external gate resistor is in series with the resulting impedance.
    """
    ds, gd, gs, ls, rg = .8e-9, .2e-9, 1.7e-9, 4.2e-9, 3.3
    c = P.Circuit()
    c.V("drain", "d", 0, 0)
    c.V("drive", "g", 0, 0)
    caps = MosfetCaps(*(ChargeCurve.linear(x) for x in (ds, gd, gs)))
    add_mosfet(c, "Q", "d", 0, level=3, gate_pin="g", channel=Channel(.22),
               driver=MillerGate(rg,2.,4.,.14,35.), caps=caps, source_inductance=ls)
    f = np.geomspace(1e3, 2e9, 111)
    jw = 2j*np.pi*f
    z_source = 1/(jw*ds+1/(jw*ls))
    expected = rg+1/(jw*gd+1/(1/(jw*gs)+z_source))
    z = P.ac_analysis(c, f, {"drive": 1}).zin("drive")
    return error(z, expected, abs(expected)), 1e-11


def test_four_level_cycle_work():
    """Periodic external work equals channel, load and gate heat at every level.
    For the level-2 resistively fed drain, integrate the square of the RC
    step over its on-time. For the fixed-drain level-3 gate, gate heat equals
    Vdrive*Ciss*(Vg_high−Vg_low), and the two channel duties follow RC crossings.
    """
    period, duty, bus, load, ron = 1e-6, .43, 6., 3., 1.5
    caps = MosfetCaps(*(ChargeCurve.linear(x*1e-9) for x in (5.,1.,4.)))
    worst = 0.
    for level in range(4):
        c = P.Circuit()
        c.V("supply", "p", 0, bus)
        if level < 3:
            c.R("load", "p", "d", load)
            gates = {"clk":[(0, duty*period)]}
            ctl = add_mosfet(c, "q", "d", 0, level=level, gate="clk", channel=Channel(ron),
                             body=DiodeLaw(.7,.2), caps=caps, vds0=bus)
        else:
            c.V("drive", "u", 0, 10.)
            c.SW("up", "u", "g", 0, math.inf, "hi")
            c.SW("down", "g", 0, 0, math.inf, "lo")
            gates = P.halfbridge(period, duty, names=("hi","lo"))
            ctl = add_mosfet(c, "q", "p", 0, level=3, gate_pin="g", channel=Channel(ron),
                             body=DiodeLaw(.7,.2), caps=caps, driver=MillerGate(20.,2.1,4.2,.2,30.), vds0=bus)
        sim = P.Simulator(c, period, {**gates, **ctl.initial}, steps=90, tol_event=1e-21)
        ctl.attach(sim)
        r = sim.transient(period) if level < 2 else sim.steady_state(tol=1e-12, n_init=4, max_iter=20)
        supplied = -r.energy("supply")
        heat = r.energy("q")
        if level < 3:
            heat += r.energy("load")
            on, target = duty*period, bus*ron/(load+ron)
            if level == 2:
                tau = 6e-9/(1/load+1/ron)
                a, b = math.exp(-on/tau), math.exp(-(period-on)/(load*6e-9))
                dv = (bus*(1-b)+b*target*(1-a))/(1-a*b)-target
                q_heat = (target**2*on+2*target*dv*tau*(1-a)+dv**2*tau*(1-a*a)/2)/ron
            else:
                q_heat = ron*(bus/(ron+load))**2*on if level else 0.
            worst = finite_max(worst, error(r.energy("q"), q_heat, supplied))
        else:
            supplied -= r.energy("drive")
            heat += r.energy("q.weak")+r.energy("q.rg")
            tau = 20*5e-9
            a, b = math.exp(-duty*period/tau), math.exp(-(1-duty)*period/tau)
            high = 10*(1-a)/(1-a*b)
            low = high*b
            gate_work = 10*5e-9*(high-low)
            worst = finite_max(worst, error(r.energy("q.rg"), gate_work))
            for name, crossing, resistance in (("q",4.2,ron/(1-ron/30)), ("q.weak",2.1,30.)):
                delay_on = tau*math.log((10-low)/(10-crossing-.1))
                delay_off = tau*math.log(high/(crossing-.1))
                duration = duty*period+delay_off-delay_on
                worst = finite_max(worst, error(r.energy(name), bus**2*duration/resistance, supplied))
        worst = finite_max(worst, error(heat, supplied), abs(r.stored_energy()-r.stored_energy(which="start"))/supplied)
    return worst, 1e-12


def test_floating_gate_half_bridge():
    """The upper gate supply returns to the moving midpoint. Its on-state
    external voltage is Vm+Vdrive, while its intrinsic Vgs is Vdrive.
    A resistive load gives Vm=B*Rload/(Rload+Ron) high and zero low.
    Verify external work and continuation through a triggered transition.
    """
    period, dead, bus, load = 4e-6, .35e-6, 18., 18.
    c = P.Circuit()
    c.V("rail","b",0,bus)
    c.R("load","x",0,load)
    caps = MosfetCaps(*(ChargeCurve.linear(k*1e-9) for k in (.7,.12,1.8)))
    gates = P.halfbridge(period,dead=dead,names=("hi","lo"))
    gates.update(not_hi=[(0,dead),(.5*period,period)], not_lo=[(0,.5*period+dead)])
    devices = []
    for name, d, s, logic, vds, vgs in (("H","b","x","hi",bus,0.), ("L","x",0,"lo",0.,10.)):
        c.V(name+"drv",name+"supply",s,10.)
        c.SW(name+"up",name+"supply",name+"pin",0,math.inf,logic)
        c.SW(name+"dn",name+"pin",s,0,math.inf,"not_"+logic)
        ctl = add_mosfet(c,name,d,s,level=3,gate_pin=name+"pin",channel=Channel(.3),caps=caps,
                         body=DiodeLaw(.6,.1),driver=MillerGate(12,1.8,3.8,.25,60.),vds0=vds,vgs0=vgs)
        gates.update(ctl.initial)
        devices.append(ctl)
    sim = P.Simulator(c,period,gates,steps=160,tol_event=1e-20)
    for device in devices:
        device.attach(sim)
    r = sim.transient(period,nsamp=200)
    upper = bus*load/(load+.3)
    worst = r.balance()["rel"]
    for t, expected in ((.45*period,[upper,10.,0.,upper+10]), (.95*period,[0.,0.,10.,0.])):
        actual = [np.interp(t,*r.wave(sig)) for sig in ("v(x)","H.gs.v","L.gs.v","v(Hpin)")]
        worst = finite_max(worst, error(actual,expected,bus))
    cut = r.switching("H")[0]["t"]+1e-9
    first = sim.transient(cut)
    last = sim.transient(period,t0=cut,x0=first.x1,key0=first.final_key,gv0=first.final_gv,
                         pending0=first.final_pending,suppress0=first.final_suppress)
    scale = -r.energy("rail")-r.energy("Hdrv")-r.energy("Ldrv")
    for n in ("rail","load","H","L","H.rg","L.rg","Hdrv","Ldrv"):
        worst = finite_max(worst, error(first.energy(n)+last.energy(n),r.energy(n),scale))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
