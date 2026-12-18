"""Capacitor-input rectifiers driven by an initially energized sinusoidal tank."""
import math

import numpy as np
import pwlsim as P

from pwlx.analytic.reference import affine_map, bisect_zero, modal_moments, scalar_response


def rectifier_simulator(bridge, impedance, load, capacitance, amplitude, initial, *, drop=0., diode_r=0.,
                        precision=None):
    """The unloaded generator has angular frequency 1 rad/s and impedance Z ohms."""
    c = P.Circuit()
    c.C("Cg", "s", "0", 1 / impedance)
    c.L("Lg", "s", "0", impedance, i0=-amplitude / impedance)
    if bridge:
        c.XF("X", [("s", "0", 1), ("a", "0", 0.5), ("0", "b", 0.5)])
        c.D("Ap", "a", "p", drop, diode_r, np.inf)
        c.D("An", "n", "a", drop, diode_r, np.inf)
        c.D("Bp", "b", "p", drop, diode_r, np.inf)
        c.D("Bn", "n", "b", drop, diode_r, np.inf)
        c.R("Rp", "p", "0", load / 2)
        c.R("Rn", "0", "n", load / 2)
        c.C("Co", "p", "n", capacitance, v0=initial)
    else:
        c.D("Ap", "s", "p", drop, diode_r, np.inf)
        c.R("R", "p", "0", load)
        c.C("Co", "p", "0", capacitance, v0=initial)
    return P.Simulator(c, 2 * math.pi, steps=64, precision=precision)


def sine_angles(bridge, load, capacitance):
    """Ideal-source turn-on and turn-off angles in [0, pi] and v(0)/Vpk."""
    tau = load * capacitance
    repeat = math.pi if bridge else 2 * math.pi
    beta = math.pi - math.atan(tau)
    initial = math.sin(beta) * math.exp(-(repeat - beta) / tau)
    alpha = bisect_zero(lambda t: math.sin(t) - initial * math.exp(-t / tau), 0., math.pi / 2)
    return alpha, beta, initial


def rectifier_wave(t, bridge, impedance, load, capacitance, amplitude, initial):
    """Exact off/on segments, diode angles and both source and load voltages."""
    t = np.atleast_1d(np.asarray(t,dtype=float))
    output, generator = np.empty_like(t), np.empty_like(t)
    tau = load * capacitance
    cg = 1 / impedance
    total = cg + capacitance
    decay = 1 / (2 * load * total)
    omega2 = 1 / (impedance * total)
    start, s0, ds0, v0 = 0., 0., amplitude, initial
    edges = []

    def write_off(stop):
        active = (t >= start) & (t <= stop)
        dt = t[active] - start
        generator[active] = s0 * np.cos(dt) + ds0 * np.sin(dt)
        output[active] = v0 * np.exp(-dt / tau)

    for j, sign in enumerate((1, -1) if bridge else (1,)):
        def mismatch(time):
            dt = time - start
            return sign * (s0 * math.cos(dt) + ds0 * math.sin(dt)) - v0 * math.exp(-dt / tau)
        turn_on = bisect_zero(mismatch, start, (j + 0.6) * math.pi)
        write_off(turn_on)
        delta = turn_on - start
        v_on = v0 * math.exp(-delta / tau)
        incoming = sign * (-s0 * math.sin(delta) + ds0 * math.cos(delta))
        slope = (cg * incoming - v_on / load) / total

        def current(dt):
            v, dv = scalar_response(decay, omega2, v_on, slope, dt)
            return capacitance * dv + v / load
        width = bisect_zero(current, 0., math.pi)
        turn_off = turn_on + width
        active = (t >= turn_on) & (t <= turn_off)
        output[active] = scalar_response(decay, omega2, v_on, slope, t[active] - turn_on)[0]
        generator[active] = sign * output[active]
        v0, dv = scalar_response(decay, omega2, v_on, slope, width)
        s0, ds0 = sign * v0, sign * (total * dv + v0 / load) / cg
        edges.append((turn_on, turn_off))
        start = turn_off
    write_off(2 * math.pi)
    return generator, output, np.array(edges)


def lossy_sine_angles(bridge,load,cap,amplitude,diode_r,drop):
    """On-state sinusoidal particular solution and off-state RC together determine both angles."""
    count = 2 if bridge else 1
    path_r,vf = count*diode_r,count*drop
    tau = load*cap
    spacing = math.pi if bridge else 2*math.pi
    b = 1/(path_r*cap)
    a = b+1/tau
    def rail(t):
        return amplitude*math.sin(t)-vf
    def particular(t):
        return b*amplitude*(a*math.sin(t)-math.cos(t))/(a*a+1)-b*vf/a
    def onset(beta):
        return bisect_zero(lambda t: rail(t)-rail(beta)*math.exp(-(spacing+t-beta)/tau),
                           math.asin(vf/amplitude),math.pi/2)
    def release(beta):
        alpha = onset(beta)
        terminal = particular(beta)+(rail(alpha)-particular(alpha))*math.exp(-a*(beta-alpha))
        return terminal-rail(beta)
    beta = bisect_zero(release,math.pi/2,math.pi-math.asin(vf/amplitude)-1e-8)
    alpha = onset(beta)
    initial = rail(beta)*math.exp(-(spacing-beta)/tau)
    return alpha,beta,initial


def lossy_rectifier_wave(t,bridge,impedance,load,cap,amplitude,diode_r,drop):
    """Signed generator and storage modes with a finite forward threshold and slope."""
    t = np.atleast_1d(np.asarray(t,dtype=float))
    count = 2 if bridge else 1
    path_r,vf = count*diode_r,count*drop
    _,_,initial = lossy_sine_angles(bridge,load,cap,amplitude,diode_r,drop)
    cg,tau = 1/impedance,load*cap
    a = np.array([[-1/(cg*path_r),-1/cg,1/(cg*path_r)],[1/impedance,0.,0.],
                  [1/(cap*path_r),0.,-(1/path_r+1/load)/cap]])
    b = np.array([vf/(cg*path_r),0.,-vf/(cap*path_r)])
    current_row = np.array([1.,0.,-1.,-vf])/path_r
    vg,vc = np.empty_like(t),np.empty_like(t)
    start,s0,ds0,out0 = 0.,0.,amplitude,initial
    edges,losses = [],[]
    def free(time):
        d = time-start
        return (s0*np.cos(d)+ds0*np.sin(d),-s0*np.sin(d)+ds0*np.cos(d),out0*np.exp(-d/tau))
    def blocked(stop):
        mask = (t>=start)&(t<=stop)
        vg[mask],_,vc[mask] = free(t[mask])
    for j,sign in enumerate((1.,-1.) if bridge else (1.,)):
        def off_gap(time):
            g,_,v = free(time)
            return sign*g-v-vf
        on = bisect_zero(off_gap,start,(j+0.6)*math.pi)
        blocked(on)
        g,dg,v = free(on)
        x0 = np.array([sign*g,-sign*cg*dg,v])
        def state(dt):
            phi,add = affine_map(a,b,dt)
            return phi@x0+add
        def current(dt):
            y = state(dt)
            return (y[0]-y[2]-vf)/path_r
        duration = bisect_zero(current,0.01,math.pi)
        end = on+duration
        for k in np.flatnonzero((t>=on)&(t<=end)):
            y = state(t[k]-on)
            vg[k],vc[k] = sign*y[0],y[2]
        first,square = modal_moments(a,b,duration,x0)
        q,iq = current_row@first,current_row@square@current_row
        losses.append(drop*q+diode_r*iq)
        y = state(duration)
        s0,ds0,out0,start = sign*y[0],-sign*y[1]/cg,y[2],end
        edges.append((on,end))
    blocked(2*math.pi)
    return vg,vc,np.array(edges),losses


def multiplier(stages, amplitude, capacitance, charge, load_mode, width=0.025, source_ratio=None, reverse_stages=False,
               precision=None):
    """Half-wave Cockcroft-Walton ladder. One-second clock, bipolar charge windows."""
    c = P.Circuit()
    c.V("E", "plus", "0", amplitude)
    c.V("N", "0", "minus", amplitude)
    for switch, rail in (("H", "plus"), ("Z", "0"), ("B", "minus")):
        c.SW(switch, rail, "rail" if source_ratio is not None else "drive", 0., np.inf, gate=switch)
    if source_ratio is not None:
        c.R("sourceR", "rail", "drive", width / (100 * capacitance))
        c.C("Cdrive", "drive", "0", capacitance)
    gates = {"H": [(0.1, 0.1 + width)], "B": [(0.6, 0.6 + width)],
             "Z": [(0., 0.1), (0.1 + width, 0.6), (0.6 + width, 1.)]}
    stage_numbers = range(stages,0,-1) if reverse_stages else range(1,stages+1)
    for j in stage_numbers:
        pump = "drive" if j==1 else f"p{j-1}"
        store = "0" if j==1 else f"s{j-1}"
        p, s = f"p{j}", f"s{j}"
        c.C(f"P{j}", p, pump, capacitance)
        c.C(f"S{j}", s, store, capacitance)
        forward_r = (width / (1000 * capacitance) if source_ratio is None
                     else width / (100 * capacitance * source_ratio))
        c.D(f"clamp{j}", store, p, 0., forward_r, np.inf)
        c.D(f"transfer{j}", p, s, 0., forward_r, np.inf)
    store = f"s{stages}"
    if load_mode == "dc":
        c.I("J", store, "0", charge)
    elif charge:
        pulses = [(0.30, 0.45)] if load_mode == "early" else [(0.30, 0.375), (0.80, 0.875)]
        c.I("J", "sink", "0", charge / 0.15)
        c.SW("draw", store, "sink", 0., np.inf, gate="draw")
        c.SW("bypass", "0", "sink", 0., np.inf, gate="bypass")
        gates["draw"] = pulses
        gates["bypass"] = list(zip([0.] + [b for _, b in pulses], [a for a, _ in pulses] + [1.]))
    return P.Simulator(c, 1., gates, steps=24, precision=precision)


def packet_levels(stages, amplitude, charge_per_cap, early_fraction):
    """Smoothing capacitor levels just after high transfer and just before the next transfer."""
    n = np.arange(stages, 0, -1)
    high = np.empty(stages)
    high[0] = 2 * amplitude - stages * charge_per_cap
    for j in range(1, stages):
        high[j] = high[j-1] - (2 * n[j] + early_fraction) * charge_per_cap
    pre = high - n * charge_per_cap
    return high, pre
