"""Exact conduction angles of a doubler with continuous sinusoidal excitation and DC load."""
import math

import numpy as np

from pwlx.analytic.reference import bisect_zero


def sine_start(amplitude,cap,current):
    """Initial storage voltage at the negative trough of the ideal periodic drive (omega=1)."""
    slope = current/cap
    beta = math.acos(-slope/amplitude)
    packet_v = 2*math.pi*slope
    def balance(alpha):
        return amplitude*(math.sin(beta)-math.sin(alpha))+slope*(beta-alpha)-2*packet_v
    alpha = bisect_zero(balance,-math.pi/2,beta)
    ta = alpha+math.pi/2
    va = amplitude*(1+math.sin(alpha))
    return va+slope*ta,ta,va


def oscillation(v,dv,frequency,t):
    angle = frequency*t
    return (v*np.cos(angle)+dv/frequency*np.sin(angle),
            dv*np.cos(angle)-frequency*v*np.sin(angle))


def wave(times,impedance,amplitude,cap,current):
    """Generator, pump and reservoir trajectories on the first cycle and its final trough."""
    initial,ta,va = sine_start(amplitude,cap,current)
    slope = current/cap
    ga,dga = oscillation(-amplitude,0.,1.,ta)
    high_omega = 1/math.sqrt(1+impedance*cap/2)
    high_slope = (dga-impedance*current/2)/(1+impedance*cap/2)
    def high(dt):
        return oscillation(ga,high_slope,high_omega,dt)
    high_width = bisect_zero(lambda dt: cap*high(dt)[1]+current,0.,math.pi/high_omega)
    crest = bisect_zero(lambda dt: cap*high(dt)[1]-current,0.,high_width)
    tb = ta+high_width
    gb,dgb = high(high_width)
    vb = va+(gb-ga-slope*high_width)/2
    ub = vb-gb
    tmin = math.pi+math.atan2(dgb,gb)
    free_width = bisect_zero(lambda dt: oscillation(gb,dgb,1.,dt)[0]+ub,0.,tmin)
    tc = tb+free_width
    gc,dgc = oscillation(gb,dgb,1.,free_width)
    low_omega = 1/math.sqrt(1+impedance*cap)
    low_slope = dgc/(1+impedance*cap)
    def low(dt):
        return oscillation(gc,low_slope,low_omega,dt)
    low_width = bisect_zero(lambda dt: low(dt)[1],0.,math.pi/(2*low_omega))
    td = tc+low_width
    gd = low(low_width)[0]
    t = np.atleast_1d(np.asarray(times,dtype=float))
    g = -amplitude*np.cos(t)
    v = initial-slope*t
    u = np.full_like(t,amplitude)
    active = (ta <= t) & (t < tb)
    g[active] = high(t[active]-ta)[0]
    v[active] = va+(g[active]-ga-slope*(t[active]-ta))/2
    u[active] = v[active]-g[active]
    after = t >= tb
    v[after] = vb-slope*(t[after]-tb)
    g[after] = oscillation(gb,dgb,1.,t[after]-tb)[0]
    u[after] = ub
    reset = (tc <= t) & (t < td)
    g[reset] = low(t[reset]-tc)[0]
    u[reset] = -g[reset]
    done = t >= td
    g[done] = gd*np.cos(t[done]-td)
    u[done] = -gd
    peak = va+(high(crest)[0]-ga-slope*crest)/2
    return np.array([g,u,v]),np.array([ta,tb,tc,td]),peak,ta+crest
