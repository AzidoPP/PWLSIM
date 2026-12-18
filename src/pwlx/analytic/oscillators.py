"""One-gate relaxation oscillators with capacitor-voltage or winding-current thresholds."""
import math

import numpy as np
import pwlsim as P

from pwlx.analytic.reference import affine_map, bisect_zero


def shunt_relay(low, high, *, capacitance=1., initial=1.8, period=1., delay=0., precision=None):
    """1 A charges C. A closed switch connects a 1 ohm shunt across C."""
    c = P.Circuit()
    c.I("J", "0", "x", 1.)
    c.C("C", "x", "0", capacitance, v0=initial)
    c.R("R", "r", "0", 1.)
    c.SW("Q", "x", "r", 0., np.inf, gate="g")
    sim = P.Simulator(c, period, {"g": 0}, steps=40, precision=precision)
    sim.add_trigger("upper", "C.v", "g", 1, direction=1, const=-high, delay=delay)
    sim.add_trigger("lower", "C.v", "g", 0, direction=-1, const=-low, delay=delay)
    return sim


def resonant_relay(half_time, precision=None):
    """A symmetric RLC relay with current thresholds obtained from its exact half-turn map."""
    voltage, inductance, cap, resistance = 3.,0.4,0.16,0.7
    matrix = np.array([[-resistance/inductance,-1/inductance],[1/cap,0.]])
    source = np.array([voltage/inductance,0.])
    phi,add = affine_map(matrix,source,half_time)
    lower = np.linalg.solve(np.eye(2)+phi,-add)
    c = P.Circuit()
    c.V("P","p","0",voltage)
    c.V("N","0","n",voltage)
    c.SW("H","p","s",0.,np.inf,gate="g")
    c.SW("B","s","n",np.inf,0.,gate="g")
    c.L("L","s","r",inductance)
    c.R("R","r","o",resistance)
    c.C("C","o","0",cap)
    sim = P.Simulator(c,2*half_time,{"g":1},steps=41,precision=precision)
    sim.add_trigger("upper","L.i","g",0,direction=1,const=lower[0])
    sim.add_trigger("lower","L.i","g",1,direction=-1,const=-lower[0])
    return sim,matrix,source,lower


def first_unreachable_edge(matrix, source, limit):
    """Cold-start crossings followed by the first signed current maximum below the threshold."""
    alpha = -matrix[0,0]/2
    omega = math.sqrt(np.linalg.det(matrix)-alpha**2)
    x, sign, time = np.zeros(2), 1., 0.
    edges = []
    for _ in range(64):
        value = sign*x[0]
        slope = sign*(matrix@x+sign*source)[0]
        sine_weight = (slope+alpha*value)/omega
        phase = math.atan2(sine_weight,value)
        t_peak = ((phase-math.atan(alpha/omega)) % (2*math.pi))/omega
        def state(dt):
            phi,add = affine_map(matrix,sign*source,dt)
            return phi@x+add
        peak = sign*state(t_peak)[0]
        if peak < limit:
            return edges,peak
        dt = bisect_zero(lambda t: sign*state(t)[0]-limit,0.,t_peak)
        x = state(dt)
        time += dt
        sign = -sign
        edges.append(time)
    raise ArithmeticError("cold relay remains active throughout the reference window")
