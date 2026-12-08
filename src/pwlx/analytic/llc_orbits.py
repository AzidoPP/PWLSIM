"""LLC half-wave orbits with two exact time-domain modes and a stiff DC output."""
import math

import numpy as np

from pwlx.analytic.reference import bisect_zero


def rotate(voltage, current, center, impedance, angle):
    """Series LC rotation on [capacitor voltage, winding current]."""
    c, s = np.cos(angle), np.sin(angle)
    return (center+(voltage-center)*c+impedance*current*s,
            current*c-(voltage-center)*s/impedance)


def interval_flow(supply,lr,cr,lm):
    """State flow for the signed rectifier rails and the open-secondary mode."""
    def advance(mode,x,clamp,dt):
        v0,ir0,im0 = x
        if mode == "O":
            v,i = rotate(v0,ir0,supply,math.sqrt((lr+lm)/cr),dt/math.sqrt((lr+lm)*cr))
            return np.array([v,i,i])
        rail = clamp if mode=="P" else -clamp
        v,i = rotate(v0,ir0,supply-rail,math.sqrt(lr/cr),dt/math.sqrt(lr*cr))
        return np.array([v,i,im0+rail*dt/lm])
    return advance


def two_mode_orbit(order, angles, supply, lr, cr, lm):
    """Angles use each mode's own resonant frequency. Return initial state and output clamp."""
    omega = {"P": 1/math.sqrt(lr*cr), "N": 1/math.sqrt(lr*cr), "O": 1/math.sqrt((lr+lm)*cr)}
    durations = np.array([angle/omega[mode] for mode, angle in zip(order, angles)])
    advance = interval_flow(supply,lr,cr,lm)

    def residual(unknown):
        start, clamp = unknown[:3], unknown[3]
        mid = advance(order[0], start, clamp, durations[0])
        end = advance(order[1], mid, clamp, durations[1])
        # The two currents coincide wherever a rectifier pair releases or changes polarity.
        return np.r_[end+start, mid[1]-mid[2]]

    constant = residual(np.zeros(4))
    matrix = np.column_stack([residual(e)-constant for e in np.eye(4)])
    solution = np.linalg.solve(matrix, -constant)
    start, clamp = solution[:3], solution[3]
    return start, clamp, durations, advance


def three_mode_orbit(order, outer, bracket, supply, lr, cr, lm):
    """Two change-of-mode constraints and half-wave closure determine the inner angle and load."""
    basis = np.eye(5)
    start,voltage,one = basis[:3],basis[3],basis[4]
    omega = 1/math.sqrt(lr*cr)
    slow = 1/math.sqrt((lr+lm)*cr)
    z,zo = math.sqrt(lr/cr),math.sqrt((lr+lm)/cr)

    def equations(middle):
        state = start
        boundaries = []
        for j,(mode,theta) in enumerate(zip(order,(outer[0],middle,outer[1]))):
            v,i,mag = state
            if mode == "O":
                v,i = rotate(v,i,supply*one,zo,theta)
                state = np.stack((v,i,i))
            else:
                rail = (1 if mode=="P" else -1)*voltage
                v,i = rotate(v,i,supply*one-rail,z,theta)
                state = np.stack((v,i,mag+rail*theta/(omega*lm)))
            if j < 2:
                if mode == "O":
                    sign = 1 if order[j+1]=="P" else -1
                    boundaries.append(lm/(lr+lm)*(supply*one-v)-sign*voltage)
                else:
                    boundaries.append(state[1]-state[2])
        return np.vstack((state+start,*boundaries))

    middle = bisect_zero(lambda theta: np.linalg.det(equations(theta)),*bracket)
    rows = equations(middle)
    solution = np.linalg.lstsq(rows[:,:4],-rows[:,4],rcond=None)[0]
    if max(abs(rows@np.r_[solution,1.])) > 1e-11*supply or solution[3] <= 0:
        raise ArithmeticError("three-mode LLC boundary equations did not close")
    clamp = solution[3]
    angles = outer[0],middle,outer[1]
    durations = np.array([theta/(slow if mode=="O" else omega) for mode,theta in zip(order,angles)])
    advance = interval_flow(supply,lr,cr,lm)
    state = solution[:3]
    for mode,theta,dt in zip(order,angles,durations):
        v,i,mag = state
        critical = [0.,theta]
        if mode == "O":
            # Test every extremum of the open-port voltage on this arc.
            phase = math.atan2(-zo*i,supply-v)
            critical.extend(phase+j*math.pi for j in range(-1,4) if 0 < phase+j*math.pi < theta)
            points = advance(mode,state,clamp,np.array(critical)/slow)
            violation = max(abs(lm/(lr+lm)*(supply-points[0])))-clamp
        else:
            sign = 1 if mode=="P" else -1
            b = (supply-sign*clamp-v)/z
            rhs = sign*clamp/(omega*lm)/math.hypot(i,b)
            if abs(rhs) <= 1:
                phase = math.atan2(i,b)
                for side in (-1,1):
                    root = side*math.acos(rhs)-phase
                    critical.extend(root+2*j*math.pi for j in range(-1,3) if 0 < root+2*j*math.pi < theta)
            points = advance(mode,state,clamp,np.array(critical)/omega)
            violation = -min(sign*(points[1]-points[2]))
        if violation > 1e-10*max(supply,clamp):
            raise ValueError("specified LLC mode violates a diode inequality inside its interval")
        state = advance(mode,state,clamp,dt)
    return solution[:3],clamp,durations,advance
