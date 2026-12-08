"""Conservative state-plane arcs for a linear winding and a piecewise-linear charge capacitor."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StorageArc:
    start: float
    stop: float
    segment: int
    amplitude: float
    phase: float
    omega: float
    impedance: float


def discharge_arcs(table,inductance,vpeak):
    """Trace one monotone descent to zero current. The return is its time reversal."""
    volts,charges = np.asarray(table,float).T
    caps = np.diff(charges)/np.diff(volts)
    j = int(np.clip(np.searchsorted(volts,vpeak,side="left")-1,0,len(caps)-1))
    v,i,time = vpeak,0.,0.
    arcs = []
    while True:
        impedance = math.sqrt(inductance/caps[j])
        omega = 1/math.sqrt(inductance*caps[j])
        amplitude = math.hypot(v,impedance*i)
        phase = math.atan2(impedance*i,v)
        turns = j==0 or volts[j] <= -amplitude
        last = math.pi if turns else math.acos(volts[j]/amplitude)
        stop = time+(last-phase)/omega
        arcs.append(StorageArc(time,stop,j,amplitude,phase,omega,impedance))
        if turns:
            return arcs
        v,i,time = volts[j],amplitude*math.sin(last)/impedance,stop
        j -= 1


def storage_wave(table,arcs,time):
    volts,charges = np.asarray(table,float).T
    caps = np.diff(charges)/np.diff(volts)
    half = arcs[-1].stop
    phase = np.remainder(np.asarray(time,dtype=float),2*half)
    down = phase<=half
    local = np.where(down,phase,2*half-phase)
    index = np.minimum(np.searchsorted([a.stop for a in arcs],local,side="right"),len(arcs)-1)
    v,i,q = (np.empty_like(phase) for _ in range(3))
    for k,arc in enumerate(arcs):
        mask = index==k
        angle = arc.phase+arc.omega*(local[mask]-arc.start)
        v[mask] = arc.amplitude*np.cos(angle)
        i[mask] = np.where(down[mask],1.,-1.)*arc.amplitude*np.sin(angle)/arc.impedance
        j = arc.segment
        q[mask] = charges[j]+caps[j]*(v[mask]-volts[j])
    return v,i,q


def charge_energy(table,v):
    volts,charges = np.asarray(table,float).T
    inner = volts[(volts>min(0.,v))&(volts<max(0.,v))]
    points = np.r_[0.,inner if v>=0 else inner[::-1],v]
    mid = (points[:-1]+points[1:])/2
    j = np.clip(np.searchsorted(volts,mid)-1,0,len(volts)-2)
    caps = np.diff(charges)/np.diff(volts)
    return np.sum(caps[j]*np.diff(points**2)/2)
