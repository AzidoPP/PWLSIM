"""Half-wave-symmetric resonant tanks feeding a physical output resistor and capacitor."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

from pwlx.analytic.reference import affine_map, bisect_zero


@dataclass(frozen=True)
class ResonantHalfCycle:
    modes: str
    matrices: tuple
    starts: tuple
    durations: tuple


def matrices(mode, supply, lr, cr, lm, load, output_c):
    size = 4 if lm is not None else 3
    a, b = np.zeros((size,size)), np.zeros(size)
    a[-1,-1] = -1/(load*output_c)
    if mode == "O":
        if lm is not None:
            a[0,1] = 1/cr
            a[1,0] = a[2,0] = -1/(lr+lm)
            b[1] = b[2] = supply/(lr+lm)
        return a,b
    sign = 1 if mode == "P" else -1
    a[0,1] = 1/cr
    a[1,0], a[1,-1], b[1] = -1/lr,-sign/lr,supply/lr
    a[-1,1] = sign/output_c
    if lm is not None:
        a[2,-1], a[-1,2] = sign/lm,-sign/output_c
    return a,b


def half_cycle(modes, supply, lr, cr, lm, load, output_c, period):
    """Periodic closure for each candidate event, followed by a scalar current-zero bracket."""
    half = period/2
    stages = tuple(matrices(mode,supply,lr,cr,lm,load,output_c) for mode in modes)
    size = len(stages[0][1])
    mirror = np.diag([-1.]*(size-1)+[1.])
    def system(time):
        p1,d1 = affine_map(*stages[0],time)
        p2,d2 = affine_map(*stages[1],half-time)
        if modes[1] == "O":
            if lm is None:
                p2[1,:] = 0.
                d2[1] = 0.
            else:
                p2[2,:], d2[2] = p2[1,:], d2[1]
        return mirror-p2@p1,p2@d1+d2,p1,d1
    def net_current(x):
        return x[1]-(x[2] if lm is not None else 0.)
    normal = np.zeros(size)
    normal[1] = 1.
    if lm is not None:
        normal[2] = -1.
    def residual(time):
        closure,offset,p1,d1 = system(time)
        # Clearing the denominator avoids spurious sign changes at singular trial half-maps.
        rows = np.column_stack((closure,-offset))
        return np.linalg.det(np.vstack((rows,np.r_[normal@p1,normal@d1])))
    near = np.geomspace(1e-8,0.05,16)
    samples = half*np.unique(np.r_[near,np.linspace(0.05,0.95,37),1-near])
    signs = [residual(time) for time in samples]
    for j in range(len(samples)-1):
        if signs[j]*signs[j+1] > 0:
            continue
        cut = bisect_zero(residual,samples[j],samples[j+1])
        closure,offset,p1,d1 = system(cut)
        x0 = np.linalg.solve(closure,offset)
        starts = (x0,p1@x0+d1)
        if abs(net_current(starts[1]))>1e-10*max(1.,np.max(abs(x0))):
            continue
        durations = (cut,half-cut)
        valid = True
        for mode,stage,x0,dt in zip(modes,stages,starts,durations):
            for fraction in np.linspace(0.001,0.999,13):
                m,d = affine_map(*stage,dt*fraction)
                x = m@x0+d
                if mode == "O":
                    open_voltage = (supply-x[0])*(lm/(lr+lm) if lm is not None else 1.)
                    valid &= abs(open_voltage) <= x[-1]+1e-12
                else:
                    valid &= (1 if mode == "P" else -1)*net_current(x) >= -1e-12
                valid &= x[-1] > 0.
        if valid:
            return ResonantHalfCycle(modes,stages,starts,durations)
    raise ValueError("the specified finite-output load has no admissible interior mode boundary")


def parallel_half_cycle(supply,lr,cr,load,co,period,guess):
    """N/O/P closure for a capacitor-input rectifier across the parallel resonant capacitor."""
    total = cr+co
    # iL, primary resonant voltage, rectified filter voltage.
    stages = []
    for mode in "NOP":
        if mode=="O":
            a = np.array([[0.,-1/lr,0.],[1/cr,0.,0.],[0.,0.,-1/(load*co)]])
            projection = np.eye(3)
        else:
            sign = -1 if mode=="N" else 1
            vo = np.array([sign/total,0.,-1/(load*total)])
            a = np.stack(([0.,0.,-sign/lr],sign*vo,vo))
            projection = np.eye(3)
            projection[1] = [0.,0.,sign]
        stages.append((a,np.array([supply/lr,0.,0.]),projection))
    expand = np.array([[1.,0.],[0.,-1.],[0.,1.]])
    pick = np.array([[1.,0.,0.],[0.,0.,1.]])
    mirror = np.diag([-1.,1.])
    def close(times):
        ds = (times[0],times[1],period/2-sum(times))
        phi,offset,maps = expand,np.zeros(3),[]
        for (a,b,projection),dt in zip(stages,ds):
            m,d = affine_map(a,b,dt)
            maps.append((m@projection,d))
            phi,offset = maps[-1][0]@phi,maps[-1][0]@offset+d
        first = expand@np.linalg.solve(mirror-pick@phi,pick@offset)
        states = [first]
        for m,d in maps[:2]:
            states.append(m@states[-1]+d)
        return ds,states
    def boundaries(times):
        _,(_,release,contact) = close(times)
        return [(-co*release[0]+cr*release[2]/load)/total,contact[1]-contact[2]]
    solution = root(boundaries,guess,tol=1e-12)
    durations,starts = close(solution.x)
    if min(durations)<=0 or max(abs(np.array(boundaries(solution.x))))>1e-11:
        raise ArithmeticError("independent parallel-resonant filter did not close")
    return ResonantHalfCycle("NOP",tuple((a,b) for a,b,_ in stages),tuple(starts),durations)
