"""Periodic discontinuous conduction with physical output storage and a resistive load."""
from dataclasses import dataclass

import numpy as np

from pwlx.analytic.reference import affine_map, bisect_zero


@dataclass(frozen=True)
class FilteredOrbit:
    stages: tuple
    durations: tuple
    starts: tuple
    jacobian: np.ndarray


def filtered_orbit(topology, drive, load, inductance, cap, period, duty, reverse_r):
    """Find the diode release time from three analytic interval maps and periodic closure."""
    stages,projection = two_state_stages(topology,drive,load,inductance,cap,reverse_r)
    return release_orbit(stages, period, duty, np.array([1.,0.]), projection)


def two_state_stages(topology,drive,load,inductance,cap,reverse_r):
    """State equations and the ideal-current constraint in primary-referred units."""
    buck = topology == "buck"
    boost = topology == "boost"
    # Flyback uses primary-referred output units and the inverting storage equations.
    on = np.array([[0., -float(buck)/inductance],
                   [float(buck)/cap, -(1/load+(0. if buck else 1/reverse_r))/cap]])
    on_drive = np.array([drive/inductance, -drive/(reverse_r*cap) if not (buck or boost) else 0.])
    off = np.array([[0., -1/inductance], [1/cap, -1/(load*cap)]])
    off_drive = np.array([drive/inductance if boost else 0., 0.])
    ideal = np.isinf(reverse_r)
    if ideal:
        idle = np.diag([0.,-1/(load*cap)])
        idle_drive = np.zeros(2)
    else:
        idle = off.copy()
        idle[0,0] = -reverse_r/inductance
        idle_drive = off_drive
    stages = ((on,on_drive), (off,off_drive), (idle,idle_drive))
    projection = np.diag([0.,1.]) if ideal else None
    return stages,projection


def release_orbit(stages, period, duty, normal, projection):
    """Close three maps and find the interior zero of the rectifier current."""
    active, passive = duty*period,(1-duty)*period
    first, d1 = affine_map(*stages[0], active)
    def solve(release):
        second, d2 = affine_map(*stages[1], release)
        third, d3 = affine_map(*stages[2], passive-release)
        if projection is not None:
            third = third@projection
        jac = third@second@first
        x0 = np.linalg.solve(np.eye(len(normal))-jac, third@(second@d1+d2)+d3)
        x1 = first@x0+d1
        x2 = second@x1+d2
        return x0, x1, x2, jac
    release = bisect_zero(lambda time: normal@solve(time)[2], 0., passive)
    start, peak, knee, jac = solve(release)
    if projection is not None:
        knee = projection@knee
    return FilteredOrbit(stages, (active,release,passive-release), (start,peak,knee), jac)


def transfer_orbit(cuk, p, reverse_r):
    """Open-diode flux constraint for the four-state Ćuk/SEPIC discontinuous orbit."""
    stages,projection = transfer_stages(cuk,p,reverse_r)
    return release_orbit(stages,p.period,p.duty,np.array([1.,1.,0.,0.]),projection)


def transfer_stages(cuk,p,reverse_r):
    """Three transfer-stage matrices on current/voltage coordinates and the idle projection."""
    i1,i2,vt,vo,one = np.eye(5)
    total = i1+i2
    source = p.supply*one
    reverse_on = -(vt+(0 if cuk else vo))/reverse_r
    on = np.vstack((source/p.l1, (vt-(vo if cuk else 0))/p.l2,
                    (reverse_on-i2)/p.transfer_c, ((i2 if cuk else reverse_on)-vo/p.load)/p.output_c))
    off = np.vstack(((source-vt-(0 if cuk else vo))/p.l1, -vo/p.l2,
                     i1/p.transfer_c, ((i2 if cuk else total)-vo/p.load)/p.output_c))
    ideal = np.isinf(reverse_r)
    if ideal:
        derivative = (source-vt+(vo if cuk else 0))/(p.l1+p.l2)
        idle = np.vstack((derivative,-derivative,i1/p.transfer_c,
                          ((-i1 if cuk else 0)-vo/p.load)/p.output_c))
        direction = np.array([1/p.l1,1/p.l2,0.,0.])
        projection = np.eye(4)-np.outer(direction,total[:4])/(1/p.l1+1/p.l2)
    else:
        idle = off.copy()
        idle[0] -= reverse_r*total/p.l1
        idle[1] -= reverse_r*total/p.l2
        projection = None
    stages = tuple((rows[:,:4],rows[:,4]) for rows in (on,off,idle))
    return stages,projection
