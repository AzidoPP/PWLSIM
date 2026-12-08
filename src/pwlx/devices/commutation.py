"""Charge and work of an unloaded half bridge with stiff rails at 0 and bus volts."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq


def _intervals(low, high, bus, start, stop):
    """Midpoint-voltage intervals and their total differential capacitances."""
    if not all(math.isfinite(v) for v in (bus, start, stop)):
        raise ValueError("rail and midpoint voltages must be finite")
    lo_edges = low.voltage[1:-1]
    hi_edges = bus-high.voltage[-2:0:-1]
    a, b = sorted((start, stop))
    all_edges = np.r_[lo_edges, hi_edges]
    edges = np.unique(np.r_[a, all_edges[(a < all_edges) & (all_edges < b)], b])
    left = edges[:-1]
    c_lo = (np.diff(low.charge)/np.diff(low.voltage))[np.searchsorted(lo_edges, left, side="right")]
    c_hi = (np.diff(high.charge)/np.diff(high.voltage))[::-1][np.searchsorted(hi_edges, left, side="right")]
    if stop < start:
        return zip(edges[:0:-1], edges[-2::-1], (c_lo+c_hi)[::-1])
    return zip(left, edges[1:], c_lo+c_hi)


def node_charge(low, high, bus, start, stop):
    """Charge in C entering the midpoint as it moves from start to stop (V)."""
    return math.fsum(c*(b-a) for a, b, c in _intervals(low, high, bus, start, stop))


def zvs_energy(low, high, bus, start, stop, *, drive=0.0):
    """Minimum initial inductor energy in J for a lossless midpoint excursion.

    The inductor's other end is clamped to drive (V). Its initial current points toward
    the requested rail. Equality can reach that rail at zero current. A nonzero initial
    perturbation is needed when starting at an equilibrium with zero current.
    """
    if not math.isfinite(drive):
        raise ValueError("inductor drive voltage must be finite")
    work = math.fsum(c*(b-a)*((a-drive)/2+(b-drive)/2) for a, b, c in _intervals(low, high, bus, start, stop))
    return max(0., work)


def hard_edge_loss(discharged, charged, bus):
    """J dissipated in a fully settled rail-to-rail edge through a finite channel.

    discharged loses its stored energy. The source supplies bus*Q to charged, which
    stores E. Any separate load current, recovery charge or gate drive needs its own balance.
    """
    if not math.isfinite(bus) or bus < 0:
        raise ValueError("bus voltage must be finite and nonnegative")
    return float(discharged.energy(bus) + bus*charged.q(bus) - charged.energy(bus))


@dataclass(frozen=True)
class ResonantTransition:
    reached: bool
    time: float
    voltage: float
    current: float


def resonant_transition(low, high, bus, start, stop, *, inductance, current, drive=0.):
    """First lossless LC excursion toward stop. The inductor connects drive to the midpoint.

    Positive current flows into the midpoint. Return the time in s and state at the
    requested voltage or the first turnaround. A stalled equilibrium has time zero.
    A caller can compare the arrival time with the available dead time.
    """
    if not all(math.isfinite(x) for x in (drive, current, inductance)) or inductance <= 0:
        raise ValueError("supply a finite drive, current and positive inductance")
    intervals = list(_intervals(low, high, bus, start, stop))
    direction = 1 if stop >= start else -1
    if start == stop:
        return ResonantTransition(True, 0., stop, current)
    if direction*current < 0:
        raise ValueError("initial current must point toward the requested endpoint")
    work = [c*(b-a)*((a-drive)/2+(b-drive)/2) for a, b, c in intervals]
    kinetic = .5*inductance*current**2
    rounding = 16*np.finfo(float).eps*(kinetic+math.fsum(abs(w) for w in work))
    running, correction, elapsed = kinetic, 0., 0.
    for (a, b, c), interval_work in zip(intervals, work):
        # In coordinates y=direction*(v-drive), u=|i|*sqrt(L/C), each interval
        # describes a circle. The half-angle identity is stable on short chords.
        y = direction*(a-drive)
        u = math.sqrt(2*kinetic/c)
        dy = direction*(b-a)
        # Compensate the work sum across the whole excursion. At a grazing rail
        # its uncertainty is set by all contributing energies, even if the last
        # interval carries very little work.
        total = running-interval_work
        if abs(running) >= abs(interval_work):
            correction += (running-total)-interval_work
        else:
            correction += (-interval_work-total)+running
        running = total
        remaining = running+correction
        time_scale = math.sqrt(inductance*c)
        if remaining < -rounding:
            radius = math.hypot(y, u)
            travel = math.atan2(u, y) if radius else 0.
            return ResonantTransition(False, elapsed+travel*time_scale, drive+direction*radius, 0.)
        kinetic = 0. if b == stop and abs(remaining) <= rounding else max(remaining, 0.)
        final_u = math.sqrt(2*kinetic/c)
        elapsed += 2*math.atan2(dy, u+final_u)*time_scale
    return ResonantTransition(True, elapsed, stop, direction*math.sqrt(2*kinetic/inductance))


@dataclass(frozen=True)
class HardCycle:
    """Periodic midpoint extremes in V, per-edge channel heat in J and total average power in W."""
    low_voltage: float
    high_voltage: float
    rising_heat: float
    falling_heat: float
    power: float


def hard_switching_cycle(low, high, bus, *, frequency, duty, ron_high, ron_low):
    """Unloaded complementary half bridge, finite channel resistances, no dead time.

    Solve its periodic RC charge/discharge exactly within each charge-table interval.
    No full-settling assumption is required. Capacitance is the sum seen at the
    midpoint. Below the rails both body diodes block, and the gate ports are AC-grounded
    to their respective sources throughout each transition.
    """
    if (not all(math.isfinite(x) for x in (bus, frequency, duty, ron_high, ron_low)) or
            bus < 0 or min(frequency, ron_high, ron_low) <= 0 or not 0 <= duty <= 1):
        raise ValueError("need positive frequency and channel resistances, nonnegative bus and duty in [0,1]")
    if bus == 0 or duty in (0., 1.):
        return HardCycle(bus*duty, bus*duty, 0., 0., 0.)

    def phase(start, rail, r, duration):
        heat, change = 0., 0.
        for a, b, cap in _intervals(low, high, bus, start, rail):
            room = rail-a
            crossing = math.inf if b == rail else r*cap*math.log1p((b-a)/(rail-b))
            if duration < crossing:
                dv = -room*math.expm1(-duration/(r*cap))
                heat += cap*dv*(room-dv/2)
                return a+dv, change+dv, heat
            dv = b-a
            heat += cap*dv*(room-dv/2)
            change += dv
            duration -= crossing
        return rail, change, heat

    def cycle(fraction):
        start = fraction*bus
        peak, up, e_up = phase(start, bus, ron_high, duty/frequency)
        _, down, e_dn = phase(peak, 0., ron_low, (1-duty)/frequency)
        return (up+down)/bus, peak, e_up, e_dn

    fraction = brentq(lambda x: cycle(x)[0], 0., 1., xtol=1e-15)
    _, peak, up_heat, down_heat = cycle(fraction)
    return HardCycle(fraction*bus, peak, up_heat, down_heat, frequency*(up_heat+down_heat))
