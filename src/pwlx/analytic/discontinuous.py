"""Three-interval current law for a clamped buck, boost or inverting stage."""
from dataclasses import dataclass
import math

import numpy as np

from pwlx.analytic.reference import bisect_zero


@dataclass(frozen=True)
class DiscontinuousOrbit:
    output: float
    inductance: float
    period: float
    on: float
    conducting: float
    valley: float
    peak: float
    rise: float
    fall: float
    tau: float
    leakage: float

    def current(self, time):
        t = np.asarray(time)
        wave = np.where(t <= self.on, self.valley+self.rise*t, self.peak-self.fall*(t-self.on))
        after = t > self.on+self.conducting
        dt = np.maximum(0., t-self.on-self.conducting)
        tail = self.fall*self.tau*np.expm1(-dt/self.tau) if self.tau else 0.
        return np.where(after, tail, wave)

    def moments(self):
        """Integrals of i and i² on the switch interval and on its complement."""
        idle = max(0., self.period-self.on-self.conducting)
        j1 = -self.tau*np.expm1(-idle/self.tau) if self.tau else 0.
        j2 = -self.tau/2*np.expm1(-2*idle/self.tau) if self.tau else 0.
        tail = -self.fall*self.tau
        on_q = (self.valley+self.peak)*self.on/2
        off_q = self.peak*self.conducting/2 + tail*(idle-j1)
        on_sq = (self.valley**2+self.valley*self.peak+self.peak**2)*self.on/3
        off_sq = self.peak**2*self.conducting/3 + tail**2*(idle-2*j1+j2)
        return on_q, off_q, on_sq, off_sq


def discontinuous_orbit(topology, fraction, voltage=9., period=0.125, load=3.2, duty=0.4, reverse_r=np.inf):
    """Discontinuous loading with K = fraction times the corresponding boundary K."""
    on = duty*period
    mccm = {"buck": duty, "boost": 1/(1-duty), "inverting": duty/(1-duty)}[topology]
    kcrit = {"buck": 1-duty, "boost": duty*(1-duty)**2/(1+duty*load/reverse_r),
             "inverting": (1-duty)**2/(1+load/reverse_r)}[topology]
    k = fraction*kcrit
    inductance = k*load*period/2
    tau = inductance/reverse_r

    def intervals(ratio):
        rise = voltage*(1-ratio if topology == "buck" else 1)/inductance
        fall = voltage*(ratio-(topology == "boost"))/inductance
        leak = voltage*{"buck": 1., "boost": ratio, "inverting": 1+ratio}[topology]/reverse_r
        valley = 0.
        # At the boundary the analytic valley is zero. The idle-tail closure has a
        # double root there and is ill-conditioned with respect to rounding the gate time.
        if tau and ratio != mccm:
            def closure(value):
                idle = max(0., period-on-(value+rise*on)/fall)
                return fall*tau*np.expm1(-idle/tau)-value
            valley = bisect_zero(closure, -fall*tau, 0.)
        peak = valley+rise*on
        conducting = period-on if fraction == 1 else peak/fall
        return DiscontinuousOrbit(voltage*ratio, inductance, period, on, conducting, valley, peak,
                                  rise, fall, tau, leak)

    def charge_error(ratio):
        orbit = intervals(ratio)
        if orbit.peak <= 0:
            # With no forward interval the nonpositive delivered charge is below the load demand.
            return -voltage*ratio/load
        q_on, q_off, _, _ = orbit.moments()
        delivered = q_off + (q_on if topology == "buck" else -orbit.leakage*on)
        return delivered/period-voltage*ratio/load
    ideal = {"buck": 2/(1+math.sqrt(1+4*k/duty**2)), "boost": (1+math.sqrt(1+4*duty**2/k))/2,
             "inverting": duty/math.sqrt(k)}[topology]
    if fraction == 1:
        ratio = mccm
    elif not tau:
        ratio = ideal
    else:
        # At the ideal-blocking ratio for this L, reverse leakage can only reduce delivered charge.
        ratio = bisect_zero(charge_error,mccm,ideal)
    return intervals(ratio)
