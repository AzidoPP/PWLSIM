"""Type I, II and III voltage-error transfer functions and their native netlist realization."""
from dataclasses import dataclass
import math

from .signals import linear, positive, voltage


@dataclass(frozen=True)
class Compensator:
    """H(s) = Ki/s * product(1+s/wz) / product(1+s/wp), frequencies in Hz, Ki in 1/s."""

    integral_gain: float
    zeros_hz: tuple = ()
    poles_hz: tuple = ()

    def __post_init__(self):
        if not math.isfinite(self.integral_gain):
            raise ValueError("integral_gain must be finite")
        for field in ("zeros_hz", "poles_hz"):
            object.__setattr__(self, field, tuple(positive(f, field) for f in getattr(self, field)))
        if len(self.zeros_hz) > 2 or len(self.poles_hz) > 2 or len(self.zeros_hz) > len(self.poles_hz) + 1:
            raise ValueError("supply a proper transfer with at most two finite zeros and two finite poles")

    @classmethod
    def from_rc(cls, r1, c1, *, r2=None, c2=None, r3=None, c3=None):
        """Ideal inverting network magnitude with error polarity chosen at the input port.

        Zf=(R2+1/sC1) || 1/sC2, Zin=R1 || (R3+1/sC3). Omit both members
        of a pair for the simpler network. R2 alone gives PI feedback.
        """
        r1, c1 = positive(r1, "r1"), positive(c1, "c1")
        if c2 is not None and r2 is None:
            raise ValueError("c2 requires r2")
        if (r3 is None) != (c3 is None) or (r3 is not None and r2 is None):
            raise ValueError("the input lead branch needs r2, r3 and c3")
        zeros, poles = [], []
        cf = c1
        if r2 is not None:
            r2 = positive(r2, "r2")
            zeros.append(1 / (2 * math.pi * r2 * c1))
            if c2 is not None:
                c2 = positive(c2, "c2")
                cf += c2
                poles.append(cf / (2 * math.pi * r2 * c1 * c2))
        if r3 is not None:
            r3, c3 = positive(r3, "r3"), positive(c3, "c3")
            zeros.append(1 / (2 * math.pi * (r1 + r3) * c3))
            poles.append(1 / (2 * math.pi * r3 * c3))
        return cls(1 / (r1 * cf), zeros, poles)


def compensator_block(ckt, name, error, spec, x0=None):
    """Add `spec` as an unloaded core block (`Circuit.LTI`) on the error expression; returns its output name.

    States: `name.x0` the integral contribution in command units (x0' = Ki e), then up to two cascaded lag states
    at the finite poles; the output adds the lead terms.  No current flows into the measured circuit.  x0: initial
    states (default 0).
    """
    poles = [2*math.pi*f for f in spec.poles_hz]
    z = [1/(2*math.pi*f) for f in spec.zeros_hz]
    t = [1/p for p in poles]
    ki = spec.integral_gain
    n = 1 + len(t)
    a = [[0.0]*n for _ in range(n)]
    b, c = [0.0]*n, [0.0]*n
    b[0], c[0] = ki, 1.0
    for j, p in enumerate(poles, 1):
        a[j][j] = -p
        if j == 1:
            b[j] = p
        else:
            a[j][j-1] = p
    lead = ki*(sum(z)-sum(t))
    slope = ki*((math.prod(z) if len(z) == 2 else 0)-(math.prod(t) if len(t) == 2 else 0))
    direct = lead
    if t:
        derivative = slope*poles[-1]
        c[-1] = lead-derivative
        direct = derivative if len(t) == 1 else 0.0
        if len(t) == 2:
            c[-2] = derivative
    ckt.LTI(name, [error], a, [[v] for v in b], [c], [[direct]], x0=x0)
    return name + ".y0"


def compensate(ckt, name, p, n, spec, *, resistance, integrator_inductance=None,
               error_integral=None):
    """Stamp a compensator from voltage p-n and return its output expression.

    Give either a physical shunt integrator [H] or an existing readout of the time
    integral of p-n [V s]. The latter can use plant flux identities for unloaded
    sensing. The finite-pole branch has open DC input and series resistance [ohm].
    """
    r = positive(resistance, "resistance")
    if (error_integral is None) == (integrator_inductance is None):
        raise ValueError("supply either integrator_inductance or error_integral")
    if integrator_inductance is not None:
        inductance = positive(integrator_inductance, "integrator_inductance")
        ckt.L(name + ".int", p, n, inductance)
        error_integral = linear((inductance, name + ".int.i"))
    z = [1 / (2 * math.pi * f) for f in spec.zeros_hz]
    t = [1 / (2 * math.pi * f) for f in spec.poles_hz]
    # Subtract the integrator: (Pz-Pp)/s = b + c*s, including coincident poles.
    b = sum(z) - sum(t)
    c = (math.prod(z) if len(z) == 2 else 0) - (math.prod(t) if len(t) == 2 else 0)
    ki = spec.integral_gain
    terms = [(ki, error_integral)]
    if t:
        tau = sum(t)
        cap = tau / r
        mid = name + ".tap"
        ckt.R(name + ".R", p, mid, r)
        if len(t) == 2:
            ckt.L(name + ".L", mid, name + ".pole", t[0] * t[1] / cap)
            mid = name + ".pole"
        ckt.C(name + ".C", mid, n, cap)
        terms.extend(((ki * b, name + ".C.v"), (ki * c / tau, name + ".R.v")))
    else:
        terms.append((ki * b, voltage(p, n)))
    return linear(*terms)
