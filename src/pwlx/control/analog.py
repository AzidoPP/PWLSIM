"""Linear readouts and passive sensing networks. Voltages are differences in volts."""
import math

from .signals import linear, positive, voltage


def reference(ckt, name, node, volts, common="0"):
    """Stamp a DC reference. Use Circuit.set(name, volts) for a reference step."""
    ckt.V(name, node, common, volts)
    return {name + ".v": 1.0}


def soft_reference(ckt, name, node, start, final, duration, *, capacitance, common="0"):
    """Physical reference ramp. A constant current charges C to the final diode-clamped rail.

    For a high-impedance input the rise/fall is linear and ends at duration seconds.
    The source current is also the available external DC load current in the clamp direction.
    """
    cap = positive(capacitance, "capacitance")
    h = positive(duration, "duration")
    if not math.isfinite(start) or not math.isfinite(final):
        raise ValueError("reference voltages must be finite")
    if start == final:
        return reference(ckt, name, node, final, common)
    rail = name + ".rail"
    ckt.V(name + ".final", rail, common, final)
    ckt.C(name + ".C", node, common, cap, v0=start)
    ckt.I(name + ".charge", common, node, cap*(final-start)/h)
    a, k = (node, rail) if final > start else (rail, node)
    ckt.D(name + ".limit", a, k, 0, 0, math.inf)
    return voltage(node, common)


def track_hold(ckt, name, p, n, out, gate, *, resistance, capacitance, initial=0.0, leakage=math.inf):
    """Physical track-and-hold. During track the input charges the storage capacitor through R.

    During hold the optional leakage resistance discharges the capacitor toward n.
    The returned voltage is available between out and n.
    """
    r = positive(resistance, "track resistance")
    cap = positive(capacitance, "capacitance")
    if not math.isfinite(initial) or not leakage > 0:
        raise ValueError("finite initial voltage and positive leakage resistance required")
    ckt.SW(name + ".sample", p, out, r, math.inf, gate)
    ckt.C(name + ".C", out, n, cap, v0=initial)
    if math.isfinite(leakage):
        ckt.R(name + ".leak", out, n, leakage)
    return voltage(out, n)


def divider(ckt, name, top, tap, bottom, r_top, r_bottom):
    """Physical two-resistor divider. Open-circuit gain is r_bottom / (r_top + r_bottom)."""
    positive(r_top, "r_top")
    positive(r_bottom, "r_bottom")
    ckt.R(name + ".top", top, tap, r_top)
    ckt.R(name + ".bottom", tap, bottom, r_bottom)
    return voltage(tap, bottom)


def error_amplifier(positive_input, negative_input, gain):
    """Ideal algebraic error output gain*(positive_input-negative_input), without port current."""
    return linear((gain, positive_input), (-gain, negative_input))


def feedforward(feedback, disturbance, gain):
    """Add gain times a measured disturbance to the feedback command."""
    return linear((1, feedback), (gain, disturbance))


def lowpass(ckt, name, p, n, *, pole_hz, resistance):
    """Series R-C across p,n. Return capacitor voltage. The input impedance is R + 1/(sC)."""
    r = positive(resistance, "resistance")
    tau = 1 / (2 * math.pi * positive(pole_hz, "pole_hz"))
    ckt.R(name + ".R", p, name + ".tap", r)
    ckt.C(name + ".C", name + ".tap", n, tau / r)
    return {name + ".C.v": 1.0}


def finite_error_amplifier(ckt, name, p, n, *, dc_gain, gbw_hz, resistance):
    """Dominant-pole differential amplifier readout with gain-bandwidth product |A0|*fp [Hz]."""
    a = float(dc_gain)
    positive(abs(a), "absolute DC gain")
    pole = positive(gbw_hz, "gbw_hz") / abs(a)
    return linear((a, lowpass(ckt, name, p, n, pole_hz=pole, resistance=resistance)))


def current_sense(ckt, name, p, n, *, shunt, gain=1.0, cutoff_hz=None, filter_resistance=None):
    """Sense the total current entering p with DC transimpedance gain*shunt [V/A].

    A series RC across the shunt gives one pole with a current-driven input. Both
    the shunt voltage drop and the filter branch current belong to the circuit.
    """
    rs = positive(shunt, "shunt")
    if (cutoff_hz is None) != (filter_resistance is None):
        raise ValueError("supply cutoff_hz and filter_resistance together")
    if cutoff_hz is not None:
        rf = positive(filter_resistance, "filter_resistance")
        tau = 1 / (2 * math.pi * positive(cutoff_hz, "cutoff_hz"))
    ckt.R(name + ".shunt", p, n, rs)
    if cutoff_hz is None:
        return linear((gain, name + ".shunt.v"))
    ckt.R(name + ".R", p, name + ".tap", rf)
    ckt.C(name + ".C", name + ".tap", n, tau / (rs + rf))
    return linear((gain, name + ".C.v"))


def clamp(ckt, name, p, n, *, lower, upper, resistance):
    """Limit a voltage through a series R and two ideal diodes to rails relative to n.

    The clamped voltage is available at node name+'.out' relative to n.
    Outside the window the driving port supplies the clamp current through R.
    """
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("lower and upper must be ordered finite voltages")
    r = positive(resistance, "resistance")
    out = name + ".out"
    ckt.V(name + ".lo", name + ".low", n, lower)
    ckt.V(name + ".hi", name + ".high", n, upper)
    ckt.R(name + ".R", p, out, r)
    ckt.D(name + ".floor", name + ".low", out, 0, 0, math.inf)
    ckt.D(name + ".ceil", out, name + ".high", 0, 0, math.inf)
    return voltage(out, n)
