"""N-channel MOSFET macros with separate electrical charge and channel control."""

from dataclasses import dataclass
import math

from .assembly import circuit_macro
from .controls import Crossing, GateControls
from .diodes import DiodeLaw, add_diode
from .terminal_charge import MosfetCaps, TerminalChargeSurface


@dataclass(frozen=True)
class Channel:
    """On/off resistance in ohm, relative temperature coefficient in 1/K."""

    ron: float
    roff: float = math.inf
    tempco: float = 0.
    reference_c: float = 25.

    def resistance(self, temperature_c):
        if not all(math.isfinite(x) for x in (self.ron, self.tempco, self.reference_c, temperature_c)):
            raise ValueError("channel temperature and on-resistance parameters must be finite")
        factor = 1 + self.tempco*(temperature_c - self.reference_c)
        value = self.ron*factor
        if self.ron < 0 or factor <= 0 or not self.roff > value:
            raise ValueError("channel needs nonnegative R_on(T) below R_off and a positive temperature factor")
        return value


@dataclass(frozen=True)
class MillerGate:
    """Gate resistance (ohm), threshold and plateau (V), plateau band width (V),
    and weak-channel resistance (ohm) from the load point below the plateau.
    """

    resistance: float
    threshold: float
    plateau: float
    band: float
    weak_resistance: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.resistance, self.threshold, self.plateau, self.band, self.weak_resistance)):
            raise ValueError("all gate parameters must be finite and positive")
        if self.band >= self.plateau-self.threshold or self.band/2 >= self.threshold:
            raise ValueError("gate thresholds must be positive with disjoint transition bands")


@circuit_macro
def add_mosfet(circuit, name, drain, source, *, level, gate=None, gate_pin=None,
               channel=None, body=None, caps=None, driver=None, source_inductance=0.,
               temperature_c=25., vds0=0., vgs0=0., source_current0=0.):
    """Stamp a level 0–3 MOSFET. Returns initial gate values and crossings to attach.

    Level 0 is an ideal scheduled switch. Level 1 adds channel resistance and the
    specified body diode. Level 2 includes the terminal charge network (gate_pin
    defaults to source). Level 3 takes an electrical gate_pin, a MillerGate and optional
    common-source inductance in H. Initial voltages refer to the intrinsic source.
    Positive source_current0 leaves that source through the package inductance.
    """
    if isinstance(level, bool) or level not in (0, 1, 2, 3):
        raise ValueError("MOSFET level must be 0, 1, 2 or 3")
    if level == 3 and (gate is not None or gate_pin is None or not isinstance(driver, MillerGate)):
        raise ValueError("level 3 requires an electrical gate_pin and MillerGate")
    if level < 3 and (gate is None or driver is not None or source_inductance != 0 or source_current0 != 0):
        raise ValueError("a clocked MOSFET requires a gate name and uses its external source directly")
    if not all(math.isfinite(x) for x in (source_inductance, source_current0, vgs0, vds0)):
        raise ValueError("package inductance and initial conditions must be finite")
    if source_inductance < 0 or (not source_inductance and source_current0):
        raise ValueError("initial package current requires a positive source inductance")
    if level >= 1 and not isinstance(channel, Channel):
        raise TypeError("a finite-level MOSFET requires a Channel")
    if body is not None and not isinstance(body, DiodeLaw):
        raise TypeError("body must be a DiodeLaw")
    if level >= 2 and not isinstance(caps, (MosfetCaps, TerminalChargeSurface)):
        raise TypeError("level 2 or 3 requires a MOSFET terminal charge model")
    ron = channel.resistance(temperature_c) if level else 0.
    roff = channel.roff if level else math.inf
    intrinsic = name+".source" if source_inductance else source
    pin = intrinsic if gate_pin is None else gate_pin
    gate_tied = str(pin) == str(intrinsic) or {str(pin).lower(), str(intrinsic).lower()} <= {"0", "gnd"}
    if level == 2 and gate_tied and vgs0 != 0:
        raise ValueError("a gate tied to its source requires vgs0=0")
    if level == 3 and not 0 < ron < driver.weak_resistance:
        raise ValueError("the enhanced channel needs positive resistance below the weak-channel resistance")

    if source_inductance:
        circuit.L(name+".ls", intrinsic, source, source_inductance, i0=source_current0)
    if level == 3:
        pin = name+".gate"
        circuit.R(name+".rg", gate_pin, pin, driver.resistance)
        gate = name+".strong"
        weak = name+".weak"
        # Once both paths conduct their parallel resistance is the specified R_on(T).
        ron = ron / (1-ron/driver.weak_resistance)
        circuit.SW(weak, drain, intrinsic, driver.weak_resistance, math.inf, weak)
    circuit.SW(name, drain, intrinsic, ron, roff, gate)
    if level >= 1 and body is not None:
        add_diode(circuit, name+".body", intrinsic, drain, body)
    if level == 2 and gate_tied:
        caps.output_curve().add_to(circuit, name+".oss", drain, intrinsic, v0=vds0)
    elif level >= 2:
        signal = caps.add_to(circuit, name, drain, pin, intrinsic, vds0, vgs0)
    if level < 3:
        return GateControls()
    thresholds = ((weak, driver.threshold), (gate, driver.plateau))
    return GateControls(
        {g: int(vgs0 >= v) for g, v in thresholds},
        tuple(Crossing(g+suffix, signal, v + direction*driver.band/2, direction, g, value)
              for g, v in thresholds for suffix, direction, value in ((".up", 1, 1), (".down", -1, 0))))
