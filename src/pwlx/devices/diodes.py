"""Two-terminal rectifier primitives with passive sign convention, anode to cathode."""

from dataclasses import dataclass
import math

import numpy as np

from .assembly import circuit_macro
from .charge import ChargeCurve
from .library import add_device


@dataclass(frozen=True)
class ForwardRecovery:
    """Positive terminal excess-drop fit with resistance in ohm and relaxation time in s."""

    resistance: float
    time_constant: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.resistance, self.time_constant)):
            raise ValueError("forward-recovery resistance and time constant must be positive")

    @classmethod
    def from_step(cls, forward_current, excess_voltage, recovery_time, fraction):
        """Fit a current step from zero. At recovery_time the excess above Vf+Ron*I
        equals fraction of its initial overshoot, with 0 < fraction < 1.
        """
        if not all(math.isfinite(x) and x > 0 for x in (forward_current, excess_voltage, recovery_time)):
            raise ValueError("the calibration step, overshoot and duration must be positive")
        if not 0 < fraction < 1:
            raise ValueError("residual fraction must lie strictly between zero and one")
        return cls(excess_voltage/forward_current, -recovery_time/math.log(fraction))

    @property
    def inductance(self):
        return self.resistance*self.time_constant


@dataclass(frozen=True)
class DiodeLaw:
    """Forward intercept (V), on/off slopes (ohm), and optional lifetime (s)."""

    vf: float = 0.
    ron: float = 0.
    roff: float = math.inf
    tau: float | None = None
    forward: ForwardRecovery | None = None

    def __post_init__(self):
        if not math.isfinite(self.vf) or self.vf < 0 or not math.isfinite(self.ron) or self.ron < 0:
            raise ValueError("diode forward drop and on-resistance must be finite and nonnegative")
        if not self.roff > self.ron:
            raise ValueError("diode off-resistance must exceed on-resistance")
        if self.tau is not None and (not math.isfinite(self.tau) or self.tau <= 0):
            raise ValueError("diode lifetime must be finite and positive")
        if self.forward is not None and not isinstance(self.forward, ForwardRecovery):
            raise TypeError("forward must be a ForwardRecovery model")


@circuit_macro
def add_diode(circuit, name, anode, cathode, law=DiodeLaw(), *, junction=None,
              reverse_voltage=0., stored_charge=0., forward_current0=0.):
    """Stamp the registered "diode" device with a DiodeLaw: the conduction branch ``name``, an optional
    forward-recovery R || L (``name.fr``, ``name.fr_l``, internal node ``name.anode``) in series, and an optional
    junction charge curve ``name.cj`` (table voltage cathode minus anode, initial value reverse_voltage).
    stored_charge is the initial recovery charge in C, forward_current0 the initial current of the
    forward-recovery inductance in A. Returns the name."""
    if junction is not None and not isinstance(junction, ChargeCurve):
        raise TypeError("junction must be a ChargeCurve")
    for label, value in (("initial stored charge", stored_charge), ("initial junction voltage", reverse_voltage),
                         ("initial relaxation current", forward_current0)):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
    forward = law.forward
    add_device(circuit, "diode", name, anode, cathode, vf=law.vf, ron=law.ron, roff=law.roff, tau=law.tau,
               fr_r=forward.resistance if forward else None, fr_tau=forward.time_constant if forward else None,
               q0=stored_charge or None, v0=reverse_voltage or None, i0=forward_current0 or None,
               junction=junction)
    return name


@dataclass(frozen=True)
class DiodeEnergy:
    """Port work, dissipative contributions and changes in stored energy, all in J."""
    port_work: float
    slope_heat: float
    barrier_heat: float
    leakage_heat: float
    excess_heat: float
    carrier_change: float
    junction_change: float
    relaxation_change: float

    @property
    def heat(self):
        return math.fsum((self.slope_heat,self.barrier_heat,self.leakage_heat,self.excess_heat))

    @property
    def stored_change(self):
        return math.fsum((self.carrier_change,self.junction_change,self.relaxation_change))


def diode_energy(result, name, law, *, junction=None):
    """Partition work of a diode stamped with the supplied law and optional junction.

    While storing carriers, i=dq/dt+q/τ and v=Vf+Ron*i. The forward intercept
    contributes Vf*dq to stored energy and Vf*q/τ to dissipated power. Without
    a lifetime its whole on-state work is dissipative. Pass the stamped junction
    curve to include displacement work and the change of ∫v dQ at the two endpoints.
    """
    split = result.split(name)
    port = result.energy(name)
    slope = law.ron*split["on"]["int_i2"]
    carrier = extra = relaxation = junction_change = 0.
    if law.tau is None:
        barrier = law.vf*split["on"]["int_i"]
    else:
        q = name+".q"
        carrier = law.vf*(result.value(q,"end")-result.value(q,"start"))
        barrier = law.vf*(result.integral(q)/law.tau)
    if law.forward is not None:
        current = name+".fr_l.i"
        i0, i1 = result.value(current,"start"), result.value(current,"end")
        relaxation = law.forward.inductance*(i1-i0)*(i1+i0)/2
        extra = result.energy(name+".fr")
        port += extra+result.energy(name+".fr_l")
    if junction is not None:
        v = name+".cj.v"
        junction_change = junction.energy(result.value(v,"end"))-junction.energy(result.value(v,"start"))
        port += result.energy(name+".cj")
    return DiodeEnergy(port,slope,barrier,split["off"]["int_vi"],extra,carrier,junction_change,relaxation)


@dataclass(frozen=True)
class StackSection:
    """One series diode with its junction and parallel sharing parts (ohm, F)."""

    law: DiodeLaw
    junction: ChargeCurve | None = None
    sharing_r: float = math.inf
    sharing_c: float = 0.

    def __post_init__(self):
        if not isinstance(self.law, DiodeLaw) or not (self.junction is None or isinstance(self.junction, ChargeCurve)):
            raise TypeError("a stack section requires a DiodeLaw and an optional ChargeCurve")
        if not self.sharing_r > 0 or not math.isfinite(self.sharing_c) or self.sharing_c < 0:
            raise ValueError("sharing resistance must be positive and sharing capacitance finite and nonnegative")

    def reverse_charge(self):
        """Parallel junction and grading capacitance as one monotone charge law."""
        if self.junction is None:
            if not self.sharing_c:
                raise ValueError("capacitive division requires capacitance across every section")
            return ChargeCurve.linear(self.sharing_c)
        v = self.junction.voltage
        return ChargeCurve(v, self.junction.charge+self.sharing_c*v)


def dc_sharing(sections, reverse_voltage):
    """Blocking-state division in V, including both diode leakage and sharing resistors."""
    sections = tuple(sections)
    if not sections or not math.isfinite(reverse_voltage) or reverse_voltage < 0:
        raise ValueError("need at least one section and a nonnegative reverse voltage")
    conductance = np.array([1/s.law.roff+1/s.sharing_r for s in sections])
    open_ = conductance == 0
    if open_.sum() > 1:
        raise ValueError("multiple ideal open sections have undetermined DC voltage sharing")
    if open_.any():
        return reverse_voltage*open_
    resistance = np.min(conductance)/conductance
    return reverse_voltage*resistance/np.sum(resistance)


def capacitive_sharing(sections, reverse_voltage):
    """Fast-limit division in V for initially uncharged sections, neglecting leakage.

    Each section receives the same series charge. The sum of their inverse Q(V)
    laws is piecewise linear on the union of their charge knots.
    """
    return reverse_charge_sharing(sections, reverse_voltage).voltages


@dataclass(frozen=True, eq=False)
class StackDivision:
    voltages: np.ndarray
    transferred_charge: float


def reverse_charge_sharing(sections, reverse_voltage, *, initial_voltages=None, recovered_charges=None):
    """Increasing reverse step of a stack. Return final section voltages and common input charge.

    Each section stays at its initial voltage while its specified reverse charge is
    removed. Surplus series charge moves onto its junction and grading capacitors.
    Voltage in V, charge in C. Leakage and finite on-voltage during recovery are neglected.
    """
    curves = [s.reverse_charge() for s in sections]
    if not curves or not math.isfinite(reverse_voltage) or reverse_voltage < 0:
        raise ValueError("need at least one section and a nonnegative reverse voltage")
    def array(values):
        a = np.zeros(len(curves)) if values is None else np.asarray(values, dtype=float)
        if a.shape != (len(curves),) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("supply a finite nonnegative initial voltage or recovery charge per section")
        return a
    v0, recovery = array(initial_voltages), array(recovered_charges)
    delta = reverse_voltage-sum(v0)
    if delta < 0:
        raise ValueError("the requested reverse voltage must reach or exceed the initial sum")
    if delta == 0:
        return StackDivision(v0.copy(), 0.)
    q0 = np.array([c.q(v) for c, v in zip(curves, v0)])
    top = min(r+c.q(v+delta)-q for c, v, q, r in zip(curves, v0, q0, recovery))
    first = min(recovery)
    knots = [recovery, *[r+c.charge-q for c, r, q in zip(curves, recovery, q0)]]
    candidates = np.concatenate(knots)
    q = np.unique(np.r_[first, candidates[(first < candidates) & (candidates < top)], top])
    def voltages(series):
        return np.array([c.voltage_at(old+np.maximum(series-r, 0.)) for c, old, r in zip(curves, q0, recovery)])
    total_v = np.sum(voltages(q), axis=0)
    common = np.interp(reverse_voltage, total_v, q)
    return StackDivision(voltages(common), float(common))


@circuit_macro
def add_stack(circuit, name, anode, cathode, sections, *, reverse_voltages=None):
    """Stamp anode-to-cathode sections numbered 1..n. Return their diode names in order."""
    sections = tuple(sections)
    initial = np.zeros(len(sections)) if reverse_voltages is None else np.asarray(reverse_voltages, float)
    if not sections or initial.shape != (len(sections),) or not np.all(np.isfinite(initial)):
        raise ValueError("need one finite initial junction voltage per section")
    nodes = [anode, *[f"{name}.tap{i}" for i in range(1, len(sections))], cathode]
    names = []
    for i, (a, k, section, v0) in enumerate(zip(nodes[:-1], nodes[1:], sections, initial), 1):
        d = f"{name}.d{i}"
        names.append(add_diode(circuit, d, a, k, section.law, junction=section.junction, reverse_voltage=v0))
        if math.isfinite(section.sharing_r):
            circuit.R(d+".r", k, a, section.sharing_r)
        if section.sharing_c:
            circuit.C(d+".c", k, a, section.sharing_c, v0=v0)
    return names
