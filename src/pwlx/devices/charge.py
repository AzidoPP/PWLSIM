"""Conservative two-terminal charge tables. Voltage is in V, charge in C and energy in J."""

from dataclasses import dataclass, field

import numpy as np

from .monotone import MonotoneTable


@dataclass(frozen=True, eq=False)
class ChargeCurve:
    """Strictly increasing Q(V), with an explicit (0, 0) and continued outer slopes."""

    voltage: np.ndarray
    charge: np.ndarray
    _law: MonotoneTable = field(init=False, repr=False)

    def __post_init__(self):
        law = MonotoneTable(self.voltage, self.charge)
        object.__setattr__(self, "voltage", law.x)
        object.__setattr__(self, "charge", law.y)
        object.__setattr__(self, "_law", law)

    @classmethod
    def linear(cls, capacitance):
        """Constant positive capacitance in F at every bias."""
        return cls([0, 1], [0, capacitance])

    @property
    def table(self):
        """Fresh (V, C) pairs suitable for Circuit.CQ and JSON."""
        return np.column_stack((self.voltage, self.charge)).tolist()

    @property
    def constant_capacitance(self):
        """F when all incremental slopes are identical, otherwise None."""
        c = self._law.slopes
        return float(c[0]) if np.all(c == c[0]) else None

    def add_to(self, circuit, name, positive, negative, *, v0=0.):
        """Stamp C for a constant slope or CQ for varying slopes. Both expose name.v."""
        if not np.isfinite(v0):
            raise ValueError("initial charge-branch voltage must be finite")
        c = self.constant_capacitance
        if c is not None:
            return circuit.C(name, positive, negative, c, v0=v0)
        return circuit.CQ(name, positive, negative, self.table, v0=v0)

    def bias(self, name, voltage):
        """AC bias for the element made by add_to, including the constant-C case."""
        return {name: voltage} if self.constant_capacitance is None else {}

    def q(self, voltage):
        """Charge in C, including reverse bias."""
        return self._law.response(voltage)

    def voltage_at(self, charge):
        """Terminal voltage in V for a charge state in C."""
        return self._law.inverse(charge)

    def energy(self, voltage):
        """Stored energy ∫ v dQ in J, with zero energy at zero voltage."""
        return self._law.work(voltage)

    def incremental(self, voltage):
        """Incremental capacitance in F, averaged across a breakpoint as in ac_analysis."""
        return self._law.incremental(voltage)

    def _effective(self, voltage, energy):
        # The anchor lies between zero and the requested voltage. Normalizing
        # before squaring keeps the equivalent capacitance finite near zero and
        # throughout outer-slope continuation.
        v = np.asarray(voltage, dtype=float)
        grid = self.voltage
        i = self._law.segment(grid, v)
        from_right = np.searchsorted(grid, v)
        from_left = np.searchsorted(grid, v, side="right")-1
        a = np.clip(np.where(v < 0, from_right, from_left), 0, len(grid)-1)
        denom = np.where(v == 0, 1., v)
        increment = self._law.slopes[i]*((v-grid[a])/denom)
        if energy:
            result = 2*((self._law.work_at_knots[a]/denom)/denom) + increment*(1+grid[a]/denom)
        else:
            result = self.charge[a]/denom + increment
        zero = self._law.slopes[self._law.segment(grid, 0.)]
        return np.where(v == 0, zero, result)[()]

    def c_time(self, voltage):
        """Q(V)/V in F. At zero use the limit from positive bias."""
        return self._effective(voltage, False)

    def c_energy(self, voltage):
        """2 E(V)/V² in F. At zero use the limit from positive bias."""
        return self._effective(voltage, True)
