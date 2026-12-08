"""Named small-signal measurements of a recorded periodic model."""

from copy import copy
import numpy as np

from .closure import ResonanceError
from .feedback import DualInjection, crossover_grid, general_feedback, margins, pole_return_ratio, return_ratio
from .harmonic import HarmonicOrbit, Interval
from .sampled import frequencies

__all__ = ["Interval", "PeriodicModel"]


class PeriodicModel:
    """Detached LTP model. Outputs and inputs occupy the last two response axes."""

    def __init__(self, intervals, period, inputs, outputs, fm, sample_indices=None, section_time=None,
                 state_names=None, pending_groups=(), initial_projection=None, state_feedthrough=None,
                 rate_guard=None, nominal_mean=None):
        self._orbit = HarmonicOrbit(intervals, period, inputs, outputs, fm, sample_indices, section_time,
                                    state_names, pending_groups, initial_projection, state_feedthrough,
                                    rate_guard, nominal_mean)
        self._default_loop = None

    @property
    def period(self):
        return self._orbit.period

    @property
    def inputs(self):
        return self._orbit.inputs

    @property
    def outputs(self):
        return self._orbit.outputs

    @property
    def states(self):
        return self._orbit.states

    @property
    def intervals(self):
        return self._orbit.intervals

    @property
    def pending_groups(self):
        return self._orbit.pending_groups

    def sampled(self, *, readout="start"):
        """Held-input model with a right-hand clock sample or the mean of the ensuing cycle."""
        return self._orbit.sampled(readout=readout)

    def frequency_sensitivity(self):
        """Free-running frequency derivative in Hz per constant input unit."""
        return self._orbit.frequency_sensitivity()

    def _bands(self, f, orders, columns, hold=False, method="integral"):
        f = frequencies(f)
        orders = tuple(orders)
        if not orders or any(not isinstance(k, (int, np.integer)) for k in orders):
            raise ValueError("sideband orders must be integers")
        if method not in ("integral", "balance"):
            raise ValueError("harmonic method must be 'integral' or 'balance'")
        orders = tuple(dict.fromkeys(orders))
        shape = (*f.shape, len(self.outputs), len(columns))
        out = {k: np.empty(shape, complex) for k in orders}
        for index in np.ndindex(f.shape):
            for k, gain in self._orbit.evaluate(f[index], orders, columns, hold, method).items():
                out[k][index] = gain
        return out

    def sidebands(self, f, orders, *, hold=False, method="integral"):
        """Return {k: H_k(f)} at f+k/period. hold=True updates the input once per orbit."""
        return self._bands(f, orders, np.arange(len(self.inputs)), hold, method)

    def response(self, f, *, sideband=0, hold=False, method="integral"):
        """Complex gain for sinusoidal excitation at f Hz. Default is the analyser component."""
        return self.sidebands(f, (sideband,), hold=hold, method=method)[sideband]

    def transfer(self, input, output, f, *, sideband=0, hold=False, method="integral"):
        """Named sinusoidal transfer, e.g. input voltage to output voltage for susceptibility."""
        h = self._bands(f, (sideband,), [self.inputs.index(input)], hold, method)[sideband]
        return h[..., self.outputs.index(output), 0]

    def real_tone(self, f, phasors, orders=(0,), *, hold=False, method="integral"):
        """Peak output phasors for real input Re(U exp(j2 pi f t)), including coincident images.

        phasors maps input labels to complex peak amplitudes. Keys of the result are signed
        sideband orders. A component at zero output frequency gives its actual DC variation.
        """
        f = frequencies(f)
        if f.ndim or f < 0:
            raise ValueError("a real tone requires one nonnegative frequency in Hz")
        u = np.zeros(len(self.inputs), complex)
        for name, value in phasors.items():
            u[self.inputs.index(name)] = value
        if not np.all(np.isfinite(u)):
            raise ValueError("tone amplitudes must be finite")
        if f == 0:
            u = u.real
        orders = tuple(orders)
        if not orders or any(not isinstance(k, (int, np.integer)) for k in orders):
            raise ValueError("sideband orders must be integers")
        columns = np.flatnonzero(u)
        if not len(columns):
            return {k: np.zeros(len(self.outputs), complex) for k in orders}
        cycles = float(2*f*self.period)
        nearest = round(cycles)
        overlap = abs(cycles-nearest) <= 4*np.finfo(float).eps*abs(cycles)
        needed = (*orders, *(-nearest-k for k in orders)) if overlap else orders
        bands = self._bands(f, needed, columns, hold, method)
        result = {}
        for k in orders:
            phasor = bands[k] @ u[columns]
            if overlap:
                phasor += np.conj(bands[-nearest-k] @ u[columns])
                if 2*k == -nearest:
                    phasor = .5*phasor.real
            result[k] = phasor
        return result

    def impedance(self, f, *, injection, voltage, current):
        """Driving-point V/I in ohms. Define the current readout positive into the tested port."""
        column = self._bands(f, (0,), [self.inputs.index(injection)])[0][..., :, 0]
        v, i = column[..., self.outputs.index(voltage)], column[..., self.outputs.index(current)]
        if np.any((i == 0) & (v == 0)):
            raise ValueError("both terminal phasors vanish and the injection does not measure this port")
        return np.divide(v, i, out=np.full(v.shape, complex(np.inf, 0.)), where=i != 0)

    def with_loop(self, injection_point, f):
        """Bind a probe and Hz grid to a new view of the same model for loop_gain() and margins()."""
        grid = crossover_grid(f).copy()
        grid.setflags(write=False)
        measured = copy(self)
        measured._default_loop = (injection_point, grid)
        return measured

    def _loop_arguments(self, point, f):
        if self._default_loop is not None:
            bound, grid = self._default_loop
            point = bound if point is None else point
            f = grid if f is None else f
        if point is None or f is None:
            raise ValueError("supply a probe and frequency grid or bind them with with_loop()")
        return point, f

    def loop_gain(self, injection_point=None, f=None):
        """Closed-loop measured return ratio for a series, shunt or dual injection."""
        injection_point, f = self._loop_arguments(injection_point, f)
        probes = ((injection_point.voltage, injection_point.current)
                  if isinstance(injection_point, DualInjection) else (injection_point,))
        names = tuple(dict.fromkeys(probe.input for probe in probes))
        columns = [self.inputs.index(name) for name in names]
        freqs = frequencies(f)
        result = np.empty(freqs.shape, complex)
        for index in np.ndindex(freqs.shape):
            try:
                response = self._orbit.evaluate(freqs[index], (0,), columns)[0]
                result[index] = return_ratio(response, names, self.outputs, injection_point)
            except ResonanceError:
                if self._orbit.autonomous:
                    raise
                residue, finite = self._orbit.probe_pole(freqs[index], columns)
                result[index] = pole_return_ratio(residue, finite, names, self.outputs, injection_point)
        return result

    def general_feedback(self, injection_point, drive, output, f):
        """Direct, asymptotic and closed transfer using the normal drive and one auxiliary injection."""
        if isinstance(injection_point, DualInjection) or injection_point.input == drive:
            raise ValueError("single injection needs one probe and a distinct normal drive")
        names = (drive, injection_point.input)
        response = self._bands(f, (0,), [self.inputs.index(name) for name in names])[0]
        return general_feedback(response, names, self.outputs, injection_point, drive, output)

    def margins(self, injection_point=None, f=None):
        """Find and refine the loop's gain and phase crossovers on the supplied Hz grid."""
        injection_point, f = self._loop_arguments(injection_point, f)
        return margins(f, self.loop_gain(injection_point, f),
                       evaluate=lambda frequency: self.loop_gain(injection_point, frequency))
