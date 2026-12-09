"""Harmonic transfer of a periodic, piecewise-constant variational system."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import expm, expm_frechet

from .balance import StateBalance
from .closure import bounded_solution, clock_factor, pole_parts, propagation, resolvent, unit_resonances
from .hold import clock_integral, moments, phase_weight
from .integrals import weighted_integral as _weighted_integral
from .sampled import SampledModel


@dataclass(frozen=True)
class Interval:
    duration: float
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    J: np.ndarray                 # state jump at the right boundary
    K: np.ndarray
    area_state: np.ndarray        # moving-boundary output impulse area per state and input
    area_input: np.ndarray
    output_drop: np.ndarray       # nominal y before minus y after the boundary
    flow: np.ndarray              # nominal xdot at the left boundary
    jump_increment: np.ndarray    # J-I before adding the identity
    nominal_output: np.ndarray    # nominal output at the initial right limit
    output_rate: np.ndarray | None = None    # ordinary output per source rate
    jump_rate: np.ndarray | None = None      # moving guard's state jump per source rate
    area_rate: np.ndarray | None = None      # moving guard's output impulse area per source rate

    def __post_init__(self):
        if not np.isfinite(self.duration) or self.duration < 0:
            raise ValueError("interval duration must be finite and nonnegative")
        for name in ("A", "B", "C", "D", "J", "K", "area_state", "area_input", "output_drop", "flow",
                     "jump_increment", "nominal_output", "output_rate", "jump_rate", "area_rate"):
            if getattr(self, name) is None:
                continue
            given = np.asarray(getattr(self, name))
            if np.iscomplexobj(given) and np.any(given.imag != 0):
                raise ValueError(f"interval {name} must be real")
            array = np.array(given.real, dtype=float, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"interval {name} contains nonfinite entries")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
class HarmonicOrbit:
    """Propagate and observe the variational equations for a detached orbit."""

    def __init__(self, intervals, period, inputs, outputs, fm, sample_indices=None, section_time=None,
                 state_names=None, pending_groups=(), initial_projection=None, state_feedthrough=None,
                 rate_guard=None, nominal_mean=None):
        self.intervals = tuple(intervals)
        self.period = float(period)
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        if not self.intervals or not np.isfinite(self.period) or self.period <= 0:
            raise ValueError("an orbit needs intervals spanning a positive finite period")
        if not np.isclose(sum(p.duration for p in self.intervals), self.period, rtol=1e-10, atol=0.):
            raise ValueError("interval durations do not span the specified period")
        if (not self.inputs or not self.outputs or len(set(self.inputs)) != len(self.inputs)
                or len(set(self.outputs)) != len(self.outputs)):
            raise ValueError("an orbit needs unique input and output labels")
        n, m, p = len(self.intervals[0].A), len(self.inputs), len(self.outputs)
        shapes = {"A": (n, n), "B": (n, m), "C": (p, n), "D": (p, m), "J": (n, n), "K": (n, m),
                  "area_state": (p, n), "area_input": (p, m), "output_drop": (p,), "flow": (n,),
                  "jump_increment": (n, n), "nominal_output": (p,), "output_rate": (p, m),
                  "jump_rate": (n, m), "area_rate": (p, m)}
        for phase in self.intervals:
            for name, shape in shapes.items():
                array = getattr(phase, name)
                if array is not None and array.shape != shape:
                    raise ValueError(f"interval {name} must have shape {shape}")
        self._fm = np.array(fm, dtype=float, copy=True)
        if self._fm.shape != (m,) or not np.all(np.isfinite(self._fm)):
            raise ValueError("frequency input factors must be finite and match the input labels")
        self._sample_indices = (np.arange(len(self.intervals[0].A)) if sample_indices is None
                                else np.asarray(sample_indices, dtype=int))
        self._section_time = section_time
        self.states = tuple(state_names) if state_names is not None else tuple(
            f"x[{i}]" for i in range(len(self._sample_indices)))
        self.pending_groups = tuple(pending_groups)
        self._matrix, self._increment = propagation(self.intervals)
        self._initial_projection = None if initial_projection is None else np.array(initial_projection, copy=True)
        self._state_feedthrough = (np.zeros((len(self._sample_indices), m)) if state_feedthrough is None
                                   else np.array(state_feedthrough, copy=True))
        self._rate_guard = np.zeros(m, bool) if rate_guard is None else np.array(rate_guard, bool, copy=True)
        self._nominal_mean = None if nominal_mean is None else np.array(nominal_mean, copy=True)

    @property
    def autonomous(self):
        return self._section_time is not None

    def _segments(self, s, rate=None, columns=None):
        columns = np.arange(len(self.inputs)) if columns is None else columns
        rate = self._fm[columns] if rate is None else rate
        m = len(columns)
        n = len(self.intervals[0].A)
        size = n + m + (n if np.any(rate) else 0)
        result = []
        for phase in self.intervals:
            g = np.zeros((size, size), dtype=complex)
            g[:n, :n] = phase.A - s * np.eye(n)
            g[:n, n:n+m] = phase.B[:, columns]
            drive = np.zeros((size, m), dtype=complex)
            drive[n:n+m] = np.eye(m)
            if size > n + m:
                # Carrier-aligned coordinates give forcing -xdot_nominal * delta_f / fs.
                g[:n, n+m:] = -np.eye(n)
                g[n+m:, n+m:] = phase.A
                drive[n+m:] = np.outer(phase.flow, rate)
            transition = expm(g * phase.duration)[:n]
            result.append((g, drive, transition[:, :n], transition @ drive))
        return result

    def _forcing(self, segments, *, section_sample=False, columns=None, s=0.):
        columns = np.arange(len(self.inputs)) if columns is None else columns
        n, m = len(self._matrix), len(columns)
        b = np.zeros((n, m))
        for i, (phase, (_, _, e, forced)) in enumerate(zip(self.intervals, segments)):
            jx, ju = phase.J, phase.K[:, columns]
            if s and phase.jump_rate is not None:
                ju = ju + s*phase.jump_rate[:, columns]
            if section_sample and self._section_time is not None and i == len(segments)-1:
                # Shift the fixed-time endpoint to its actual section crossing.
                time_x, time_u = self._section_time
                velocity = self.intervals[0].flow
                jx = jx + np.outer(velocity, time_x)
                ju = ju + np.outer(velocity, time_u[columns])
            b = jx @ (e @ b + forced) + ju
        return b

    def _forcing_dz(self, s, segments, columns):
        """Derivative in z of the physical one-period forcing at a removable alias."""
        n = len(self._matrix)
        x = np.zeros((n, len(columns)), complex)
        dx = np.zeros_like(x)
        for phase, (generator, drive, e, forced) in zip(self.intervals, segments):
            direction = np.zeros_like(generator)
            direction[:n, :n] = -phase.duration*np.eye(n)
            prime = expm_frechet(generator*phase.duration, direction, compute_expm=False)[:n]
            dx = phase.J @ (e @ dx + prime[:, :n] @ x + prime @ drive)
            x = phase.J @ (e @ x + forced) + phase.K[:, columns]
            if phase.jump_rate is not None:
                x += s*phase.jump_rate[:, columns]
                dx += phase.jump_rate[:, columns]
        return x + dx/self.period

    @cached_property
    def _resonances(self):
        return unit_resonances(self._matrix, self._increment)

    def _divided_forcing(self, s0, segments, columns, darg, z, z0, gap):
        """b(z0) and [b(z)-b(z0)]/(z-z0) without subtracting near-equal propagations."""
        n = len(self._matrix)
        x0 = np.zeros((n, len(columns)), complex)
        diff = np.zeros_like(x0)
        anchor = self._segments(s0, columns=columns)
        for phase, actual, base in zip(self.intervals, segments, anchor):
            g, _, e, _ = actual
            g0, drive, e0, forced0 = base
            size = len(g)
            block = np.zeros((2*size, 2*size), complex)
            block[:size, :size], block[size:, size:] = g*phase.duration, g0*phase.duration
            block[:n, size:size+n] = -phase.duration*np.eye(n)
            divided = expm(block)[:n, size:]
            diff = phase.J @ (e @ diff + divided[:, :n] @ x0 + divided @ drive)
            x0 = phase.J @ (e0 @ x0 + forced0) + phase.K[:, columns]
            if phase.jump_rate is not None:
                diff += phase.jump_rate[:, columns]
                x0 += s0*phase.jump_rate[:, columns]
        return z0*x0, x0+(z*darg/(self.period*gap))*diff

    def _driven_start(self, f, s, z, dz, b, segments, columns, hold):
        cycles = float(f*self.period)
        nearest = None
        for phase, z0, space in self._resonances:
            turns = round(cycles-phase)
            offset = (cycles-turns) - phase
            if abs(offset) <= np.cbrt(np.finfo(float).eps) and (nearest is None or abs(offset) < abs(nearest[0])):
                nearest = (offset, turns+phase, z0, space)
        if nearest is None:
            derivative = None if hold else lambda: self._forcing_dz(s, segments, columns)
            return bounded_solution(self._matrix, self._increment, z, dz, b, derivative)
        offset, origin, z0, space = nearest
        darg = 2j*np.pi*offset
        gap = z0*np.expm1(darg)
        # at the resonance: the clock offset is within the rounding of `cycles`, or within the band of the
        # resolvent's own rank decision (the resonance phase is an eigenvalue of a computed matrix; two
        # computations of it differ by more than 4 eps |cycles|)
        if abs(offset) <= 4*np.finfo(float).eps*max(abs(cycles), abs(origin)) or space.on_pole(gap):
            derivative = np.zeros_like(b) if hold else self._forcing_dz(s, segments, columns)
            return space.continued(0., b, b, derivative)
        b0, divided = (b, np.zeros_like(b)) if hold else self._divided_forcing(
            2j*np.pi*origin/self.period, segments, columns, darg, z, z0, gap)
        return space.continued(gap, b, b0, divided)

    def _mean_readout(self, segments):
        n, m = self.intervals[0].B.shape
        p = len(self.outputs)
        x = np.column_stack([np.eye(n), np.zeros((n, m))])
        u = np.column_stack([np.zeros((m, n)), np.eye(m)])
        total = np.zeros((p, n+m), complex)
        for phase, (generator, drive, e, forced) in zip(self.intervals, segments):
            initial = drive @ u
            initial[:n] += x
            rows = np.zeros((p, len(generator)))
            rows[:, :n], rows[:, n:n+m] = phase.C, phase.D
            total += _weighted_integral(generator, rows, phase.duration, self.period, 0.) @ initial
            pre = e @ x + forced @ u
            total += (phase.area_state @ pre + phase.area_input @ u)/self.period
            x = phase.J @ pre + phase.K @ u
        if self._section_time is not None:
            tx, tu = self._section_time
            dt = tx @ pre + tu @ u
            total += np.outer(self.intervals[0].nominal_output-self._nominal_mean, dt)/self.period
        return total[:, :n].real, total[:, n:].real

    def sampled(self, *, readout="start"):
        """Held-input model with a right-limit sample or the mean of the ensuing cycle."""
        if readout not in ("start", "mean"):
            raise ValueError("sampled readout must be 'start' or 'mean'")
        if np.any(self._rate_guard):
            raise ValueError("holding this source creates an impulse in a switching guard at the clock")
        segments = self._segments(0.)
        b = self._forcing(segments, section_sample=True)
        a, delta = (self._matrix, self._increment) if self._section_time is None else propagation(
            self.intervals, self._section_time)
        first = self.intervals[0]
        keep = self._sample_indices
        c, d = (first.C, first.D) if readout == "start" else self._mean_readout(segments)
        a, b, delta, c = a.real[np.ix_(keep, keep)], b.real[keep], delta[np.ix_(keep, keep)], c[:, keep]
        if self._initial_projection is not None:
            proj = self._initial_projection
            a, delta, c = a @ proj, (proj-np.eye(len(proj))) + delta @ proj, c @ proj
        states, lifted, impulse = self.states, self._state_feedthrough, first.output_rate
        if readout == "mean" and impulse is not None and np.any(impulse):
            # A source step carries E*(u[k]-u[k-1]) of charge or flux into this cycle.
            active = np.flatnonzero(np.any(impulse != 0, axis=0))
            count, n = len(active), len(a)
            a, delta = np.pad(a, ((0, count), (0, count))), np.pad(delta, ((0, count), (0, count)))
            delta[n:, n:] = -np.eye(count)
            b = np.vstack([b, np.eye(len(self.inputs))[active]])
            c = np.column_stack([c, -impulse[:, active]/self.period])
            d = d + impulse/self.period
            states += tuple(f"previous {self.inputs[u]}" for u in active)
            lifted = np.pad(lifted, ((0, count), (0, 0)))
            impulse = None
        return SampledModel(a, b, c, d, self.period, self.inputs, self.outputs, states=states,
                            map_increment=delta, state_feedthrough=lifted, clock_impulse=impulse)

    def _autonomous_phase(self, lhs, b, integral):
        velocity = self.intervals[0].flow
        n, m = b.shape
        bordered = np.zeros((n+1, n+1), complex)
        bordered[:n, :n] = lhs
        bordered[:n, n] = integral*velocity
        bordered[n, np.argmax(abs(velocity))] = 1.
        solution = np.linalg.solve(bordered, np.vstack([b, np.zeros((1, m))]))
        return solution[:n], solution[n]

    def _autonomous_carrier(self, f, s, columns, segments, b, lhs, offset, turns, z):
        """Continue compatible forcing through a natural harmonic using the known phase tangent."""
        velocity = self.intervals[0].flow
        n = len(velocity)
        gauge = np.zeros(n)
        gauge[np.argmax(abs(velocity))] = 1.
        adjoint = np.block([[-self._increment.T, gauge[:, None]], [velocity[None, :], np.zeros((1, 1))]])
        left = np.linalg.solve(adjoint, np.r_[np.zeros(n), 1.])[:n]
        section, _ = self._autonomous_phase(lhs, b, self.period)
        exact = abs(offset) <= 4*np.finfo(float).eps*abs(f*self.period)
        if exact:
            b0, divided = b, self._forcing_dz(s, segments, columns)
            gap = 0.
        else:
            darg = 2j*np.pi*offset
            gap = np.expm1(darg)
            b0, divided = self._divided_forcing(2j*np.pi*turns/self.period, segments, columns,
                                                darg, z, 1., gap)
        residue = left @ b0
        bound = 256*n*np.finfo(float).eps*(abs(left) @ (abs(b0)+abs(divided)))
        driven = abs(residue) > bound
        if exact and np.any(driven):
            raise ValueError("forcing at the autonomous carrier harmonic excites secular phase motion")
        phase = left @ (divided-section)
        if not exact:
            phase += np.where(driven, residue, 0.)/gap
        return section + np.outer(velocity, phase)

    def frequency_sensitivity(self):
        """Free-running frequency derivative in Hz per unit of each constant input."""
        if self._section_time is None:
            raise ValueError("frequency sensitivity requires a free-running orbit")
        b = self._forcing(self._segments(0.))
        _, rate = self._autonomous_phase(-self._increment, b, self.period)
        return rate.real/self.period

    def evaluate(self, f, orders, columns, hold=False, method="integral"):
        s = 2j * np.pi * f
        z, dz = clock_factor(f, self.period)
        if hold and dz == 0:
            # The clock samples a constant at every integer multiple of the orbit frequency.
            alias = round(f*self.period)
            dc = self.evaluate(0., tuple(k+alias for k in orders), columns, method=method)
            return {k: dc[k+alias] for k in orders}
        if hold and np.any(self._rate_guard[columns]):
            raise ValueError("holding this source creates an impulse in a switching guard at the clock")
        drive_s = 0. if hold else s
        segments = self._segments(drive_s, columns=columns)
        b = self._forcing(segments, columns=columns, s=drive_s)
        if not hold:
            b = z*b
        rate = self._fm[columns]
        if self._section_time is None:
            q = self._driven_start(f, s, z, dz, b, segments, columns, hold)
        else:
            lhs = resolvent(self._matrix, self._increment, z, dz)
            cycles = f*self.period
            if f == 0 and any(orders):
                raise ValueError("DC sidebands of a free-running orbit depend on its carrier phase")
            turns = round(cycles)
            if not hold and turns and abs(cycles-turns) <= np.cbrt(np.finfo(float).eps):
                q = self._autonomous_carrier(f, s, columns, segments, b, lhs, cycles-turns, turns, z)
            else:
                integral = self.period if hold or s == 0 else dz/s
                q, rate = self._autonomous_phase(lhs, b, integral)
                segments = self._segments(drive_s, rate, columns)
        n, m = b.shape
        p = len(self.outputs)
        result = {k: np.zeros((p, m), complex) for k in orders}
        balance = StateBalance(self.intervals[0], self.period, f, orders, columns, hold) if method == "balance" else None
        start = 0.
        for phase, (generator, drive, e, forced) in zip(self.intervals, segments):
            initial = drive.copy()
            initial[:n] = q
            rows = np.zeros((p, len(generator)))
            rows[:, :n], rows[:, n:n+m] = phase.C, phase.D[:, columns]
            pre = e @ q + forced
            ju, area = phase.K[:, columns], phase.area_input[:, columns]
            if drive_s and phase.output_rate is not None:
                rows = rows.astype(complex)
                rows[:, n:n+m] += drive_s*phase.output_rate[:, columns]
                ju = ju + drive_s*phase.jump_rate[:, columns]
                area = area + drive_s*phase.area_rate[:, columns]
            impulse = (phase.area_state @ pre + area) / self.period
            end = start + phase.duration
            for k in orders:
                shift = 2j * np.pi * k / self.period + (s if hold else 0.)
                ph0, ph1 = np.exp(-shift * start), np.exp(-shift * end)
                if balance is None:
                    integral = _weighted_integral(generator, rows, phase.duration, self.period, shift)
                    regular = ph0 * (integral @ initial)
                else:
                    regular = balance.interval(k, phase, generator, rows, initial, pre, ju, start, shift, ph0, ph1)
                result[k] += regular + ph1 * impulse
                if hold and np.any(rate):
                    coef = clock_integral(phase, start, shift, self.period,
                                          phase_weight(s, shift, self.period, dz),
                                          self.intervals[0].nominal_output)
                    result[k] += np.outer(coef, rate)
                elif k and np.any(rate):
                    if f == 0:
                        raise ValueError("DC frequency modulation has unbounded carrier phase in sidebands")
                    # Return from clock coordinates to physical time, including carrier jumps.
                    slope = _weighted_integral(phase.A, phase.C, phase.duration, self.period, shift)
                    coeff = ph0 * (slope @ phase.flow) - ph1 * phase.output_drop / self.period
                    result[k] += np.outer(coeff, rate) / s
            q = phase.J @ pre + ju
            start = end
        if hold and self.intervals[0].output_rate is not None:
            clock = (dz/z/self.period)*self.intervals[0].output_rate[:, columns]
            for k in orders:
                result[k] += clock
        if balance is not None:
            for k in orders:
                value = balance.complete(k, result[k])
                result[k] = self.evaluate(f, (k,), columns, hold)[k] if value is None else value
        return result

    def boundary_states(self, f, columns):
        """Envelope of the state variation just after each boundary for inputs exp(j2 pi f t) (index: the interval
        that follows; 0 is the right limit at the period start).  The physical variation is exp(j2 pi f t) times it."""
        if self._section_time is not None:
            raise ValueError("boundary samples need a driven orbit")
        s = 2j*np.pi*f
        z, dz = clock_factor(f, self.period)
        segments = self._segments(s, columns=columns)
        b = z*self._forcing(segments, columns=columns, s=s)
        q = self._driven_start(f, s, z, dz, b, segments, columns, False)
        out = [q]
        for phase, (_, _, e, forced) in zip(self.intervals[:-1], segments):
            ju = phase.K[:, columns]
            if phase.jump_rate is not None:
                ju = ju + s*phase.jump_rate[:, columns]
            q = phase.J @ (e @ q + forced) + ju
            out.append(q)
        return out

    def probe_pole(self, f, columns):
        """Fundamental probe residues and finite terms, including the derivative of the readout."""
        s = 2j*np.pi*f
        z, dz = clock_factor(f, self.period)
        segments = self._segments(s, columns=columns)
        b = z*self._forcing(segments, columns=columns, s=s)
        db = self._forcing_dz(s, segments, columns)
        pole, q = pole_parts(self._matrix, self._increment, z, dz, b, db)
        n, m = b.shape
        residue = np.zeros((len(self.outputs), m), complex)
        finite = np.zeros_like(residue)
        bound = np.zeros(residue.shape)
        start = 0.
        for ph, (g, drive, e, forced) in zip(self.intervals, segments):
            initial = drive.copy()
            initial[:n] = q
            rows = np.zeros((len(self.outputs), len(g)), complex)
            rows[:, :n], rows[:, n:n+m] = ph.C, ph.D[:, columns]
            area, ju = ph.area_input[:, columns], ph.K[:, columns]
            if ph.output_rate is not None:
                rows[:, n:n+m] += s*ph.output_rate[:, columns]
                area, ju = area+s*ph.area_rate[:, columns], ju+s*ph.jump_rate[:, columns]
            pre, rp = e @ q + forced, e @ pole
            finite += _weighted_integral(g, rows, ph.duration, self.period, 0.) @ initial
            finite += (ph.area_state @ pre+area)/self.period
            ix, it = moments(ph.A-s*np.eye(n), ph.C, ph.duration, self.period)
            regular_area = ix @ pole
            moving_area = (ph.area_state @ rp)/self.period
            residue += regular_area + moving_area
            bound += abs(ix) @ abs(pole) + abs(ph.area_state) @ abs(rp)/self.period
            end = start+ph.duration
            # dY/dz times the state residue also contributes to the finite output.
            finite -= (it @ pole + start*regular_area + end*moving_area)/(self.period*z)
            q, pole = ph.J @ pre+ju, ph.J @ rp
            start = end
        residue[abs(residue) <= 256*np.finfo(float).eps*bound] = 0.
        return residue, finite
