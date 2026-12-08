"""Controlled map differences for scalar parameters held through one period."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pwlsim as P

from ._engine_access import check_basis, increment_roundoff_scale, readout_snapshot, starting_readout
from .orbit import orbit_map
from .differentiation import PatternChange, central_difference
from .sampled import SampledModel


@dataclass(frozen=True)
class Parameter:
    """Physical value, fresh simulator factory, and optional initial step in parameter units."""

    value: float
    build: Callable
    step: float | None = None


def _readout_change(current, original, n):
    sources, rows, z = current
    names, ref, z0 = original
    if names != sources:
        # A factory can insert algebraic sources while preserving the electrical state basis.
        # Use a union of named coordinates before subtracting rows and source values.
        common = sorted(set(names) | set(sources))
        def align(labels, coefficients, point):
            indices = [*range(n), *(n+common.index(name) for name in labels), n+len(common)]
            full = np.zeros((len(coefficients), n+len(common)+1))
            state = np.zeros(full.shape[1])
            full[:, indices], state[indices] = coefficients, point
            return full, state
        rows, z = align(sources, rows, z)
        ref, z0 = align(names, ref, z0)
    return (rows-ref) @ z0 + rows @ (z-z0)


def _event_groups(result):
    groups = {}
    for event in result.events:
        if event["t"] <= result.t0:
            continue
        atoms = groups.setdefault(event["piece"], Counter())
        atoms.update(("guard", *label) for label in event["triggered"])
        atoms.update((event["kind"], *change) for change in event["changes"])
    return tuple(group for group in groups.values() if group)


def _same_itinerary(template, candidate):
    """A coincident nominal group can split while preserving all its individual transitions."""
    i = 0
    for group in template:
        remaining = group.copy()
        while remaining:
            if i == len(candidate) or not candidate[i] <= remaining:
                return False
            remaining -= candidate[i]
            i += 1
    return i == len(candidate)


def sampled_parameters(orbit, inputs, outputs, *, rtol=1e-7):
    """Differentiate a driven return map with respect to arbitrary held scalar parameters.

    inputs maps labels to Parameter. outputs maps labels to engine output expressions at
    the start of the interval. A changing clock samples at the end of the new period.
    """
    if getattr(orbit, "kind", None) != "steady_state":
        raise ValueError("held-parameter samples require a driven operating point")
    if not inputs or not outputs or not np.isfinite(rtol) or rtol <= 0:
        raise ValueError("provide named inputs, outputs and a positive derivative tolerance")
    data = orbit_map(orbit)
    n = len(data.names)
    pending = orbit.info["pending"]
    expressions = tuple(outputs.values())
    base_pattern = _event_groups(orbit)
    readout = readout_snapshot(orbit, expressions)
    base_pending = [(g, v) for _, g, v in pending]
    columns, differences = [], {}

    def observation(result, raw):
        timers = result.final_pending
        for group in data.pending_groups:
            if any(abs(timers[j][0] - timers[group[0]][0]) > 2e-12*data.period for j in group[1:]):
                raise PatternChange("a shared delayed gate action split across the parameter difference")
        dx = (raw["x_start"]-orbit.x0) + raw["dx"]
        times = [timers[group[0]][0]-pending[group[0]][0] for group in data.pending_groups]
        dy = _readout_change(readout_snapshot(result, expressions), readout, len(orbit.x0))
        return np.r_[dx, times, dy]

    roundoff = np.r_[increment_roundoff_scale(orbit), np.full(len(data.pending_groups), data.period),
                     np.zeros(len(expressions))]
    expected = np.r_[data.state_change, np.zeros(len(expressions))]

    for label, parameter in inputs.items():
        def evaluate(value):
            try:
                sim = parameter.build(value)
            except (ValueError, P.PWLError) as err:
                if value == parameter.value:
                    raise
                raise PatternChange(f"parameter factory rejected {label}={value:g}") from err
            check_basis(orbit, sim)
            end = sim.T * orbit.info["nper"]
            start = dict(x0=orbit.x0, key0=orbit.key_start, gv0=orbit.info["gv0"],
                         pending0=pending, suppress0=orbit.info["suppress"])
            result = sim.transient(end, **start, nsamp=1)
            if ((result.key0, result.key1) != (orbit.key0, orbit.key1) or
                    not _same_itinerary(base_pattern, _event_groups(result)) or
                    [(g, v) for _, g, v in result.final_pending] != base_pending):
                raise PatternChange("event sequence changed across the parameter difference")
            # Recording gives the full event sequence. The public raw run also supplies the
            # accumulated state increment before it is rounded onto the DC operating state.
            return observation(result, sim.transient(end, **start, record=False))

        base = evaluate(parameter.value)
        if not np.allclose(base, expected, rtol=1e-8, atol=1e-12 + 32*np.finfo(float).eps*roundoff):
            raise ValueError("parameter factory does not reproduce the nominal orbit")
        column, differences[label] = central_difference(evaluate, parameter.value, parameter.step,
                                                        base, rtol, magnitude_floor=roundoff)
        columns.append(column)
    derivative = np.column_stack(columns)
    return SampledModel(data.matrix, derivative[:n], starting_readout(orbit, expressions, len(data.pending_groups)),
                        derivative[n:], data.period, tuple(inputs), tuple(outputs), differences,
                        states=data.names, map_increment=data.map_increment)
