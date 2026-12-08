"""Composition and differentiability of simultaneous event variations."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Jump:
    state: np.ndarray
    input: np.ndarray
    area_state: np.ndarray
    area_input: np.ndarray
    increment: np.ndarray

    def followed_by(self, step):
        return Jump(step.state @ self.state, step.state @ self.input + step.input,
                    self.area_state + step.area_state @ self.state,
                    self.area_input + step.area_state @ self.input + step.area_input,
                    step.increment + step.state @ self.increment)

    def agrees(self, other):
        for a, b in ((self.increment, other.increment), (self.input, other.input),
                     (self.area_state, other.area_state), (self.area_input, other.area_input)):
            # A row has common output units. Allow rounding of a cancellation within that row.
            scale = np.maximum(abs(a), abs(b))
            roundoff = 64*np.finfo(float).eps*np.max(scale, axis=1, initial=0.)[:, None]
            if np.any(abs(a-b) > 2e-10*scale + roundoff):
                return False
        return True


def saltation(flow_change, time_x, time_u, output_drop, projector=None):
    """Continuous nominal state, a movable boundary, and optional storage projection."""
    n, size = len(flow_change), len(time_x)
    bump = np.zeros((size, size))
    bump[:n] = np.outer(flow_change, time_x)
    state = np.eye(size) + bump
    drive = np.zeros((size, len(time_u)))
    drive[:n] = np.outer(flow_change, time_u)
    if projector is not None:
        normal, lift = projector
        correction = lift @ (normal @ state[:n])
        state[:n] -= correction
        bump[:n] -= correction
        drive[:n] -= lift @ (normal @ drive[:n])
    return Jump(state, drive, np.outer(output_drop, time_x), np.outer(output_drop, time_u), bump)


def _component(start_key, indices, advance, identity):
    count = len(indices)
    paths = {0: (start_key, identity)}
    for mask in range(1 << count):
        key, previous = paths.pop(mask)
        if mask == (1 << count)-1:
            return key, previous
        for i in range(count):
            bit = 1 << i
            if bit & mask:
                continue
            following, step = advance(key, indices[i])
            result = previous.followed_by(step)
            target = mask | bit
            if target in paths:
                known_key, known = paths[target]
                if following != known_key or not known.agrees(result):
                    raise ValueError("simultaneous events have an order-dependent first variation")
            else:
                paths[target] = following, result


def compose_orders(start_key, end_key, components, advance, identity):
    """Compare orderings within electrically connected groups and compose the full transition."""
    if len(components) == 1:
        key, result = _component(start_key, components[0], advance, identity)
    else:
        for group in components:
            if len(group) > 1:
                _component(start_key, group, advance, identity)
        # Independent domains commute. Use the recorded ordering for the joint result.
        key, result = start_key, identity
        for i in range(sum(map(len, components))):
            key, step = advance(key, i)
            result = result.followed_by(step)
    if key != end_key:
        raise ValueError("simultaneous transition does not reach the recorded configuration")
    return result
