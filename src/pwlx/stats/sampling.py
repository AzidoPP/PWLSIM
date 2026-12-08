"""Circuit sampling with nearest solved periodic states local to each SweepPool worker."""
from dataclasses import dataclass
from functools import partial
import numpy as np
import pwlsim as P

from .model import event_signature, warm_start


class OrbitSampler:
    """Carry detached warm states between samples in a single process."""

    def __init__(self, model):
        self.model = model
        self.scale = model.parameters.scales
        self.points = []
        self.starts = []
        self.ids = []

    def evaluate(self, point, index):
        point = self.model.parameters.vector(point)
        scaled = point/self.scale
        near, warm = -1, None
        if self.points:
            delta = np.asarray(self.points) - scaled
            k = np.argmin(np.einsum("ij,ij->i", delta, delta))
            near, warm = self.ids[k], self.starts[k]
        try:
            result = self.model.solve(point, warm)
        except (P.ConvergenceError, P.ConsistencyError, P.ChatteringError, P.SingularConfigError,
                np.linalg.LinAlgError):
            if warm is None:
                raise
            near = -1
            result = self.model.solve(point)
        values = self.model.measure(result)
        self.points.append(scaled)
        self.starts.append(warm_start(result))
        self.ids.append(index)
        return values, event_signature(result), near


def _evaluate(worker, item, previous):
    index, point = item
    values, _, near = worker.evaluate(point, index)
    return (values, near), None


@dataclass(frozen=True)
class SampleBatch:
    points: np.ndarray
    values: np.ndarray
    warm_from: np.ndarray
    failures: dict

    def require_complete(self):
        if self.failures:
            i = min(self.failures)
            raise ValueError(f"{len(self.failures)} failed sample(s), first at {i}: {self.failures[i]}")
        return self.values


def evaluate_samples(model, points, *, workers=1):
    """Preserve input order. A failed point keeps its row with NaNs and a SweepFailure.

    Each worker seeds a solve from its nearest successful point in scaled parameter space.
    For workers > 1 supply picklable builders and measures and guard the script entry point.
    """
    p = np.asarray(points, float)
    if (p.ndim != 2 or p.shape[1] != len(model.parameters.names) or not np.isfinite(p).all()
            or not isinstance(workers, (int, np.integer)) or workers < 1):
        raise ValueError("supply finite rows in parameter order and a positive worker count")
    with P.SweepPool(partial(OrbitSampler, model), workers=workers, solve=_evaluate) as pool:
        rows = pool.map(enumerate(p))
    failures = {i: row for i, row in enumerate(rows) if isinstance(row, P.SweepFailure)}
    types = [v[0].dtype for i, v in enumerate(rows) if i not in failures]
    values = np.full((len(p), len(model.measures)), np.nan, dtype=np.result_type(float, *types))
    near = np.full(len(p), -1)
    for i, row in enumerate(rows):
        if i not in failures:
            values[i], near[i] = row
    return SampleBatch(p.copy(), values, near, failures)
