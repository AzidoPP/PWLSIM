"""Multiwinding linear and nonlinear transformer circuits, signed turns at the first pin."""

from dataclasses import dataclass
import math
import operator

import numpy as np

from .assembly import circuit_macro
from .controls import GateControls
from .hysteresis import MagneticLoss, StopLoop, add_stop_loop
from .magnetics import FluxCurve, MagneticWinding, add_hysteresis, add_saturating_inductor


def _matrix(value):
    m = np.asarray(value, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or len(m) < 2 or not np.all(np.isfinite(m)):
        raise ValueError("supply a finite square inductance matrix for at least two windings")
    if not np.allclose(m, m.T, rtol=1e-13, atol=0.):
        raise ValueError("the inductance matrix must be symmetric")
    try:
        np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise ValueError("the inductance matrix must be positive definite") from exc
    # With exactly dependent rows, the last Cholesky pivot can round positive.
    # The engine also solves this matrix as a general system.
    if np.linalg.slogdet(m)[0] <= 0:
        raise ValueError("the inductance matrix must be nonsingular and positive definite")
    return m


def _currents(values, size):
    i = np.zeros(size) if values is None else np.asarray(values, dtype=float)
    if i.shape != (size,) or not np.all(np.isfinite(i)):
        raise ValueError("supply one finite initial current per winding")
    return i


@circuit_macro
def add_coupled(circuit, name, terminals, matrix, *, currents=None):
    """Stamp named L windings and one K group. Matrix entries in H include leakage."""
    m = _matrix(matrix)
    pins = tuple(terminals)
    i0 = _currents(currents, len(m))
    if len(pins) != len(m) or any(len(pin) != 2 for pin in pins):
        raise ValueError("supply a pin pair per matrix row")
    names = [circuit.L(f"{name}.w{k+1}", a, b, m[k, k], i0=i0[k]) for k, (a, b) in enumerate(pins)]
    circuit.K(name, names, m)
    return names


def leakage_matrix(magnetizing, turns, leakage):
    """Return diag(L_leak) + Lm*n*nᵀ in H, with n the signed turns ratios to winding 1."""
    n, leak = np.asarray(turns, dtype=float), np.asarray(leakage, dtype=float)
    if (n.ndim != 1 or len(n) < 2 or leak.shape != n.shape or not np.all(np.isfinite(n))
            or np.any(n == 0) or not np.all(np.isfinite(leak)) or np.any(leak < 0)
            or not math.isfinite(magnetizing) or magnetizing <= 0):
        raise ValueError("need positive Lm, nonzero signed turns and nonnegative leakage per winding")
    n = n/n[0]
    return np.diag(leak) + magnetizing*np.outer(n, n)


@dataclass(frozen=True, eq=False)
class WindingFit:
    matrix: np.ndarray
    rms_relative: float
    max_relative: float


def fit_winding_matrix(open_inductances, short_tests):
    """Recover L in H from open self-inductances and pairwise shorts, other ports open.

    A short test is (drive_index, shorted_index, measured_H, mutual_sign) with
    zero-based indices, signed polarity from a separate turns test. A pair needs
    at least one observation. Repeated or reciprocal observations minimize squared
    fractional short-inductance error with the measured diagonal held fixed.
    """
    diagonal = np.asarray(open_inductances, dtype=float)
    if diagonal.ndim != 1 or len(diagonal) < 2 or not np.all(np.isfinite(diagonal) & (diagonal > 0)):
        raise ValueError("supply positive finite open-winding inductances")
    pairs = {}
    for driven, shorted, measured, sign in short_tests:
        i, j = operator.index(driven), operator.index(shorted)
        if i == j or not 0 <= min(i,j) <= max(i,j) < len(diagonal):
            raise ValueError("a short test requires two distinct winding indices")
        if sign not in (-1,1) or not (math.isfinite(measured) and 0 < measured <= diagonal[i]):
            raise ValueError("supply signed polarity and a positive short inductance no larger than the open value")
        key = tuple(sorted((i,j)))
        polarity, fractions = pairs.setdefault(key, (sign, []))
        if polarity != sign:
            raise ValueError(f"conflicting mutual polarity for winding pair {key}")
        fractions.append(measured/diagonal[i])
    if len(pairs) != len(diagonal)*(len(diagonal)-1)//2:
        raise ValueError("a short-circuit measurement is required for each winding pair")
    matrix = np.diag(diagonal)
    errors = []
    for (i,j), (sign, measured) in pairs.items():
        ratios = np.array(measured)
        weights = (np.min(ratios)/ratios)**2
        short_fraction = np.average(ratios, weights=weights)
        mutual = sign*math.sqrt(diagonal[i])*math.sqrt(diagonal[j])*math.sqrt(max(0.,1-short_fraction))
        matrix[i,j] = matrix[j,i] = mutual
        errors.extend(short_fraction/ratios-1)
    _matrix(matrix)
    matrix.setflags(write=False)
    residual = np.array(errors)
    return WindingFit(matrix, float(np.sqrt(np.mean(residual**2))), float(np.max(abs(residual))))


@dataclass(frozen=True)
class Transformer:
    magnetizing: MagneticWinding
    core_loss: str | None
    loss: MagneticLoss

    @property
    def controls(self):
        a, b = self.magnetizing.controls, self.loss.controls
        return GateControls({**a.initial, **b.initial}, a.crossings+b.crossings)


@circuit_macro
def add_transformer(circuit, name, windings, *, magnetizing, leakage, remanence=0.,
                    hysteresis=None, currents=None, direction_at_knee=0, hysteresis_currents=None):
    """Stamp an ideal XF with per-winding series leakage and a primary magnetizing branch.

    windings contains (positive pin, negative pin, signed turns) triples. magnetizing is
    a positive inductance in H or a primary FluxCurve. remanence is the initial primary
    flux linkage in Wb·turn. currents initializes the series leakage windings in A.
    """
    windings, leakage = tuple(windings), tuple(leakage)
    if (len(windings) < 2 or len(leakage) != len(windings) or
            any(len(w) != 3 or not math.isfinite(w[2]) or w[2] == 0 for w in windings) or
            any(not math.isfinite(x) or x < 0 for x in leakage) or not math.isfinite(remanence)):
        raise ValueError("need signed winding triples, nonnegative leakage per winding and finite remanence")
    i0 = _currents(currents, len(windings))
    if isinstance(hysteresis, StopLoop):
        hysteresis.initial_state(hysteresis_currents)
    elif hysteresis_currents is not None:
        raise ValueError("initial hysteresis currents require a StopLoop")
    curve = magnetizing if isinstance(magnetizing, FluxCurve) else FluxCurve([0, 1], [0, magnetizing])
    internal = []
    for k, ((p, n, turns), leak) in enumerate(zip(windings, leakage), 1):
        if leak:
            inner = f"{name}.pin{k}"
            circuit.L(f"{name}.leak{k}", p, inner, leak, i0=i0[k-1])
            p = inner
        internal.append((p, n, turns))
    circuit.XF(name, internal)
    p, n, _ = internal[0]
    winding = add_saturating_inductor(circuit, name+".mag", p, n, curve,
                                      i0=float(curve.current_at(remanence)), direction_at_knee=direction_at_knee)
    if isinstance(hysteresis, StopLoop):
        loss = add_stop_loop(circuit, name+".core", p, n, hysteresis, currents=hysteresis_currents)
        return Transformer(winding, None, loss)
    sink = None if hysteresis is None else add_hysteresis(circuit, name+".core", p, n, hysteresis)
    return Transformer(winding, sink, MagneticLoss(GateControls(), (sink,) if sink else ()))


@dataclass(frozen=True)
class Cantilever:
    turns: tuple
    magnetizing: float
    leakage_links: tuple


def cantilever_parameters(matrix):
    """Extended cantilever referred to winding 1. Each link is (zero-based i, j, H).

    n_i=L_i1/L_11 fixes the open-circuit ratios. The referred inverse L is
    H=diag(n) L^-1 diag(n). H*1 has only one nonzero entry, 1/L_11.
    Each pair therefore needs an inductance -1/H_ij. Positive off-diagonal
    terms require a negative branch and are diagnosed. add_coupled accepts
    any symmetric positive-definite matrix, including that case.
    """
    m = _matrix(matrix)
    turns = m[:, 0]/m[0, 0]
    if np.any(turns == 0):
        raise ValueError("a cantilever needs every winding coupled to its reference winding")
    referred = (m/turns[:,None])/turns[None,:]
    referred = (referred+referred.T)/2
    h = np.linalg.solve(referred, np.eye(len(m)))
    h = (h+h.T)/2
    # d(G^-1) = -G^-1 dG G^-1. Account for the scale of the measured matrix
    # and the inverse solve before interpreting a very small off-diagonal term.
    eps = np.finfo(float).eps
    uncertainty = len(m)*eps*(np.abs(h)@np.abs(referred)@np.abs(h))
    links, uncertain = [], []
    for i in range(len(m)):
        for j in range(i+1, len(m)):
            coupling = -h[i,j]
            if coupling < -uncertainty[i,j]:
                raise ValueError(f"windings {i+1}, {j+1} require a negative cantilever link; use add_coupled")
            if coupling > uncertainty[i,j]:
                links.append((i, j, 1/coupling))
            elif coupling > 0:
                uncertain.append((i, j, 1/coupling))
    if uncertain:
        # Omit uncertain links only if the sparse graph reproduces the supplied
        # inductances at round-off. A resolvable weak branch remains in the graph.
        graph = np.zeros_like(h)
        graph[0,0] = 1/m[0,0]
        for i, j, l in links:
            graph[i,i] += 1/l
            graph[j,j] += 1/l
            graph[i,j] -= 1/l
            graph[j,i] -= 1/l
        try:
            actual = np.linalg.solve(graph, np.eye(len(m)))
            norm = np.sqrt(np.outer(np.diag(referred), np.diag(referred)))
            unresolved = np.max(np.abs(actual-referred)/norm) <= 32*len(m)*eps
        except np.linalg.LinAlgError:
            unresolved = False
        if not unresolved:
            links = sorted(links+uncertain)
    return Cantilever(tuple(turns), m[0, 0], tuple(links))


@circuit_macro
def add_cantilever(circuit, name, terminals, matrix, *, currents=None):
    """Stamp a positive extended cantilever as XF ratios and uncoupled L branches."""
    m = _matrix(matrix)
    model = cantilever_parameters(m)
    pins = tuple(terminals)
    if len(pins) != len(m) or any(len(pin) != 2 for pin in pins):
        raise ValueError("supply one pin pair per winding")
    phi = (m @ _currents(currents, len(m)))/model.turns
    ref = pins[0][1]
    nodes = [pins[0][0]]
    for k, ((p, n), ratio) in enumerate(zip(pins[1:], model.turns[1:]), 2):
        local = f"{name}.port{k}"
        circuit.XF(f"{name}.turns{k}", [(p, n, ratio), (local, ref, 1.)])
        nodes.append(local)
    circuit.L(name+".mag", nodes[0], ref, model.magnetizing, i0=phi[0]/model.magnetizing)
    for i, j, inductance in model.leakage_links:
        circuit.L(f"{name}.link{i+1}_{j+1}", nodes[i], nodes[j], inductance, i0=(phi[i]-phi[j])/inductance)
    return model
