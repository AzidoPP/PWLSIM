"""One physical configuration of the network as the core realizes it."""
import ctypes

import numpy as np

from ._core import PwlConfiguration, pointer

CONSTRAINT_KINDS = 'loop', 'cut', 'mixed'


class ConfigurationView:
    """Read-only realization of one physical configuration.

    key: physical configuration key; M: augmented dynamics z' = M z with z = [x; u]; A: state block of M;
    Y: output rows over z; Cev: oriented guard rows over z, one per entry of ev_id (kind, element, sign);
    cons_x, cons_u, cons_P: constraint rows on x and u and the energy-normalized projector (None without
    constraints); constraint_kinds, constraint_states: per constraint 'loop', 'cut' or 'mixed' and the names of its states;
    free_directions: the directions of the network unknowns (node voltages, branch currents, signals) that the equations the
    constraints make redundant leave free, as columns."""
    __slots__ = ('key', 'M', 'A', 'Y', 'Cev', 'ev_id', 'cons_x', 'cons_u', 'cons_P', 'constraint_kinds',
                 'constraint_states', 'free_directions')

    def __init__(self, net, key, read):
        """read(PwlConfiguration): the call of the core that sets its counts and fills its arrays"""
        n, m, N = net.n, net.m, net.N
        c = PwlConfiguration()
        read(ctypes.byref(c))
        shapes = dict(M=(N, N), Y=(net.n_out, N), Cev=(c.n_ev, N), cons_x=(c.n_cons, n), cons_u=(c.n_cons, m),
                      cons_P=(n, c.n_cons), free=(net.dim, c.n_free))
        arrays = {name: np.empty(shape) for name, shape in shapes.items()}
        arrays.update(ev_id=np.empty((c.n_ev, 3), dtype=np.int32), cons_kind=np.empty(c.n_cons, dtype=np.int32))
        for name, a in arrays.items():
            setattr(c, name, pointer(a))
        read(ctypes.byref(c))
        for a in arrays.values():
            a.flags.writeable = False
        self.key = tuple(int(v) for v in key)
        self.M, self.A, self.Y, self.Cev = arrays['M'], arrays['M'][:n, :n], arrays['Y'], arrays['Cev']
        self.ev_id = tuple(map(tuple, arrays['ev_id'].tolist()))
        constrained = c.n_cons > 0
        self.cons_x, self.cons_u, self.cons_P = (arrays[k] if constrained else None for k in ('cons_x', 'cons_u', 'cons_P'))
        self.constraint_kinds = tuple(CONSTRAINT_KINDS[k] for k in arrays['cons_kind'].tolist())
        self.constraint_states = tuple(
            tuple(net.x_names[i] for i in np.flatnonzero(np.abs(row) > 1e-9 * np.abs(row).max())) for row in arrays['cons_x'])
        self.free_directions = arrays['free']

    def constraint_residual(self, state, inputs):
        """Energy-normalized constraint residuals for the supplied storage and source vectors."""
        if self.cons_x is None:
            return np.empty(0)
        return self.cons_x @ state + self.cons_u @ inputs

    def state_projection(self):
        """Return P and Q in the consistent initialization map x_consistent = P x + Q u."""
        state_count = self.A.shape[0]
        identity = np.eye(state_count)
        if self.cons_x is None:
            return identity, np.zeros((state_count, self.M.shape[1] - state_count))
        return identity - self.cons_P @ self.cons_x, -self.cons_P @ self.cons_u
