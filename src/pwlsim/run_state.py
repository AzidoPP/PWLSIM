"""What a run hands to the run that continues it (C++ run.hpp RunState)."""
import numpy as np

from . import validate as _V
from .constants import EV_CQDN, EV_CQUP, EV_TRIG, EVENT_NAMES
from .segments import MODE_EVENTS
from .errors import InputError


def _fixed(values, dtype):
    out = np.array(values, dtype=dtype).ravel()
    out.flags.writeable = False
    return out


class RunState:
    """The state of a run at the time t: Result.end_state, and of an orbit Result.start_state.  A run started from it
    (transient, replay, period_map, steady_state: start=) goes on as the run it came from.

    t            time [s]
    x            the state in the order of state_names (read-only); the states of time-varying sources are not among them, they
                 follow from the law of the source and t
    key          the configuration before the changes due at t, one entry per entry (kind, name) of elements
    gates        the gates before the changes due at t, in the order of gate_names (read-only)
    pending      the delayed gate writes still to come: ((time after t, gate, value), ...)
    fired        the guards that crossed and wait for their function to come back to zero: ((kind, element, sign), ...), the
                 element as its index among those of its kind

    The object does not change; replace(x=..., ...) gives a state with other values.  It pickles and holds no simulator.
    Simulators of a circuit with other states, gates, elements or triggers refuse it by their names."""
    __slots__ = ('t', 'x', 'key', 'gates', 'pending', 'fired',
                 'state_names', 'gate_names', 'elements', 'trigger_names')
    NAMES = ('state_names', 'gate_names', 'elements', 'trigger_names')

    def __init__(self, names, t, x, key, gates, pending=(), fired=()):
        def put(field, value):
            object.__setattr__(self, field, value)
        for field, given in zip(self.NAMES, names):
            put(field, tuple(given))
        put('t', float(t))
        put('x', _fixed(x, float))
        put('key', tuple(int(v) for v in key))
        put('gates', _fixed(gates, np.int8))
        put('pending', tuple((float(d), str(g), int(v)) for d, g, v in pending))
        put('fired', tuple(sorted(fired)))

    def __setattr__(self, name, value):
        raise AttributeError('a RunState does not change: replace(%s=...) gives another one' % name)

    def __delattr__(self, name):
        raise AttributeError('a RunState does not change')

    def __eq__(self, other):
        if not isinstance(other, RunState):
            return NotImplemented
        return all(np.array_equal(getattr(self, field), getattr(other, field)) for field in self.__slots__)

    def __hash__(self):
        return hash((self.t, self.key, self.x.tobytes(), self.gates.tobytes(), self.pending))

    def __reduce__(self):
        return RunState, (self.names, self.t, self.x, self.key, self.gates, self.pending, self.fired)

    @property
    def names(self):
        return tuple(getattr(self, field) for field in self.NAMES)

    @property
    def arguments(self):
        """the arguments of a run that starts from this state (integrate.run_core), its time apart"""
        return dict(key0=self.key, gv0=self.gates, suppress0=self.fired, left=True,
                    pending0=[(self.t + delay, self.gate_names.index(gate), value) for delay, gate, value in self.pending])

    def replace(self, *, t=None, x=None, key=None, gates=None, pending=None):
        """this state with other values: x as a vector or {state name: value}, gates as a vector or {gate: 0/1}, the others as
        the fields"""
        return RunState(self.names, self.t if t is None else _V.real('RunState', 't', t),
                        self.x if x is None else self._changed('x', self.state_names, self.x, x),
                        self.key if key is None else key,
                        self.gates if gates is None else self._changed('gates', self.gate_names, self.gates, gates),
                        self.pending if pending is None else pending, self.fired)

    @staticmethod
    def _changed(field, names, old, given):
        if not isinstance(given, dict):
            return _V.array('RunState', field, given, shape=(len(names),))
        new = np.array(old, dtype=float)
        for name, value in given.items():
            if name not in names:
                raise InputError('RunState: %s has no %r (%s)' % (field, name, ', '.join(names)))
            new[names.index(name)] = _V.real('RunState', name, value)
        return new

    def check(self, owner, names):
        """refuse the state where these names, a simulator's, are others than its own"""
        for what, own, given in zip(('states', 'gates', 'elements', 'triggers'), names, self.names):
            if tuple(own) != given:
                here, there = [n for n in own if n not in given], [n for n in given if n not in own]
                raise InputError('%s: start is the state of another circuit: %s' % (owner, '; '.join(
                    '%s only in %s: %s' % (what, where, ', '.join(map(str, listed)))
                    for where, listed in (('this circuit', here), ('that one', there)) if listed)
                    or '%s in another order' % what))

    def guard(self, event):
        """a guard in words"""
        kind, element, sign = event
        if kind == EV_TRIG:
            return '%s (%s)' % (self.trigger_names[element], 'rising' if sign > 0 else 'falling')
        owner = 'charge curve' if kind in (EV_CQUP, EV_CQDN) else 'mode' if kind in MODE_EVENTS else 'diode'
        return '%s: %s' % ([name for kind_, name in self.elements if kind_ == owner][element], EVENT_NAMES[kind])

    def __repr__(self):
        parts = ['t=%.12g' % self.t, 'x={%s}' % ', '.join('%s: %.9g' % p for p in zip(self.state_names, self.x)),
                 'key={%s}' % ', '.join('%s: %d' % (name, v) for (_, name), v in zip(self.elements, self.key)),
                 'gates={%s}' % ', '.join('%s: %d' % p for p in zip(self.gate_names, self.gates))]
        if self.pending:
            parts.append('pending=[%s]' % ', '.join('%s = %d after %.6g s' % (g, v, d) for d, g, v in self.pending))
        if self.fired:
            parts.append('fired=[%s]' % ', '.join(map(self.guard, self.fired)))
        return 'RunState(%s)' % ', '.join(parts)