"""Right-limit source constraints and sensed switch initialization."""
import pwlsim as P


def start_interval(sim, hold, triggers, a, b, state, continuation):
    """Reconcile source-imposed constraints and hysteresis memory on the right of an edge."""
    names = sorted(sim.gates) if triggers else ()
    seen = set()
    # Read the algebraic state on the right of the edge from a public transient.
    end = min(b, a + sim.T * 1e-5)
    if end <= a:
        end = b
    while True:
        physical, jumps = state, ()
        if hold is not None:
            # An imposed voltage/current can supply an impulse. Project physical
            # energy states with the sources fixed at their right-limit values,
            # so the initial jump cannot alter a prescribed ramp or sine phase.
            initial = hold.transient(a, t0=a, x0=state, record=False, **continuation)
            physical = dict(zip(hold.state_names, initial["x"]))
            jumps = initial["start_jump_energy"]
        if not triggers:
            return physical, continuation, jumps
        trial = sim.transient(end, t0=a, x0=physical, nsamp=1, **continuation)
        initial = dict(zip(names, map(int, trial.gv0)))
        updated = initial.copy()
        for gate, probe, high, low in triggers:
            value = trial.value(probe)
            if value > high:
                updated[gate] = 1
            elif value < low:
                updated[gate] = 0
        if initial == updated:
            return physical, continuation, jumps
        key = tuple(updated.values())
        if key in seen:
            raise P.ConsistencyError("sensed switches have no consistent initial gate state")
        seen.add(key)
        continuation = dict(continuation, gv0=updated)
