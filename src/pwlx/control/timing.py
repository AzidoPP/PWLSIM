"""Clock-sampled phase shift and a phase-accumulator oscillator, as core cards (see guarded.py for the form)."""
from .bits import gate_outputs, sawtooth
from .signals import linear, positive


def sampled_phase_bridge(ckt, name, period, shift, *, gates, phase=0.0, dead_time=0.0):
    """Full bridge with leg B lagging leg A by a lag sampled once per clock.

    gates = (A_high, A_low, B_high, B_low).  Leg A: half a period high from each edge of the clock `name.clock`
    (phase + k period).  At each clock edge the lag `shift` (in cycles) is sampled and clipped to [0, 1/2]
    (`name.lag`, a DiscretePID with kp = 1 used as a limiter); leg B is commanded high while the 0..1 sawtooth
    `name.carrier` of the clock lies in [lag, lag + 1/2) (comparators `name.rise`, `name.fall`), so both of its
    edges use the same sample.  dead_time delays every turn-on of both legs (`Circuit.DeadTime`).
    """
    t = positive(period, "period")
    if len(gates) != 4 or len(set(gates)) != 4 or not 0 <= dead_time < t/2:
        raise ValueError("four distinct gate names and dead_time in [0, T/2) required")
    ah, al, bh, bl = gates
    clock, carrier, lag = name + ".clock", name + ".carrier", name + ".lag"
    ckt.Clock(clock, t, offset=phase)
    sawtooth(ckt, carrier, t, phase)
    ckt.DiscretePID(lag, shift, clock, ts=t, kp=1.0, lower=0.0, upper=0.5)
    ckt.Comparator(name + ".rise", linear((1, carrier), (-1, lag + ".y0")), init=1)
    ckt.Comparator(name + ".fall", linear((1, carrier), (-1, lag + ".y0"), offset=-0.5), init=1)
    ckt.Logic(name + ".settled", "not", [name + ".fall"])
    ckt.Logic(name + ".B", "and", [name + ".rise", name + ".settled"])
    gate_outputs(ckt, name + ".A", clock, ah, al, dead_time)
    gate_outputs(ckt, name + ".B", name + ".B", bh, bl, dead_time)
    return dict(clock=clock, carrier=carrier, lag=lag, rise=name + ".rise", fall=name + ".fall")


def phase_oscillator(ckt, name, frequency, gate, *, complement=None, dead_time=0.0):
    """Oscillator driven by an instantaneous frequency signal in Hz (an expression over outputs, > 0).

    The phase (in cycles) is the integrator `name.phase` of the frequency; the comparator `name.half` (phase above
    1/2) ends the high half cycle and `name.cycle` (phase above 1) restarts the phase at 0 (`Circuit.Reset`
    `name.restart`), which starts the next high half.  The free orbit is solved with
    `steady_state_autonomous(name + '.cycle.on')` (or any other trigger of the orbit).
    """
    phase, half, cycle, pulse = name + ".phase", name + ".half", name + ".cycle", name + ".pulse"
    ckt.Integrator(phase, frequency)
    ckt.Comparator(half, linear((1, phase + ".y0")), 0.5)
    ckt.Comparator(cycle, linear((1, phase + ".y0")), 1.0)
    ckt.Reset(name + ".restart", phase, cycle)
    ckt.Logic(pulse, "not", [half])
    gate_outputs(ckt, name, pulse, gate, complement, dead_time)
    return dict(phase=phase, half=half, cycle=cycle, pulse=pulse, gate=gate)
