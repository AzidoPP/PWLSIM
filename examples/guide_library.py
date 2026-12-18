"""The device library (pwlx.devices) and the control library (pwlx.control): registered device models added to a
circuit, a closed-loop voltage-mode buck with a type-III compensator, a load step that continues the orbit's state,
and a free-running constant-on-time buck solved as an autonomous orbit.

usage: python -B guide_library.py"""
import math

import pwlsim as P
from pwlx.control import transient_steps
from pwlx.control.examples import cot_buck, voltage_buck
from pwlx.devices import DEVICES, add_device, describe


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def devices():
    print("PASS %-26s %d registered device kinds, e.g. %s" % ("DEVICES", len(DEVICES), ", ".join(sorted(DEVICES)[:6])))
    assert describe("opamp").startswith("opamp (inp, inn, out, ref)")      # pins in order, then parameters
    # an inverting amplifier: pins (inp, inn, out, ref); gain, vol, voh are required parameters
    c = P.Circuit("inverting amplifier")
    c.V("Vs", "s", "0", 1.0)
    c.R("R1", "s", "m", 1e3)
    c.R("R2", "m", "o", 10e3)
    add_device(c, "opamp", "U1", "0", "m", "o", "0", gain=1e5, vol=-12.0, voh=12.0)
    r = P.Simulator(c, 1e-3, precision='required').steady_state()
    check("opamp closed-loop gain", r.avg("v(o)"), -10.0 / (1.0 + 11.0 / 1e5))
    try:
        add_device(c, "opamp", "U2", "0", "m", "o", "0", gain=1e5)     # vol, voh are required
    except P.InputError as err:
        print("PASS %-26s %s" % ("missing parameter", err))


def closed_loop_buck():
    sim = voltage_buck()                               # 12 V in, 5 V reference, 4 ohm, 100 kHz, type-III loop
    op = sim.steady_state(tol=1e-11)
    check("regulated mean output", op.avg("output.v"), 5.0, rtol=1e-9)
    # the circuit's 'step' current source adds load current; transient_steps changes element values at the given
    # instants and keeps the continuous state, configuration, gates and pending actions across each step
    step, = transient_steps(sim, [(30 * sim.T, {"step": 0.1})], start=op, nsamp=1)
    t, v = step.samples("output.v")
    assert len(t) == 30 and v.min() < op.avg("output.v")
    print("PASS %-26s %d clock samples over the step; the lowest is %.4f V" % ("transient_steps", len(t), v.min()))


def free_running():
    # constant on-time buck: the output voltage falling through 3.5 V starts a 3 us pulse; section 'timer.start'
    ohms, vin, vlo, w, L = 1.7, 9.0, 3.5, 3e-6, 48e-6
    orbit = cot_buck(ohms).steady_state_autonomous("timer.start", tol=1e-11)
    vhi = vin + (vlo - vin) * math.exp(-ohms * w / L)       # the voltage at the end of the pulse
    period = w + (L / ohms) * math.log(vhi / vlo)           # pulse, then free-wheeling decay back to the threshold
    check("COT period", orbit.info["period"], period, rtol=1e-8)
    print("PASS %-26s switching frequency %.3f kHz" % ("COT frequency", 1e-3 / orbit.info["period"]))


def main():
    devices()
    closed_loop_buck()
    free_running()


if __name__ == "__main__":
    main()
