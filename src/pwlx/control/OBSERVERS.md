# Unloaded continuous control

A readout filter measures native voltages and currents without adding a circuit branch: a core block
(`Circuit.LTI`, `TF`, `Integrator`) whose input is an expression over outputs.  Its states are states of the
network (kind 'B'): the engine propagates them exactly with the plant, they are unknowns of a periodic orbit and its
comparators locate their crossings on the exact trajectory.  Use this path when a physical sense resistor, capacitor
or integrating winding would change the circuit under test.

~~~python
import math
import pwlsim as P
from pwlx.control import Compensator, compensator_block, guarded_voltage_pwm, linear

c = P.Circuit()
c.V("line", "in", "0", 12)
c.V("reference", "ref", "0", 5)
c.SW("high", "in", "sw", 0, math.inf, "hi")
c.SW("low", "sw", "0", 0, math.inf, "lo")
c.L("power", "sw", "out", 47e-6)
c.C("output", "out", "0", 33e-6)
c.R("load", "out", "0", 4)
spec = Compensator(258, (1500, 3000), (22000, 48000))
amp = compensator_block(c, "amp", {"reference.v": 1, "output.v": -1}, spec)
guarded_voltage_pwm(c, "pwm", 10e-6, linear((1, amp), (1/12, "reference.v")), "hi", complement="lo")
orbit = P.Simulator(c, 10e-6, {}, precision='required').steady_state(x0={"power.i": 1.25, "output.v": 5.0}, tol=1e-9)
print(orbit.avg("output.v"))                     # 5 V
~~~

`compensator_block(ckt, name, error, spec, x0=None)` realises H(s) = Ki/s (1+s/wz).../(1+s/wp)... with the state
`name.x0` = the integral contribution in command units (x0' = Ki e) and up to two cascaded lag states at the finite
poles; the output `name.y0` adds the lead terms.  A general one-input readout is `ckt.LTI(name, [input], A, B, C,
D)`.  Block inputs may read other block outputs; a loop of direct terms is solved with the network (a singular one
is refused).

`pwlsim.ac_analysis` gives the transfer function of a readout block (`r.value('name.y0')`); the tests check the
realisations by their exact step responses and the type-3 block's AC by its closed form
(`tests/analysis/test_ac_network.py`).

`tests/control/test_observer.py` checks step responses with repeated poles, the equilibrium of coupled blocks with direct
terms in both directions, a narrow pulse missed by every uniform sample, the closed PI orbit with its monodromy and
the complete analog state of a type-III LC buck against independent equations.
