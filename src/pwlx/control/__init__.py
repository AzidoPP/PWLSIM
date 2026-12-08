"""Analog feedback, switching events and sampled control for pwlsim."""

from .analog import (clamp, current_sense, divider, error_amplifier, feedforward,
                     finite_error_amplifier, linear, lowpass, reference, soft_reference, track_hold, voltage)
from .bits import edge_set, gate_outputs, phase_delay, sawtooth, triangle
from .carrier import Carrier, ramp_source
from .compensator import Compensator, compensate, compensator_block
from .gates import Crossing, GateControl, combine
from .modulation import (average_current_pwm, constant_time, current_mode, hysteresis,
                         phase_shift_bridge, synchronous_rectifier, voltage_oscillator, voltage_pwm)
from .transient import transient_steps
from .guarded import guarded_current_mode, guarded_voltage_pwm, line_feedforward_pwm
from .sampled import sampled_pwm
from .protection import burst_enable, hiccup
from .timing import phase_oscillator, sampled_phase_bridge
