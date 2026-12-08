"""One-call generic and converter analyses for piecewise-linear circuits.

The generic layer accepts the public ``pwlsim.Circuit`` and ``Simulator``
objects.  Converter helpers compose the same calls with source/load
perturbations.  Results retain the underlying exact engine result, so existing
``avg``, ``rms``, ``wave``, ``fourier``, ``switching`` and ``balance`` methods
remain available.
"""

from ._common import (ACResult, AnalysisResult, DCResult, DCSweepResult,
                      RunResult, as_simulator)
from .core import (FRAResult, ac, ac_analysis, ac_dc, ac_periodic, autonomous, dc, dc_ac,
                   dc_operating_point, dc_sweep, linear_ac, operating_point,
                   periodic, pop, small_signal, steady_state, sweep_dc,
                   quasiperiodic, quasi_periodic, time_fra, transient, transient_analysis)
from .measure import (average, crossings, delay, duty, efficiency, energy,
                      evaluate, extrema, fall_time, fft, frequency, integral,
                      maximum, mean, measure, minimum, overshoot, p2p, peak,
                      peak_to_peak, power, rise_time, rms, settling_time, thd,
                      undershoot)
from .converter import (AveragedModel, FrequencyAnalysis, Snapshot,
                        SteadyStateReport, averaged_model, control_to_output,
                        input_impedance, line_ramp, line_step,
                        line_to_output, load_step, loop_gain, middlebrook_check,
                        multi_tone, output_impedance, restart_from_snapshot,
                        short_circuit, shutdown, startup, steady_state_report,
                        long_transient,
                        transient_from_orbit, transient_from_periodic, load_release)
from .sweep import SweepResult, monte_carlo, multi_step
from .testplan import PlanResult, PlanTest, parse_plan, run_plan

__all__ = [name for name in globals() if not name.startswith("_")]
