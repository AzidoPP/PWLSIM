"""The test processes state the arithmetic of their simulators (Simulator.precision has no default): the environment
variable below, unless the process already has one; a test of another setting passes `precision=`."""
import os

os.environ.setdefault('PWLSIM_PRECISION', 'required')
