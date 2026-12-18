"""Startup, step, snapshot, report, and time-domain FRA smoke cases."""

import numpy as np
import pwlsim as P

from pwlx.analysis import (line_ramp, load_step, long_transient, restart_from_snapshot,
                           startup, steady_state_report, time_fra)


def circuit():
    c = P.Circuit("switched_rc")
    c.V("Vin", "in", "0", 12.0)
    c.SW("S", "in", "out", 0.1, 1e9, gate="clk")
    c.R("Load", "out", "0", 10.0)
    c.C("C", "out", "0", 1e-3)
    return c, {"clk": [(0.0, 0.5e-3)]}


def main():
    c, gates = circuit()
    started = startup(c, input_source="Vin", duration=1e-3, stop=2e-3,
                      period=1e-3, gates=gates, nsamp=32, precision="required")
    stepped = load_step(c, "Load", 10.0, 20.0, 1e-3, period=1e-3,
                        gates=gates, nsamp=32, precision="required")
    ramp = line_ramp(c, "Vin", 6.0, 12.0, 1e-3, period=1e-3,
                     gates=gates, nsamp=16, precision="required")
    long = long_transient(c, 2e-3, period=1e-3, gates=gates,
                          snapshot_interval=1e-3, nsamp=16, precision="required")
    restarted = restart_from_snapshot(c, long.metadata["snapshots"][-1],
                                      3e-3, period=1e-3, gates=gates, nsamp=16, precision="required")
    report = steady_state_report(stepped.raw if hasattr(stepped, "raw") else stepped,
                                 expressions=("v(out)",), input_port="Vin", output_port="Load")
    print("startup samples", len(started.raw.samples("v(out)" )[0]))
    print("step final", stepped.raw.value("v(out)", "end"))
    print("ramp final", ramp.final.value("v(out)", "end"))
    print("restart final", restarted.raw.value("v(out)", "end"))
    print("efficiency", report.efficiency)


if __name__ == "__main__":
    main()
