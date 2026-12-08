"""Baseline diagnostic for a directional root just after a clock edge. Exit 1 on timing error."""
from ._checks import main
import math
import pwlsim as P


def test_root_near_clock(check):
    """A capacitor charged at 1/T V/s reaches 0.8+1e-11 V at (0.8+1e-11)*T exactly."""
    t, threshold = 0.1, 0.8+1e-11
    c = P.Circuit()
    c.C("C", "r", "0", t)
    c.I("charge", "0", "r", 1)
    c.V("source", "bus", "0", 1)
    c.SW("marker", "bus", "out", 0, math.inf, "g")
    c.R("load", "out", "0", 1)
    sim = P.Simulator(c, t, {"g": [(0.8*t, 0.94*t)]}, steps=40, tol_event=t*1e-13)
    sim.add_trigger("trip", "C.v", "g", 0, const=-threshold, delay=0.05*t)
    tr = sim.transient(t)
    located, = [ev["t"]/t for ev in tr.events if ("trigger", "trip") in ev["triggered"]]
    print(f"analytic phase {threshold:.15g}, located {located:.15g}, event tolerance/T 1e-13")
    check.near(located, threshold, tol=1e-9)


def test_arming_state_at_transient_cut(check):
    """An arbitrary cut just before the crossing should reproduce its time in the uninterrupted run."""
    t, threshold = 0.1, 0.8+1e-11
    c = P.Circuit()
    c.C("C", "r", "0", t)
    c.I("charge", "0", "r", 1)
    c.V("source", "bus", "0", 1)
    c.SW("marker", "bus", "out", 0, math.inf, "g")
    c.R("load", "out", "0", 1)
    s = P.Simulator(c, t, {"g": 0}, steps=40, tol_event=t*1e-13)
    s.add_trigger("trip", "C.v", "g", 1, const=-threshold)
    whole = s.transient(t).switching("marker")[0]["t"]/t
    cut = s.transient(0.8*t)
    tail = s.transient(t, t0=cut.t1, x0=cut.x1, gv0=cut.final_gv, key0=cut.final_key,
                       pending0=cut.final_pending, suppress0=cut.final_suppress)
    split = tail.switching("marker")[0]["t"]/t
    print(f"uncut phase {whole:.15g}, restarted {split:.15g}, analytic {threshold:.15g}")
    check.near([whole, split], [threshold, threshold], tol=1e-9)


if __name__ == "__main__":
    main(__name__)
