"""Baseline diagnostic, independent of the extension. Exit 1 if ideal commutations lose continuity."""
from ._checks import main
import pwlsim as P


def test_positive_current_freewheel(check):
    """At t=0.5 the current is 2 A. The ideal diode should take over without a state jump."""
    c = P.Circuit()
    c.V("Vin", "in", "0", 3)
    c.V("Vo", "out", "0", 1)
    c.SW("S", "in", "sw", 0, float("inf"), "g")
    c.D("D", "0", "sw", 0, 0, float("inf"))
    c.L("L", "sw", "out", 1, i0=1)
    s = P.Simulator(c, 1, {"g": [(0, 0.9)]}, steps=32)
    s.add_trigger("trip", "L.i", "g", 0, const=-2)
    result = s.transient(0.6)
    check.near(result.value("L.i", "end"), 1.9, tol=1e-9)


def test_charged_capacitor_restart(check):
    """Closing S reverse-biases the rectifier. The charged positive capacitor must remain continuous."""
    t = 10e-6
    c = P.Circuit()
    c.V("in", "in", "0", 4)
    c.C("C", "out", "0", 5e-6, v0=8)
    c.R("R", "out", "0", 8)
    c.L("L", "in", "sw", 35e-6, i0=1.5)
    c.SW("S", "sw", "0", 0, 1e6, "g")
    c.D("D", "sw", "out", 0, 0, 1e6)
    s = P.Simulator(c, t, {"g": [(0, 0.47*t)]})
    first = s.transient(t)
    restart = dict(t0=t, x0=first.x1, gv0=first.final_gv, pending0=first.final_pending,
                   suppress0=first.final_suppress)
    fresh = s.transient(1.05*t, **restart)
    carried = s.transient(1.05*t, key0=first.final_key, **restart)
    before = first.value("C.v", "end")
    print(f"pre-edge {before:.12g} V; fresh {fresh.value('C.v'):.12g} V; "
          f"carried {carried.value('C.v'):.12g} V; previous key {first.final_key}; next gates {first.final_gv}")
    check.near([fresh.value("C.v"), carried.value("C.v")], [before, before], scale=before, tol=1e-9)


if __name__ == "__main__":
    main(__name__)
