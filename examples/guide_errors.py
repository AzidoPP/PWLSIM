"""Errors, refusals and the precision setting: which exception a bad input or a failed solve raises, what it carries,
and how Simulator.precision changes the arithmetic of stiff circuits.

usage: python -B guide_errors.py"""
import math
import os
import warnings

import pwlsim as P


def raises(kind, call):
    try:
        call()
    except kind as err:
        return err
    raise AssertionError("expected %s" % kind.__name__)


def refusals():
    # InputError (a PWLError and a ValueError): an invalid element, card, run argument or setting; raised where the
    # input enters, before any solve, the same on both backends
    c = P.Circuit()
    err = raises(P.InputError, lambda: c.R("R1", "a", "0", -1.0))
    assert isinstance(err, ValueError) and isinstance(err, P.PWLError)
    print("PASS InputError            %s" % err)
    c.R("R1", "a", "0", 1.0)
    raises(P.InputError, lambda: c.R("R1", "b", "0", 1.0))                 # duplicate element name
    raises(P.InputError, lambda: P.Simulator(c, -1.0, precision='required'))     # period must be > 0
    raises(P.InputError, lambda: P.Simulator(c, 1e-3, precision="best"))         # not one of the three settings
    stated = os.environ.pop("PWLSIM_PRECISION", None)                            # a simulator needs a statement:
    try:                                                                         # the argument or this variable
        err = raises(P.InputError, lambda: P.Simulator(c, 1e-3))
    finally:
        if stated is not None:
            os.environ["PWLSIM_PRECISION"] = stated
    assert "PWLSIM_PRECISION" in str(err) and all(name in str(err) for name in ("'required'", "'fast'", "'full'"))
    raises(P.InputError, lambda: P.Simulator(c, 1e-3, precision='required').transient(
        1e-3, x0=[1.0, 2.0]))                                                    # wrong state length
    raises(ValueError, lambda: P.set_backend("gpu"))                       # backend names: auto, cpp, python

    # SingularConfigError: the network equations of a configuration have no unique solution
    s = P.Circuit()
    s.V("V1", "a", "0", 1.0)
    s.V("V2", "a", "0", 2.0)                                               # two ideal voltage sources in parallel
    s.R("R", "a", "0", 1.0)
    err = raises(P.SingularConfigError, lambda: P.Simulator(s, 1e-3, precision='required').steady_state())
    print("PASS SingularConfigError   %s..." % str(err)[:78])

    # LogicLoopError (an InputError): a zero-delay loop in the logic network, found when the network is compiled
    g = P.Circuit()
    g.V("V", "a", "0", 1.0)
    g.R("R", "a", "0", 1.0)
    g.Logic("x", "not", ["x"])
    err = raises(P.LogicLoopError, lambda: P.Simulator(g, 1e-3, {}, precision='required').steady_state())
    print("PASS LogicLoopError        nodes on the loop: %s" % err.nodes)

    # QuasiPeriodicError (an InputError): the source period and the schedule period have no common multiple
    q = P.Circuit()
    q.V("V", "a", "0", P.Sine(1.0, 1234.5678))
    q.R("R", "a", "0", 1.0)
    sim = P.Simulator(q, 1e-3, precision='required')
    err = raises(P.QuasiPeriodicError, lambda: sim.steady_state())
    name, period, ratio, error = err.ratios[0]
    print("PASS QuasiPeriodicError    source %s: period %.9g s, best ratio %s, frequency error %.1e" % (
        name, period, ratio, error))
    snapped = sim.steady_state(snap=True)             # move the source frequency to the nearest commensurate one
    print("PASS snap=True             orbit of %.6g s, snapped sources %s" % (
        snapped.span, [s[0] for s in snapped.info["snapped_sources"]]))

    # EventDensityError (a ChatteringError): more state events per period than Simulator.max_events_period
    r = P.Circuit()
    r.V("V", "a", "0", P.Sine(5.0, 1e3, phase=30.0))   # a rectifier: two diode events per period
    r.D("D", "a", "b", 0.0, 0.0, P.INF)
    r.R("R", "b", "0", 1.0)
    dense = P.Simulator(r, 1e-3, precision='required')
    dense.max_events_period = 1
    err = raises(P.EventDensityError, lambda: dense.steady_state())
    assert isinstance(err, P.ChatteringError)
    print("PASS EventDensityError     limit %d, events seen %d" % (err.limit, err.events))

    # UnstableOrbitError and ConvergenceError carry diagnostics: see guide_runs.py
    assert issubclass(P.UnstableOrbitError, P.ConvergenceError) and issubclass(P.StructureError, P.ConvergenceError)
    assert issubclass(P.NonUniqueConfigError, P.ConsistencyError)


def stiff_circuit():
    c = P.Circuit("charge sharing through 1 nOhm and 0.1 nOhm")
    c.C("C1", "a", "0", 1e-6, v0=10.0)
    c.SW("S", "a", "b", 1e-9, P.INF, gate="g")
    c.C("Cb", "b", "0", 0.1e-6)
    c.R("R2", "b", "c", 1e-10)
    c.C("Cc", "c", "0", 1e-6)
    c.R("Rl", "c", "0", 1e4)
    return c


def precision_setting():
    # C1 (1 uF, 10 V) shares its charge with the 2.1 uF total once S closes at 0.5 ms, then decays through 10 kOhm
    exact = 10.0 / 2.1 * math.exp(-0.5e-3 / (1e4 * 2.1e-6))
    for precision in ("required", "full", "fast"):
        sim = P.Simulator(stiff_circuit(), 1e-3, {"g": [(0.5e-3, 1e-3)]}, precision=precision)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = sim.transient(1e-3, nsamp=8)
        v = r.value("C1.v", "end")
        warned = [w for w in caught if "stiff configurations" in str(w.message)]
        if precision == "fast":
            assert abs(v - exact) > 1e-4 * exact and len(warned) == 1 and "precision='required'" in str(warned[0].message)
            assert r.info["stiffness"] > 1e-10
        else:
            assert abs(v - exact) <= 1e-9 * exact and not warned
        if precision == "fast":
            print("PASS precision=%-10s error per base step %.1e, stiffness warning issued, v(C1) off the closed form by "
                  "more than 1e-4 relative" % (repr(precision), r.info["stiffness"]))
        else:
            print("PASS precision=%-10s v(C1) = %.9f V (closed form %.9f V), error per base step %.1e, no warning" % (
                repr(precision), v, exact, r.info["stiffness"]))


def main():
    refusals()
    precision_setting()


if __name__ == "__main__":
    main()
