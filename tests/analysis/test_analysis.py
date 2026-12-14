"""Checks of pwlx.analysis against closed forms and stated rules: test-plan limits and the time-domain FRA of an RC low-pass."""

import math

from pwlx.analysis import parse_plan, run_plan


def test_testplan_limits():
    """limits of every accepted form give the right verdict; JSON limits in a text plan are parsed, not executed;
    an unknown limit form fails the row instead of passing"""
    plan = "\n".join([
        'dict_pass | a |  | {"min": 1, "max": 3}',
        'dict_fail | a |  | {"min": 2.5}',
        'pair_fail | a |  | [3, 4]',
        'expr_pass | a |  | 1 <= x <= 3',
        'expr_fail | a |  | value > 2',
        'implied_pass | a |  | < 2.5',
        'equal_pass | a |  | 2.0000000001',
        'unknown_key | a |  | {"minimum": 1}',
        'code | a |  | ().__class__',
        'call | a |  | x < len("ab")',
    ])
    tests = parse_plan(plan)
    rows = {r["name"]: r for r in run_plan(tests, runner=lambda test: 2.0).rows}
    expect = dict(dict_pass=True, dict_fail=False, pair_fail=False, expr_pass=True, expr_fail=False,
                  implied_pass=True, equal_pass=True, unknown_key=False, code=False, call=False)
    got = {k: rows[k]["pass"] for k in expect}
    assert got == expect, (got, {k: rows[k]["reason"] for k in rows})
    for k in ("unknown_key", "code", "call"):
        assert rows[k]["reason"].startswith("ValueError"), rows[k]
    json_plan = '{"tests": [{"name": "j", "limit": {"max": 1}}, {"name": "k", "limit": {"min": 1, "max": 3}}]}'
    rows = {r["name"]: r["pass"] for r in run_plan(json_plan, runner=lambda test: 2.0).rows}
    assert rows == {"j": False, "k": True}, rows
    print("PASS testplan limits: dict / pair / expression / JSON-in-text verdicts, unknown forms fail")


def test_time_fra_rc():
    """time-domain FRA of an RC low-pass (tau = 1 ms) against 1 / (1 + j w tau) at 50 Hz, 159 Hz and 1 kHz; the
    held-sample injection (16 steps per cycle) and the zero start state do not bias the result"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import time_fra
    c = P.Circuit("rc_fra")
    c.V("Vin", "in", "0", 0.0)
    c.R("R", "in", "out", 1_000.0)
    c.C("C", "out", "0", 1e-6)
    f = np.array([50.0, 1.0 / (2 * np.pi * 1e-3), 1000.0])
    fra = time_fra(c, f, source="Vin", output="v(out)", cycles=2, samples_per_cycle=16, rtol=1e-9)
    gain = fra.raw.gain
    exact = 1.0 / (1.0 + 2j * np.pi * f * 1e-3)
    err = np.abs(gain / exact - 1.0)
    assert np.all(err < 1e-6), (gain, exact, err, fra.raw.details)
    print("PASS time_fra RC low-pass: relative error %.1e (closed form 1/(1+jw tau))" % err.max())


def test_source_restore():
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import dc_sweep, time_fra

    c = P.Circuit()
    drive, bias = P.Sine(2., 1., offset=3.), P.Sine(1., 2., offset=4.)
    c.V("src", "x", 0, drive)
    c.I("bias", 0, "y", bias)
    c.R("rx", "x", 0, 1.)
    c.R("ry", "y", 0, 1.)
    sim = P.Simulator(c, 1.)
    def failing_injection():
        with np.testing.assert_raises_regex(P.InputError, "missing"):
            time_fra(sim, [1.], source="src", output="missing", cycles=1)

    for analyse in (lambda: dc_sweep(sim, "src", [1., 2.]),
                    lambda: time_fra(sim, [1.], source="src", output="v(x)", cycles=1),
                    failing_injection):
        analyse()
        assert c["src"].p["law"] is drive and c["bias"].p["law"] is bias
        result = sim.transient(.125)
        np.testing.assert_allclose([result.value("v(x)", "end"), result.value("v(y)", "end")],
                                   [3. + np.sqrt(2.), 5.], rtol=1e-12)
    print("PASS DC sweep and FRA preserve driven and unrelated source laws")


def test_static_analysis_domains():
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import dc_operating_point, steady_state_report, time_fra
    from pwlx.analysis.testplan import _limit

    c = P.Circuit()
    c.V("vin", "p", 0, 10.)
    c.SW("s", "p", "x", 0., math.inf, "g")
    c.R("load", "x", 0, 10.)
    r = dc_operating_point(c, gates={"g": 1}).raw
    held = dc_operating_point(c, gates={"g": [(0., 1.)]}).raw
    np.testing.assert_allclose(held.avg("v(x)"), 10., rtol=1e-12)
    assert math.isnan(steady_state_report(r).efficiency)
    assert abs(steady_state_report(r, input_port="vin", output_port="load").efficiency - 1.) < 1e-12
    with np.testing.assert_raises(P.InputError):
        steady_state_report(r, expressions=["missing"])
    pwm = P.Simulator(c, 1., {"g": [(0., .4)]})
    for branches in (True, False):
        with np.testing.assert_raises_regex(ValueError, "fixed switch"):
            dc_operating_point(pwm, branches=branches)
    # Two injection cycles contain three switching periods. The exact
    # phasor of the chopped staircase follows from the interval overlaps.
    f, count = 2/3, 32
    actual = time_fra(pwm, [f], source="vin", output="v(x)", cycles=3, samples_per_cycle=count)
    h = 1 / (count*f)
    w = 2j * np.pi * f
    def integral(a, b):
        return (np.exp(-w*a)-np.exp(-w*b)) / w if b > a else 0.
    u = y = 0.
    for k in range(2*count):
        a, b = k*h, (k+1)*h
        v = 10. + np.sin(2*np.pi*f*(a+b)/2)
        u += v*integral(a,b)
        y += v*sum(integral(max(a,j), min(b,j+.4)) for j in range(3))
    np.testing.assert_allclose(actual.raw.gain, [y/u], rtol=1e-11)
    assert not _limit(0., {"equals": 1e-11})[0]
    for value, limit in ((np.nan, {"min": 1}), (1., [2., 0.]), (1., {"min": 2., "max": 0.})):
        with np.testing.assert_raises(ValueError):
            _limit(value, limit)
    print("PASS static points, power reports, coherent FRA and measurement limits")


TESTS = [test_testplan_limits, test_time_fra_rc, test_source_restore, test_static_analysis_domains]


def run_all():
    failed = 0
    for test in TESTS:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__}  {type(exc).__name__}: {exc}")
    return failed


if __name__ == "__main__":
    raise SystemExit(run_all())
