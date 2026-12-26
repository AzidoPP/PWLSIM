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


def test_circuit_copy():
    """Circuit.copy declares the same circuit (values, laws, blocks, carriers, discrete layer) and shares nothing:
    a static analysis of a Circuit with controlled sources, a block and a comparator matches the dc closed form, and
    an edit of the original does not reach the copy"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import dc_operating_point

    c = P.Circuit("copied")
    c.V("Vin", "in", 0, 2.)
    c.TF("f", "v(in)", [1.], [1e-3, 1.])                      # dc gain 1: f.y0 = 2
    c.E("e", "x", 0, {"f.y0": 3.})                            # v(x) = 6
    c.R("r", "x", "y", 1000.)
    c.SW("s", "y", 0, 1., 1e9, "over")
    c.Comparator("over", "v(in)", 1.)                         # v(in) = 2 > 1: s is on
    c.SW("g", "x", "z", 1., 1e9, "free")
    c.R("rz", "z", 0, 1000.)
    c.F("F", 0, "q", "e", 2.)                                 # 2 i(e), i(e) the current into the + terminal of e
    c.R("rq", "q", 0, 1000.)
    both = dc_operating_point(c)
    assert [g["free"] for g in both.gates] == [0, 1] and all("over" not in g for g in both.gates), both.gates
    for gates, solution in zip(both.gates, both.solutions):
        series = 1000. + (1. if gates["free"] else 1e9)
        np.testing.assert_allclose([solution.value(p, "end") for p in ("v(y)", "v(z)", "v(q)")],
                                   [6. / 1001., 6000. / series, -2000. * (6. / 1001. + 6. / series)], rtol=1e-12)

    law = P.Sine(2., 1., offset=3.)
    c.V("src", "a", 0, law)
    c.Carrier("saw", P.Sawtooth(0., 1., 1.))
    copied, text = c.copy(), c.summary()
    assert copied.summary() == text and copied.title == "copied"
    assert [len(copied.blocks), len(copied.carriers), len(copied.discrete)] == [1, 1, 1]
    c.set("src", 0.)
    c.set("r", 5.)
    c.R("more", "a", 0, 1.)
    assert copied["r"].val == 1000. and "more" not in copied
    np.testing.assert_allclose(copied["src"].p["law"].value(.25), 5., rtol=1e-15)
    print("PASS circuit copy: static analysis of controlled sources, block and comparator; independent copy")


def test_studies_restore_what_they_change():
    """a study leaves the caller's circuit as it found it, whatever it changes: a load resistor set by a perturbation,
    the law of a source replaced by a restart from a snapshot or by a failed step"""
    import os
    import tempfile
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import Snapshot, periodic, restart_from_snapshot, transient_from_orbit
    from pwlx.control.transient import transient_steps

    c = P.Circuit()
    c.V("v", "in", 0, 1.)
    c.R("r", "in", "out", 1000.)
    c.R("load", "out", 0, 1000.)
    c.C("c", "out", 0, 1e-6)
    orbit = periodic(c, period=1e-3, precision="required")
    stepped = transient_from_orbit(orbit, 1e-2, changes={"load": 500.})
    np.testing.assert_allclose(stepped.value("v(out)", "end"), 1. / 3., rtol=1e-11)
    assert c["load"].val == 1000.

    drive = P.Sine(2., 1., offset=3.)
    d = P.Circuit()
    d.V("src", "x", 0, drive)
    d.R("series", "x", "out", 1.)
    d.R("load", "out", 0, 1.)
    sim = P.Simulator(d, 1., precision="required")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "snapshot")
        Snapshot.from_result(sim.transient(.125)).save(path)
        d.set("src", .5)
        again = restart_from_snapshot(sim, path, .375)
    np.testing.assert_allclose(again.value("v(out)", "end"), 1.5 + math.sin(.75 * math.pi), rtol=1e-12)
    assert d["src"].val == .5 and "law" not in d["src"].p

    d.set("src", drive)
    with np.testing.assert_raises(P.PWLError):
        transient_steps(sim, [(.1, {"src": 1.}), (.2, {"series": 0., "load": 0.})])
    assert d["src"].p["law"] is drive and d["series"].val == 1. and d["load"].val == 1.
    print("PASS studies restore load values and source laws")


def test_studies_from_a_driven_start():
    """a source with a time law, replaced by numbers in the study: the study starts from the driven orbit's capacitor
    voltage, or from zero, and follows the RC closed form"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import line_step, load_step, startup, transient_from_orbit

    for backend in ("python", "cpp"):
        c = P.Circuit()
        c.V("V", "a", 0, P.Sine(1., 1e3, offset=.5))
        c.R("R", "a", "b", 1e3)
        c.C("C", "b", 0, 1e-6)
        sim = P.Simulator(c, 1e-3, {}, backend=backend, precision="required")
        orbit = sim.steady_state(nsamp=2)
        v0, kept = orbit.value("C.v", "end"), np.exp(-1.)
        ends = [(transient_from_orbit(orbit, 1e-3, changes={"V": 3.}), 3. + (v0-3.)*kept),
                (line_step(sim, "V", 1., 2., 1e-3, start=orbit), 2. + (v0-2.)*kept),
                (startup(sim, input_source="V", target=1., duration=1e-3, points=1), 1. - kept)]
        for result, exact in ends:
            assert abs(result.value("C.v", "end") - exact) < 1e-12, (backend, result.value("C.v", "end"), exact)
        assert "law" in c["V"].p
        c = P.Circuit()
        c.V("V", "a", 0, 2.)
        c.R("R", "a", "b", 1e3)
        c.C("C", "b", 0, 1e-6)
        c.I("I", "b", 0, P.Sine(1e-3, 1e3))
        orbit = P.Simulator(c, 1e-3, {}, backend=backend, precision="required").steady_state(nsamp=2)
        result, v0 = load_step(orbit.sim, "I", 0., 1e-3, 1e-3, start=orbit), orbit.value("C.v", "end")
        assert abs(result.value("C.v", "end") - (1. + (v0-1.)*kept)) < 1e-12, (backend, result.value("C.v", "end"))
    print("PASS studies start from the state of a circuit whose source law they replace")


def test_parameter_studies():
    """a parameter study has one row per point: a point whose measure fails is one failure, an error raised inside an
    analysis is not answered by calling it again, and an analysis takes the parameters as one mapping or by name"""
    import numpy as np
    from pwlx.analysis import monte_carlo, multi_step

    def reciprocal(result):
        return 1. / result["x"]

    calls = []

    def analyse(point):
        calls.append(point)
        return dict(point)

    sweep = multi_step(analyse, {"x": [1., 0., 4.]}, measures=reciprocal)
    assert len(calls) == len(sweep.results) == len(sweep.waveforms) == 3
    assert sweep.results[1] is None and [i for i, _ in sweep.failures] == [1]
    np.testing.assert_array_equal(sweep.scalars["reciprocal"], [1., np.nan, .25])

    def broken(point):
        calls.append(point)
        raise TypeError("inside the analysis")

    calls.clear()
    failed = multi_step(broken, [{"point": 1.}])
    assert len(calls) == 1 and failed.failures == ((0, "TypeError: inside the analysis"),)
    named = multi_step(lambda x, scale=2.: {"x": x * scale}, [{"x": 1.}], measures={"y": lambda r: r["x"]})
    assert named.scalars["y"][0] == 2. and not named.failures
    with np.testing.assert_raises_regex(ValueError, "lognormal"):
        monte_carlo(analyse, {"x": {"distribution": "lognormal", "low": 0., "high": 1.}}, 2)
    with np.testing.assert_raises_regex(ValueError, "condition"):
        parse_plan('[{"name": "t", "condition": "x > 0"}]')
    with np.testing.assert_raises_regex(ValueError, "objective"):
        parse_plan('{"tests": [{"name": "t", "objective": "minimise"}]}')
    for key in ("condition", "objective", "limit"):
        with np.testing.assert_raises_regex(ValueError, key):
            parse_plan('{"tests": [{"name": "t"}], "%s": "< 1"}' % key)
    print("PASS parameter studies: one row per point, one call per point, unknown forms refused")


def test_measures_of_a_run_over_intervals():
    """a study of several intervals is measured over all of them: a ramp from 0 to 1 V in four equal steps has the
    mean (1 + 2 + 3 + 4) / 16 = 0.625 V and the mean square (1 + 4 + 9 + 16) / 64"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import average, integral, line_ramp, multi_step, rms

    c = P.Circuit()
    c.V("Vin", "in", 0, 0.)
    c.R("r", "in", 0, 1.)
    run = line_ramp(c, "Vin", 0., 1., 1e-3, points=4, period=1e-3, precision="required")
    mean, effective = .625, math.sqrt(30. / 64.)
    np.testing.assert_allclose([run.avg("v(in)"), run.average("v(in)"), average(run, "v(in)"),
                                run.integral("v(in)"), integral(run, "v(in)"), run.rms("v(in)"), rms(run, "v(in)")],
                               [mean, mean, mean, 1e-3 * mean, 1e-3 * mean, effective, effective], rtol=1e-12)
    assert run_plan("ramp | line | v(in) | 0.625", runner=lambda test: run).passed == 1
    np.testing.assert_allclose(multi_step(lambda point: run, [{"point": 1.}], measures="v(in)").scalars["v(in)"],
                               [mean], rtol=1e-12)
    print("PASS measures of a ramp in four intervals: mean and rms over all of them")


def test_dc_sweep_order():
    """the reverse pass of a dc sweep is listed like the forward one, in the order of the values: a comparator with
    hysteresis (on above 2.25 V, off below 0.75 V) closes a switch into a 1 Ohm load"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import dc_sweep

    c = P.Circuit()
    c.V("v", "in", 0, 0.)
    c.V("s", "a", 0, 1.)
    c.Comparator("h", "v(in)", 1.5, hysteresis=1.5)
    c.SW("k", "a", "y", 1., 1e9, "h")
    c.R("r", "y", 0, 1.)
    on, off = .5, 1. / (1e9 + 1.)
    r = dc_sweep(c, "v", [0., 1., 2., 3.], measures=lambda result: result.avg("v(y)"), precision="required")
    (forward, reverse), = r.hysteresis.values()
    np.testing.assert_allclose(forward, [off, off, off, on], rtol=1e-12)
    np.testing.assert_allclose(reverse, [off, on, on, on], rtol=1e-12)
    np.testing.assert_allclose([p.value("v(y)", "end") for p in r.reverse], reverse, rtol=1e-12)
    print("PASS dc sweep with hysteresis: both passes in the order of the values")


def test_poles_and_zeros_in_hz():
    """poles and zeros are Hz-equivalent (s / 2 pi) from every route: H = (1 + s R2 C) / (1 + s (R1 + R2) C)"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import ac_dc, averaged_model

    r1, r2, cap = 1000., 250., 1e-6
    c = P.Circuit()
    c.V("Vin", "in", 0, 0.)
    c.R("R1", "in", "out", r1)
    c.R("R2", "out", "x", r2)
    c.C("C", "x", 0, cap)
    f = np.geomspace(10., 1e4, 25)
    h = (1 + 2j * np.pi * f * r2 * cap) / (1 + 2j * np.pi * f * (r1 + r2) * cap)
    pole, zero = -1 / (2 * np.pi * (r1 + r2) * cap), -1 / (2 * np.pi * r2 * cap)
    ac = ac_dc(c, f, drive={"Vin": 1.}, output="v(out)", source="Vin", precision="required")
    fit = averaged_model(f, h, order=1)
    for model in (ac, fit):
        np.testing.assert_allclose(model.poles, [pole], rtol=1e-9)
        np.testing.assert_allclose(model.zeros, [zero], rtol=1e-9)
    np.testing.assert_allclose(fit(f), h, rtol=1e-9)
    print("PASS poles and zeros of the AC analysis and of a fit, in Hz")


def test_settling_time():
    """the time from the first sample after which the signal stays in the band: inf when it ends outside, 0 when it
    never leaves"""
    from pwlx.analysis import settling_time

    wave = ([5., 6., 7., 8.], [0., 1., 1.5, 1.])
    assert settling_time(wave, reference=1.) == 3.
    assert settling_time(wave, reference=1.5) == math.inf
    assert settling_time(wave, band=2., reference=1.) == 0.
    print("PASS settling time of a sampled wave")


def test_measures_of_samples():
    """edges, crossings, duty and harmonics of sampled waves against their closed forms"""
    import numpy as np
    from pwlx.analysis import average, crossings, duty, fall_time, fft, integral, rise_time, rms, thd

    # a trapezoid that starts inside its rising edge: the first whole edges are the fall at 2 .. 3 and the rise at 4 .. 5
    wave = ([0., 1., 2., 3., 4., 5., 6.], [.5, 1., 1., 0., 0., 1., 1.])
    np.testing.assert_allclose([rise_time(wave), fall_time(wave)], [.8, .8], rtol=1e-12)
    with np.testing.assert_raises(ValueError):
        rise_time(wave, occurrence=2)
    # through a stretch on the level once, back from it not at all
    steps = [0., 1., 2., 3.]
    assert crossings((steps, [-1., 0., 0., 1.])).tolist() == [1.]
    assert not len(crossings((steps, [1., 0., 0., 1.])))
    assert crossings((steps, [0., 1., -1., 0.])).tolist() == [0., 1.5, 3.]
    assert crossings((steps, [0., 1., -1., 0.]), direction=-1).tolist() == [1.5]
    t = np.linspace(0., 1., 11)
    triangle = (t, 1. - abs(2.*t - 1.))
    np.testing.assert_allclose([duty(triangle, .75), duty(triangle, .75, direction=-1)], [.25, .75], rtol=1e-12)
    # harmonics at any sample times, at a repeated end point and of a record of one period
    for t in (np.linspace(0., 1., 4001), np.linspace(0., 1., 4001)**2):
        y = np.cos(2*np.pi*t) + .1*np.sin(6*np.pi*t)
        assert abs(thd((t, y), fundamental=1.) - .1) < 1e-5
    y = np.sin(2*np.pi*np.linspace(0., 1., 101))
    assert thd((np.linspace(0., 1., 101), y)) < 1e-12
    t = np.linspace(0., 10., 1001)
    for n in (None, 500):
        f, spectrum = fft((t, np.sin(2*np.pi*t)), n=n)
        k = int(np.argmax(abs(spectrum)))
        assert abs(f[k] - 1.) < 1e-12 and abs(abs(spectrum[k]) - 1.) < 1e-12, (n, f[k], abs(spectrum[k]))
    for measured in (average, integral, rms):
        with np.testing.assert_raises_regex(ValueError, "nondecreasing"):
            measured(([0., 2., 1.], [1., 1., 1.]))
    print("PASS measures of sampled waves: edges, crossings, duty, harmonics")


def test_measures_over_a_joint():
    """an RC driven by 0 V, then 1 V: the current jumps at the joint of the two runs and its peak, power and samples show
    it; the harmonics of an orbit are its exact Fourier coefficients on the axis of its period"""
    import numpy as np
    import pwlsim as P
    from pwlx.analysis import RunResult, efficiency, fft, maximum, peak, power, thd

    T, tau = 1e-3, 1e-5
    for backend in ("python", "cpp"):
        c = P.Circuit()
        c.V("V", "a", 0, 0.)
        c.R("R", "a", "b", 1.)
        c.C("C", "b", 0, tau)
        sim = P.Simulator(c, T, {}, backend=backend, precision="required")
        first = sim.transient(T, nsamp=20)
        c.set("V", 1.)
        run = RunResult((first, sim.transient(2*T, t0=T, x0=first.x1, nsamp=20)))
        np.testing.assert_allclose([maximum(run, "R.i"), peak(run, "R.i")["t_max"], power(run, "R.v", "R.i"),
                                    run.power("R"), efficiency(run, "R", "V")],
                                   [1., T, .25*tau/T, .25*tau/T, .5], rtol=1e-9)
        t, i = run.wave("R.i")
        assert i[t == T].tolist() == [0., 1.] and np.all(np.diff(t) >= 0.)
        s = P.Circuit()
        s.V("V", "a", 0, P.Sine(1., 1./T))
        s.R("R", "a", 0, 1.)
        orbit = P.Simulator(s, T, {}, backend=backend, precision="required").steady_state(nsamp=50)
        assert thd(orbit, "v(a)") < 1e-9
        f, spectrum = fft(orbit, "v(a)", window=None)
        assert abs(f[1]*T - 1.) < 1e-12 and abs(abs(spectrum[1]) - 1.) < 1e-9
    print("PASS measures over the joint of two runs and of an orbit")


TESTS = [test_testplan_limits, test_time_fra_rc, test_source_restore, test_static_analysis_domains, test_circuit_copy,
         test_studies_restore_what_they_change, test_studies_from_a_driven_start, test_parameter_studies,
         test_measures_of_a_run_over_intervals, test_measures_of_samples, test_measures_over_a_joint,
         test_dc_sweep_order,
         test_poles_and_zeros_in_hz, test_settling_time]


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
