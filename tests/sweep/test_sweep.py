"""Checks of the range-study service against closed forms.

The solve functions are algebraic (out = x + y, y = x^2, ...), so every expected value is exact.  Checks named
in KNOWN_DEFECTS fail on the current code for the reason given there; the runner reports them as XFAIL (and as
XPASS, which is a failure of the record, once the code is fixed).
"""

from pathlib import Path
import tempfile

import numpy as np

from pwlx.sweep import (ContinuationPolicy, CoupledParameter, Parameter, ParameterSpace,
                        ResultStore, SweepRunner, SweepRecord, map_2d, monte_carlo, optimize,
                        sensitivity, sweep_1d, track_limit)


KNOWN_DEFECTS = {}


def _sum_space():
    return ParameterSpace([
        Parameter("x", 0., range=(-1., 1.), points=3),
        Parameter("y", 1., range=(.5, 1.5), points=3,
                  distribution={"type": "uniform", "low": .5, "high": 1.5}),
    ])


def _sum(point, warm=None, predictor=None):
    return {"result": point, "quantities": {"out": point["x"] + point["y"]}, "mode": "normal", "warm": point}


def test_parameter_roles_grid_and_coupling():
    space = ParameterSpace([
        Parameter("r", 2., kind="design", unit="ohm", range=(1., 3.), points=3),
        Parameter("vin", 12., kind="assumed", unit="V"),
    ], coupled=[CoupledParameter("power", ("r", "vin"), lambda p: p["vin"]**2/p["r"])])
    assert space.kinds["r"] == "design"
    assert space.kinds["vin"] == "assumed"
    assert space.kinds["power"] == "operating"
    assert [p["r"] for p in space.grid("r")] == [1., 2., 3.]
    assert space.resolve({"r": 1.})["power"] == 144.


def test_continuation_brackets_mode_boundary():
    # mode changes at x = 0; four refinements of the 0.5 grid step bracket it within 0.5 / 2**4
    space = ParameterSpace([Parameter("x", 0., range=(-1., 1.), points=5)])
    def solve(point, warm=None, predictor=None):
        x = point["x"]
        if x > .75 and warm is not None:
            raise ValueError("warm branch unavailable")
        return {"result": point, "quantities": {"y": x*x},
                "mode": "left" if x < 0 else "right", "warm": {"x": x}}
    result = SweepRunner(solve, space=space,
                         policy=ContinuationPolicy(max_refinements=4,
                                                   boundary_tolerance=1e-3)).run(space=space)
    assert len(result.boundaries) == 1
    b = result.boundaries[0]
    assert b.low["x"] < 0. <= b.high["x"] and b.width <= .5 / 2**4, b
    for record in result.successful:
        assert record.quantities["y"] == record.point["x"]**2
    assert any(r.point["x"] == 1. and r.status == "failed" for r in result.failures)


def test_sqlite_store_attempts_resume_and_csv():
    records = [SweepRecord({"x": 1.}, quantities={"v": 2.}),
               SweepRecord({"x": 2.}, status="failed", reason="bad")]
    with ResultStore(":memory:", provenance="test") as store:
        for record in records:
            store.save(record)
        assert len(store) == 2
        assert store.status({"x": 2.})["status"] == "failed"
        assert store.attempts({"x": 2.})[0]["reason"] == "bad"
        with tempfile.TemporaryDirectory() as directory:
            path = store.export_csv(Path(directory) / "result.csv")
            assert path.read_text(encoding="utf8").count("point_id") == 1
    space = ParameterSpace([Parameter("x", 1., values=(1., 2.))])
    calls = []
    def solve(point):
        calls.append(point["x"])
        return {"quantities": {"v": point["x"]}}
    with ResultStore(":memory:", provenance="resume") as store:
        runner = SweepRunner(solve, space=space, store=store)
        runner.run(space=space)
        runner.run(space=space)
        assert calls == [1., 2.]          # the second run resumes from the store and solves nothing


def test_band_map_and_limit():
    space = _sum_space()
    band = sweep_1d(space, "x", solve=_sum, quantity="out", tolerance_space=space, tolerance_points=2)
    x = np.array([-1., 0., 1.])
    assert np.allclose(band.points, x, rtol=0, atol=1e-15)
    assert np.allclose(band.nominal, x + 1., rtol=0, atol=1e-15)
    assert np.allclose(band.lower, x + .5, rtol=0, atol=1e-15)   # y over [0.5, 1.5]
    assert np.allclose(band.upper, x + 1.5, rtol=0, atol=1e-15)
    grid = map_2d(space, "x", "y", solve=_sum, quantity="out")            # rows follow y, columns x
    assert np.allclose(grid.values, np.add.outer(grid.y, grid.x), rtol=0, atol=1e-15), grid.values
    limits = track_limit(space, "x", "y", (-1., 1.),
                         lambda result, point: point["x"] + point["y"] - 1.,
                         solve=_sum, along_values={"y": [.5, 1.5]})
    for point in limits.points:
        exact = 1. - point.along["y"]
        assert point.low <= exact <= point.high and abs(point.value - exact) <= point.error <= 1e-6, point


def test_monte_carlo_values_follow_points():
    mc = monte_carlo(_sum_space(), 8, solve=_sum, quantity="out", seed=7)
    expected = np.array([p["x"] + p["y"] for p in mc.points])
    assert np.allclose(mc.values, expected, rtol=0, atol=1e-15), (mc.values, expected)


def test_sensitivity_sign():
    rows = {row.parameter: row for row in sensitivity(_sum_space(), _sum, quantity="out")}
    for name in ("x", "y"):
        assert abs(rows[name].derivative - 1.) < 1e-9, rows[name]


def test_coupled_parameter_follows_map():
    space = ParameterSpace([Parameter("a", 1., values=(1., 2., 3.)), Parameter("b", 1., values=(1., 2.))],
                           coupled=[CoupledParameter("ab", ("a", "b"), lambda p: p["a"]*p["b"])])
    def solve(point, warm=None, predictor=None):
        return {"result": point, "quantities": {"ab": point["ab"]}, "mode": "normal", "warm": point}
    grid = map_2d(space, "a", "b", solve=solve, quantity="ab")
    assert np.allclose(grid.values, np.multiply.outer(grid.y, grid.x), rtol=0, atol=1e-15), grid.values


def _coupled_space():
    # c = 10 x + y is derived; out = c - x - y would be 9 x exactly if c follows the varied point
    return ParameterSpace([Parameter("x", .5, range=(-1., 1.), points=3,
                                     distribution={"type": "uniform", "low": -1., "high": 1.}),
                           Parameter("y", 1., range=(.5, 1.5), points=3)],
                          coupled=[CoupledParameter("c", ("x", "y"), lambda p: 10.*p["x"] + p["y"])])


def _coupled(point, warm=None, predictor=None):
    return {"result": point, "quantities": {"out": point["c"] - point["x"] - point["y"]}, "mode": "normal",
            "warm": point}


def test_sweep_1d_request_order_and_coupling():
    # values given out of order: the runner solves -1, 0, 1, but the band must follow the request
    space = _coupled_space()
    values = (1., -1., 0.)
    band = sweep_1d(space, "x", values, solve=_coupled, quantity="out", tolerance_space=space,
                    tolerance_points=2)
    assert np.array_equal(band.nominal, 9.*np.asarray(values)), band.nominal
    assert np.array_equal(band.lower, band.nominal) and np.array_equal(band.upper, band.nominal), band


def test_sample_limit_optimize_follow_coupling():
    space = _coupled_space()
    mc = monte_carlo(space, 6, solve=_coupled, quantity="out", seed=3)
    assert all(p["c"] == 10.*p["x"] + p["y"] for p in mc.points)
    assert np.allclose(mc.values, [9.*p["x"] for p in mc.points], rtol=0, atol=1e-14), mc.values
    limits = track_limit(space, "x", "y", (-1., 1.), lambda result, point: point["c"] - 2.,
                         solve=_coupled, along_values={"y": [.5, 1.5]})
    for point in limits.points:                     # c = 2 at x = (2 - y)/10
        exact = (2. - point.along["y"])/10.
        assert point.low <= exact <= point.high, point
    rows = {row.parameter: row for row in sensitivity(space, _coupled, quantity="out")}
    assert abs(rows["x"].derivative - 9.) < 1e-9 and abs(rows["y"].derivative) < 1e-9, rows
    best = optimize(space, lambda result, point: (point["c"] - 3.)**2, solve=_coupled, bounds={"x": (-1., 1.)})
    assert abs(best.point["x"] - .2) < 1e-6 and best.point["c"] == 10.*best.point["x"] + 1., best


TESTS = [test_parameter_roles_grid_and_coupling, test_continuation_brackets_mode_boundary,
         test_sqlite_store_attempts_resume_and_csv, test_band_map_and_limit,
         test_monte_carlo_values_follow_points, test_sensitivity_sign, test_coupled_parameter_follows_map,
         test_sweep_1d_request_order_and_coupling, test_sample_limit_optimize_follow_coupling]


def run_all():
    failed = 0
    for test in TESTS:
        known = KNOWN_DEFECTS.get(test.__name__)
        try:
            test()
        except Exception as exc:
            if known:
                print(f"XFAIL {test.__name__}  known defect: {known}")
            else:
                failed += 1
                print(f"FAIL {test.__name__}  {type(exc).__name__}: {exc}")
            continue
        if known:
            failed += 1
            print(f"XPASS {test.__name__}  listed as a known defect but passes: update KNOWN_DEFECTS")
        else:
            print(f"PASS {test.__name__}")
    return failed


if __name__ == "__main__":
    raise SystemExit(run_all())
