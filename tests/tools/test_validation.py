"""Regression checks for test runners. Artificial failures must reach the caller."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests.support.numeric import finite_max, finite_min
from tests.support.paths import TMP


class Validation(unittest.TestCase):
    def test_finite_reductions(self):
        for reduce in finite_min, finite_max:
            for x in (np.nan, np.inf, -np.inf):
                with self.assertRaises(AssertionError):
                    reduce(0., x, 1.)
                with self.assertRaises(AssertionError):
                    reduce(v for v in (0., x))

    def test_event_order(self):
        from tests.xval.metrics import event_comparison
        # Both traces resolve A before C. The placement of B inside the
        # resolution interval cannot decide whether it belongs to A or C.
        left = [(2., "a"), (2.9, "b"), (3.8, "c")]
        right = [(2., "a"), (3.1, "b"), (3.8, "c")]
        ok, deviation, _, _ = event_comparison(left, right, 10., 1.)
        self.assertTrue(ok)
        self.assertAlmostEqual(deviation, .02)
        self.assertFalse(event_comparison(left, right[:-1], 10., 1.)[0])
        self.assertFalse(event_comparison(left, [(2., "c"), (2.9, "b"), (3.8, "a")], 10., 1.)[0])
        self.assertTrue(event_comparison(left, [(2., "b"), (2.9, "a"), (3.8, "c")], 10., 1.)[0])

    def test_diode_pulse_and_sampling(self):
        from tests.xval.cases import general
        from tests.xval.metrics import transitions, phase_mesh
        case = next(c for c in general() if c.name == "g2-pfc-boost")
        t = phase_mesh(case.deck.period, case.deck)
        self.assertGreater(np.min(abs(t/5e-6 - np.round(t/5e-6))), 0.)
        v = np.array([0., .7 + .05*3e-6, 0., .7 + .05*5, 0.])
        i = np.array([0., 3e-6, 0., 5., 0.])
        events = transitions(case.deck, np.arange(5.), {"d1.v": v, "d1.i": i})
        self.assertEqual([name for _, name in events], ["d1=1", "d1=0"]*2)

    def test_native_pfc(self):
        from tests.xval.cases import general
        from tests.xval.compare import recorded_checks
        from tests.xval.metrics import engine_metrics, read_names
        case = next(c for c in general() if c.name == "g2-pfc-boost")
        # The native finite-leakage diode turns on at Vf. A continuous
        # two-slope model switches at Vf/(1-Ron/Roff), measurably later.
        r = case.native(continuous=False)
        first = r.switching("d1")[0]
        self.assertEqual(first["new"], 1)
        self.assertAlmostEqual(first["v_before"], .7, delta=1e-10)
        measured = engine_metrics(case.deck, r, read_names(case.deck, case.probe), r.span)
        checks = recorded_checks(case, measured)
        self.assertTrue(checks)
        self.assertTrue(all(row["verdict"] in ("IN", "NEAR") for row in checks))

    def test_multiple_ac_probes(self):
        from tests.xval.cases import general
        from tests.xval.metrics import from_table, engine_metrics
        from tests.xval.solvers import Table
        import pwlx.netlist as N
        case = next(c for c in general() if c.name == "ac-capacitor-loop")
        d = case.deck
        tab = Table(np.array(d.analysis.values), {n: v for (n, _), v in case.theory.items()})
        for measured in (from_table(d, tab, case.names, 1.), engine_metrics(d, N.simulate(d), case.names, 1.)):
            self.assertEqual(set(measured.values), set(case.theory))
            for key, ref in case.theory.items():
                np.testing.assert_allclose(measured.values[key], ref, rtol=1e-11, atol=0.)

    def test_integration_exit(self):
        from tests.integration import run_all
        for out in ("", "SKIP missing", "PASS one\nFAIL two"):
            process = subprocess.CompletedProcess([], 0, out, "")
            with patch.object(sys, "argv", ["run_all", "--suite", "views"]), \
                    patch.object(run_all.subprocess, "run", return_value=process), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_all.main(), 1)

    def test_baseline_step_failure(self):
        from tests.elements import baseline
        xr = baseline.read(baseline.BASE / "crosscheck.csv") + baseline.read(baseline.BASE / "events.csv")
        cover = baseline.read(baseline.BASE / "coverage.csv")
        three = baseline.read(baseline.BASE / "THREEWAY.csv")
        steps = [dict(r, rc="1") if r["step"] == "threeway" else r for r in baseline.read(baseline.BASE / "steps.csv")]
        with patch.object(baseline, "tables", return_value=(xr, cover, three, steps)), \
                patch.object(Path, "write_text"), patch.object(baseline, "write"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(baseline.main(["--run", str(TMP), "--strict"]), 2)

    def test_baseline_csv_only(self):
        from tests.elements import baseline
        TMP.mkdir(exist_ok=True)
        xr = baseline.read(baseline.BASE / "crosscheck.csv") + baseline.read(baseline.BASE / "events.csv")
        cover = baseline.read(baseline.BASE / "coverage.csv")
        three = baseline.read(baseline.BASE / "THREEWAY.csv")
        steps = baseline.read(baseline.BASE / "steps.csv")
        with tempfile.TemporaryDirectory(dir=TMP) as folder, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(baseline, "tables", return_value=(xr, cover, three, steps)):
                expected = baseline.diff(xr, cover, three, strict=True)[1]
                self.assertEqual(baseline.main(["--run", folder, "--strict", "--csv-only"]), expected)
            self.assertEqual([f.name for f in Path(folder).iterdir()], ["RESULTS.csv"])

    def test_backend_restored(self):
        import pwlsim as P
        from tests.devices import test_library
        from tests.xval import sampled_loop
        previous = P.get_backend()
        try:
            P.set_backend("python")
            test_library.values("V1 a 0 1\nR1 a 0 1", ["v(a)"], 1e-3)
            self.assertEqual(P.get_backend(), "python")
            with patch.object(P.Simulator, "steady_state", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    sampled_loop.engine("cpp")
            self.assertEqual(P.get_backend(), "python")
        finally:
            P.set_backend(previous)

    def test_steady_failure(self):
        from tests.adversarial import soak
        with patch.object(soak.P.Simulator, "steady_state", side_effect=soak.P.ConvergenceError("failed")):
            with self.assertRaises(soak.P.ConvergenceError):
                soak.steady_case(5000)

    def test_unjustified_refusal(self):
        from tests.adversarial import soak
        with patch.object(soak.P.Simulator, "transient", side_effect=soak.P.SingularConfigError("requires a state jump")):
            with self.assertRaises(AssertionError):
                soak.ideal_case(3000)

    def test_xval_exit(self):
        from tests.xval import compare, run_all
        from pwlsim import Simulator
        TMP.mkdir(exist_ok=True)
        real = compare.compare

        def falsify(case, *args):
            case.theory = {k: 2*np.asarray(v) + 1 for k, v in case.theory.items()}
            return real(case, *args)

        argv = ["xval", "--engine-route", "python", "--group", "analytic", "--case", "peak-resolved"]
        with tempfile.TemporaryDirectory(dir=TMP) as folder, patch.object(run_all, "ROOT", Path(folder)), \
                patch.object(sys, "argv", argv), patch.dict("os.environ"), patch.object(tempfile, "tempdir", folder), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_all.main(), 0)
            with patch.object(compare, "compare", falsify):
                self.assertEqual(run_all.main(), 1)
            with patch.object(Simulator, "transient", side_effect=RuntimeError("failed")):
                self.assertEqual(run_all.main(), 1)
            argv[-1] = "missing"
            self.assertEqual(run_all.main(), 1)

    def test_mode_block_differential(self):
        import re
        from tests.xval import mode_blocks as mb, solvers
        calls = []

        def run(exe, directory, text, probes, *, step, end, level):
            self.assertEqual(text.count(".tran "), 1)
            self.assertEqual(text.count(".subckt "), 2)
            self.assertEqual([p.channel for p in probes], ["op", "on"])
            sources = re.findall(r"(?im)^vr a 0 SIN\(\S+ (\S+) (\S+)", text)
            (a, f), (b, g) = [(float(x), float(y.rstrip(")"))) for x, y in sources]
            self.assertEqual((a, f), (-b, g))
            calls.append((a, step))
            t = np.linspace(0., end, 8193)
            carrier = np.cos(2*np.pi*t/mb.T)
            response = 2*a*np.sin(2*np.pi*f*t)
            return solvers.Table(t, {"p": carrier+response, "n": carrier-response}, "")

        with patch.object(solvers, "ngspice", run), patch("pwlx.toolpaths.ngspice", return_value=None):
            _, levels, _, scale, reltol = mb.ngspice("pi", TMP)
        self.assertEqual(len(calls), 3*len(mb.FREQS))
        self.assertEqual(calls[len(mb.FREQS)], tuple(x/2 for x in calls[0]))
        np.testing.assert_allclose(levels, 2., rtol=1e-12, atol=1e-12)
        # the fine level's branch peak (1 + 2 a, a = 0.5 mV) over the perturbation 2 a, and its relative tolerance
        np.testing.assert_allclose(scale, (1 + 1e-3) / 1e-3, rtol=1e-6)
        self.assertEqual(reltol, solvers.ngspice_reltol(1, False))

    def test_mode_block_refinement(self):
        import numpy as np
        from tests.xval.mode_blocks import within_refinement
        h = np.array([1., 1e-3j])
        levels = [h * 1.03, h * 1.01]
        np.testing.assert_array_equal(within_refinement("ngspice", h, levels, 1.), [True, True])
        # two levels that agree by chance at a tone: the bar is what the tool can be trusted to
        levels[0][1] = levels[1][1]
        np.testing.assert_array_equal(within_refinement("ngspice", h, levels, 1.), [True, False])
        np.testing.assert_array_equal(within_refinement("ngspice", h, levels, 1e3, 1e-7), [True, True])
        np.testing.assert_array_equal(within_refinement("simplis", h, levels, np.abs(h)), [True, True])
        with self.assertRaises(ValueError):
            within_refinement("plecs", h, [], 1.)
        with self.assertRaises(ValueError):
            within_refinement("ngspice", h, levels + [h * np.nan], 1.)

    def test_stamp(self):
        from pwlsim.provenance import execution_stamp
        stamp = execution_stamp(backend="python")
        for name in ("PRECISION", "MAX_EVENTS_PERIOD", "REC_STEPS_MAX", "PIECE_STEPS_FULL", "CHECK_D1C",
                     "CREEP", "CREEP_CAP_S", "CREEP_K", "CREEP_NTARGET"):
            with patch.dict("os.environ", {"PWLSIM_" + name: "changed"}):
                self.assertNotEqual(stamp, execution_stamp(backend="python"), name)


if __name__ == "__main__":
    unittest.main()
