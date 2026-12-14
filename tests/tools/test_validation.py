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

    def test_integration_exit(self):
        from tests.integration import run_all
        for out in ("", "SKIP missing", "PASS one\nFAIL two"):
            process = subprocess.CompletedProcess([], 0, out, "")
            with patch.object(sys, "argv", ["run_all", "--suite", "views"]), \
                    patch.object(run_all.subprocess, "run", return_value=process), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_all.main(), 1)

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

    def test_stamp(self):
        from pwlsim.provenance import execution_stamp
        stamp = execution_stamp(backend="python")
        for name in ("PRECISION", "MAX_EVENTS_PERIOD", "REC_STEPS_MAX", "PIECE_STEPS_FULL", "CHECK_D1C",
                     "CREEP", "CREEP_CAP_S", "CREEP_K", "CREEP_NTARGET"):
            with patch.dict("os.environ", {"PWLSIM_" + name: "changed"}):
                self.assertNotEqual(stamp, execution_stamp(backend="python"), name)


if __name__ == "__main__":
    unittest.main()
