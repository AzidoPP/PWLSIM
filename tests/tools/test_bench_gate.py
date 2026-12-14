"""Performance gate: the work counts of the benchmark set (tools.bench) equal the stored baseline of this platform
(every case on the C++ backend, the quick cases on the Python backend); CPU time is reported as the ratio to the
baseline's, not judged (machine load).  A count that moves fails: the change does more or less work for the same
circuits -- write a new baseline (python -B -m tools.bench gate --write) when that is intended, and say why."""
import argparse
import contextlib
import io
import json
import platform
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from tools import bench


class BenchGateTest(unittest.TestCase):
    def test_all_repeats_and_pairs(self):
        a = argparse.Namespace(backend="cpp", cases="buck_ccm_steady", baseline=str(bench.BASELINE),
                              repeat=2, core=None, write=False, full=False, pairs=2, a="one", b="two")
        row = dict(case=a.cases, backend=a.backend, cpu_s=1., values={"x": 1.}, counts={"runs": 1})
        bad = dict(row, values={"x": float("nan")})
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            a.out = folder
            a.baseline = str(Path(folder) / "reference.json")
            key = f"{platform.system().lower()}/{a.cases}/{a.backend}"
            Path(a.baseline).write_text(json.dumps({key: row}))
            with patch.object(bench, "gate_runs", return_value=([[row], [bad]], [])):
                self.assertEqual(bench.cmd_gate(a), 1)
            with patch.object(bench, "child", return_value=1):
                self.assertEqual(bench.cmd_pair(a), 1)
            for name in ("a_0", "b_0", "a_1", "b_1"):
                Path(folder, name + ".jsonl").write_text(json.dumps(bad if name == "b_1" else row))
            self.assertEqual(bench.report(Path(folder), 2, None), 1)

    def test_section_counts(self):
        import pwlsim
        if not pwlsim.cpp_available():
            self.skipTest("counting needs the C++ core")
        import pwlsim._cpp_backend as CB
        with patch.dict("os.environ", {"PWLSIM_CPP_TIMERS": "1"}):
            try:
                runs = [bench.run_case("buck_ccm_steady", "cpp") for _ in range(2)]
                self.assertTrue(runs[0]["sections"])
                self.assertEqual(runs[0]["sections"], runs[1]["sections"])
            finally:
                CB.cpp_timers(enable=False, reset=True)

    def test_counts_equal_the_baseline(self):
        base = json.loads(bench.BASELINE.read_text()) if bench.BASELINE.exists() else {}
        plat = platform.system().lower()
        if not any(k.startswith(plat + "/") for k in base):
            self.skipTest("no stored baseline for platform %s" % plat)
        import pwlsim
        backend = "both" if pwlsim.cpp_available() else "python"
        a = argparse.Namespace(backend=backend, cases="", baseline=str(bench.BASELINE), repeat=1, core=None,
                               write=False, full=False)
        self.assertEqual(bench.cmd_gate(a), 0, "work counts differ from the baseline (see the table above)")


if __name__ == "__main__":
    unittest.main()
