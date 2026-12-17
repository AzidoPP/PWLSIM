"""Performance gate: the benchmark set (tools.bench) against the stored rows of this platform (every case on the C++
backend, the quick cases on the Python backend): the same outcomes, no more work than the rows beyond the spread of the
stored platforms, the same event structure (tools.bench judge); CPU time is reported as the ratio to the row's, not
judged (machine load).  A change that does more work for the same circuits fails -- write new rows (python -B -m
tools.bench gate --write) when that is intended, and say why.  A platform without rows is skipped here and fails the
gate itself."""
import argparse
import contextlib
import io
import json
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
            key = f"{bench.platform_key()}/{a.cases}/{a.backend}"
            Path(a.baseline).write_text(json.dumps({key: row}))
            with patch.object(bench, "gate_runs", return_value=([[row], [bad]], [])):
                self.assertEqual(bench.cmd_gate(a), 1)
            with patch.object(bench, "child", return_value=1):
                self.assertEqual(bench.cmd_pair(a), 1)
            for name in ("a_0", "b_0", "a_1", "b_1"):
                Path(folder, name + ".jsonl").write_text(json.dumps(bad if name == "b_1" else row))
            self.assertEqual(bench.report(Path(folder), 2, None), 1)

    def test_judge_rule(self):
        row = dict(counts={"runs": 80, "events": 700}, values={"p": 2.0, "stability": "stable",
                                                               "events_per_period": [8]})
        other = dict(row, counts={"runs": 88, "events": 810})
        # more events than the row within the spread of the stored platforms (700 .. 810), fewer runs: passes
        fails, notes = bench.judge(row, dict(row, counts={"runs": 70, "events": 800}), [row, other])
        self.assertEqual(fails, [])
        self.assertTrue(notes)
        # beyond that spread: more work
        fails, _ = bench.judge(row, dict(row, counts={"runs": 80, "events": 811}), [row, other])
        self.assertTrue(any(f.startswith("more work") for f in fails))
        # one platform stored: any increase is more work
        fails, _ = bench.judge(row, dict(row, counts={"runs": 81, "events": 700}), [row])
        self.assertTrue(any(f.startswith("more work") for f in fails))
        # screened (border candidates no probe can reach) is not work: its increase is reported, not judged
        fails, notes = bench.judge(row, dict(row, counts={"runs": 80, "events": 700, "screened": 5}), [row])
        self.assertEqual(fails, [])
        self.assertTrue(any(n.startswith("changed") for n in notes))
        # another event structure, another outcome, a continuous value beyond its bar
        for values, prefix in (({"events_per_period": [10]}, "event structure"), ({"stability": "grazing"}, "values"),
                               ({"p": 2.0 * (1 + 3 * bench.VALUE_RTOL)}, "continuous")):
            fails, _ = bench.judge(row, dict(row, values=dict(row["values"], **values)), [row])
            self.assertTrue(any(f.startswith(prefix) for f in fails), (values, fails))
        # a platform without rows fails the gate
        a = argparse.Namespace(backend="cpp", cases="buck_ccm_steady", repeat=1, core=None, write=False, full=False)
        cur = dict(case=a.cases, backend="cpp", cpu_s=1., **row)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            a.baseline = str(Path(folder) / "reference.json")
            Path(a.baseline).write_text(json.dumps({f"elsewhere/{a.cases}/cpp": row}))
            with patch.object(bench, "gate_runs", return_value=([[cur]], [])):
                self.assertEqual(bench.cmd_gate(a), 1)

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
        plat = bench.platform_key()
        if not any(k.startswith(plat + "/") for k in base):
            self.skipTest("no stored rows for platform %s: python -B -m tools.bench gate fails there" % plat)
        import pwlsim
        backend = "both" if pwlsim.cpp_available() else "python"
        a = argparse.Namespace(backend=backend, cases="", baseline=str(bench.BASELINE), repeat=1, core=None,
                               write=False, full=False)
        self.assertEqual(bench.cmd_gate(a), 0, "outcome, work or event structure differ from the rows (see the table above)")


if __name__ == "__main__":
    unittest.main()
