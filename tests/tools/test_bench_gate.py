"""Performance gate: the work counts of the benchmark set (tools.bench) equal the stored baseline of this platform
(every case on the C++ backend, the quick cases on the Python backend); CPU time is reported as the ratio to the
baseline's, not judged (machine load).  A count that moves fails: the change does more or less work for the same
circuits -- write a new baseline (python -B -m tools.bench gate --write) when that is intended, and say why."""
import argparse
import json
import platform
import unittest

from tools import bench


class BenchGateTest(unittest.TestCase):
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
