"""Small AST fixture with a known import cycle, a foreign field and an outside consumer."""
import csv
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from tools import structure
from tools._runtime import HERE, REPO as CLONE, environment, work_directory


class StructureTest(unittest.TestCase):
    def test_deferred_registry(self):
        environment(CLONE / "tmp")
        with work_directory(CLONE / "tmp") as base:
            pkg = base / "src/pwlsim"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("import sys\nfrom .dispatch import register\n"
                                             "register(sys.modules[__name__], {'sweep': ('run',)})\n")
            (pkg / "dispatch.py").write_text("from importlib import import_module\n"
                "def register(root, values):\n    root.cache = values\n"
                "def load(name):\n    return import_module('.' + name, __package__)\n")
            (pkg / "sweep.py").write_text("from . import cache\ndef run():\n    return cache\n")
            with patch.object(structure, "external_files", return_value=[]), redirect_stdout(StringIO()):
                self.assertTrue(structure.inspect(pkg.parent, HERE / "layers.json", base))
            with (base / "cycles.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f)), [])
            with (base / "possible_cycles.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["modules"], "pwlsim, pwlsim.dispatch, pwlsim.sweep")
            with (base / "state.csv").open() as f:
                self.assertIn("cache", {r["name"] for r in csv.DictReader(f)})

    def test_imports_attributes_and_side_effects(self):
        environment(CLONE / "tmp")
        with work_directory(CLONE / "tmp") as base:
            pkg = base / "src/pwlsim"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("from .netlist import Simulator\n")
            (pkg / "errors.py").write_text(
                "from . import netlist as ev\nREGISTRY = {}\nREGISTRY.clear()\n"
                "def read(s: ev.Simulator):\n    alias = s\n    return alias._threshold\n")
            (pkg / "netlist.py").write_text("from .errors import REGISTRY\nclass Simulator:\n"
                "    def __init__(self):\n        self._threshold = 3\n")
            (pkg / "other.py").write_text("pass\n")
            consumer = base / "consumer.py"
            consumer.write_text("import pwlsim as P\ns = P.Simulator()\nprint(s._threshold, P.__file__)\n")
            out = base / "out"
            with patch.object(structure, "external_files", return_value=[(consumer, "consumer.py")]), \
                    redirect_stdout(StringIO()):
                self.assertTrue(structure.inspect(pkg.parent, HERE / "layers.json", out))
            def rows(filename):
                with (out / (filename + ".csv")).open(encoding="utf-8") as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(rows("cycles")), 1)
            self.assertTrue(any(r["relation"] == "upward" and r["target"] == "pwlsim.netlist" for r in rows("imports")))
            self.assertTrue(any(r["layer"] == "unmapped" for r in rows("modules")))
            self.assertTrue(any(r["attribute"] == "_threshold" and r["classification"] == "foreign"
                                for r in rows("attributes")))
            self.assertEqual({r["name"] for r in rows("outside")}, {"__file__", "_threshold"})
            self.assertTrue(any(r["name"] == "REGISTRY" for r in rows("state")))
            self.assertTrue(any("REGISTRY.clear" in r["expression"] for r in rows("effects")))


if __name__ == "__main__":
    unittest.main()
