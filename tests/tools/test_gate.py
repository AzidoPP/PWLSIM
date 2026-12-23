"""The gate reports every failure: a suite that fails or runs over its time makes tests/run_all.py fail and leaves no
process behind, the suites README.md names are all part of it, and tools/golden.py check exits 1 on a difference, a missing
case, a case whose process ends and one that does not return, 0 without."""
import gzip
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

import psutil

from tests import run_all
from tests.support.paths import REPO
from tests.support.workers import run_each
from tools import golden

CASE = 'instant/coincident_events'


def ends(name, backend):
    os._exit(3)


def never_returns(name, backend):
    time.sleep(1e6)


def square_or_end(x):
    if x == 2:
        os._exit(5)
    if x == 3:
        time.sleep(1e6)
    return x * x


class Workers(unittest.TestCase):
    def test_calls_fail_alone(self):
        got = {item[0]: (result, reason) for item, result, reason in
               run_each(square_or_end, [(k,) for k in range(6)], 2, lambda item: 20.0 if item[0] == 3 else 300.0)}
        self.assertEqual({k: r for k, (r, _) in got.items()}, {0: 0, 1: 1, 2: None, 3: None, 4: 16, 5: 25})
        self.assertIn('exit code 5', got[2][1])
        self.assertIn('not finished', got[3][1])


class GoldenExitCode(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name) / 'record.json.gz'

    def golden(self, *args):
        return golden.main([*args, '--only', CASE, '--jobs', '1'])

    def test_check(self):
        self.assertEqual(self.golden('record', '--out', str(self.file)), 0)
        check = 'check', '--against', str(self.file)
        self.assertEqual(self.golden(*check), 0)
        record = golden.load(self.file)
        for by in record['cases'].values():
            for got in by.values():
                got['wall_s'] = 0.1
        self.write(record)
        for function, limit in ((ends, 180.0), (never_returns, 5.0)):
            with mock.patch.object(golden, 'run_case', function), mock.patch.object(golden, 'SHORTEST_LIMIT', limit):
                self.assertEqual(self.golden(*check), 1)
                self.assertEqual(self.golden('record', '--out', str(self.file) + '.new') if function is ends else 1, 1)
        self.assertFalse(Path(str(self.file) + '.new').exists())
        record['cases'][CASE]['cpp']['entries'][0]['outcome']['events'].pop()
        self.write(record)
        self.assertEqual(self.golden(*check), 1)
        del record['cases'][CASE]['cpp']
        self.write(record)
        self.assertEqual(self.golden(*check, '--backend', 'python'), 0)
        self.assertEqual(self.golden(*check), 1)
        self.assertEqual(golden.main([*check, '--only', 'no such case']), 1)

    def write(self, record):
        with gzip.open(self.file, 'wt', encoding='utf-8') as f:
            json.dump(record, f)


class Suites(unittest.TestCase):
    def test_failures(self):
        python = [sys.executable, '-B', '-c']
        child = 'import subprocess, sys, time; subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]); '
        plan = [('passes', python + ['pass'], {}), ('fails', python + ['raise SystemExit(2)'], {}),
                ('hangs', python + [child + 'time.sleep(600)'], {})]
        before = {p.pid for p in psutil.Process().children(recursive=True)}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run_all, 'LOGS', Path(folder)), \
                mock.patch.object(run_all, 'TIMEOUT', 45.0):
            self.assertEqual(sorted(run_all.run_suites(plan, 3, dict(os.environ), {})), ['fails', 'hangs'])
        self.assertEqual({p.pid for p in psutil.Process().children(recursive=True)} - before, set())

    def test_every_suite_of_the_readme(self):
        commands = [' '.join(map(str, command)) for _, command, _ in run_all.suites('merge', 1)]
        text = (REPO / 'README.md').read_text(encoding='utf-8')
        text = text[text.index('## Tests and gates'):]
        named = set(re.findall(r'-m (tests\.[\w.]+)', text)) - {'tests.run_all', 'tests.integration.compare_suite_logs'}
        self.assertGreater(len(named), 3)
        for module in sorted(named) + ['tools.structure', 'rerun_baseline.ps1']:
            self.assertTrue(any(module in c for c in commands) or
                            module == 'tests.regression.run_all' and any('tests.regression' in c for c in commands), module)
        for folder in ('core', 'tools'):
            for file in (REPO / 'tests' / folder).glob('test_*.py'):
                self.assertTrue(any(c.endswith('tests.%s.%s' % (folder, file.stem)) for c in commands), file)


if __name__ == '__main__':
    unittest.main()
