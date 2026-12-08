# -*- coding: utf-8 -*-
"""Run the regression scripts of this folder one after the other, each in its own process, with
PWLSIM_TEST_CONTINUE=1 (a failed check is recorded and the script goes on to its end).  One row per script: exit
code, wall time, the SKIP lines (a missing external tool) and the script's summary line; logs and the table
(summary.csv) in tmp/regression/.  Scripts that must continue after an engine exception run through run_each.py.

usage: python -B -m tests.regression.run_all [--engine <source tree>] [script names without .py]"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time

from tests.support.engine import environment
from tests.support.paths import REPO, TMP

HERE = Path(__file__).resolve().parent
EACH = ('test_continuation_triggers', 'test_near_ideal', 'test_starts', 'test_triggers')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, help='source tree of the engine (default: the importable pwlsim)')
    p.add_argument('scripts', nargs='*')
    args = p.parse_args()
    names = args.scripts or sorted(f.stem for f in HERE.glob('test_*.py'))
    out = TMP / 'regression'
    out.mkdir(parents=True, exist_ok=True)
    env = environment(args.engine)
    env.update(MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8',
               PWLSIM_TEST_CONTINUE='1', TMP=str(out), TEMP=str(out), TMPDIR=str(out), SIMPLIS_RUN_ROOT=str(out))
    rows = []
    for name in names:
        module = 'tests.regression.' + name
        cmd = [sys.executable, '-B', '-m', 'tests.regression.run_each', module] if name in EACH else \
            [sys.executable, '-B', '-m', module]
        log = out / (name + '.log')
        t0 = time.time()
        try:
            with open(log, 'w', encoding='utf-8') as f:
                rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
        lines = [ln.strip() for ln in log.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()]
        skipped = sum(ln.startswith('SKIP') for ln in lines)
        summary = [ln for ln in lines if ln.startswith('-- ') or 'checks passed' in ln or 'passed,' in ln]
        last = summary[-1] if summary else (lines[-1] if lines else '')
        rows.append(dict(test=name, rc=rc, wall_s='%.1f' % (time.time() - t0), skipped=skipped, summary=last[:200]))
        print('%-30s rc %-7s %7s s  skipped %d  %s' % (name, rc, rows[-1]['wall_s'], skipped, last[:120]), flush=True)
    with open(out / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['test', 'rc', 'wall_s', 'skipped', 'summary'])
        w.writeheader()
        w.writerows(rows)
    bad = [r['test'] for r in rows if r['rc'] != 0]
    print('%d scripts, %d with exit code != 0: %s' % (len(rows), len(bad), ' '.join(bad) or '-'))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
