"""The whole gate in one command: every suite in its own process, several at a time, one line per suite.

  python -B -m tests.run_all --tier stage      after a change: the golden check if a record exists (tools/golden.py),
                                               tests/core, tests/tools with the bench gate
  python -B -m tests.run_all --tier merge      before a merge: stage, the integration suites and the regression scripts
                                               on both backends, the soak campaigns
  --jobs N        suites at a time, and worker processes of the golden check (default: by the free cores and memory, at
                  most 6)
  --only PATTERN  suites whose name contains or matches PATTERN
  --tools         use ngspice, SIMPLIS and PLECS where they are installed, and run the three-way element baseline;
                  without it no suite finds a tool and each test that needs one prints SKIP
  --engine TREE   the engine of another source tree

The suites are found by name (tests/core/test_*.py, tests/tools/test_*.py, tests/regression/test_*.py) or in the table of
tests/integration/run_all.py.  A suite that runs both backends itself runs once.  They start longest first by the times
of the last run (local/gate_seconds.json), each only while the machine has the memory for it (tests/support/machine.py).
The full output of a suite is out/gate/<suite>.log; a failed one is printed with its last lines.  Exit code 1 on any
failure."""
import argparse
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from tests.integration.run_all import SUITES
from tests.regression.run_all import child as regression_child
from tests.support.engine import environment
from tests.support.machine import MIN_FREE_GB, default_jobs, end_tree, free_gb
from tests.support.paths import REPO, TMP

LOGS = REPO / 'out' / 'gate'
SECONDS = REPO / 'local' / 'gate_seconds.json'
TIMEOUT = 4 * 3600.0
TAIL = 25

# integration suites that choose their backends themselves
SELF_BACKEND = ('native', 'options', 'lazy_powers', 'stamp_hook')
THREE_WAY = 'elements/three_way'            # the element baseline: nothing without the external tools
HOURS = {'regression/test_near_ideal [python]': 'takes hours: PWLSIM_BACKEND=python python -B -m '
                                                'tests.regression.run_all test_near_ideal'}
TOOL_VARIABLES = ('NGSPICE_EXE', 'SIMPLIS_EXE', 'PLECS_RPC', 'PLECS_SERVER_EXE')
TOOL_COMMANDS = ('ngspice_con', 'ngspice', 'simplis')


def modules(folder):
    return sorted(f.stem for f in (REPO / 'tests' / folder).glob('test_*.py'))


def suites(tier, jobs):
    """[(name, command, environment changes)] of a tier"""
    from tools.golden import default_file
    out, python = [], [sys.executable, '-B']
    if default_file().exists():
        out.append(('golden', python + ['-m', 'tools.golden', 'check', '--jobs', str(jobs)], {}))
    else:
        print('SKIP golden: no record of this platform (python -B -m tools.golden record)')
    for folder in ('core', 'tools'):
        out += [('%s/%s' % (folder, m), python + ['-m', 'tests.%s.%s' % (folder, m)], {}) for m in modules(folder)]
    if tier == 'stage':
        return out
    for name, command in SUITES:
        for backend in (None,) if name in SELF_BACKEND else ('cpp', 'python'):
            out.append(('integration/' + name + (' [%s]' % backend if backend else ''),
                        python + ['-m', 'tests.integration.run_all', '--suite', name],
                        dict(PWLSIM_BACKEND=backend) if backend else {}))
    for m in modules('regression'):
        for backend in ('cpp', 'python'):
            scratch = TMP / 'regression' / backend
            scratch.mkdir(parents=True, exist_ok=True)
            command, changes = regression_child(m, scratch)
            out.append(('regression/%s [%s]' % (m, backend), python + command, dict(changes, PWLSIM_BACKEND=backend)))
    out += [('soak/' + campaign, python + ['-m', 'tests.adversarial.soak', campaign], {})
            for campaign in ('transient', 'ideal', 'steady')]
    out.append(('structure', python + ['-m', 'tools.structure', '--out', str(REPO / 'out' / 'structure')], {}))
    out.append((THREE_WAY, ['powershell', '-NoProfile', '-File', str(REPO / 'tests' / 'elements' / 'rerun_baseline.ps1'),
                            '-Python', sys.executable, '-Strict'], {}))
    return out


def without_tools(env):
    """the environment in which pwlx.toolpaths finds no external tool"""
    env = {k: v for k, v in env.items() if k not in TOOL_VARIABLES}
    env['PWLSIM_TOOLS_CONFIG'] = str(TMP / 'no_tools.json')
    env['PATH'] = os.pathsep.join(p for p in env.get('PATH', '').split(os.pathsep)
                                  if not any(shutil.which(c, path=p) for c in TOOL_COMMANDS if p))
    return env


def base(name):
    return name.split(' [')[0]


def left_out(name, tools):
    """why a suite is not started, or None"""
    if name in HOURS:
        return HOURS[name]
    if name == THREE_WAY and not (tools and shutil.which('powershell')):
        return 'needs ngspice, SIMPLIS and PLECS on Windows (--tools)'


def start(name, command, env):
    log = LOGS / (re.sub(r'[^\w.-]+', '_', name).strip('_') + '.log')
    with open(log, 'w', encoding='utf-8') as f:
        process = subprocess.Popen(command, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    return dict(name=name, process=process, log=log, started=time.perf_counter())


def finish(run, seconds):
    """print the line of a finished suite; True when it failed"""
    wall = seconds[run['name']] = round(time.perf_counter() - run['started'], 1)
    code = run['process'].returncode
    lines = run['log'].read_text(encoding='utf-8', errors='replace').splitlines()
    skipped = sum(bool(re.match(r'\s*\[?SKIP\b', line)) for line in lines)
    print('%-5s %-46s %7.1f s%s' % ('FAIL' if code else 'ok', run['name'], wall,
                                    '  %d skipped' % skipped if skipped else ''), flush=True)
    if code:
        print('      exit %s, last lines of %s:' % (code, run['log']))
        for line in lines[-TAIL:]:
            print('      | ' + line)
    return bool(code)


def run_suites(plan, jobs, env, seconds):
    """run the suites, up to `jobs` at a time, and return the names of those that failed.  The golden check has worker
    processes of its own and runs alone, before the others; two runs of one suite never overlap (they may share a scratch
    folder)."""
    waiting = sorted(plan, key=lambda s: (s[0] != 'golden', -seconds.get(s[0], 1e9)))
    running, failed, told = [], [], False
    try:
        while waiting or running:
            for run in [r for r in running if r['process'].poll() is not None or
                        time.perf_counter() - r['started'] > TIMEOUT]:
                if run['process'].poll() is None:
                    end_tree(run['process'])
                running.remove(run)
                if finish(run, seconds):
                    failed.append(run['name'])
            busy = {base(r['name']) for r in running}
            ready = next((s for s in waiting if base(s[0]) not in busy), None)
            if ready and len(running) < jobs and 'golden' not in busy and (ready[0] != 'golden' or not running):
                if free_gb() >= MIN_FREE_GB:
                    waiting.remove(ready)
                    running.append(start(ready[0], ready[1], dict(env, **ready[2])))
                    time.sleep(1.0)         # its memory shows before the next start is judged
                    continue
                if not running and not told:
                    print('waiting: %.1f GB of memory available, %.1f needed' % (free_gb(), MIN_FREE_GB), flush=True)
                    told = True
            time.sleep(0.2)
    finally:
        for run in running:
            end_tree(run['process'])
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tier', choices=('stage', 'merge'), default='stage')
    p.add_argument('--jobs', type=int, default=0)
    p.add_argument('--only', default='')
    p.add_argument('--tools', action='store_true')
    p.add_argument('--engine', type=Path)
    a = p.parse_args(argv)
    a.jobs = a.jobs or default_jobs()
    env = environment(a.engine)
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    if not a.tools:
        env = without_tools(env)
    LOGS.mkdir(parents=True, exist_ok=True)
    plan, started = [], time.perf_counter()
    for suite in suites(a.tier, a.jobs):
        if a.only and a.only not in suite[0] and not fnmatch.fnmatch(suite[0], a.only):
            continue
        reason = left_out(suite[0], a.tools)
        if reason:
            print('SKIP %s: %s' % (suite[0], reason))
        else:
            plan.append(suite)
    seconds = json.loads(SECONDS.read_text(encoding='utf-8')) if SECONDS.exists() else {}
    failed = run_suites(plan, a.jobs, env, seconds)
    SECONDS.parent.mkdir(exist_ok=True)
    SECONDS.write_text(json.dumps(seconds, indent=1, sort_keys=True), encoding='utf-8')
    print('%d suites, %d failed, %d s%s' % (len(plan), len(failed), time.perf_counter() - started,
                                            ': ' + ', '.join(sorted(failed)) if failed else ''))
    return int(bool(failed) or not plan)


if __name__ == '__main__':
    raise SystemExit(main())
