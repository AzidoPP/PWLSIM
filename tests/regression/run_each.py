# -*- coding: utf-8 -*-
"""Run every test_* function of a test module in source order, catching an exception per function (reported as a
failed check) so one engine error does not hide the later checks.
usage: python -B -m tests.regression.run_each tests.regression.<module>"""
import importlib
import inspect
import sys
import time
import traceback

from tests.support import util as U

name = sys.argv[1][:-3] if sys.argv[1].endswith('.py') else sys.argv[1]
m = importlib.import_module(name)
fns = sorted([f for n, f in inspect.getmembers(m, inspect.isfunction) if n.startswith('test_') and f.__module__ == name],
             key=lambda f: f.__code__.co_firstlineno)
# keep the call order of the script's main block where it differs from the source order
src = open(m.__file__, encoding='utf-8').read()
main_part = src[src.rfind("__main__"):] if "__main__" in src else src
order = {f.__name__: main_part.find(f.__name__ + '(') for f in fns}
fns = [f for f in fns if order[f.__name__] >= 0] or fns
fns.sort(key=lambda f: order[f.__name__])
t0 = time.perf_counter()
for f in fns:
    try:
        f()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        U.RESULTS.append((f.__name__ + ' raised ' + type(e).__name__ + ': ' + str(e)[:150], None, None, None, False))
print('  total %.1f s' % (time.perf_counter() - t0))
sys.exit(0 if U.summary() else 1)
