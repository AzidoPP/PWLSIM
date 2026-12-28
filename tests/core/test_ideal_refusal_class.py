"""The class of a refused ideal-circuit instant does not depend on the names and order of the circuit.

Random ideal circuits (tests/adversarial/randckt.py generate(seed, ideal=True): ron = 0 switches and diodes) whose
transient reaches an instant that needs an impulsive transition: an ideal switch closes across a charged capacitor
(or a loop of capacitors with different voltages).  A run does not enter a state jump at a gate edge, so the run is
refused.  The instantaneous solver looks for a configuration consistent without a jump, then for one that needs a
jump and has consistent pair verdicts at its projected state, and when neither exists returns the first configuration
that needs a jump (cpp/src/lcp.cpp, search): the refusal is then always SingularConfigError 'requires a state jump',
whatever the pair verdicts at the rounding level of the projected state decide (verdicts at that level differ between
platforms and between a circuit and its relabelling).

usage: python -B -m tests.core.test_ideal_refusal_class"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import warnings  # noqa: E402

from tests.adversarial import soak  # noqa: E402

SEEDS = (13049, 13399, 23356)


def test_refusal_class():
    out = []
    for seed in SEEDS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            outcome = soak.ideal_case(seed)          # asserts the same class for the relabelled circuit
        assert outcome == 'SingularConfigError (jump)', (seed, outcome)
        out.append('%d: %s' % (seed, outcome))
    print('[PASS] refusal class of ideal instants, circuit and relabelled circuit: ' + '; '.join(out))


def main():
    try:
        test_refusal_class()
    except AssertionError as e:
        print('[FAIL] test_refusal_class: %s' % (e,))
        raise SystemExit(1)
    print('ALL IDEAL-REFUSAL TESTS PASSED.')


if __name__ == '__main__':
    main()
