"""Checks of the block exponentials / powers (PWLSIM_BLOCKS=1) against the dense ones.

    python -B -m tests.integration.test_block_dynamics

Random augmented dynamics z' = M z with constant input rows, built as (a) two independent groups, (b) one
lower block-triangular (one-way coupled) group, (c) a coupled bank plus an isolated cell, (d) a dense matrix.
Required: the partition found as constructed, exact zeros where the structure has them, levels and ordered
powers within bars.TOOL_RESOLUTION (tests/support/bars.py) of the dense expm_e / fill (scaled by the largest entry
of each level), the dense path taken (None) for (d); then a switched circuit run with the option off and on: same event sequence.
"""
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
for key in ('PWLX_NATIVE', 'PWLSIM_BLOCKS', 'PWLSIM_CANONICAL_PEAKS', 'PWLSIM_STORAGE'):
    os.environ.pop(key, None)

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from pwlsim import kernels as K  # noqa: E402
from pwlsim.config import fill_chunk_powers  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402

rng = np.random.default_rng(130363)


def stable(n):
    A = rng.normal(size=(n, n)) / np.sqrt(n)
    return A - (np.abs(np.linalg.eigvals(A)).max() + 0.5) * np.eye(n)


def augmented(blocks, inputs=2, lower=None):
    n = sum(blocks)
    M = np.zeros((n + inputs, n + inputs))
    at = 0
    for b in blocks:
        M[at:at + b, at:at + b] = stable(b)
        M[at:at + b, n:] = rng.normal(size=(b, inputs))
        at += b
    if lower is not None:                     # one-way coupling: block 1 driven by block 0
        b0, b1 = blocks[0], blocks[1]
        M[b0:b0 + b1, :b0] = lower * rng.normal(size=(b1, b0))
    return M


def compare(M, h=0.05, L=20, width=8):
    dense = K.expm_e(M, h, levels=L)
    blocks = K.block_levels(M, h, L, K.expm_e)
    scale = np.abs(dense).reshape(L + 1, -1).max(axis=1)[:, None, None]
    lev = float(np.max(np.abs(blocks - dense) / scale))
    zero = dense == 0.0
    P_d = np.empty((width,) + M.shape)
    P_d[0] = dense[0]
    fill_chunk_powers(P_d, dense[0], 1)
    P_b = np.empty((width,) + M.shape)
    P_b[0] = blocks[0]
    K.block_powers(P_b, blocks[0], 1, M, fill_chunk_powers)
    pw = float(np.max(np.abs(P_b - P_d)) / np.abs(P_d).max())
    return lev, pw, bool(np.all(blocks[zero] == 0.0))


def main():
    checks = 0
    # block vs dense kernels, two computations: bars.TOOL_RESOLUTION of each level's / the table's largest entry
    # (tests/support/bars.py)
    bar = bars.TOOL_RESOLUTION
    M = augmented([5, 7])
    groups = K.block_partition(M)
    assert groups is not None and len(groups) == 2, groups   # a cut may split off the input columns
    lev, pw, zeros = compare(M)
    assert lev < bar and pw < bar and zeros, (lev, pw)
    print(f'independent groups: levels {lev:.2e}, powers {pw:.2e}')
    checks += 3
    M = augmented([6, 6], lower=0.7)
    groups = K.block_partition(M)
    assert groups is not None and len(groups) == 1 and groups[0][2] > 0, groups
    lev, pw, zeros = compare(M)
    assert lev < bar and pw < bar and zeros, (lev, pw)
    print(f'triangular group: levels {lev:.2e}, powers {pw:.2e}')
    checks += 3
    M = augmented([12, 1])
    groups = K.block_partition(M)
    assert groups is not None and len(groups) == 2
    lev, pw, zeros = compare(M)
    assert lev < bar and pw < bar and zeros, (lev, pw)
    print(f'bank + isolated cell: levels {lev:.2e}, powers {pw:.2e}')
    checks += 3
    M = augmented([20])                       # inputs < 15 % of the columns: no triangular split, dense
    assert K.block_partition(M) is None
    # no partition: block_levels returns the dense call itself (same operations), exact equality shows that path
    assert np.array_equal(K.block_levels(M, 0.05, 20, K.expm_e), K.expm_e(M, 0.05, levels=20))
    checks += 2
    runs = {}
    for flag in ('0', '1'):
        os.environ['PWLSIM_BLOCKS'] = flag
        circuit, gates, t, _ = greinacher(stages=2)
        sim = P.Simulator(circuit, t, gates, steps=80)
        res = sim.transient(4 * t, nsamp=40)
        runs[flag] = ([(e.get('triggered'), e.get('key')) for e in res.events], res.x1)
        os.environ.pop('PWLSIM_BLOCKS', None)
    assert runs['0'][0] == runs['1'][0], 'event sequence'
    dev = float(np.max(np.abs(runs['0'][1] - runs['1'][1])) / max(np.abs(runs['0'][1]).max(), 1.0))
    print(f'greinacher 2 stages: events identical, end state deviation {dev:.2e}')
    checks += 1
    print(f'PASS block dynamics: {checks} checks')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
