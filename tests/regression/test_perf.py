# -*- coding: utf-8 -*-
"""Performance of pwlsim (FB LCC with T-model transformer, Coss on 4 switches, FB rectifier with Cj, voltage-sink
output; multipliers; small normalized circuits): prints the wall times and work per solve as information.  Wall time
on an unknown machine is not judged; the work of these solves is gated by the benchmark set (tools/bench.py gate:
lcc_steady, lcc_frequency_ladder, multiplier_steady).  Checked: the steady state of a slow output stage simulates less
than one output time constant (a solve that waits for the transient would need many)."""
import time
import platform
import subprocess
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P


def cpu_name():
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor).Name'], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0


def row(name, sim, res, dt, extra=''):
    info = res.info if hasattr(res, 'info') else {}
    print('  %-46s %3d st %3d cfg %4s ev/T %3s it %7.3f s  (Newton %.3f, record+result %.3f) %s'
          % (name, sim.net.n, sim.configuration_count(), info.get('events_per_period', '-'),
             info.get('iterations', '-'), dt, info.get('cpu_s', float('nan')),
             dt - info.get('cpu_s', 0.0), extra))


def bench_lcc():
    print('== FB LCC, T-model transformer, 4 x Coss, FB rectifier with Cj (spec target)')
    ckt, gates, T, q = CC.lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=200)
    res, dt = timed(sim.steady_state)
    row('cold start (zero state, config builds)', sim, res, dt)
    ckt.set('Vin', 44.0)
    res2, dt2 = timed(sim.steady_state, x0=res.x0, key0=res.key_start)
    row('warm: new V_in, continuation, cached configs', sim, res2, dt2)
    ckt.set('Vin', 48.0)
    # frequency sweep with continuation (h fixed -> exponentials stay cached)
    fs = np.linspace(95e3, 115e3, 12)
    x, k = res.x0, res.key_start
    ts = []
    po = []
    for f in fs:
        T = 1.0 / f
        sim.set_timing(T, P.fullbridge(T, dead=q['dead']))
        r, d = timed(sim.steady_state, x0=x, key0=k)
        x, k = r.x0, r.key_start
        ts.append(d)
        po.append(r.power('Vo'))
    print('  frequency sweep 95..115 kHz, 12 points: %.3f s/point (max %.3f), configs cached: %d,'
          ' P_out %.1f..%.1f W' % (np.mean(ts), np.max(ts), sim.configuration_count(), min(po), max(po)))
    # raw period cost
    sim.set_timing(1 / q['f'], P.fullbridge(1 / q['f'], dead=q['dead']))
    n = 20
    t0 = time.perf_counter()
    for i in range(n):
        sim.period_map(res.x0, res.key_start, jac=False)
    tp = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for i in range(n):
        sim.period_map(res.x0, res.key_start, jac=True)
    tj = (time.perf_counter() - t0) / n
    print('  one period: %.2f ms without, %.2f ms with exact monodromy; ngspice (same circuit,'
          ' gear, reltol 1e-6): ~25 ms per period from the PSS (test_spice)' % (tp * 1e3, tj * 1e3))
    print('  configuration build: %d algebraic (%.2f ms each), %d exponential sets (%.2f ms each)'
          % (sim.stats['n_alg'], 1e3 * sim.stats['t_alg'] / max(sim.stats['n_alg'], 1),
             sim.stats['n_dyn'], 1e3 * sim.stats['t_dyn'] / max(sim.stats['n_dyn'], 1)))
    # slow output capacitor
    ckt, gates, T, q = CC.lcc_fb(output='rc', Co=1e-6, Rload=13e3)
    sim = P.Simulator(ckt, T, gates, steps=200)
    res, dt = timed(sim.steady_state)
    row('RC output, Co = 1 uF (tau = 13 ms = 1300 T)', sim, res, dt)
    # work, not wall time: the simulated time of the whole solve (periods, Newton, classification probes) against the
    # output time constant Co Rload, which a transient settling to the solve tolerance would have to exceed many times
    tau = 1e-6 * 13e3
    U.check_true('slow output state converges without transient waiting (simulated time < Co Rload)',
                 sim.stats['t_simulated'] < tau, '%.1f periods simulated, Co Rload = %.0f periods'
                 % (sim.stats['t_simulated'] / T, tau / T))


def bench_mult():
    print('== Cockcroft-Walton multipliers (square-wave drive), cold start from zero')
    for st in (1, 2, 3, 4, 5):
        ckt, gates, T, q = CC.greinacher(stages=st)
        sim = P.Simulator(ckt, T, gates, steps=200)
        res, dt = timed(sim.steady_state)
        row('%d stage(s)' % st, sim, res, dt, 'PTC steps %d, V_o %.0f V'
            % (res.info['ptc_steps'], res.avg('v(d%d)' % st)))


def bench_small():
    print('== small normalized circuits (test_resonant)')
    import math
    from .test_resonant import src_circuit, prc_circuit
    for (nm, ckt, F) in (('SRC F=1.2 M=0.5', src_circuit(0.5), 1.2),
                         ('PRC F=0.8 J=1.2', prc_circuit(1.2), 0.8)):
        T = 2 * math.pi / F
        sim = P.Simulator(ckt, T, P.fullbridge(T), steps=200)
        res, dt = timed(sim.steady_state)
        row(nm, sim, res, dt)


if __name__ == '__main__':
    print('machine: %s; Python %s, numpy %s' % (cpu_name(), platform.python_version(), np.__version__))
    bench_lcc()
    bench_mult()
    bench_small()
    assert U.summary()
