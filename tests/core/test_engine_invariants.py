import math
import pickle
import unittest
from unittest.mock import patch

import numpy as np

import pwlsim as P


class IdealTopologyTests(unittest.TestCase):
    def test_dependent_capacitors_expose_consistency_projection(self):
        circuit = P.Circuit()
        circuit.C('C1', 'x', 0, 1.0)
        circuit.C('C2', 'x', 0, 3.0)
        circuit.R('R', 'x', 0, 1.0)
        topology = P.Simulator(circuit, 1.0).configuration(())
        state, inputs = np.array([2.0, 0.0]), np.array([1.0])
        self.assertEqual(topology.constraint_kinds, ('loop',))
        self.assertEqual(set(topology.constraint_states[0]), {'C1.v', 'C2.v'})
        self.assertGreater(abs(topology.constraint_residual(state, inputs)[0]), 0.0)
        px, pu = topology.state_projection()
        corrected = px @ state + pu @ inputs
        np.testing.assert_allclose(corrected, [0.5, 0.5], atol=2e-15)
        np.testing.assert_allclose(topology.constraint_residual(corrected, inputs), 0.0, atol=2e-15)
        np.testing.assert_allclose(px @ px, px, atol=2e-15)

    def test_singular_topology_is_cached_until_generation_is_cleared(self):
        from pwlsim import config

        circuit = P.Circuit()
        circuit.L('L', 'x', 0, 1.0)
        sim = P.Simulator(circuit, 1.0, reduce=False, backend='python')      # the Python builder is wrapped below
        with patch.object(config, '_build_alg', wraps=config._build_alg) as build:
            messages = []
            for _ in range(2):
                with self.assertRaises(P.SingularConfigError) as error:
                    sim.configuration(())
                messages.append(str(error.exception))
            self.assertEqual(build.call_count, 1)
            self.assertEqual(messages[0], messages[1])
            sim.clear_cache()
            with self.assertRaises(P.SingularConfigError):
                sim.configuration(())
            self.assertEqual(build.call_count, 2)

    def test_clamp_selection_checks_original_storage_state(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                circuit = P.Circuit()
                circuit.V('E', 'source', 0, 2.0)
                circuit.L('L', 'source', 'x', 1.0, i0=-1.0)
                diodes = [('Dp', 'x', 0, 0.0), ('Dn', 0, 'x', 1.0)]
                for diode in reversed(diodes) if reverse else diodes:
                    circuit.D(*diode, 0.0, math.inf)
                result = P.Simulator(circuit, 0.1).transient(0.1)
                self.assertAlmostEqual(result.value('L.i', 'end'), -0.7, places=11)
                self.assertAlmostEqual(result.value('Dn.i', 'end'), 0.7, places=11)

    def test_series_and_parallel_ideal_paths_preserve_inductor_state(self):
        for series in (False, True):
            with self.subTest(series=series):
                circuit = P.Circuit()
                circuit.L('L', 'x', 0, 1.0, i0=0.5)
                if series:
                    nodes = ['0', *[f'n{i}' for i in range(6)], 'x']
                    for i, (anode, cathode) in enumerate(zip(nodes, nodes[1:])):
                        circuit.D(f'D{i}', anode, cathode, 0.0, 0.0, math.inf)
                else:
                    circuit.D('D1', 0, 'x', 0.0, 0.0, math.inf)
                    circuit.D('D2', 0, 'x', 0.0, 0.0, math.inf)
                result = P.Simulator(circuit, 1.0).transient(0.6)
                self.assertAlmostEqual(result.value('L.i', 'end'), 0.5, places=12)
                self.assertAlmostEqual(result.stored_energy(), 0.125, places=12)

    def test_clock_at_release_and_distinct_clock_edges(self):
        circuit = P.Circuit()
        circuit.V('E', 'source', 0, 1.0)
        circuit.SW('Q', 'source', 'x', 0.0, math.inf, 'g')
        circuit.L('L', 'x', 0, 1.0, i0=0.5)
        circuit.D('D', 0, 'x', 1.0, 0.0, math.inf)
        coincident = P.Simulator(circuit, 1.0, {'g': [(0.5, 0.8)]}, reduce=False)
        result = coincident.transient(0.6)
        self.assertAlmostEqual(result.value('L.i', 'end'), 0.1, places=11)
        switch = [event for event in result.events if event['changes']]
        self.assertEqual([event['t'] for event in switch], [0.5])
        self.assertIn(('gate:g', 0, 1), switch[0]['changes'])

        early = P.Simulator(circuit, 1.0, {'g': [(0.4999, 0.8)]}, reduce=False)
        self.assertAlmostEqual(early.transient(0.6).value('L.i', 'end'), 0.1002, places=11)
        late = P.Simulator(circuit, 1.0, {'g': [(0.5001, 0.8)]}, reduce=False)
        with self.assertRaises(P.SingularConfigError):
            late.transient(0.6)


class FactoredMomentTests(unittest.TestCase):
    def test_small_branch_work_charge_and_rms(self):
        drop = 2.0 ** -32
        work = -(drop ** 2) * math.expm1(-4.0) / 4.0
        charge = -drop * math.expm1(-2.0) / 2.0
        checks = [
            lambda r: self.assertAlmostEqual(r.rms('R.i') / math.sqrt(work), 1.0, places=12),
            lambda r: self.assertAlmostEqual(r.energy('R') / work, 1.0, places=12),
            lambda r: self.assertAlmostEqual(r.energy('E') / -charge, 1.0, places=12),
            lambda r: self.assertAlmostEqual(r.integral('R.i') / charge, 1.0, places=12),
            lambda r: self.assertAlmostEqual(r.integral('1 - v(x)') / charge, 1.0, places=12)]
        totals = []
        for backend in ('python', 'cpp'):
            for order in (checks, checks[::-1]):        # the totals do not depend on which query comes first
                circuit = P.Circuit()
                circuit.V('E', 's', 0, 1.0)
                circuit.R('R', 's', 'x', 1.0)
                circuit.C('C', 'x', 0, 0.5, v0=1.0 - drop)
                result = P.Simulator(circuit, 1.0, steps=17, backend=backend).transient(1.0, nsamp=19)
                for check in order:
                    check(result)
                t, q = result.integral_wave('1 - v(x)')
                np.testing.assert_allclose(q / charge, np.expm1(-2.0 * t) / math.expm1(-2.0), atol=1e-12)
                totals.append([[r.integral(k), r.integral_sq(k), r.energy('R')]
                               for r in (result, pickle.loads(pickle.dumps(result))) for k in ('R.i', 'v(x)')])
            np.testing.assert_allclose(totals[-1], totals[-2], rtol=1e-14)

    def test_stiff_leakage_rms_matches_closed_form(self):
        for resistance in (1e4, 1e6, 1e7):
            for bias in (0.0, 0.5):
                with self.subTest(resistance=resistance, bias=bias):
                    circuit = P.Circuit()
                    circuit.V('E', 's', 0, 1.0)
                    circuit.L('La', 's', 'x', 25e-6, i0=bias)
                    circuit.L('Lb', 'x', 0, 25e-6, i0=bias)
                    circuit.R('R', 'x', 0, resistance)
                    duration = 1e-5
                    tau = 25e-6 / (2.0 * resistance)
                    exact = 0.5 * math.sqrt(1.0 + 2.0 * tau / duration * math.expm1(-duration / tau)
                                            - tau / (2.0 * duration) * math.expm1(-2.0 * duration / tau))
                    result = P.Simulator(circuit, duration, steps=64).transient(duration)
                    self.assertAlmostEqual(result.rms('R.v') / exact, 1.0, places=8)

    def test_extrema_on_an_aliased_grid(self):
        circuit = P.Circuit()
        circuit.L('L', 'x', 0, 1.0, i0=1.0)
        circuit.C('C', 'x', 0, 1.0)
        duration = 128.0 * math.pi
        result = P.Simulator(circuit, duration).transient(duration, nsamp=65)
        extreme = result.peak('C.v')
        self.assertAlmostEqual(extreme['min'], -1.0, places=11)
        self.assertAlmostEqual(extreme['max'], 1.0, places=11)


class CircuitConstraintTests(unittest.TestCase):
    def test_invalid_storage_edit_is_atomic(self):
        circuit = P.Circuit()
        circuit.CQ('C', 'x', 0, [(0.0, 0.0), (1.0, 1.0)])
        circuit.L('L1', 'x', 0, 1.0)
        circuit.L('L2', 'y', 0, 1.0)
        circuit.K('K', ['L1', 'L2'], [[1.0, .5], [.5, 1.0]])
        version = circuit.version
        for name, value in (('C', [(0.0, 0.0), (1.0, math.nan)]),
                            ('K', [[1.0]]), ('K', [[1.0, 2.0], [2.0, 1.0]])):
            with self.subTest(name=name, value=value), self.assertRaises(P.PWLError):
                circuit.set(name, value)
        self.assertEqual(circuit.version, version)
        np.testing.assert_array_equal(circuit['C'].val, [[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_array_equal(circuit['K'].val, [[1.0, .5], [.5, 1.0]])

    def test_floating_ac_checks_each_frequency(self):
        circuit = P.Circuit()
        circuit.I('I', 0, 'x', 0.0)
        with self.assertRaisesRegex(P.PWLError, '2 Hz'):
            P.ac_analysis(circuit, [1.0, 2.0], drive={'I': [0.0, 1e-15]})
        circuit.I('J', 'x', 0, 0.0)
        analysis = P.ac_analysis(circuit, [1.0, 2.0], drive={'I': [0.0, 1e-15], 'J': [0.0, 1e-15]})
        np.testing.assert_array_equal(analysis.v('x'), [0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
