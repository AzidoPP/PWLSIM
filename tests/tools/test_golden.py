"""tools/golden.py detects and names a dropped trigger, a swapped pair of events and a value changed by 1e-5 of its
scale, reports a change of 1e-9 without judging it, and does not see the order of the changes inside one instant.
Every change is made in a copy of the record of two small cases."""
import copy
import unittest

from tools import golden


class GoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.triggers = golden.run_case('instant/triggers', 'python')[2]['entries']
        cls.coincident = golden.run_case('instant/coincident_events', 'python')[2]['entries']

    def changed(self, entries, change):
        """(judged differences, (largest deviation, where)) after change(outcome or entry of the first call)"""
        other = copy.deepcopy(entries)
        change(other[0])
        bad, worst, _ = golden.compare_case(entries, other)
        return bad, worst

    def test_unchanged(self):
        again = golden.run_case('instant/triggers', 'python')[2]['entries']
        self.assertEqual(golden.compare_case(self.triggers, again), ([], (0.0, '-'), []))

    def test_dropped_trigger(self):
        events = self.triggers[0]['outcome']['events']
        k, name = next((k, e[2][0][-1]) for k, e in enumerate(events) if e[2])

        def drop(entry):
            entry['outcome']['events'][k][2] = entry['outcome']['events'][k][2][1:]
        bad, _ = self.changed(self.triggers, drop)
        self.assertEqual(len(bad), 1)
        self.assertIn('events[%d]' % k, bad[0])
        self.assertIn(name, bad[0])

    def test_swapped_events(self):
        events = self.triggers[0]['outcome']['events']
        k = next(k for k in range(len(events) - 1) if events[k] != events[k + 1])

        def swap(entry):
            e = entry['outcome']['events']
            e[k], e[k + 1] = e[k + 1], e[k]
        bad, _ = self.changed(self.triggers, swap)
        self.assertEqual(len(bad), 1)
        self.assertIn('events[%d]' % k, bad[0])

    def test_changed_values(self):
        for key in ('end', 'avg', 'times'):
            for size, judged in ((1e-5, True), (1e-9, False)):
                def change(entry):
                    if key == 'times':
                        entry['times'][-1] += size
                    else:
                        value, scale = entry['values'][key]
                        value[0] += size * scale[0]
                bad, (worst, where) = self.changed(self.triggers, change)
                self.assertAlmostEqual(worst / size, 1.0, places=5)
                self.assertIn(key, where)
                self.assertEqual(len(bad), int(judged), bad)
                self.assertTrue(all(key in line for line in bad))

    def test_backend_and_work(self):
        def fallback(entry):
            entry['outcome']['backend'] = ['python', 'reason']
        self.assertIn('reason', self.changed(self.triggers, fallback)[0][0])
        other = copy.deepcopy(self.triggers)
        other[0]['work']['n_events'] += 1
        bad, _, work = golden.compare_case(self.triggers, other)
        self.assertEqual(bad, [])
        self.assertIn('n_events', work[0])

    def test_order_inside_an_instant(self):
        """the changes of an instant are recorded sorted: the engine's listing order is no outcome"""
        import pwlsim as P
        from tests.support import outcomes
        c = P.Circuit()
        for k in range(2):
            c.I('I%d' % k, '0', 'a%d' % k, 1e-3)
            c.C('C%d' % k, 'a%d' % k, '0', 1e-6)
            c.D('D%d' % k, 'a%d' % k, '0', 0.7, 1.0, 1e6)
        result = P.Simulator(c, 1e-3, {}, backend='python').transient(1e-3, nsamp=4)
        both = next(e for e in result.events if len(e['changes']) == 2)
        before = outcomes.outcome(result)
        both['changes'].reverse()
        both['triggered'].reverse()
        self.assertIsNone(outcomes.first_difference(before, outcomes.outcome(result)))
        self.assertTrue(any(len(e[1]) == 2 for e in self.coincident[0]['outcome']['events']))


if __name__ == '__main__':
    unittest.main()
