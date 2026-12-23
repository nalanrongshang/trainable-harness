import unittest

from bench import Model, controller, measure, route, stream
from calibrate import Estimator


class Checks(unittest.TestCase):
    def test_rolling_history(self):
        policy = Estimator()
        for number in range(32):
            policy.observe((number%2, 2), .8, bool(number%2))
        values = policy.features((0,2), .8)
        self.assertEqual(len(values), 37)
        self.assertAlmostEqual(values[1], 16/(20**.5))
        self.assertAlmostEqual(values[19], 8/(12**.5))
        self.assertAlmostEqual(values[25], 8/(12**.5))
        self.assertAlmostEqual(values[31], 0.)

    def test_uncertain(self):
        policy = Estimator()
        tools, budget, _, _ = next(stream(1019001, 'local_drop'))
        with self.assertRaises(ValueError):
            route(policy, Model(), tools, budget, lambda index: None)
        self.assertFalse(policy.records)

    def test_matched_prefix(self):
        baseline = list(stream(1019001, 'accurate'))
        for condition in ('local_drop', 'local_flip','switch'):
            varied = list(stream(1019001, condition))
            self.assertEqual(baseline[:12], varied[:12])
            if condition != 'switch':
                for original, changed in zip(baseline, varied):
                    for index, tool in enumerate(original[0]):
                        if tool.target != 2:
                            self.assertEqual(original[2][index], changed[2][index])

    def test_artifacts(self):
        first = measure(1020071, 'local_drop', controller('59001'), Model())
        second = measure(1020071, 'local_drop', controller('59001'), Model(), True)
        self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()
