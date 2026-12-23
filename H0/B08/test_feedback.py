import unittest

from feedback import Feedback, Model, Tool, route
from trials import batch


class FeedbackTest(unittest.TestCase):
    def test_unobserved_never_updated(self):
        policy = Feedback()
        tools = [Tool(0, 1, 1, .8), Tool(1, 2, 1, .8)]
        snapshot = [policy.predict((item.source, item.target), item.probability) for item in tools]
        result = route(policy, Model(), tools, 2, lambda index: False)
        self.assertEqual(result['estimates'], snapshot)
        self.assertEqual(policy.records, {(0, 1): (0, 1)})
        self.assertFalse(result['success'])

    def test_reject_ambiguous(self):
        policy = Feedback()
        with self.assertRaises(ValueError):
            route(policy, Model(), [Tool(0, 1, 1, .5)], 1, lambda index: None)
        self.assertEqual(policy.records, {})

    def test_new_batch_clears_feedback(self):
        policy = Feedback()
        key = (0, 1)
        prior = policy.predict(key, .83)
        for _ in range(5):
            policy.observe(key, .83, False)
        self.assertNotEqual(policy.predict(key, .83), prior)
        self.assertEqual(Feedback().predict(key, .83), prior)

    def test_trace_matches_disk(self):
        simulated = batch(991002, 'switch', Feedback(), Model())
        actual = batch(991002, 'switch', Feedback(), Model(), True)
        self.assertEqual(simulated, actual)


if __name__ == '__main__':
    unittest.main()
