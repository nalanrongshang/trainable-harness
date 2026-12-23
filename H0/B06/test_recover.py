import unittest
from recover import recover, Controller


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.controller = Controller()

    def test_no_replay_by_default(self):
        for response, expected in [('match', 'confirmed'), ('absent', 'deferred'), ('conflict', 'conflict')]:
            result = recover(self.controller, 'db', lambda: response, self.fail, read_cost=3, write_cost=4)
            self.assertEqual(result['status'], expected)
            self.assertEqual(result['calls'], ['inspect'])

    def test_timeout(self):
        def lost():
            raise TimeoutError
        result = recover(self.controller, 'db', lost, self.fail, read_cost=1, write_cost=4)
        self.assertEqual(result['status'], 'deferred')
        self.assertFalse(self.controller.memory)

    def test_conflict(self):
        result = recover(self.controller, 'db', self.fail, lambda: 'conflict', read_cost=5,
                         write_cost=4, replay_safe=True)
        self.assertEqual(result['status'], 'conflict')
        self.assertFalse(self.controller.memory)

    def test_tools(self):
        initial = self.controller.predict('db')
        self.controller.observe('file', True)
        self.assertEqual(initial, self.controller.predict('db'))
        self.assertNotEqual(initial, self.controller.predict('file'))

    def test_recovery(self):
        result = recover(self.controller, 'db', lambda: 'absent', lambda: 'created', read_cost=1,
                         write_cost=4, replay_safe=True)
        self.assertEqual(result['status'], 'confirmed')
        self.assertEqual(result['cost'], 5)


if __name__ == '__main__':
    unittest.main()
