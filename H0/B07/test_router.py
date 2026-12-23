import tempfile
import unittest
from pathlib import Path

from demo import run, read, sample, scenario
from router import Tool, Task, Model, execute


class RoutingTest(unittest.TestCase):
    def test_fallback(self):
        task = Task([Tool(0, 1, 1, .5), Tool(0, 1, 1, .8)], 2)
        self.assertAlmostEqual(task.oracle(task.initial)[0], .9)
        result = execute(task, Model(), lambda index: index == 1)
        self.assertTrue(result['success'])
        self.assertLessEqual(result['spent'], 2)

    def test_budget(self):
        task = Task([Tool(0, 1, 2, .9), Tool(1, 2, 1, .5)], 2)
        result = execute(task, Model(), self.fail)
        self.assertFalse(result['success'])
        self.assertEqual(result['spent'], 0)

    def test_ambiguous(self):
        task = Task([Tool(0, 1, 1, .6)], 1)
        with self.assertRaises(ValueError):
            execute(task, Model(), lambda index: None)

    def test_failed_converter(self):
        task, _ = scenario(920001)
        model = Model()
        first = task.choose(task.initial, model)
        outcomes = [index != first for index in range(len(task.tools))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'result.zip'
            result = run(task, model, outcomes, sample(42), path)
            self.assertFalse(result['trace'][0][1])
            self.assertTrue(result['success'])
            self.assertEqual(read(path), sample(42))
            with self.assertRaises(FileExistsError):
                run(task, model, outcomes, sample(9), path)
            self.assertEqual(read(path), sample(42))


if __name__ == '__main__':
    unittest.main()
