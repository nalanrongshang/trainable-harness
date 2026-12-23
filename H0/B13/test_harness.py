import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bundle import build
from cases import scenario,environment
from demo import inputs
from harness import Job,Tool,Need,Action,run


class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.job = Job([Tool('input',1,2,2,1.),Tool('build',1,4,4,1.,.9)],4,7)

    def test_exact_probe(self):
        solve = self.job.planner()
        value,options = solve(self.job.start)
        self.assertAlmostEqual(value,1.)
        self.assertAlmostEqual(options[Action(1,False)],.1)
        self.assertAlmostEqual(options[Action(1,True)],1.)
        solve.cache_clear()

    def test_missing_then_retry(self):
        task = Job(self.job.tools,4,10)
        hidden = [(0,True),(2,True)]
        row = run(task,environment(hidden),'direct')
        self.assertTrue(row['success'])
        self.assertEqual([event[0] for event in row['events']],['build','input','build'])
        self.assertEqual(row['spent'],10)

    def test_unknown(self):
        row = run(self.job,lambda *_:None,'direct')
        self.assertEqual(row['reason'],'unknown')
        self.assertFalse(row['success'])
        self.assertEqual(len(row['events']),1)

    def test_changed(self):
        clock = [1]
        def invoke(*args):
            clock[0] += 1
            return True
        row = run(self.job,invoke,'direct',lambda:clock[0])
        self.assertEqual(row['reason'],'changed')
        self.assertFalse(row['success'])

    def test_bad_receipt(self):
        for invalid in (Need(4),Need(1),Need(0),'unknown',1):
            with self.assertRaises(ValueError):
                run(self.job,lambda *_:invalid,'direct')

    def test_causal_first_choice(self):
        actions = []
        for outcome in (True,False):
            def invoke(index,query,ready):
                actions.append((index,query))
                return Need(0) if query else outcome
            run(self.job,invoke)
            if outcome:
                first = actions[0]
                actions.clear()
        self.assertEqual(first,actions[0])

    def test_never_exceeds_budget(self):
        for seed in range(2600000,2600064):
            task,hidden = scenario(seed,large=True)
            for mode in ('68001','69001','conservative'):
                result = run(task,environment(hidden),mode)
                self.assertLessEqual(result['spent'],task.start.left)
                self.assertTrue(all(event[3]>=0 for event in result['events']))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = inputs(root)
            output = root/'app.pyz'
            result = build(files,output,1)
            self.assertFalse(result['success'])
            self.assertFalse(output.exists())
            output.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                build(files,output)
            self.assertEqual(output.read_bytes(),b'keep')

    def test_changed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = inputs(root)
            output = root/'app.pyz'
            from bundle import archive_bytes
            def changed(records):
                paths[-1].write_text('print(1)',encoding='utf8')
                return archive_bytes(records)
            with patch('bundle.archive_bytes',changed):
                with self.assertRaises(RuntimeError):
                    build(paths,output)
            self.assertFalse(output.exists())

    def test_never_runs_user_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'entry.py'
            path.write_text('raise RuntimeError("should not be executed")',encoding='utf8')
            self.assertTrue(build([path],root/'result.pyz')['success'])
            path.write_text('import external_unavailable_module',encoding='utf8')
            with self.assertRaises(ValueError):
                build([path],root/'bad.pyz')
            self.assertFalse((root/'bad.pyz').exists())


if __name__=='__main__':
    unittest.main()
