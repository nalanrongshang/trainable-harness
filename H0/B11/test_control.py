import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

from control import Task, Tool, execute, weights, score, features
from files import run_files
from problems import FILES, problem, receipt


def exhaustive(task):
    @lru_cache(None)
    def visit(state):
        if state.ready & task.goal:
            return 1.
        best = 0.
        for index,tool in enumerate(task.tools):
            if state.ready & tool.output or tool.needs & ~state.ready:
                continue
            if state.pending >> index & 1:
                price,lost = tool.check,0.
            elif state.used >> index & 1:
                continue
            else:
                price,lost = tool.cost,tool.loss
            if state.left < price:
                continue
            success = visit(task.advance(state,index,True))
            failure = visit(task.advance(state,index,False))
            total = (1-lost)*(tool.chance*success+(1-tool.chance)*failure)
            if lost:
                total += lost*visit(task.advance(state,index,None))
            best = max(best,total)
        return best
    result = visit(task.start)
    visit.cache_clear()
    return result


class Tests(unittest.TestCase):
    def setUp(self):
        self.task = Task([Tool(1,2,2,1,.85,.3),Tool(2,4,1,2,.9,.4)],4,4)

    def test_unknown_and_no_replay(self):
        pending = self.task.advance(self.task.start,0,None)
        self.assertEqual(self.task.options(pending)[0],[0])
        self.assertEqual(pending.ready,1)
        with self.assertRaises(ValueError):
            self.task.advance(pending,1,True)
        with self.assertRaises(ValueError):
            self.task.advance(pending,0,None)
        failed = self.task.advance(pending,0,False)
        self.assertFalse(self.task.options(failed)[0])
        with self.assertRaises(ValueError):
            self.task.advance(failed,0,True)

    def test_budget(self):
        task = Task(self.task.tools,4,3)
        row = execute(task,lambda index,check:None)
        self.assertFalse(row['success'])
        self.assertEqual(row['spent'],2)
        with self.assertRaises(ValueError):
            task.advance(task.start,0,'unknown')

    def test_solver(self):
        for seed in range(1830000,1830012):
            task,_ = problem(seed,'normal','small')
            solve = task.planner()
            self.assertAlmostEqual(solve(task.start)[0],exhaustive(task),places=9)
            solve.cache_clear()

    def test_causality(self):
        task,hidden = problem(1830500,'normal','small')
        other = [(not success,lost) for success,lost in hidden]
        decisions = []
        for table in (hidden,other):
            row = execute(task,lambda index,checking:receipt(table,index,checking))
            decisions.append(row['events'][0][:2])
        self.assertEqual(decisions[0],decisions[1])

    def test_dual_inputs(self):
        task = Task([Tool(needs,target,1,1,.9,.3) for needs,target in FILES[0]],16,10)
        hidden = [(True,True)]*len(task.tools)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'verified.zip'
            row = run_files(task,hidden,'65001',1,path)
            self.assertTrue(row['success'])
            self.assertTrue(path.exists())
            self.assertTrue(any(event[1] for event in row['events']))
            with self.assertRaises(FileExistsError):
                run_files(task,hidden,'65001',1,path)

    def test_unverified_goal(self):
        task = Task([Tool(1,2,1,2,.9,.4)],2,2)
        row = execute(task,lambda index,checking:None)
        self.assertFalse(row['success'])
        self.assertEqual(row['events'],[(0,False,None,1)])

    def test_order(self):
        task = Task([Tool(1,2,2,1,.9,.3),Tool(1,2,1,1,.8,.1)],2,4)
        reverse = Task(task.tools[::-1],2,4)
        def values(job):
            actions,plans = job.options(job.start)
            return [score(weights('65001'),features(job,job.start,index,plans)) for index in actions]
        for first,second in zip(values(task),values(reverse)[::-1]):
            self.assertAlmostEqual(first,second,places=8)


if __name__=='__main__':
    unittest.main()
