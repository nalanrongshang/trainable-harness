import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from demo import read, run
from gate import Gate,solver
from routes import candidates,routes
from world import Edge,Job,STOP_UNREACHABLE,execute,workload


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.job = Job([Edge(1,2,1,.9),Edge(1,4,1,.7),Edge(6,8,1,.9),Edge(1,2,1,.8)],8,4)

    def test_dependency_and_failure(self):
        job = self.job
        self.assertEqual(job.actions(job.initial),(0,1,3))
        state = job.advance(job.initial,0,False)
        self.assertEqual(job.actions(state),(1,3))
        state = job.advance(state,1,True)
        self.assertEqual(job.actions(state),(3,))
        state = job.advance(state,3,True)
        self.assertEqual(job.actions(state),(2,))
        self.assertFalse(job.actions((*state[:2],0)))

    def test_unknown_action_and_receipt(self):
        for action in (2,STOP_UNREACHABLE):
            with self.assertRaises(ValueError):
                execute(self.job,lambda *_:action,lambda _:True)
        with self.assertRaises(ValueError):
            execute(self.job,lambda *_:0,lambda _:None)

    def test_pruning_value(self):
        for seed in range(1610100,1610228):
            job,truth,outcomes = next(workload(seed,'mixed',large=True))
            original,pruned = job.planner(truth),solver(job,truth)
            state = job.initial
            while allowed := job.actions(state):
                self.assertAlmostEqual(original(state)[0],pruned(state)[0],places=10)
                plans = routes(job,state,truth)
                self.assertTrue(set(candidates(allowed,plans)).issubset(job.feasible(state,allowed)))
                index = allowed[0]
                state = job.advance(state,index,outcomes[index])
            original.cache_clear()
            pruned.cache_clear()

    def test_no_future_or_cross_batch(self):
        first = Gate('64001')
        second = Gate('64001')
        for router in (first,second):
            router.begin(self.job)
        initial = self.job.initial
        actions = self.job.actions(initial)
        choice = first.choose(initial,actions)
        self.assertEqual(choice,second.choose(initial,actions))
        first.finish([(choice,False,3)])
        first.begin(self.job)
        self.assertLess(first.rates[choice],second.rates[choice])
        self.assertEqual(second.rates[choice],self.job.edges[choice].prior)
        with self.assertRaises(ValueError):
            first.begin(Job([Edge(1,2,1,.9)],2,1))

    def test_unreachable(self):
        job = Job(self.job.edges,8,2)
        router = Gate('64001')
        router.begin(job)
        result = execute(job,router.choose,lambda _:self.fail('Unexpected call'))
        self.assertEqual(result,dict(success=False,spent=0,events=[]))

    def test_data_and_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            source = path/'duplicate.json'
            source.write_text('{"A":1,"A":2}')
            with self.assertRaises(ValueError):
                read(source)
            inputs = ({'甲':3,'B':4},{'B':150,'甲':21})
            with self.assertRaises(ValueError):
                run((inputs[0],{'B':1}),path,'always',False)
            trace = run(inputs,path,'64001',True)
            self.assertFalse(trace['events'][0]['verified'])
            self.assertTrue(trace['success'])
            with zipfile.ZipFile(path/'bundle.zip') as bundle:
                self.assertEqual(json.loads(bundle.read('totals.json')),{'甲':63,'B':600})
            with self.assertRaises(FileExistsError):
                run(inputs,path,'always',False)


if __name__ == '__main__':
    unittest.main()
