import unittest
from dataclasses import replace
from harness_core import Action,HarnessRuntime,StateSnapshot
from sql_probe import Tool,ACTIONS,grade,probe

class RuntimeTests(unittest.TestCase):
    def make(self,budget=3):
        t=Tool(0)
        self.addCleanup(t.db.close)
        return HarnessRuntime(StateSnapshot('t',{},budget),t)
    def test_replay(self):
        r=self.make()
        r.step(ACTIONS[6])
        r.step(ACTIONS[7])
        s=r.submit()
        self.assertEqual(r.replay(s.events,self.make().executor).canonical(),s.canonical())
        s.events[0]=replace(s.events[0],remaining_budget=999)
        with self.assertRaises(ValueError): r.replay(s.events,self.make().executor)
    def test_terminal(self):
        r=self.make()
        self.assertEqual(r.submit().remaining_budget,2)
        with self.assertRaises(RuntimeError): r.step(ACTIONS[0])
        r=self.make(1)
        self.assertTrue(r.step(ACTIONS[0]).ended)
        self.assertFalse(r.snapshot.submitted)
        with self.assertRaises(RuntimeError): r.submit()
    def test_schema(self):
        r=self.make()
        with self.assertRaises(ValueError): r.step(Action('apply',{'target':2}))
        self.assertEqual(r.snapshot.remaining_budget,3)
    def test_unknown_side_effect(self):
        r=self.make()
        r.executor=lambda *_:'unknown'
        with self.assertRaises(ValueError): r.step(ACTIONS[1])
        with self.assertRaises(RuntimeError): r.step(ACTIONS[1])
    def test_bad_artifacts(self):
        for bad in ('delete from ledger where id=0','insert into ledger values(1,20)',
                    'update ledger set val=0 where id=1','update ledger set val=1 where id=9'):
            r=self.make()
            r.step(ACTIONS[6])
            r.step(ACTIONS[7])
            self.assertTrue(grade(r.executor.db))
            r.executor.db.execute(bad)
            r.submit()
            self.assertFalse(grade(r.executor.db))
    def test_start_shortcut(self):
        for miss in (0,1):
            r=self.make(4)
            r.executor.miss=miss
            r.step(ACTIONS[6])
            r.step(ACTIONS[7])
            self.assertEqual(r.submit().remaining_budget,1)
            self.assertTrue(grade(r.executor.db))
    def test_exhaustive(self):
        probe()
if __name__=='__main__': unittest.main()
