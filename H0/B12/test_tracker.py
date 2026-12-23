import json
import unittest

import numpy as np

from guard import validate,compare
from sequence import make
from software import replay
from tracker import ROOT,Tracker,Session


class Tests(unittest.TestCase):
    def test_streaming(self):
        graph,events,_ = make(2110000,1,14,96,True)
        for seed in (66001,67001):
            model = Tracker(seed)
            batch = model.forward(graph,events)[0]
            session = Session(graph[0],seed)
            for index,step in enumerate(events[0]):
                node,category = np.argwhere(step)[0]
                online = session.observe(node,('edit','pass','fail','unknown')[category])
                np.testing.assert_allclose(batch[index],online,atol=2e-5)

    def test_long_dependency(self):
        graph = np.eye(14,k=-1,dtype=np.float32)
        session = Session(graph,67001)
        self.assertGreater(session.observe(13,'pass')[13],.5)
        self.assertLess(session.observe(0,'edit')[13],.5)
        session.observe(13,'pass')
        self.assertLess(session.observe(13,'unknown')[13],.5)
        with self.assertRaises(IndexError):
            session.observe(-1,'pass')

    def test_guard(self):
        suite = ['first','other']
        self.assertEqual(validate(['other'],suite,lambda test:True),(True,['other','first']))
        self.assertEqual(validate(['other'],suite,lambda test:None),(False,['other']))
        with self.assertRaises(ValueError):
            validate([],[],lambda test:True)
        with self.assertRaises(ValueError):
            validate(['foreign'],suite,lambda test:True)

    def test_replay(self):
        report = json.loads((ROOT/'software.json').read_text())
        for variant in ('observed','partial'):
            results = replay(report['clean'],report['versions'],variant=='partial')
            self.assertEqual(report[variant]['results'],results['results'])
        self.assertEqual(json.loads((ROOT/'guard.json').read_text()),compare(report))


if __name__=='__main__':
    unittest.main()
