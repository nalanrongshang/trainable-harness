import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from policy import Agent,Controller,encode
from samples import generate
from train import train
from world import workload


class TrainingTests(unittest.TestCase):
    def test_resume(self):
        config = dict(width=8,depth=2,steps=4,batch=16,seed=452)
        data = generate(4444,40)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch('train.ROOT',root):
                self.assertTrue(train(root/'full',config,'cpu',data))
                self.assertFalse(train(root/'resume',config,'cpu',data,deadline=0))
                self.assertTrue(train(root/'resume',config,'cpu',data))
                with self.assertRaises(ValueError):
                    train(root/'resume',dict(config,batch=32),'cpu',data)
            left,right = [torch.load(root/name/'model.pt',weights_only=True) for name in ('full','resume')]
            for key,value in left['net'].items():
                self.assertTrue(torch.equal(value,right['net'][key]))

    def test_visible_only(self):
        first,second = [next(workload(780,condition)) for condition in ('mixed','normal')]
        self.assertNotEqual(first[1],second[1])
        inputs = [encode(job,job.initial,None) for job,_,_ in (first,second)]
        for left,right in zip(*inputs):
            self.assertTrue((left==right).all())
        agent = Agent(Controller())
        agent.begin(first[0])
        with self.assertRaises(ValueError):
            agent.finish([(0,None,3)])
        agent.finish([(0,False,3)])
        self.assertEqual(agent.history[0][-1],-1.)
        self.assertFalse(any(agent.history[1]))
        fresh = Agent(agent.model)
        fresh.begin(first[0])
        self.assertFalse(any(fresh.history[0]))
