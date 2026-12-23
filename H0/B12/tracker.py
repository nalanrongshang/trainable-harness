"""NumPy inference, one public event at a time or batched for evaluation."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


class Tracker:
    def __init__(self, seed=66001):
        saved = json.loads((ROOT/'models'/f'{seed}.json').read_text())
        self.net = {name:np.asarray(value,dtype=np.float32) for name,value in saved['net'].items()}

    def linear(self, name, data):
        return data @ self.net[name+'.weight'].T + self.net.get(name+'.bias',0.)

    def forward(self, edges, events, reset=False, initial=None):
        batch,length,size,_ = events.shape
        bounded = 'send.bias' not in self.net
        source = self.linear('send',events)
        source = np.clip(source,0.,1.) if bounded else np.tanh(source)
        message = source
        for _ in range(size-1):
            combined = source+edges[:,None]@message
            message = np.clip(combined,0.,1.) if bounded else np.tanh(combined)
        state = np.zeros((batch,size,1),np.float32) if initial is None else initial
        output = []
        for current in np.concatenate((events,message),axis=-1).transpose(1,0,2,3):
            inputs = np.concatenate((current,np.zeros_like(state) if reset else state),axis=-1)
            hidden = np.tanh(self.linear('update.0',inputs))
            state = 1/(1+np.exp(-self.linear('update.2',hidden)))
            output.append(state)
        return np.concatenate(output,axis=-1).transpose(0,2,1)


class Session:
    def __init__(self,edges,seed=66001):
        self.tracker = Tracker(seed)
        self.edges = np.asarray(edges,dtype=np.float32).copy()
        size = len(self.edges)
        if self.edges.shape!=(size,size) or not size or not np.isin(self.edges,[0,1]).all():
            raise ValueError('Expected square binary dependency graph')
        self.state = np.zeros((1,size,1),np.float32)

    def observe(self,node,event):
        code = ('edit','pass','fail','unknown').index(event)
        if not 0<=node<len(self.edges):
            raise IndexError(node)
        current = np.zeros((1,1,len(self.edges),4),np.float32)
        current[0,0,node,code] = 1.
        values = self.tracker.forward(self.edges[None],current,initial=self.state)
        self.state = values.transpose(0,2,1)
        return values[0,0].copy()
