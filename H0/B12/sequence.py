"""Visible observations and independently maintained reference state."""
import numpy as np

SPLITS = {'held':(2010000,6,12),'long':(2020000,6,96),
          'wide':(2030000,14,96),'chain':(2040000,14,96)}


def closure(edges):
    reach = edges.astype(bool).copy()
    for node in range(edges.shape[-1]):
        reach |= reach[..., :,node,None] & reach[...,None,node,:]
    return reach


def reference(edges,events,direct=False):
    graph = edges.astype(bool) if direct else closure(edges)
    state = np.zeros(edges.shape[:2],bool)
    output = []
    for current in events.transpose(1,0,2,3):
        edit,passed,failed,lost = current.transpose(2,0,1).astype(bool)
        changed = edit | (graph & edit[:,None,:]).any(-1)
        state = (state & ~(changed|failed|lost)) | passed
        output.append(state)
    return np.stack(output,axis=1).astype('float32')


def make(start,count,size,length,chain=False):
    graphs = np.empty((count,size,size),np.float32)
    events = np.zeros((count,length,size,4),np.float32)
    for index in range(count):
        rng = np.random.default_rng(start+index)
        edges = np.eye(size,k=-1) if chain else np.tril(rng.random((size,size))<.30,-1)
        order = rng.permutation(size)
        graphs[index] = edges[order][:,order]
        targets = rng.integers(size,size=length)
        codes = np.searchsorted([.30,.82,.92],rng.random(length))
        events[index,np.arange(length),targets,codes] = 1.
    return graphs,events,reference(graphs,events)
