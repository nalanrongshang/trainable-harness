from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WINDOW = 12
FEATURES = WINDOW+10


def encode(job, state, history, limit=None):
    count = len(job.edges)
    size = limit or count
    ready, used, left = state
    features = np.zeros((size, FEATURES), np.float32)
    graph = np.zeros((3, size, size), np.float32)
    for index, edge in enumerate(job.edges):
        missing = edge.requires & ~ready
        active = not (used >> index & 1 or edge.output & ready)
        features[index, :10] = (edge.cost/4, edge.prior, left/12, float(edge.output == job.goal),
                                edge.requires.bit_count()/3, missing.bit_count()/3,
                                float(not missing), float(active), float(edge.cost <= left), 1.)
        if history:
            features[index, 10:] = history[index]
        if active:
            for other, neighbor in enumerate(job.edges):
                if other == index or used >> other & 1 or neighbor.output & ready:
                    continue
                graph[0,index,other] = bool(missing & neighbor.output)
                graph[1,index,other] = bool(neighbor.requires & edge.output)
                graph[2,index,other] = neighbor.output == edge.output
    return features, graph.reshape(3*size, size)


class Controller(nn.Module):
    def __init__(self, width=48, depth=4):
        super().__init__()
        self.encoder = nn.Linear(FEATURES, width)
        self.layers = nn.ModuleList(nn.Linear(4*width, width) for _ in range(depth))
        self.output = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, features, graph):
        hidden = self.encoder(features).tanh()
        batch, count, width = hidden.shape
        for layer in self.layers:
            messages = torch.bmm(graph, hidden).reshape(batch, 3, count, width)
            combined = torch.cat((hidden, *messages.unbind(1)), dim=2)
            hidden = hidden + .5*layer(combined).tanh()
        return self.output(hidden).squeeze(-1)


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = Controller(saved['config']['width'], saved['config']['depth'])
    model.load_state_dict(saved['net'])
    return model.eval()


class Agent:
    def __init__(self, model, reset=False):
        self.model = model
        self.reset = reset
        self.history = None
        self.signature = None

    def begin(self, job):
        signature = tuple((edge.requires, edge.output) for edge in job.edges)
        if self.signature is None:
            self.signature = signature
            self.history = [[0.]*WINDOW for _ in job.edges]
        if signature != self.signature:
            raise ValueError('Changed tool graph requires a new batch')

    @torch.no_grad()
    def choose(self, job, state, allowed):
        if len(allowed) == 1:
            return allowed[0]
        inputs = encode(job, state, None if self.reset else self.history)
        scores = self.model(*(torch.from_numpy(array).unsqueeze(0) for array in inputs))[0].tolist()
        return max(allowed, key=scores.__getitem__)

    def finish(self, events):
        results = [0.]*len(self.history)
        for index, success, _ in events:
            if type(success) is not bool:
                raise ValueError('Unverified outcome')
            results[index] = 1. if success else -1.
        self.history = [previous[1:]+[result] for previous, result in zip(self.history, results)]
