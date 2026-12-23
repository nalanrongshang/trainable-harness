"""Shared reliability model with causal, graph-relative receipt features."""
import json
import math
import sys
from collections import deque
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'feedback.py').exists():
    sys.path.insert(0, str(ROOT.parent / 'B08'))

from feedback import Feedback, Model, route


@lru_cache(None)
def parameters(seed):
    return json.loads((ROOT/'models'/f'{seed}.json').read_text(encoding='utf8'))


def event_vector(prior, success):
    sign = (prior-.715)*4
    error = float(success)-prior
    log_ratio = math.log(prior/(1.43-prior) if success else (1-prior)/(prior-.43))
    return (1., error, sign*error, log_ratio, sign, abs(sign))


class Estimator:
    def __init__(self, seed=59001, local_only=False):
        self.layers = parameters(seed)
        self.local_only = local_only
        self.records = {}
        self.recent = deque(maxlen=16)
        self.recent_totals = {}

    @staticmethod
    def add(target, key, values, multiplier):
        current = target.setdefault(key, [0.]*6)
        for index, value in enumerate(values):
            current[index] += multiplier*value

    def observe(self, key, prior, success):
        if type(success) is not bool:
            raise ValueError('Expected verified result')
        event = event_vector(prior, success)
        if len(self.recent) == self.recent.maxlen:
            old_key, old = self.recent.popleft()
            self.add(self.recent_totals, old_key, old, -1)
        self.recent.append((key, event))
        self.add(self.recent_totals, key, event, 1)
        self.add(self.records, key, event, 1)

    def features(self, key, prior):
        values = [(prior-.715)*4]
        for observations in (self.records, self.recent_totals):
            groups = [[0.]*6 for _ in range(3)]
            for other, totals in observations.items():
                group = 0 if key == other else (1 if other[1] == key[1] else 2)
                if self.local_only and group != 0:
                    continue
                for index, value in enumerate(totals):
                    groups[group][index] += value
            for group in groups:
                denominator = math.sqrt(4+group[0])
                values.extend(value/denominator for value in group)
        return values

    def predict(self, key, prior):
        values = self.features(key, prior)
        for matrix, offsets in self.layers:
            values = [bias + sum(map(float.__mul__, row, values)) for row, bias in zip(matrix, offsets)]
            if len(values) > 1:
                values = list(map(math.tanh, values))
        return 1/(1+math.exp(-values[0]))


class Switching:
    def __init__(self):
        self.chance = .5

    def predict(self, key, prior):
        return self.chance*prior+(1-self.chance)*(1.43-prior)

    def observe(self, key, prior, success):
        likelihood = prior if success else 1-prior
        reverse = 1.43-prior if success else prior-.43
        yes = self.chance*likelihood
        self.chance = .02+.96*yes/(yes+(1-self.chance)*reverse)


def controller(mode):
    if mode == 'switching':
        return Switching()
    if mode == 'local':
        return Estimator(local_only=True)
    if mode.startswith('59'):
        return Estimator(int(mode))
    return Feedback(mode)
