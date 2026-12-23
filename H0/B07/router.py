"""Route through a directed acyclic graph of interchangeable, validated artifacts."""
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Tool:
    source: int
    target: int
    cost: int
    probability: float


class Task:
    def __init__(self, tools, budget):
        self.tools = tuple(tools)
        self.goal = max(tool.target for tool in tools)
        if budget <= 0 or any(not (0 <= tool.source < tool.target and tool.cost > 0 and
                                  0 < tool.probability <= 1) for tool in tools):
            raise ValueError('Invalid graph')
        self.initial = (1, 0, budget)
        self.options = lru_cache(None)(self._options)
        self.oracle = lru_cache(None)(self._oracle)

    def advance(self, state, index, success):
        known, used, left = state
        tool = self.tools[index]
        return (known | ((1 << tool.target) if success else 0), used | (1 << index), left-tool.cost)

    def complete(self, state):
        return bool(state[0] & (1 << self.goal))

    def _options(self, state):
        if self.complete(state):
            return {}
        known, used, left = state
        available = [(index, tool) for index, tool in enumerate(self.tools)
                     if not used >> index & 1 and not known >> tool.target & 1]
        paths = {self.goal: [(0, 1., 0)]}
        for node in range(self.goal-1, -1, -1):
            paths[node] = [(cost+tool.cost, prob*tool.probability, length+1)
                           for _, tool in available if tool.source == node
                           for cost, prob, length in paths[tool.target] if cost+tool.cost <= left]
        choices = {}
        for index, tool in available:
            if known >> tool.source & 1:
                options = [(cost+tool.cost, prob*tool.probability, length+1)
                           for cost, prob, length in paths[tool.target] if cost+tool.cost <= left]
                if options:
                    choices[index] = options
        return choices

    def _oracle(self, state):
        if self.complete(state):
            return 1., {}
        scores = {}
        for index in self.options(state):
            probability = self.tools[index].probability
            win = self.oracle(self.advance(state, index, True))[0]
            miss = self.oracle(self.advance(state, index, False))[0]
            scores[index] = probability*win + (1-probability)*miss
        return max(scores.values(), default=0.), scores

    def features(self, state):
        choices = self.options(state)
        left = state[2]
        rows = {}
        for index, paths in choices.items():
            tool = self.tools[index]
            best = max(prob for _, prob, _ in paths)
            cheapest = min(cost for cost, _, _ in paths)
            backups = [(cost, prob) for other, routes in choices.items() if index != other
                       for cost, prob, _ in routes if cost+tool.cost <= left]
            rows[index] = [tool.cost/left, tool.probability, float(tool.target == self.goal),
                           best, cheapest/left, min(length for _, _, length in paths)/5,
                           max(prob*left/cost for cost, prob, _ in paths)/5,
                           sum(prob for _, prob, _ in paths)/len(paths),
                           max((prob for cost, prob, _ in paths if cost == cheapest), default=0.),
                           min(cost for cost, prob, _ in paths if prob == best)/left,
                           min(len(paths), 5)/5, min(len(choices), 6)/6,
                           max((prob for _, prob in backups), default=0.),
                           min((cost for cost, _ in backups), default=left)/left,
                           max((prob for other in choices if other != index
                                for _, prob, _ in choices[other]), default=0.),
                           float(bool(backups))]
        return rows

    def choose(self, state, method):
        options = self.options(state)
        if not options:
            return None
        if len(options) == 1 or method == 'fixed':
            return next(iter(options))
        if method == 'oracle':
            scores = self.oracle(state)[1]
        elif method == 'reliable':
            scores = {index: max(prob for _, prob, _ in routes) for index, routes in options.items()}
        elif method == 'ratio':
            scores = {index: max(prob/cost for cost, prob, _ in routes) for index, routes in options.items()}
        elif method == 'cheap':
            scores = {index: -min(cost for cost, _, _ in routes) for index, routes in options.items()}
        else:
            scores = {index: method(row) for index, row in self.features(state).items()}
        return max(scores, key=scores.get)


class Model:
    def __init__(self, seed=57001):
        self.layers = json.loads((ROOT/'models'/f'{seed}.json').read_text(encoding='utf8'))

    def __call__(self, features):
        values = features
        for weight, bias in self.layers:
            values = [offset + sum(map(float.__mul__, row, values)) for row, offset in zip(weight, bias)]
            if len(values) > 1:
                values = [math.tanh(value) for value in values]
        return values[0]


def execute(task, method, invoke):
    state = task.initial
    trace = []
    while (index := task.choose(state, method)) is not None:
        outcome = invoke(index)
        if type(outcome) is not bool:
            raise ValueError('Require confirmed success or definite failure')
        state = task.advance(state, index, outcome)
        trace.append((index, outcome, state[2]))
    return dict(success=task.complete(state), spent=task.initial[2]-state[2], trace=trace)
