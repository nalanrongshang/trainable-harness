"""Update a task-wide reliability estimate after verified tool calls."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT/'router.py').exists():
    sys.path[:0] = [str(ROOT.parent/'B07'), str(ROOT.parent/'B06')]

from router import Model, Task, Tool, execute
from recover import Controller


def load_weights(seed):
    return json.loads((ROOT/'models'/f'{seed}.json').read_text(encoding='utf8'))


def linear(weights, key, values):
    return [bias+sum(map(float.__mul__, row, values)) for row, bias in
            zip(weights[key+'.weight'], weights[key+'.bias'])]


class Feedback:
    def __init__(self, mode='58001', weights=None):
        self.mode = mode
        self.records = {}
        self.balance = 0.
        self.local = Controller() if mode == 'B06' else None
        if mode.isdigit():
            self.weights = weights or load_weights(mode)
            self.state = [0.] * len(self.weights['cell.bias'])
        elif mode not in ('static', 'B06', 'counts', 'bayes'):
            raise ValueError(mode)

    def evidence(self, key):
        yes, total = self.records.get(key, (0, 0))
        return (yes-.715*total)/(total+4), total/(total+4)

    def predict(self, key, prior):
        if self.mode == 'static':
            return prior
        if self.local:
            return self.local.predict(key) if key in self.records else prior
        yes, total = self.records.get(key, (0, 0))
        if self.mode == 'counts':
            return (yes+4*prior)/(total+4)
        if self.mode == 'bayes':
            original = 1/(1+math.exp(-self.balance))
            return prior*original+(1-original)*(1.43-prior)
        features = self.state + [(prior-.715)*4, *self.evidence(key)]
        hidden = list(map(math.tanh, linear(self.weights, 'hidden', features)))
        logit = linear(self.weights, 'out', hidden)[0]
        return 1/(1+math.exp(-logit))

    def observe(self, key, prior, success):
        if type(success) is not bool:
            raise ValueError('Only confirmed outcomes may update the controller')
        if self.local:
            self.local.observe(key, success)
        if self.mode.isdigit():
            signed = (prior-.715)*4
            outcome = float(success)-.715
            signals = [signed, outcome, signed*outcome]
            residuals = linear(self.weights, 'event', signals)
            current = linear(self.weights, 'cell', self.state)
            self.state = [math.tanh(value+residual) for value, residual in zip(current, residuals)]
        if self.mode == 'bayes':
            inverse = 1.43-prior
            likelihood = prior/inverse if success else (1-prior)/(1-inverse)
            self.balance = max(-60., min(60., self.balance+math.log(likelihood)))
        yes, total = self.records.get(key, (0, 0))
        self.records[key] = (yes+int(success), total+1)


def route(controller, scorer, tools, budget, invoke):
    keys = [(tool.source, tool.target) for tool in tools]
    if len(set(keys)) != len(keys):
        raise ValueError('Expected unique tool identifiers')
    if not all(.45 <= tool.probability <= .98 for tool in tools):
        raise ValueError('Estimates outside the calibrated range')
    updated = [Tool(tool.source, tool.target, tool.cost, controller.predict(key, tool.probability))
               for tool, key in zip(tools, keys)]
    task = Task(updated, budget)

    def observed(index):
        success = invoke(index)
        controller.observe(keys[index], tools[index].probability, success)
        return success

    result = execute(task, scorer, observed)
    result['estimates'] = [tool.probability for tool in updated]
    return result
