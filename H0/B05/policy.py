"""Local per-object policy. No tool execution, network or external packages."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
EVENTS = ('start', 'match', 'absent', 'committed', 'read_unknown',
          'write_unknown', 'rejected', 'invalidate')
ACTIONS = ('inspect', 'apply', 'ready')
CHOICES = ('ready', 'apply', 'inspect', 'refresh', 'defer')


class Policy:
    def __init__(self, path=root/'run01'/'55001.json'):
        data = json.loads(Path(path).read_text(encoding='utf8'))
        if tuple(data['events']) != EVENTS or tuple(data['actions']) != ACTIONS:
            raise ValueError('Unexpected model schema')
        self.weights = data['weights']
        self.states = {}

    def observe(self, key, event):
        column = EVENTS.index(event)
        weights = self.weights
        if event == 'start' or key not in self.states:
            self.states[key] = [0.] * len(weights['recur.bias'])
            if event != 'start':
                self.observe(key, 'start')
        previous = self.states[key]
        self.states[key] = [
            math.tanh(bias + row[column] + sum(map(float.__mul__, recurrent, previous)))
            for row, recurrent, bias in zip(weights['inputs.weight'], weights['recur.weight'],
                                             weights['recur.bias'])]

    def action(self, key):
        if key not in self.states:
            self.observe(key, 'start')
        scores = [bias + sum(map(float.__mul__, row, self.states[key]))
                  for row, bias in zip(self.weights['head.weight'], self.weights['head.bias'])]
        return ACTIONS[max(range(len(scores)), key=scores.__getitem__)]

    def forget(self, key):
        self.states.pop(key, None)


class CostPolicy(Policy):
    def __init__(self, seed=55001):
        super().__init__(root/'run01'/f'{seed}.json')
        data = json.loads((root/'run02'/f'{seed}.json').read_text(encoding='utf8'))
        if tuple(data['choices']) != CHOICES or data['seed'] != seed:
            raise ValueError('Unexpected cost model')
        self.cost = data['weights']

    def decide(self, key, available, *, allow_refresh=False):
        if available < 1:
            return 'defer'
        if key not in self.states:
            self.observe(key, 'start')
        features = self.states[key] + ([1., 0.] if available == 1 else [0., 1.])
        hidden = [math.tanh(bias + sum(map(float.__mul__, row, features)))
                  for row, bias in zip(self.cost['0.weight'], self.cost['0.bias'])]
        values = [bias + sum(map(float.__mul__, row, hidden))
                  for row, bias in zip(self.cost['2.weight'], self.cost['2.bias'])]
        if not allow_refresh:
            values[CHOICES.index('refresh')] = math.inf
        return CHOICES[min(range(len(values)), key=values.__getitem__)]
