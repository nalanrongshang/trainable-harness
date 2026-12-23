"""Per-task controller for lost acknowledgements on atomic create-only tools."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Controller:
    def __init__(self, seed=56101):
        data = json.loads((ROOT/'models'/f'{seed}.json').read_text(encoding='utf8'))
        self.weights = data['weights']
        self.memory = {}
        self.width = len(self.weights['cell.bias'])

    def predict(self, tool):
        state = self.memory.get(tool, [0.] * self.width)
        weights = self.weights
        logit = weights['out.bias'][0] + sum(map(float.__mul__, weights['out.weight'][0], state))
        return 1. / (1. + math.exp(-logit))

    def observe(self, tool, already_present):
        if type(already_present) is not bool:
            raise ValueError('Expected a verified outcome')
        state = self.memory.get(tool, [0.] * self.width)
        weights = self.weights
        self.memory[tool] = [
            math.tanh(bias + token[int(already_present)] + sum(map(float.__mul__, row, state)))
            for row, token, bias in zip(weights['cell.weight'], weights['event.weight'], weights['cell.bias'])]


def recover(controller, tool, inspect, create, *, read_cost, write_cost, replay_safe=False):
    """Resolve one lost reply. Callbacks are bound to the same immutable request.
    Inspect must return match, absent or conflict. Create must atomically return
    existing, created or conflict. Ambiguous calls and conflicts stop the attempt.
    """
    if not all(math.isfinite(cost) and cost > 0 for cost in (read_cost, write_cost)):
        raise ValueError('Positive finite costs required')
    probability = controller.predict(tool)
    if not 0 <= probability <= 1:
        raise ValueError('Invalid probability')
    check = replay_safe is not True or probability * write_cost >= read_cost
    result = dict(probability=probability, first='inspect' if check else 'replay',
                  status='deferred', cost=0, calls=[])
    try:
        if check:
            result['cost'] += read_cost
            result['calls'].append('inspect')
            response = inspect()
            if response == 'match':
                controller.observe(tool, True)
                result['status'] = 'confirmed'
                return result
            if response == 'conflict':
                result['status'] = 'conflict'
                return result
            if response != 'absent' or replay_safe is not True:
                return result
        result['cost'] += write_cost
        result['calls'].append('create')
        response = create()
        if response == 'conflict':
            result['status'] = 'conflict'
        elif response in ('created', 'existing'):
            if not check or response == 'created':
                controller.observe(tool, response == 'existing')
            result['status'] = 'confirmed'
    except TimeoutError:
        pass
    return result
