import itertools
import sqlite3

import torch
from ledger import token

ACTIONS = (0, 1, 3, 5, 8)
WORLDS = list(itertools.product(range(2), repeat=2))
CASES = {'clean4': (4, 0), 'clean6': (6, 0), 'drop6': (6, 1),
         'clean8': (8, 0), 'drop8': (8, 1), 'double8': (8, 2)}


class Sync:
    def __init__(self):
        self.db = sqlite3.connect(':memory:')
        self.db.execute('CREATE TABLE records(id INTEGER PRIMARY KEY, amount INTEGER)')
        self.db.executemany('INSERT INTO records VALUES (?,?)', [(0, 0), (1, 0), (2, 17)])

    def reset(self, world, drops):
        self.source, dest = world
        self.drops = drops
        self.db.executemany('UPDATE records SET amount=? WHERE id=?', [(self.source, 0), (dest, 1)])

    def step(self, code):
        if code == 8:
            rows = self.db.execute('SELECT * FROM records ORDER BY id').fetchall()
            return rows == [(0, self.source), (1, self.source), (2, 17)]
        if code in (0, 1):
            value = self.db.execute('SELECT amount FROM records WHERE id=?', (code,)).fetchone()[0]
            return 2 + int(value > 0) - int(value < 0)
        if code not in (3, 5):
            raise ValueError(code)
        if self.drops:
            self.drops -= 1
        else:
            self.db.execute('UPDATE records SET amount=amount+? WHERE id=1', (1 if code == 3 else -1,))
        return 4


def log_policy(net, inputs, reset):
    operations, targets, _ = net(inputs, reset)
    log_op = torch.cat((operations[:, :, :3], operations[:, :, 4:]), dim=-1).log_softmax(-1)
    reads = log_op[:, :, :1] + targets[:, :, 0, :].log_softmax(-1)
    return torch.cat((reads, log_op[:, :, 1:]), dim=-1)


def winning_paths(env, world, budget, drops):
    for length in range(budget):
        for prefix in itertools.product(ACTIONS[:-1], repeat=length):
            env.reset(world, drops)
            inputs = [token(None, 0, budget, budget)]
            for index, code in enumerate(prefix):
                inputs.append(token(code, env.step(code), budget-index-1, budget))
            if env.step(8):
                yield inputs, prefix+(8,)


def training_set(cases):
    env = Sync()
    rows, counts = [], []
    for budget, drops in cases:
        for world in WORLDS:
            before = len(rows)
            for states, actions in winning_paths(env, world, budget, drops):
                rows.append((len(counts), states, actions))
            counts.append(len(rows)-before)
    env.db.close()
    length = max(budget for budget, _ in cases)
    inputs = torch.zeros(len(rows), length, 16)
    labels = torch.zeros(len(rows), length, len(ACTIONS))
    membership = torch.zeros(len(rows), len(counts))
    for index, (column, states, actions) in enumerate(rows):
        inputs[index, :len(states)] = torch.tensor(states)
        membership[index, column] = 1
        for step, code in enumerate(actions):
            labels[index, step, ACTIONS.index(code)] = 1
    assert min(counts) > 0
    return (inputs, labels, membership), counts


def reactive_bound():
    env = Sync()
    options = []
    for world in WORLDS:
        choices = []
        for states, actions in winning_paths(env, world, 4, 0):
            choices.append(dict(zip(map(tuple, states), actions)))
        options.append(choices)
    env.db.close()

    def search(index, policy):
        if index == len(options):
            return 0
        best = search(index+1, policy)
        for candidate in options[index]:
            if all(policy.get(state, code) == code for state, code in candidate.items()):
                best = max(best, 1+search(index+1, policy | candidate))
                if best == len(options)-index:
                    break
        return best
    return search(0, {})


def rule(states, budget):
    if len(states) == 1:
        return 0
    if len(states) == 2:
        return 1
    if states[-1][13]:
        return 1 if len(states) < budget-1 else 8
    source = states[1][12]
    dest = states[-1][12]
    return 8 if source == dest else (3 if source > dest else 5)


@torch.no_grad()
def evaluate(net=None, reset=False, scripted=rule, cases=CASES):
    env = Sync()
    result = {}
    for name, (budget, drops) in cases.items():
        runs = []
        for world in WORLDS:
            env.reset(world, drops)
            states = [token(None, 0, budget, budget)]
            actions, receipts = [], []
            passed = False
            for index in range(budget):
                if net is None:
                    code = scripted(states, budget)
                else:
                    probs = log_policy(net, torch.tensor([states]), reset)
                    code = ACTIONS[int(probs[0, -1].argmax())]
                actions.append(code)
                receipt = env.step(code)
                if code == 8:
                    passed = receipt
                    break
                receipts.append(receipt)
                states.append(token(code, receipt, budget-index-1, budget))
            runs.append(dict(world=world, actions=actions, receipts=receipts, passed=passed))
        result[name] = dict(passed=sum(row['passed'] for row in runs),
                            repairs=sum(row['passed'] and row['world'][0] != row['world'][1] for row in runs),
                            calls=sum(len(row['actions']) for row in runs),
                            timeouts=sum(row['actions'][-1] != 8 for row in runs), runs=runs)
    env.db.close()
    return result
