import hashlib
import sys
import time
from collections import defaultdict

import torch
from ledger import token
from model import Controller, Unrolled, device
from sync_env import ACTIONS, CASES, WORLDS, Sync, evaluate, log_policy, training_set
from sync_train import ROOT, objective, update
from train import cpu_state, save


def plan(budget, drops, reverse):
    worlds = [(world, mode) for mode in drops for world in WORLDS]
    env = Sync()
    order = ACTIONS[::-1] if reverse else ACTIONS

    def visit(group, history):
        choices = []
        for action in order:
            if action != 8 and len(history)+1 == budget:
                continue
            branches = defaultdict(list)
            solved = 0
            cost = len(group)
            paths = {}
            for index in group:
                env.reset(*worlds[index])
                for previous in history:
                    env.step(previous)
                receipt = env.step(action)
                if action == 8:
                    solved += int(receipt)
                    paths[index] = [8]
                else:
                    branches[receipt].append(index)
            for branch in branches.values():
                wins, calls, suffixes = visit(branch, history+(action,))
                solved += wins
                cost += calls
                paths.update({index:[action]+suffix for index, suffix in suffixes.items()})
            choices.append((solved, cost, paths))
        return max(choices, key=lambda item: (item[0], -item[1]))

    wins, cost, paths = visit(range(len(worlds)), ())
    env.db.close()
    assert wins == len(worlds)
    assert cost == sum(map(len, paths.values()))
    return [dict(world=world, drop=drop, budget=budget, actions=paths[index])
            for index, (world, drop) in enumerate(worlds)]


def examples(rows):
    env = Sync()
    length = max(row['budget'] for row in rows)
    inputs = torch.zeros(len(rows), length, 16)
    labels = torch.zeros(len(rows), length, len(ACTIONS))
    decisions = {}
    for index, row in enumerate(rows):
        env.reset(row['world'], row['drop'])
        budget = row['budget']
        last, receipt = None, 0
        history = ()
        for step, action in enumerate(row['actions']):
            state = token(last, receipt, budget-step, budget)
            history += (tuple(state),)
            assert decisions.setdefault(history, action) == action
            inputs[index, step] = torch.tensor(state)
            labels[index, step, ACTIONS.index(action)] = 1
            last, receipt = action, env.step(action)
        assert last == 8 and receipt is True
    env.db.close()
    return inputs, labels


def imitate(net, optimizer, batch, reset):
    inputs, labels = batch
    optimizer.zero_grad(set_to_none=True)
    loss = -(log_policy(net, inputs, reset)*labels).sum()/labels.sum()
    loss.backward()
    optimizer.step()
    return loss.detach()


def train(out, key, seed, reset, dev, host, batch, expert, eps=1e-8):
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = Unrolled().to(dev)
    cpu = Controller()
    cpu.load_state_dict(cpu_state(net))
    args = dict(lr=.006, weight_decay=.01, foreach=False, eps=eps)
    opt = torch.optim.AdamW(net.parameters(), **args)
    refopt = torch.optim.AdamW(cpu.parameters(), **args)
    labels = tuple(item.to(dev) for item in expert)
    ref = imitate(cpu, refopt, expert, reset)
    curve, errors = [], {}
    for step in range(1, 241):
        if step <= 80:
            loss = imitate(net, opt, labels, reset)
        else:
            loss = update(net, opt, batch, reset)
        if step == 1:
            errors['loss'] = abs(ref.item()-loss.item())
            errors['grad'] = max((actual.grad.cpu()-expected.grad).abs().max().item() for actual, expected
                                 in zip(net.parameters(), cpu.parameters()) if actual.grad is not None)
            errors['update'] = max((item-cpu.state_dict()[name]).abs().max().item()
                                   for name, item in cpu_state(net).items())
            assert net.enc.weight.grad.cpu().norm().item() > 0
        if step in (1, 40, 80, 81, 120, 160, 200, 240):
            curve.append([step-1, loss.item()])
        if step in (80, 240):
            cpu.load_state_dict(cpu_state(net))
            with torch.no_grad():
                final, rates = objective(cpu, host, reset)
                gpu_loss, gpu_rates = objective(net, batch, reset)
                errors[str(step)] = (rates-gpu_rates.cpu()).abs().max().item()
                assert torch.isfinite(gpu_loss).item() and all(val < 1e-4 for val in errors.values()), errors
            if step == 80:
                early = evaluate(cpu, reset)
            torch.save(cpu.state_dict(), out/f'{key}-{step}.pt')
    curve.append([240, final.item()])
    return dict(scores=evaluate(cpu, reset), cleared=evaluate(cpu, True) if not reset else None,
                early=early, errors=errors, curve=curve, rates=rates[0].tolist(), seconds=time.perf_counter()-start)


def run(out, eps=1e-8):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev, name = device()
    host, counts = training_set(list(CASES.values())[:3])
    batch = tuple(item.to(dev) for item in host)
    files = [ROOT/file for file in ('sync_env.py', 'sync_train.py', 'branch_train.py', 'branch_protocol.md',
                                    'model.py', 'train.py', 'ledger.py', '../partner/controller.py')]
    results = dict(device=name, torch=str(torch.__version__), counts=counts, eps=eps,
                   hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                   teachers={}, models={})
    print(name, flush=True)
    for reverse in (False, True):
        tag = 'desc' if reverse else 'asc'
        paths = plan(4, [0], reverse) + plan(6, [0, 1], reverse)
        expert = examples(paths)
        results['teachers'][tag] = paths
        print(tag, [row['actions'] for row in paths], flush=True)
        save(out/f'{tag}.json', paths)
        for seed in (2107, 2108, 2109):
            for reset in (False, True):
                key = tag + ('_reset' if reset else '_gru') + str(seed)
                row = train(out, key, seed, reset, dev, host, batch, expert, eps)
                results['models'][key] = row
                print(key, *[[case['passed'] for case in row[field].values()] for field in ('early','scores')], flush=True)
                save(out/'results.json', results)


if __name__ == '__main__':
    run(ROOT/sys.argv[1])
