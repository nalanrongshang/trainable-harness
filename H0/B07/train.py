"""Distill exact small-graph success advantages into an action scorer."""
import json
import random
import time

import torch
import torch_directml
from torch import nn

from router import Task, Tool, Model, ROOT

SEEDS = (57001, 57002, 57003, 57004)


def make_task(rng, large=False):
    goal = rng.randint(6, 7) if large else rng.randint(3, 5)
    edges = [(node, node+1) for node in range(goal)]
    candidates = [(src, dst) for src in range(goal) for dst in range(src+2, goal+1)]
    edges += rng.sample(candidates, min(len(candidates), rng.randint(4, 6) if large else rng.randint(2, 4)))
    rng.shuffle(edges)
    tools = [Tool(src, dst, rng.randint(1, 5), rng.uniform(.35, .98)) for src, dst in edges]
    return Task(tools, rng.randint(6, 13) if large else rng.randint(4, 10))


def examples(count):
    rng = random.Random(307000)
    rows = []
    while len(rows) < count:
        task = make_task(rng)
        state = task.initial
        while task.options(state):
            options = list(task.options(state))
            if len(options) > 1:
                scores = task.oracle(state)[1]
                features = task.features(state)
                for offset, first in enumerate(options):
                    for second in options[offset+1:]:
                        rows.append((features[first], features[second], scores[first]-scores[second]))
            index = rng.choice(options)
            state = task.advance(state, index, rng.random() < task.tools[index].probability)
        task.options.cache_clear()
        task.oracle.cache_clear()
    first, second, advantage = zip(*rows[:count])
    return torch.tensor(first), torch.tensor(second), torch.tensor(advantage)


def setup(seed, device):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.003, foreach=False)


def update(net, opt, sample, device):
    first, second, advantage = (value.to(device) for value in sample)
    opt.zero_grad(set_to_none=True)
    delta = (net(first)-net(second)).squeeze(1)
    loss = (delta-advantage).square().mean()
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def main():
    torch.set_num_threads(4)
    device = torch_directml.device(0)
    name = torch_directml.device_name(0).strip(chr(0))
    print(name, flush=True)
    samples = examples(64000)
    batch = [value[:256] for value in samples]
    cpu, cpu_opt = setup(57000, 'cpu')
    gpu, gpu_opt = setup(57000, device)
    error = abs(update(cpu, cpu_opt, batch, 'cpu')-update(gpu, gpu_opt, batch, device))
    difference = max(float((left.detach()-right.detach().cpu()).abs().max())
                     for left, right in zip(cpu.parameters(), gpu.parameters()))
    print('CPU check', error, difference, flush=True)
    if not (error < .0001 and difference < .0002):
        raise RuntimeError('CPU mismatch')
    folder = ROOT/'models'
    folder.mkdir()
    for seed in SEEDS:
        net, opt = setup(seed, device)
        start = time.perf_counter()
        generator = torch.Generator().manual_seed(20000+seed)
        for step in range(1, 1601):
            indices = torch.randint(64000, (2048,), generator=generator)
            loss = update(net, opt, [item[indices] for item in samples], device)
            if not 0 <= loss < 100:
                raise ArithmeticError(loss)
            if step % 400 == 0:
                print(seed, step, loss, round(time.perf_counter()-start, 2), flush=True)
                with (folder/'metrics.jsonl').open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(dict(seed=seed, step=step, loss=loss, device=name))+'\n')
        layers = [(layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist())
                  for layer in net if isinstance(layer, nn.Linear)]
        (folder/f'{seed}.json').write_text(json.dumps(layers, allow_nan=False), encoding='utf8')
        model = Model(seed)
        reference = net(samples[0][:128].to(device)).detach().cpu().flatten().tolist()
        if max(abs(model(row)-score) for row, score in zip(samples[0][:128].tolist(), reference)) > .0001:
            raise RuntimeError('Export mismatch')


if __name__ == '__main__':
    main()
