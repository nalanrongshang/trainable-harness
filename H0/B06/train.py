"""Predict next outcome from past resolved writes. No action labels."""
import argparse
import json
import math
import time

import torch
import torch_directml
from torch import nn

from recover import Controller, ROOT

SEEDS = (56001, 56002, 56003, 56004)
WIDTH, LENGTH, BATCH, STEPS = 48, 32, 2048, 1000


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.event = nn.Linear(2, WIDTH, bias=False)
        self.cell = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, 1)

    def forward(self, events):
        inputs = self.event(events)
        states = [torch.zeros_like(inputs[:, 0])]
        for item in inputs[:, :-1].unbind(1):
            states.append((self.cell(states[-1])+item).tanh())
        return self.out(torch.stack(states, 1)).squeeze(-1).sigmoid()


def batch(generator, size, mixed=False):
    def random(*shape):
        return torch.rand(*shape, generator=generator)
    hazard = .01 + .17 * random(size, 1)
    if mixed:
        regime = random(size, 1)
        hazard = torch.where(regime < .35, 1-hazard, torch.where(regime < .55, .5, hazard))
    flips = random(size, LENGTH) < hazard
    flips[:, 0] = random(size) < .5
    high = flips.long().cumsum(1).remainder(2).bool()
    noise = .03 + .25 * random(size, 1)
    outcomes = random(size, LENGTH) < torch.where(high, 1-noise, noise)
    return torch.eye(2)[outcomes.long()], outcomes.float()


def setup(seed, device):
    torch.manual_seed(seed)
    net = Predictor().to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)


def update(net, opt, data, device):
    examples, targets = (value.to(device) for value in data)
    opt.zero_grad(set_to_none=True)
    loss = (net(examples)-targets).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=False)
    opt.step()
    score = float(loss.detach().cpu())
    if not math.isfinite(score+float(norm.cpu())):
        raise ArithmeticError('Non-finite update')
    return score


def fit(seed, device, folder):
    net, opt = setup(seed, device)
    generator = torch.Generator().manual_seed(800000+seed)
    started = time.perf_counter()
    for step in range(1, STEPS+1):
        loss = update(net, opt, batch(generator, BATCH, seed >= 56100), device)
        if step == 1 or step % 100 == 0:
            row = dict(seed=seed, step=step, train_brier=loss, seconds=round(time.perf_counter()-started, 3))
            print(row, flush=True)
            with (folder/'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row)+'\n')
    weights = {key: value.detach().cpu() for key, value in net.state_dict().items()}
    data = dict(seed=seed, steps=STEPS, weights={key: value.tolist() for key, value in weights.items()})
    (folder/f'{seed}.json').write_text(json.dumps(data, allow_nan=False), encoding='utf8')
    reference = Predictor()
    reference.load_state_dict(weights)
    events, target = batch(torch.Generator().manual_seed(919010), 4096, seed >= 56100)
    with torch.no_grad():
        probabilities = reference(events)
    exported = Controller(seed)
    for index in range(10):
        for number, outcome in enumerate(target[index]):
            assert abs(exported.predict(index)-float(probabilities[index, number])) < 1e-5
            exported.observe(index, bool(outcome))
    return dict(seed=seed, validation_brier=float((probabilities-target).square().mean()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mixed', action='store_true')
    mixed = parser.parse_args().mixed
    torch.set_num_threads(4)
    device = torch_directml.device(0)
    name = torch_directml.device_name(0).strip(chr(0))
    print(name, flush=True)
    test = batch(torch.Generator().manual_seed(12), 64)
    baseline, baseline_opt = setup(9, 'cpu')
    candidate, candidate_opt = setup(9, device)
    error = abs(update(baseline, baseline_opt, test, 'cpu')-update(candidate, candidate_opt, test, device))
    delta = max(float((left.detach()-right.detach().cpu()).abs().max())
                for left, right in zip(baseline.parameters(), candidate.parameters()))
    print('CPU comparison', error, delta, flush=True)
    if not (error < .0001 and delta < .0002):
        raise RuntimeError('Backend mismatch')
    folder = ROOT/'models'
    folder.mkdir(exist_ok=True)
    seeds = [seed+100 for seed in SEEDS] if mixed else SEEDS
    if any((folder/f'{seed}.json').exists() for seed in seeds):
        raise FileExistsError('Use a new output directory')
    results = []
    for seed in seeds:
        results.append(fit(seed, device, folder))
        print(results[-1], flush=True)
        (folder/('mixed.json' if mixed else 'training.json')).write_text(json.dumps(dict(device=name, length=LENGTH, batch=BATCH,
            steps=STEPS, width=WIDTH, seeds=results, cpu_loss_delta=error, cpu_param_delta=delta),
            indent=2), encoding='utf8')
