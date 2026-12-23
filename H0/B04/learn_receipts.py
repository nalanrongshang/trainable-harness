"""Local CPU development experiment on uncertainty, with the B04 policy frozen."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch import nn

from local_backend import root, original, tasks
from receipt_probe import evaluate, policies

DELEGATE = 9
DELAYS = (0, 4, 12)


def training_batch(index, count, generator, short=False):
    lengths = (0, 1, 2, 3, 4, 7, 11, 15) if short else (4, 7, 11, 15)
    length = lengths[index % len(lengths)]
    def draw(high, *shape):
        return torch.randint(high, shape or (count,), generator=generator)

    rows = torch.arange(count)
    times = torch.arange(length + 1)[None, :]
    target = draw(2)
    other = 1 - target
    delay = draw(max(1, length - 1))
    delay[draw(3) == 0] = 0
    position = length - delay
    actions = draw(2, count, length + 1)
    receipts = 1 + draw(2, count, length + 1)
    actions[:, 0] = -1
    receipts[:, 0] = 0
    actions = torch.where(times > position[:, None], other[:, None], actions)
    receipts = torch.where(times > position[:, None], 1, receipts)
    kind = draw(8)
    actions[rows, position] = torch.where(kind == 7, target, 2 + target)
    receipts[rows, position] = torch.where(kind == 5, 4, torch.where(kind == 6, 3, 0))
    resolved = (kind == 4) & (delay > 0)
    actions[rows[resolved], -1] = target[resolved]
    receipts[rows[resolved], -1] = 1 + draw(2)[resolved]
    remaining = 1 + draw(5)
    budget = (length + remaining)[:, None]
    features = tasks.tokens(actions, receipts, times, budget)
    advice = torch.where((kind < 5) & ~resolved & (remaining >= 3), target, DELEGATE)
    if short:
        neutral = (draw(5) == 0) | (length == 0)
        actions[neutral, 0] = -1
        receipts[neutral, 0] = 0
        actions[neutral, 1:] = draw(2, count, length)[neutral]
        receipts[neutral, 1:] = 1 + draw(2, count, length)[neutral]
        advice[neutral] = DELEGATE
        features = tasks.tokens(actions, receipts, times, budget)
    return features, advice


class Correction(nn.Module):
    def __init__(self, latest, short=False):
        super().__init__()
        self.latest = latest
        self.short = short
        self.cell = nn.GRU(17 if short else 16, 32, batch_first=True)
        self.readout = nn.Linear(32, 10)

    def forward(self, features):
        if self.latest:
            features = features[:, -1:]
        if self.short:
            remaining = (features[..., 14] * features[..., 15] * 16).round()
            features = torch.cat([features, remaining.unsqueeze(-1) / 5], -1)
        return self.readout(self.cell(features)[0][:, -1])


class Combined(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base = base
        self.correction = correction

    def forward(self, features):
        op, target, value = self.base(features)
        action = int(self.correction(features).argmax(-1).item())
        if action != DELEGATE:
            op[0, -1].fill_(-100)
            op[0, -1, action // 2] = 0
            if action < 8:
                target[0, -1, action // 2].fill_(-100)
                target[0, -1, action // 2, action % 2] = 0
        return op, target, value


def train(seed, latest, out, short):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1700)
    model = Correction(latest, short)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for index in range(1000 if short else 500):
        features, advice = training_batch(index, 128, generator, short)
        loss = nn.functional.cross_entropy(model(features), advice)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    name = 'latest' if latest else 'history'
    torch.save(model.state_dict(), out / f'{name}-{seed}.pt')
    print(name, seed, 'final training loss', float(loss.detach()), flush=True)
    return model.eval()


@torch.no_grad()
def test(folder, model, mode):
    real = tasks.real(model, mode)
    results = dict(real=[dict(case=row['case'], start=row['start'], passed=row['passed'],
                              cost=row['costs'], reasons=row['reasons']) for row in real])
    for delay in DELAYS:
        results[str(delay)] = evaluate(folder, model, mode, 'natural', delay)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--short', action='store_true')
    short = parser.parse_args().short
    if not __debug__:
        raise RuntimeError('Checks disabled')
    torch.set_num_threads(1)
    out = root / ('cpu_receipts02' if short else 'cpu_receipts01')
    out.mkdir(exist_ok=False)
    arms = ('base', 'latest', 'history')
    corrections = {seed: {arm: train(seed, arm == 'latest', out, short) for arm in arms[1:]}
                   for seed in range(54001, 54005)}
    records = {}
    with tempfile.TemporaryDirectory(prefix='h0_correct_') as directory:
        folder = Path(directory) / 'case'
        rules = {arm: {str(delay): evaluate(folder, None, None, arm, delay) for delay in DELAYS}
                 for arm in ('read_rule', 'refresh_rule')}
        original.save(out / 'rules.json', rules)
        for name, base, mode in policies():
            if not name.endswith('mixed'):
                continue
            seed = int(name.split('-')[0])
            records[name] = {}
            for arm in arms:
                model = base if arm == 'base' else Combined(base, corrections[seed][arm])
                records[name][arm] = test(folder, model.eval(), mode)
            original.save(out / (name + '.json'), records[name])
            print('tested', name, flush=True)
    summary = {}
    for arm in arms:
        selected = [record[arm] for record in records.values()]
        summary[arm] = {'real': sum(row['passed'] for item in selected for row in item['real'])}
        for delay in map(str, DELAYS):
            reports = [item[delay]['summary'] for item in selected]
            summary[arm][delay] = {key: sum(report[key] for report in reports) for key in reports[0]}
    original.save(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
