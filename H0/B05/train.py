"""Train a shared recurrent policy on public events per independent object."""
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch_directml
from torch import nn

from policy import EVENTS, ACTIONS, Policy, root

SEEDS = (55001, 55002, 55003, 55004)
STEPS = 700
BATCH = 4096
LENGTH = 16
WIDTH = 64


class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = nn.Linear(len(EVENTS), WIDTH, bias=False)
        self.recur = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, len(ACTIONS))

    def forward(self, batch):
        encoded = self.inputs(batch)
        state = torch.zeros_like(encoded[:, 0])
        history = []
        for item in encoded.unbind(1):
            state = (self.recur(state) + item).tanh()
            history.append(state)
        return self.head(torch.stack(history, 1))


def generate(generator, size):
    events = torch.randint(1, len(EVENTS), (size, LENGTH), generator=generator)
    events[:, 0] = 0
    events[torch.rand(size, LENGTH, generator=generator) < .22] = EVENTS.index('read_unknown')
    events[:, 0] = 0
    labels = torch.zeros_like(events)
    for step in range(1, LENGTH):
        previous = labels[:, step-1]
        current = events[:, step]
        target = torch.zeros_like(previous)
        for name in ('read_unknown', 'rejected'):
            target = torch.where(current == EVENTS.index(name), previous, target)
        target = torch.where(current == EVENTS.index('absent'), 1, target)
        for name in ('match', 'committed'):
            target = torch.where(current == EVENTS.index(name), 2, target)
        target = torch.where((current == EVENTS.index('write_unknown')) & (previous == 2), 2, target)
        labels[:, step] = target
    return torch.eye(len(EVENTS))[events], torch.eye(len(ACTIONS))[labels]


def update(net, optimizer, data, device):
    features, target = [tensor.to(device) for tensor in data]
    optimizer.zero_grad(set_to_none=True)
    scores = net(features)
    loss = -(target * scores.log_softmax(-1)).sum(-1).mean()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=False)
    optimizer.step()
    values = float(loss.detach().cpu()), float(norm.cpu())
    if not all(map(math.isfinite, values)):
        raise ArithmeticError(values)
    return values


def setup(seed, device):
    torch.manual_seed(seed)
    model = Cell().to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)


def verify(device):
    reference, cpu_opt = setup(55000, 'cpu')
    model, opt = setup(55000, device)
    data = generate(torch.Generator().manual_seed(87000), 128)
    expected = update(reference, cpu_opt, data, 'cpu')
    actual = update(model, opt, data, device)
    delta = max(float((left.detach() - right.detach().cpu()).abs().max())
                for left, right in zip(reference.parameters(), model.parameters()))
    print('CPU / AMD', expected, actual, 'max weight delta', delta, flush=True)
    if abs(actual[0]-expected[0]) > .0001 or delta > .0002:
        raise ValueError('First update mismatch')


def train(seed, device, folder):
    model, opt = setup(seed, device)
    generator = torch.Generator().manual_seed(300000+seed)
    start = time.perf_counter()
    for step in range(1, STEPS+1):
        loss, norm = update(model, opt, generate(generator, BATCH), device)
        if step % 100 == 0 or step == 1:
            row = dict(seed=seed, step=step, loss=loss, grad_norm=norm,
                       elapsed=round(time.perf_counter()-start, 2))
            print(row, flush=True)
            with (folder/'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row)+'\n')
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    path = folder / f'{seed}.json'
    path.write_text(json.dumps(dict(seed=seed, steps=STEPS, events=EVENTS, actions=ACTIONS,
                                  weights={name: value.tolist() for name, value in state.items()}),
                               allow_nan=False, separators=(',', ':')), encoding='utf8')
    net = Cell()
    net.load_state_dict(state)
    features, labels = generate(torch.Generator().manual_seed(906531), BATCH)
    with torch.no_grad():
        predictions = net(features).argmax(-1)
    errors = int((predictions != labels.argmax(-1)).sum())
    exported = Policy(path)
    for sample in range(32):
        for index, token in enumerate(features[sample].argmax(-1).tolist()):
            exported.observe(str(sample), EVENTS[token])
            if exported.action(str(sample)) != ACTIONS[predictions[sample, index]]:
                raise RuntimeError('Export mismatch')
    return dict(seed=seed, validation_errors=errors, total=predictions.numel(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    torch.set_num_threads(4)
    device = torch_directml.device(0)
    name = torch_directml.device_name(0).strip('\0')
    print(name, flush=True)
    verify(device)
    folder = root/'run01'
    folder.mkdir()
    results = []
    for seed in SEEDS:
        results.append(train(seed, device, folder))
        print(results[-1], flush=True)
        (folder/'results.json').write_text(json.dumps(dict(device=name, seeds=results,
            batch=BATCH, length=LENGTH, width=WIDTH, steps=STEPS), indent=2), encoding='utf8')
