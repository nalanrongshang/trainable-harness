import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from artifacts import Store, grade, test

SEEDS = list(range(41801, 41807))
MODELS = ('rank4', 'matrix', 'prefix', 'latest')
FIXED = ('retry', 'refresh', 'count', 'svd', 'oracle')
ROOT = Path(__file__).resolve().parent


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def device(backend):
    torch.set_num_threads(1)
    if backend == 'amd':
        import torch_directml as dml
        name = dml.device_name(0).strip('\0')
        if 'AMD' not in name:
            raise RuntimeError(name)
        return dml.device(0), name
    if backend == 'cuda':
        if not torch.cuda.is_available() or '5080' not in torch.cuda.get_device_name(0):
            raise RuntimeError('RTX 5080 required')
        torch.backends.cuda.matmul.allow_tf32 = False
        return torch.device('cuda'), torch.cuda.get_device_name(0)
    if backend != 'cpu':
        raise ValueError(backend)
    return torch.device('cpu'), 'cpu'


def mechanism():
    rng = np.random.default_rng(1812)
    factors = [np.linalg.qr(rng.normal(size=(16, 4)))[0] for _ in range(2)]
    return factors[0] @ factors[1].T / 2


TRUE = mechanism()


def sample(rng, size, shifted=False):
    early, late = rng.normal(size=(2, size, 16)).astype('float32')
    if shifted:
        early[:, ::2] *= 1.5
        late[:, 1::2] *= .7
    response = ((early @ TRUE) * late).sum(1)
    target = response + rng.normal(scale=.25 if shifted else .15, size=size) > 0
    goals = rng.integers(2, size=size).tolist()
    return early, late, target, goals


class Release:
    def __init__(self, kind, case, broken):
        self.early, self.late, self.target, self.goals = case
        self.store = Store(kind, [1-value for value in self.goals],
                           [int(index in broken) for index in range(len(self.goals))])
        self.phase = ['new'] * len(self.goals)

    def step(self, index, action):
        phase = self.phase[index]
        goal = self.goals[index]
        if phase == 'new' and action == 'apply':
            self.store.step(index, goal+1)
            self.phase[index] = 'pending'
            return 'accepted', self.early[index]
        if phase == 'pending' and action == 'inspect':
            self.phase[index] = 'ok' if self.store.step(index, 0) == goal+1 else 'bad'
            return self.phase[index], self.late[index]
        if phase == 'bad' and action in ('retry', 'refresh'):
            if (action == 'refresh') == self.target[index]:
                self.store.step(index, goal+1)
                self.phase[index] = 'ok'
            return self.phase[index], None
        return 'invalid', None

    def submit(self):
        passed = grade(self.store.kind, self.store.artifact(), self.goals)
        self.store.close()
        return passed


def pool(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(768):
        env = Release('sql', sample(rng, 1), [0])
        _, early = env.step(0, 'apply')
        status, late = env.step(0, 'inspect')
        assert status == 'bad'
        sign = int(rng.choice([-1, 1]))
        env.step(0, 'refresh' if sign == 1 else 'retry')
        outcome = int(env.submit())
        rows.append((early, late, sign, outcome))
    return tuple(torch.tensor(np.asarray(column), dtype=torch.float32) for column in zip(*rows))


class Repair(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == 'rank4':
            self.first = nn.Linear(16, 4, bias=False)
            self.second = nn.Linear(16, 4, bias=False)
        elif mode == 'matrix':
            self.full = nn.Linear(16, 16, bias=False)
        else:
            self.mlp = nn.Sequential(nn.Linear(16 if mode == 'latest' else 32, 64),
                                     nn.ReLU(), nn.Linear(64, 1))

    def forward(self, early, late):
        if self.mode == 'rank4':
            return (self.first(early) * self.second(late)).sum(-1)
        if self.mode == 'matrix':
            return (self.full(early) * late).sum(-1)
        return self.mlp(late if self.mode == 'latest' else torch.cat([early, late], -1)).squeeze(-1)


def reload_model(path, mode):
    model = Repair(mode)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def optimize(model, data, steps):
    early, late, sign, outcome = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, foreach=False, eps=1e-6)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(early, late) * sign
        loss = nn.functional.binary_cross_entropy_with_logits(logits, outcome)
        loss.backward()
        optimizer.step()
        if step == 0:
            first = torch.cat([loss.detach().reshape(1).cpu()] +
                              [value.detach().cpu().flatten().clone() for param in model.parameters()
                               for value in (param.grad, param)])
    return first, float(loss.detach().cpu())


def fit(out, seed, mode, data, dev, steps):
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = Repair(mode)
    reference = Repair(mode)
    reference.load_state_dict(net.state_dict())
    expected, _ = optimize(reference, data, 1)
    batch = [value.to(dev) for value in data]
    net.to(dev)
    actual, loss = optimize(net, batch, steps)
    error = float((expected-actual).abs().max())
    assert error < 1e-4, (mode, error)
    checkpoint = out / f'{seed}-{mode}.pt'
    torch.save({key: value.cpu() for key, value in net.state_dict().items()}, checkpoint)
    model = reload_model(checkpoint, mode)
    with torch.no_grad():
        difference = float((model(*data[:2]).sigmoid() - net(*batch[:2]).sigmoid().cpu()).abs().max())
    assert difference < 1e-4, (mode, difference)
    return dict(first_error=error, reload_error=difference, loss=loss, sha=digest(checkpoint),
                seconds=time.perf_counter()-start, params=sum(param.numel() for param in net.parameters()))


def controls(data):
    early, late, sign, outcome = data
    label = sign * (2*outcome-1)
    cross = early.T @ (late * label[:, None])
    left, values, right = torch.linalg.svd(cross)
    return dict(count=float(label.mean()), svd=((left[:, :4]*values[:4]) @ right[:4]).tolist())


def train(out, backend, smoke):
    test()
    dev, name = device(backend)
    out.mkdir(exist_ok=False)
    report = dict(device=name, torch=str(torch.__version__), numpy=np.__version__,
                  steps=3 if smoke else 240, pools={}, sources={
                      file:digest(ROOT/file) for file in ('repair18.py','artifacts.py','dev18_plan.md')})
    print(name, flush=True)
    for seed in SEEDS[:1] if smoke else SEEDS:
        data = pool(seed)
        fingerprint = hashlib.sha256(b''.join(value.numpy().tobytes() for value in data)).hexdigest()
        entry = dict(data=fingerprint, controls=controls(data), models={})
        report['pools'][str(seed)] = entry
        for mode in MODELS:
            stats = fit(out, seed, mode, data, dev, report['steps'])
            entry['models'][mode] = stats
            print(seed, mode, stats, flush=True)
        save(out/'training.json', report)
    assert len(set(row['data'] for row in report['pools'].values())) == len(report['pools'])
    if backend == 'cuda':
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    save(out/'training.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--backend', choices=['cpu', 'amd', 'cuda'], required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    train(args.out, args.backend, args.smoke)
