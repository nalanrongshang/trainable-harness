"""Fit batch reliability predictions causally from verified attempts."""
import json
import time

import torch
import torch_directml
from torch import nn

from feedback import Feedback, ROOT

WIDTH, LENGTH, SIZE, STEPS = 24, 48, 1024, 1200


def data(generator, size):
    def uniform(*shape):
        return torch.rand(*shape, generator=generator)
    quality = .45 + .53*uniform(size, 8)
    tools = torch.randint(8, (size, LENGTH), generator=generator)
    actual = quality.gather(1, tools)
    mode = uniform(size, 1)
    before = uniform(size, 1) > .50
    change = (torch.arange(LENGTH) >= 12+24*uniform(size, 1)) & (mode < .25)
    reverse = before ^ change
    prior = torch.where(reverse, 1.43-actual, actual)
    prior = torch.where(mode > .80, .715, prior)
    outcome = (uniform(size, LENGTH) < actual).float()
    signed = (prior-.715)*4
    signal = torch.stack((signed, outcome-.715, signed*(outcome-.715)), dim=2)
    mask = torch.eye(8)[tools]
    trials = (mask.cumsum(1)-mask).gather(2, tools.unsqueeze(-1)).squeeze(-1)
    success = mask*outcome.unsqueeze(-1)
    wins = (success.cumsum(1)-success).gather(2, tools.unsqueeze(-1)).squeeze(-1)
    queries = torch.stack((signed, (wins-.715*trials)/(trials+4), trials/(trials+4)), dim=2)
    return signal, queries, outcome


class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.event = nn.Linear(3, WIDTH)
        self.cell = nn.Linear(WIDTH, WIDTH)
        self.hidden = nn.Linear(WIDTH+3, WIDTH)
        self.out = nn.Linear(WIDTH, 1)

    def forward(self, signals, queries):
        inputs = self.event(signals)
        states = [torch.zeros_like(inputs[:, 0])]
        for item in inputs[:, :-1].unbind(1):
            states.append((self.cell(states[-1])+item).tanh())
        features = torch.cat((torch.stack(states, 1), queries), dim=2)
        return self.out(self.hidden(features).tanh()).sigmoid().squeeze(-1)


def setup(seed, device):
    torch.manual_seed(seed)
    net = Calibrator().to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)


def update(net, optimizer, batch, device):
    signals, queries, target = (item.to(device) for item in batch)
    optimizer.zero_grad(set_to_none=True)
    loss = (net(signals, queries)-target).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=False)
    optimizer.step()
    score = float(loss.detach().cpu())
    if not 0 <= score <= 1:
        raise ArithmeticError(score)
    return score


def fit(seed, device, folder):
    net, opt = setup(seed, device)
    generator = torch.Generator().manual_seed(960000+seed)
    started = time.perf_counter()
    for step in range(1, STEPS+1):
        score = update(net, opt, data(generator, SIZE), device)
        if step % 300 == 0:
            row = dict(seed=seed, step=step, train_brier=score, seconds=time.perf_counter()-started)
            print(row, flush=True)
            with (folder/'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row)+'\n')
    weights = {key: tensor.detach().cpu().tolist() for key, tensor in net.state_dict().items()}
    probe = Feedback(str(seed), weights)
    signals, queries, targets = data(torch.Generator().manual_seed(100001), 2048)
    with torch.no_grad():
        predictions = net(signals.to(device), queries.to(device)).cpu()
    for index in range(32):
        key = index
        prior = .715 + float(queries[index, 0, 0])/4
        if abs(probe.predict(key, prior)-float(predictions[index, 0])) > .0001:
            raise RuntimeError('Invalid export')
    (folder/f'{seed}.json').write_text(json.dumps(weights, allow_nan=False), encoding='utf8')
    return dict(seed=seed, brier=float((predictions-targets).square().mean()))


if __name__ == '__main__':
    torch.set_num_threads(4)
    backend = torch_directml.device(0)
    name = torch_directml.device_name(0).strip(chr(0))
    batch = data(torch.Generator().manual_seed(9710), 64)
    cpu, cpu_opt = setup(58000, 'cpu')
    gpu, gpu_opt = setup(58000, backend)
    loss_delta = abs(update(cpu, cpu_opt, batch, 'cpu')-update(gpu, gpu_opt, batch, backend))
    delta = max(float((left.detach()-right.detach().cpu()).abs().max())
                for left, right in zip(cpu.parameters(), gpu.parameters()))
    print(name, loss_delta, delta, flush=True)
    if not (loss_delta < .0001 and delta < .0002):
        raise RuntimeError('CPU check failed')
    folder = ROOT/'models'
    folder.mkdir()
    records = []
    for seed in range(58001, 58005):
        records.append(fit(seed, backend, folder))
        print(records[-1], flush=True)
        (folder/'train.json').write_text(json.dumps(dict(device=name, steps=STEPS, batch=SIZE, length=LENGTH,
            loss_delta=loss_delta, max_weight_delta=delta, records=records), indent=2), encoding='utf8')
