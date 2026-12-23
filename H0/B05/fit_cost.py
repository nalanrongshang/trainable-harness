"""Fit expected action costs on synthetic branches with frozen recurrent features."""
import json
import hashlib

import torch
from torch import nn
import torch_directml

from train import SEEDS, WIDTH, Cell, generate
from policy import root, CHOICES


def sample(net, generator, batch):
    events, labels = generate(generator, batch)
    with torch.no_grad():
        state = torch.zeros(batch, WIDTH)
        for event in net.inputs(events).unbind(1):
            state = (net.recur(state) + event).tanh()
    evidence = labels[:, -1].argmax(-1)
    present = torch.where(evidence == 0, torch.rand(batch, generator=generator) < .5, evidence == 2)
    slots = torch.randint(1, 3, (batch,), generator=generator)
    features = torch.cat((state, torch.eye(2)[slots-1]), dim=-1)
    missing = (~present).float()
    costs = torch.stack((20*missing, 3+20*present.float(),
                         1+torch.where(slots == 1, 20., 3.)*missing,
                         torch.full_like(missing, 5.), torch.full_like(missing, 9.)), dim=-1)
    return features, costs / 20


def fit(seed, device, out):
    data = json.loads((root/'run01'/f'{seed}.json').read_text(encoding='utf8'))
    cell = Cell()
    cell.load_state_dict({key: torch.tensor(value) for key, value in data['weights'].items()})
    torch.manual_seed(seed+100)
    net = nn.Sequential(nn.Linear(WIDTH+2, 64), nn.Tanh(), nn.Linear(64, len(CHOICES))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, foreach=False)
    generator = torch.Generator().manual_seed(seed+562000)
    for step in range(1, 801):
        features, rewards = sample(cell, generator, 2048)
        opt.zero_grad(set_to_none=True)
        loss = (net(features.to(device))-rewards.to(device)).square().mean()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(seed, step, loss.detach().cpu().item(), flush=True)
    weights = {key: value.detach().cpu().tolist() for key, value in net.state_dict().items()}
    path = out/f'{seed}.json'
    path.write_text(json.dumps(dict(seed=seed, steps=step, choices=CHOICES, weights=weights),
                               allow_nan=False, separators=(',', ':')), encoding='utf8')
    return dict(seed=seed, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    torch.set_num_threads(4)
    destination = root/'run02'
    destination.mkdir()
    results = [fit(seed, torch_directml.device(0), destination) for seed in SEEDS]
    (destination/'results.json').write_text(json.dumps(results, indent=2), encoding='utf8')
