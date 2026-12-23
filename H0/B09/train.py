import json
import time

import torch
import torch_directml
from torch import nn

from calibrate import ROOT, Estimator

STEPS, BATCH = 1800, 2048


def generate(seed, size):
    generator = torch.Generator().manual_seed(seed)
    def uniform(*shape):
        return torch.rand(*shape, generator=generator)
    rates = .45 + .53*uniform(size, 8)
    kind = torch.randint(8, (size, 1), generator=generator)
    priors = torch.where(kind==1, .715, torch.where(kind==2, 1.43-rates, rates))
    times = torch.arange(80)[None, :]
    length = torch.randint(80, (size, 1), generator=generator)
    edges = torch.randint(8, (size, 81), generator=generator)
    destinations = torch.tensor([1,2,3,2,4,3,4,4])[edges]
    target = edges[:, -1:]
    goal = destinations[:, -1:]
    affected = torch.randint(1, 5, (size, 1), generator=generator)
    changed = torch.arange(81)[None, :] >= torch.randint(10, 46, (size, 1), generator=generator)
    changed[:, -1:] = length >= changed.logical_not()[:, :-1].sum(1, keepdim=True)
    local = destinations == affected
    original = rates.gather(1, edges)
    actual = torch.where(changed & ((kind==3) | ((kind==4) & local)), 1.43-original, original)
    actual = torch.where(changed & local & ((kind==5) | (kind==6)), .02+.24*uniform(size,1), actual)
    actual = torch.where(changed & (kind==7) & (edges == torch.randint(8, (size,1), generator=generator)), .08, actual)
    success = uniform(size, 81) < actual
    estimate = priors.gather(1, edges)
    signed = (estimate-.715)*4
    error = success.float()-estimate
    ratio = torch.where(success, estimate/(1.43-estimate), (1-estimate)/(estimate-.43)).log()
    events = torch.stack((torch.ones_like(error), error, signed*error, ratio, signed, signed.abs()), -1)[:, :-1]
    same = edges[:, :-1]==target
    related = destinations[:, :-1]==goal
    groups = torch.stack((same, related & ~same, ~related), 1)
    masks = torch.cat([groups & (times<length)[:, None], groups & ((times<length)&(times>=length-16))[:, None]], 1)
    totals = torch.bmm(masks.float(), events)
    features = torch.cat([signed[:, -1:], (totals/(4+totals[:, :, :1]).sqrt()).flatten(1)], 1)
    return features, success[:, -1].float()


def dataset(seed, chunks):
    samples = [generate(seed+index, 4096) for index in range(chunks)]
    return tuple(torch.cat(values) for values in zip(*samples))


def setup(seed, device):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(37, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(),
                        nn.Linear(32, 1), nn.Sigmoid()).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)


def update(net, opt, features, targets, device):
    opt.zero_grad(set_to_none=True)
    loss = (net(features.to(device)).flatten()-targets.to(device)).square().mean()
    loss.backward()
    opt.step()
    result = float(loss.detach().cpu())
    if not 0 <= result <= 1:
        raise ArithmeticError(result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(4)
    gpu = torch_directml.device(0)
    name = torch_directml.device_name(0).strip(chr(0))
    check = generate(2300, 128)
    reference, adam = setup(59000, 'cpu')
    candidate, opt = setup(59000, gpu)
    diff = abs(update(reference, adam, *check, 'cpu')-update(candidate, opt, *check, gpu))
    delta = max(float((left.detach()-right.detach().cpu()).abs().max())
                for left, right in zip(reference.parameters(), candidate.parameters()))
    print(name, diff, delta, flush=True)
    if diff > 1e-4 or delta > 2e-4:
        raise RuntimeError('Numerical comparison failed')
    inputs, targets = dataset(201000, 128)
    held, values = dataset(202000, 8)
    folder = ROOT/'models'
    folder.mkdir()
    results = []
    for seed in range(59001,59005):
        model, optimizer = setup(seed, gpu)
        generator = torch.Generator().manual_seed(300000+seed)
        start = time.perf_counter()
        for step in range(1, STEPS+1):
            indices = torch.randint(len(inputs), (BATCH,), generator=generator)
            loss = update(model, optimizer, inputs[indices], targets[indices], gpu)
            if step % 450 == 0:
                row = dict(seed=seed, step=step, brier=loss, seconds=time.perf_counter()-start)
                print(row, flush=True)
                with (folder/'metrics.jsonl').open('a', encoding='utf8') as log:
                    log.write(json.dumps(row)+'\n')
        layers = [(layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist())
                  for layer in model if isinstance(layer, nn.Linear)]
        (folder/f'{seed}.json').write_text(json.dumps(layers, allow_nan=False), encoding='utf8')
        with torch.no_grad():
            output = model(held.to(gpu)).flatten().cpu()
        results.append(dict(seed=seed, brier=float((output-values).square().mean())))
        (folder/'results.json').write_text(json.dumps(dict(device=name, samples=len(inputs), batch=BATCH,
            steps=STEPS, cpu_loss_delta=diff, max_weight_delta=delta, results=results), indent=2), encoding='utf8')
