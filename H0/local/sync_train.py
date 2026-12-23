import hashlib
import sys
import time
from pathlib import Path

import torch
from model import Controller, Unrolled, device
from sync_env import CASES, evaluate, log_policy, reactive_bound, training_set
from train import cpu_state, save

ROOT = Path(__file__).resolve().parent


def objective(net, batch, reset):
    inputs, labels, membership = batch
    log_paths = (log_policy(net, inputs, reset) * labels).sum(2).sum(1)
    success = log_paths.exp().reshape(1, -1) @ membership
    return -success.log().mean(), success


def update(net, optimizer, batch, reset):
    optimizer.zero_grad(set_to_none=True)
    loss, _ = objective(net, batch, reset)
    loss.backward()
    optimizer.step()
    return loss.detach()


def fit(out, dev, batch, host, seed, reset, key, eps=1e-8):
    started = time.perf_counter()
    torch.manual_seed(seed)
    net = Unrolled().to(dev)
    cpu = Controller()
    initial = cpu_state(net)
    cpu.load_state_dict(initial)
    options = dict(lr=.006, weight_decay=.01, foreach=False, eps=eps)
    optimizer = torch.optim.AdamW(net.parameters(), **options)
    cpuopt = torch.optim.AdamW(cpu.parameters(), **options)
    cpu_loss = update(cpu, cpuopt, host, reset)
    curve = []
    for step in range(240):
        loss = update(net, optimizer, batch, reset)
        if step == 0:
            updated = cpu_state(net)
            grad = max((actual.grad.cpu()-expected.grad).abs().max().item() for actual, expected
                       in zip(net.parameters(), cpu.parameters()) if actual.grad is not None)
            diff = max((item-cpu.state_dict()[name]).abs().max().item() for name, item in updated.items())
            errors = dict(grad=grad, update=diff, loss=abs(loss.item()-cpu_loss.item()))
            change = (updated['enc.weight'] - initial['enc.weight']).abs().max().item()
            assert change > 0 and net.enc.weight.grad.cpu().norm().item() > 0
            assert all(error < 1e-4 for error in errors.values()), errors
        if step % 40 == 0:
            curve.append([step, loss.item()])
    cpu.load_state_dict(cpu_state(net))
    with torch.no_grad():
        cpu_loss, rates = objective(cpu, host, reset)
        gpu_loss, gpu_rates = objective(net, batch, reset)
        errors['final'] = (rates-gpu_rates.cpu()).abs().max().item()
        assert errors['final'] < 1e-4 and torch.isfinite(gpu_loss).item()
        curve.append([240, gpu_loss.item()])
    torch.save(cpu.state_dict(), out/f'{key}.pt')
    return dict(scores=evaluate(cpu, reset), cleared=evaluate(cpu, True) if not reset else None,
                errors=errors, change=change, curve=curve, rates=rates[0].tolist(),
                seconds=time.perf_counter()-started)


def run(out, eps=1e-8):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev, name = device()
    host, counts = training_set(list(CASES.values())[:3])
    batch = tuple(item.to(dev) for item in host)
    files = [ROOT/file for file in ('sync_env.py', 'sync_train.py', 'sync_protocol.md', 'model.py',
                                    'train.py', 'ledger.py', '../partner/controller.py')]
    results = dict(device=name, torch=str(torch.__version__), counts=counts, eps=eps,
                   hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                   reactive4=reactive_bound(), rule=evaluate(), submit=evaluate(scripted=lambda *_: 8), models={})
    print(name, counts, results['reactive4'], flush=True)
    save(out/'start.json', results)
    for seed in (2107, 2108, 2109):
        for reset in (False, True):
            key = ('reset' if reset else 'gru') + str(seed)
            row = fit(out, dev, batch, host, seed, reset, key, eps)
            results['models'][key] = row
            print(key, row['errors'], row['curve'][-1], [case['passed'] for case in row['scores'].values()], flush=True)
            save(out/'results.json', results)


if __name__ == '__main__':
    run(ROOT/sys.argv[1])
