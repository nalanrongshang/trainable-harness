"""AMD training with atomic, resumable CPU checkpoints."""
import json
import math
import os
import time
from pathlib import Path

import torch
import torch_directml

from policy import ROOT, Controller
from samples import generate


def save(path, item):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(item, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    return value


def setup(config, device):
    torch.manual_seed(config['seed'])
    model = Controller(config['width'], config['depth']).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)


def update(model, opt, example, device):
    inputs, graph, target, mask = [item.to(device) for item in example]
    opt.zero_grad(set_to_none=True)
    scores = model(inputs, graph).sigmoid()
    loss = ((scores-target).square()*mask).sum()/mask.sum()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
    opt.step()
    value = float(loss.detach().cpu())
    if not math.isfinite(value+float(norm.cpu())):
        raise ArithmeticError('Non-finite update')
    return value


def verify(device):
    config = dict(seed=60000, width=48, depth=4)
    cpu, adam = setup(config, 'cpu')
    gpu, opt = setup(config, device)
    sample = generate(173111, 64)
    delta = abs(update(cpu, adam, sample, 'cpu')-update(gpu, opt, sample, device))
    error = max(float((left.detach()-right.detach().cpu()).abs().max())
                for left, right in zip(cpu.parameters(), gpu.parameters()))
    print('CPU check', delta, error, flush=True)
    if not (delta < 1e-4 and error < .00025):
        raise RuntimeError('CPU mismatch')
    return dict(loss_delta=delta, max_weight_delta=error)


def train(folder, config, device, dataset, deadline=math.inf):
    folder.mkdir(exist_ok=True)
    checkpoint = folder/'model.pt'
    model, opt = setup(config, device)
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['config'] != config:
            raise ValueError('Resume mismatch')
        model.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        start = saved['step']
    started = time.perf_counter()
    for index in range(start, config['steps']):
        generator = torch.Generator().manual_seed(config['seed']*100000+index)
        if callable(dataset):
            example = dataset(index, generator)
        else:
            selected = torch.randint(len(dataset[0]), (config['batch'],), generator=generator)
            example = [array.index_select(0, selected) for array in dataset]
        loss = update(model, opt, example, device)
        step = index+1
        stop = (ROOT/'STOP').exists() or time.time() >= deadline
        if step % 250 == 0 or step == config['steps'] or stop or step == 10:
            temp = folder/'model.partial'
            torch.save(dict(config=config, step=step, net=portable(model.state_dict()),
                            opt=portable(opt.state_dict())), temp)
            temp.replace(checkpoint)
        if step % 100 == 0 or step == config['steps'] or stop or step in (start+1, 10):
            elapsed = time.perf_counter()-started
            row = dict(job=folder.name, pid=os.getpid(), step=step, loss=loss, total=config['steps'],
                       samples_s=round((step-start)*config['batch']/elapsed), timestamp=time.time())
            save(folder/'status.json', row)
            with (folder/'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row)+'\n')
            if step % 500 == 0 or step in (start+1, 10, config['steps']) or stop:
                print(row, flush=True)
        if stop:
            return False
    return True


def backend():
    torch.set_num_threads(4)
    device = torch_directml.device(0)
    name = torch_directml.device_name(0).strip(chr(0))
    print(name, flush=True)
    if 'AMD' not in name:
        raise RuntimeError(name)
    return device, name


if __name__ == '__main__':
    device, name = backend()
    comparison = verify(device)
    folder = ROOT/'main'
    folder.mkdir(exist_ok=True)
    save(folder/'backend.json', dict(device=name, **comparison))
    data = generate(1200000, 49152)
    for seed in range(60001, 60005):
        settings = dict(seed=seed, width=48, depth=4, batch=1024, steps=2400, dataset=1200000)
        if not train(folder/str(seed), settings, device, data):
            break
