import argparse
import json
import math
import msvcrt
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path

import torch

from local_backend import amd, make, original, root, source, step, verify

queue = [(54004, 'prefix', 'original')] + [
    (seed, mode, branch) for seed in (54005, 54006)
    for branch in ('mixed', 'original') for mode in ('gru', 'prefix')
]
replications = [
    (seed, mode, branch) for seed in range(54001, 54005)
    for branch in ('mixed', 'original') for mode in ('gru', 'prefix')
    if (seed, mode, branch) not in queue
]


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    return value


def checkpoint(path, name, config, net, optimizer, completed):
    temp = path.with_suffix('.partial')
    torch.save(dict(config=config, name=name, step=completed, net=portable(net.state_dict()),
                    opt=portable(optimizer.state_dict())), temp)
    temp.replace(path)


def restore(path, name, config, net, optimizer):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['config'] != config or saved['name'] != name or not 0 < saved['step'] <= config['steps']:
        raise ValueError(path)
    net.load_state_dict(saved['net'])
    net.requires_grad_(True)
    optimizer.load_state_dict(saved['opt'])
    return saved['step']


def train(folder, config, device, seed, mode, branch):
    name = f'{seed}-{mode}-{branch}'
    path = folder / (name + '.pt')
    report = folder / (name + '.json')
    if report.exists():
        record = json.loads(report.read_text(encoding='utf8'))
        if record['config'] != config or record['checkpoint'] != original.sha(path):
            raise ValueError(name)
        return
    torch.manual_seed(seed)
    net, optimizer = make(mode, device)
    start = restore(path, name, config, net, optimizer) if path.exists() else 0
    print(now(), name, 'start', start, flush=True)
    clock = time.perf_counter()
    last = start
    for index in range(start, config['steps']):
        if (folder / 'STOP').exists():
            if index:
                checkpoint(path, name, config, net, optimizer, index)
            raise SystemExit('Paused by STOP')
        example = original.batch(seed, index, config['batch'], 'cpu', branch)
        loss, norm = step(net, optimizer, mode, example, config['micro'], device)
        if not math.isfinite(loss + norm):
            raise ArithmeticError((name, index, loss, norm))
        count = index + 1
        if count % 100 == 0 or count in (10, config['steps']):
            checkpoint(path, name, config, net, optimizer, count)
        if count % 20 == 0 or count in (start + 1, 10, config['steps']):
            rate = (count - last) * config['batch'] / (time.perf_counter() - clock)
            status = dict(time=now(), pid=os.getpid(), model=name, step=count, loss=loss, grad_norm=norm,
                          seq_s=round(rate, 1), completed=len(list(folder.glob('54*.json'))),
                          total_models=2 if config['smoke'] else len(replications if config.get('replicate') else queue))
            print(json.dumps(status), flush=True)
            with (folder / 'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(status, allow_nan=False) + '\n')
            original.save(folder / 'status.json', status)
            last = count
            clock = time.perf_counter()
    del net, optimizer
    reference, _ = original.make(mode, 'cpu')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    reference.load_state_dict(saved['net'])
    tests, tools = original.evaluate(reference, mode, 'cpu', config['smoke'])
    original.save(report, dict(config=config, model=name, checkpoint=original.sha(path), tests=tests, tools=tools))
    print(now(), name, 'tool passes', sum(case['passed'] for case in tools), 'of', len(tools), flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--replicate', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(5)
    device, name = amd()
    folder = root / ('amd_smoke' if args.smoke else 'amd_run01')
    if args.replicate:
        folder = root / 'amd_replications01'
    folder.mkdir(exist_ok=args.resume)
    lock = (folder / 'train.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    config = dict(device=name, source=source, torch=str(torch.__version__), backend='DirectML',
                  precision='float32', generator='cpu', evaluation='cpu', batch=64 if args.smoke else 8192,
                  micro=32 if args.smoke else 1024, steps=3 if args.smoke else 4000, smoke=args.smoke,
                  adapter=original.sha(root / 'local_backend.py'))
    config_file = folder / 'config.json'
    if args.replicate:
        config['replicate'] = True
    if args.resume:
        if json.loads(config_file.read_text()) != config:
            raise ValueError('Incompatible resume configuration')
    else:
        original.save(config_file, config)
    print(now(), config, flush=True)
    for mode in ('prefix', 'gru'):
        verify(mode, device)
    jobs = replications if args.replicate else queue
    for seed, mode, branch in (jobs[:2] if args.smoke else jobs):
        train(folder, config, device, seed, mode, branch)
        with zipfile.ZipFile(folder / 'results.partial', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in [config_file, folder / 'metrics.jsonl', *sorted(folder.glob('54*.json'))]:
                archive.write(path, path.name)
        (folder / 'results.partial').replace(folder / 'results.zip')
    status = json.loads((folder / 'status.json').read_text())
    status.update(completed=len(list(folder.glob('54*.json'))), finished=now())
    original.save(folder / 'status.json', status)
    print(now(), 'completed', flush=True)


if __name__ == '__main__':
    main()
