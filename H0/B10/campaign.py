"""Bounded AMD queue with per-arm reports and paired next-batch evaluations."""
import argparse
import ctypes
import hashlib
import json
import msvcrt
import os
import shutil
import time
import traceback
from datetime import datetime
from statistics import mean, stdev

import torch

from evaluate import CONDITIONS, trial
from policy import ROOT, load_model
from samples import generate
from train import backend, save, train, verify

OUT = ROOT/'campaign01'


def iso(moment):
    return datetime.fromtimestamp(moment).astimezone().isoformat(timespec='seconds')


def plan():
    for stage, steps, width, batch in [('pilot',3600,80,2048), ('scale',9600,128,4096)]:
        for seed in range(61001,61005):
            for name, depth, returns in [('graph4',4,False),('graph7',7,False),('rollout',7,True)]:
                yield f'{stage}-{seed}-{name}', dict(seed=seed, steps=steps, width=width, batch=batch,
                    depth=depth, returns=returns, refresh=1200, dataset=1300000+(seed-61001)*30,
                    samples=32768 if stage == 'pilot' else 65536)


class Stream:
    def __init__(self, config):
        self.config = config
        self.block = -1
        self.data = None

    def __call__(self, index, generator):
        config = self.config
        block = index//config['refresh']
        if block != self.block:
            self.data = None
            self.data = generate(config['dataset']+block, config['samples'], diverse=True)
            self.block = block
        indices = torch.randint(config['samples'], (config['batch'],), generator=generator)
        examples = [item.index_select(0, indices) for item in self.data]
        draw = torch.rand(examples[2].shape, generator=generator)
        if config['returns']:
            examples[2] = (draw < examples[2]).float()
        return examples


def check(folder, config):
    checkpoint = folder/'model.pt'
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if saved['config'] != config or saved['step'] != config['steps']:
        raise ValueError(folder)
    for item in saved['opt']['state'].values():
        if int(item['step']) != config['steps'] or not all(torch.isfinite(value).all() for value in item.values()):
            raise ArithmeticError(folder)
    model = load_model(checkpoint)
    if not all(torch.isfinite(value).all() for value in model.parameters()):
        raise ArithmeticError(folder)
    return model, hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def evaluate(folder, config, deadline):
    model, digest = check(folder, config)
    progress = folder/'evaluation.json'
    result = json.loads(progress.read_text()) if progress.exists() else dict(sha256=digest, conditions={})
    if digest != result['sha256']:
        raise ValueError('Evaluation weights changed')
    torch.set_num_threads(1)
    try:
        for condition in CONDITIONS:
            if condition in result['conditions']:
                continue
            data = {}
            for mode in ('learner', 'reset', 'feasible', 'prior', 'counts'):
                policy = mode if mode in ('prior','counts') else (model, mode=='reset')
                rows = []
                for seed in range(1350100,1350116):
                    if (ROOT/'STOP').exists() or time.time() >= deadline:
                        return False
                    row, events = trial(seed, condition, policy, large=True, feasible=mode=='feasible')
                    rows.append(row)
                data[mode] = dict(passed=sum(row['passed'] for row in rows),
                                  late=sum(row['late'] for row in rows), calls=sum(row['calls'] for row in rows),
                                  spent=sum(row['spent'] for row in rows), batches=rows)
            for mode in data:
                differences = [(main['passed']-ref['passed'])*100/24
                               for main,ref in zip(data['learner']['batches'],data[mode]['batches'])]
                data[mode].update(delta_pp=mean(differences), paired_se=stdev(differences)/4)
            result['conditions'][condition] = data
            save(progress, result)
        result['config'] = config
        save(folder/'complete.json', result)
        return True
    finally:
        torch.set_num_threads(4)


def summary():
    lines = ['# B10 持续实验记录', '', '每行覆盖四种条件，每种 16 批，每批 24 次任务。分母 1536。各训练种子按相同评测种子复验。',
             '空历史组每次作业前清除历史。预算检查组排除即使后续全部成功也无法交付的动作，若无可行方案则按模型继续。', '',
             '| 组别 | 图网络 | 空历史 | 预算检查 | 静态规划 | 计数规划 |', '|---|---:|---:|---:|---:|---:|']
    count = 0
    for name, config in plan():
        path = OUT/name/'complete.json'
        if path.exists():
            data = json.loads(path.read_text())['conditions']
            totals = [sum(entry[mode]['passed'] for entry in data.values())
                      for mode in ('learner','reset','feasible','prior','counts')]
            lines.append('| '+name+' | '+' | '.join(map(str,totals))+' |')
            count += 1
    if not count:
        lines.append('')
        lines.append('首组完成训练和评测后自动填入。')
    temp = OUT/'progress.tmp'
    temp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    temp.replace(OUT/'progress.md')
    return count


def supervise(resume):
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        state = OUT/'status.json'
        if state.exists() and not resume:
            raise RuntimeError('Use --resume for existing campaign')
        if (ROOT/'STOP').exists():
            raise RuntimeError('STOP present')
        start = time.time()
        deadline = start+8*3600
        details = dict(pid=os.getpid(), start=iso(start), deadline=iso(deadline), total=len(list(plan())),
                       completed=summary(), active=None)
        def report(phase):
            save(state, dict(**details, phase=phase, checked=iso(time.time())))
        keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
        details['awake'] = bool(keep_awake(0x80000001))
        try:
            report('verify')
            device, name = backend()
            details.update(device=name, verification=verify(device))
            for job, config in plan():
                folder = OUT/job
                details.update(active=job)
                if (folder/'complete.json').exists():
                    _, digest = check(folder, config)
                    if digest != json.loads((folder/'complete.json').read_text())['sha256']:
                        raise ValueError(job)
                    continue
                if time.time() >= deadline or (ROOT/'STOP').exists():
                    report('paused')
                    return
                if shutil.disk_usage(ROOT).free < 1024**3:
                    raise OSError('Disk space below 1 GiB')
                print(iso(time.time()),job,config,flush=True)
                report('training')
                if not train(folder,config,device,Stream(config),deadline):
                    report('paused')
                    return
                report('evaluating')
                if not evaluate(folder,config,deadline):
                    report('paused')
                    return
                details.update(completed=summary())
                report('verified')
            details.update(active=None)
            report('complete')
        except BaseException:
            details['error'] = traceback.format_exc()
            report('failed')
            raise
        finally:
            keep_awake(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    supervise(parser.parse_args().resume)
