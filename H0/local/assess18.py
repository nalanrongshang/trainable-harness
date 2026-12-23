import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from repair18 import Release, SEEDS, MODELS, FIXED, ROOT, TRUE, digest, reload_model, sample, save

METHODS = MODELS + FIXED
KINDS = ('sql', 'zip')
CELLS = [(False, 11), (False, 12), (True, 11), (True, 12)]


def task(kind, split, index):
    rng = np.random.default_rng([18101, split, KINDS.index(kind), index])
    case = sample(rng, 4, index % 2 == 1)
    return case, sorted(rng.choice(4, size=2, replace=False).tolist())


def load(out):
    report = json.loads((out/'training.json').read_text())
    assert report['steps'] == 240
    assert all(digest(ROOT/key) == value for key, value in report['sources'].items())
    models = {}
    for seed in SEEDS:
        row = report['pools'][str(seed)]
        models[seed] = row['controls']
        for mode in MODELS:
            path = out/f'{seed}-{mode}.pt'
            assert digest(path) == row['models'][mode]['sha']
            models[seed][mode] = reload_model(path, mode)
    return models


@torch.no_grad()
def decisions(early, late, models):
    first, last = torch.tensor(early), torch.tensor(late)
    plans = {}
    for seed, row in models.items():
        choices = {mode: row[mode](first, last).numpy() for mode in MODELS}
        for mode, matrix in [('svd', row['svd']), ('oracle', TRUE)]:
            choices[mode] = ((early @ matrix)*late).sum(-1)
        choices.update(retry=np.full(len(first), -1), refresh=np.ones(len(first)),
                       count=np.full(len(first), row['count']))
        plans[seed] = {key:(values > 0).astype(int).tolist() for key, values in choices.items()}
    return plans


def begin(env):
    first = [env.step(index, 'apply')[1] for index in range(4)]
    results = [env.step(index, 'inspect') for index in range(4)]
    invalid = [index for index, (status, _) in enumerate(results) if status == 'bad']
    return np.stack(first), np.stack([value for _, value in results]), invalid


def run(kind, case, broken, budget, repair):
    env = Release(kind, case, broken)
    _, _, invalid = begin(env)
    trace = []
    pending = []
    for index in invalid:
        action = repair[index]
        status = env.step(index, ('retry', 'refresh')[action])[0]
        trace.append((index, action, status))
        if status == 'bad':
            pending.append(index)
    for index in pending:
        if 9 + len(trace) == budget:
            break
        action = 1-repair[index]
        trace.append((index, action, env.step(index, ('retry', 'refresh')[action])[0]))
    passed = env.submit()
    remaining = set(broken)
    for index, action, status in trace:
        assert index in remaining
        if action == case[2][index]:
            remaining.remove(index)
        assert status == ('bad' if index in remaining else 'ok')
    assert passed == (not remaining) and 9 + len(trace) <= budget
    return [int(passed), 9+len(trace), trace]


def evaluate(out, models, split, count, kind):
    started = time.perf_counter()
    scores = {mode:np.zeros((6, count, 4, 2), dtype=int) for mode in METHODS}
    with gzip.open(out/f'cases{split}_{kind}.jsonl.gz','xt', encoding='utf8') as stream:
        for index in range(count):
            case, faults = task(kind, split, index)
            env = Release(kind, case, faults)
            first, last, invalid = begin(env)
            assert not env.submit() and invalid == faults
            plans = decisions(first, last, models)
            traces = {}
            for slot, seed in enumerate(SEEDS):
                for mode, choices in plans[seed].items():
                    for cell, (fault, budget) in enumerate(CELLS):
                        broken = faults if fault else []
                        key = str(cell) + ''.join(str(choices[position]) for position in broken)
                        if key not in traces:
                            traces[key] = run(kind, case, broken, budget, choices)
                        scores[mode][slot, index, cell] = traces[key][:2]
            stream.write(json.dumps([index, faults, plans, traces])+'\n')
    summary = {mode:dict(rate=float(rows[...,0].mean()), calls=int(rows[...,1].sum()),
                         cells=rows[...,0].mean(axis=(0,1)).tolist(),
                         pools=rows[...,0].mean(axis=(1,2)).tolist()) for mode,rows in scores.items()}
    print(kind, split, {key:round(row['rate'],5) for key,row in summary.items()}, flush=True)
    return scores, dict(methods=summary, seconds=time.perf_counter()-started)


def compare(proposed, baseline):
    delta = proposed[...,0]-baseline[...,0]
    by_group = delta.mean(axis=(0,2))
    rng = np.random.default_rng(18077)
    intervals = np.quantile(rng.choice(by_group, (10000,len(by_group))).mean(axis=1), [.025,.975])
    cost = proposed[...,1]-baseline[...,1]
    return dict(gain=float(delta.mean()), ci=intervals.tolist(), pools=delta.mean(axis=(1,2)).tolist(),
                calls_delta=int(cost.sum()), wide_calls_delta=int(cost[:,:,3].sum()),
                tight_calls_equal=bool((cost[:,:,2]==0).all()), tight_gain=float(delta[:,:,2].mean()),
                wide_gain=float(delta[:,:,3].mean()), shifted=float(delta[:,1::2].mean()),
                original=float(delta[:,::2].mean()), normal_loss=int((delta[:,:,:2]<0).sum()),
                repaired=int((delta>0).sum()), broken=int((delta<0).sum()),
                pooled_pass=int(proposed[...,0].sum()), comparison_pass=int(baseline[...,0].sum()),
                pooled_calls=int(proposed[...,1].sum()), comparison_calls=int(baseline[...,1].sum()))


def local(row):
    return (row['gain'] >= .02 and row['ci'][0]>0 and min(row['pools'])>0 and row['normal_loss']==0
            and row['tight_calls_equal'] and row['tight_gain']>0 and row['wide_calls_delta']<=0
            and row['shifted']>0 and row['original']>0)


def assess(out):
    torch.set_num_threads(1)
    models = load(out)
    selection = dict(script=digest(Path(__file__)), training=digest(out/'training.json'), dev={}, best={})
    for kind in KINDS:
        _, report = evaluate(out, models, 0, 120, kind)
        selection['dev'][kind] = report
        methods = report['methods']
        selection['best'][kind] = min((key for key in METHODS if key not in ('rank4','oracle')),
                                      key=lambda key:(-methods[key]['rate'], methods[key]['calls'], key))
    save(out/'selection.json',selection)
    print(selection['best'],flush=True)
    results = dict(selection=digest(out/'selection.json'), formal=False, held={})
    for kind, best in selection['best'].items():
        scores, report = evaluate(out, models, 1, 600, kind)
        row = compare(scores['rank4'],scores[best])
        results['held'][kind] = dict(best=best, paired=row, mechanism=local(row), **report)
        print(kind, row, flush=True)
    save(out/'results.json',results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    assess(parser.parse_args().out)
