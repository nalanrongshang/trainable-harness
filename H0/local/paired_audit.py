import csv
import json
import random
import statistics
import sys
from pathlib import Path

import torch
from slack import ROOT, BudgetPolicy, Policy, make, check_replay, episode, execute
from artifacts import test


def interval(values):
    rng = random.Random(601)
    samples = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000))
    return [round(100*value,3) for value in (statistics.mean(values),samples[124],samples[4874])]


def compare(models, kind, candidate, baseline):
    group = [0.]*36
    wins = losses = calls = original_calls = 0
    for name,case in models[candidate]['scores'].items():
        if not name.startswith(kind+'_'):
            continue
        ref = models[baseline]['scores'][name]
        for index,(row,other) in enumerate(zip(case['rows'],ref['rows'],strict=True)):
            delta = int(row['passed'])-int(other['passed'])
            wins += delta>0
            losses += delta<0
            group[index] += delta/6
            calls += len(row['actions'])
            original_calls += len(other['actions'])
    return dict(candidate=candidate,kind=kind,baseline=baseline,wins=wins,losses=losses,
                interval=interval(group),calls=calls,baseline_calls=original_calls)


def run(folder):
    torch.set_num_threads(1)
    test()
    models = json.loads((folder/'results.json').read_text(encoding='utf8'))['models']
    assert len(models)==16
    results = []
    for key,data in models.items():
        net = None
        if key.startswith('budget'):
            net = BudgetPolicy()
            net.load_state_dict(torch.load(folder/f'{key}.pt',weights_only=True))
        elif key.startswith('frozen'):
            net = Policy()
            net.load_state_dict(torch.load(ROOT/'dev08'/f'table{key[-4:]}.pt',weights_only=True))
        for label,case in data['scores'].items():
            kind,slot,fault = label.split('_')
            assert len(case['rows'])==36
            for index,row in enumerate(case['rows']):
                size = 5+index%6
                task = make(index,kind,71000 if kind=='sql' else 91000,size,(0,size,size+4)[int(slot)],int(fault))
                check_replay(task,row)
                if key.startswith('budget') or key=='scan':
                    replayed = episode(task,kind,net)
                else:
                    replayed = execute(kind,task,'table' if net else key,net)
                assert replayed==row,(key,label,index)
            assert case['passed']==sum(row['passed'] for row in case['rows'])
            assert case['calls']==sum(len(row['actions']) for row in case['rows'])
            assert case['timeouts']==sum(row['timeout'] for row in case['rows'])
        for kind in ('sql','zip'):
            scores = [case for label,case in data['scores'].items() if label.startswith(kind+'_')]
            results.append([key,kind,sum(case['passed'] for case in scores),
                            sum(case['calls'] for case in scores),sum(case['timeouts'] for case in scores)])
    contrasts = []
    for kind in ('sql','zip'):
        for seed in range(2107,2113):
            for baseline in ['scan',f'frozen{seed}']:
                contrast = compare(models,kind,f'budget{seed}',baseline)
                contrasts.append(contrast)
                if baseline=='scan':
                    print(kind,seed,contrast['interval'],contrast['wins'],contrast['losses'],flush=True)
    (folder/'contrast.json').write_text(json.dumps(contrasts,indent=2),encoding='utf8')
    with (folder/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['policy','source','passed_of_216','calls','timeouts'])
        writer.writerows(results)
    print('OK',len(results)*216)


if __name__=='__main__':
    run(ROOT/sys.argv[1])
