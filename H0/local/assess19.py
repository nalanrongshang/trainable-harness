import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from assess18 import CELLS, KINDS, METHODS, compare, decisions, load, run, task
from repair18 import ROOT, Release, SEEDS, digest, save
from schedule19 import TEACHER, compile_policy, states

SHIFT = np.linalg.qr(np.random.default_rng(99981).normal(size=(16,16)))[0] / 4
STRATEGIES = ['learned','fixed'] + ['dp_'+mode for mode in METHODS]


def generate(kind,split,index):
    case, faults = task(kind,split,index)
    if split == 4:
        early, late, _, goals = case
        rng = np.random.default_rng([1951,index,KINDS.index(kind)])
        response = ((early @ SHIFT)*late).sum(1) + rng.normal(scale=.15,size=4)
        case = (early,late,response>0,goals)
    return case, faults


def execute(kind,case,broken,budget,policy,repair):
    env = Release(kind,case,broken)
    phases = [0]*4
    found = 0
    history = []
    for left in range(budget,0,-1):
        state = tuple(phases.count(code) for code in range(4))+(found,left)
        code = policy[state]
        if code == 4:
            passed = env.submit()
            history.append([state,-1,'submit',int(passed)])
            return [int(passed),len(history),0,history]
        if code not in phases:
            history.append([state,-1,code,'invalid'])
            continue
        index = phases.index(code)
        if code < 2:
            action = ('apply','inspect')[code]
        else:
            action = ('retry','refresh')[repair[index] ^ int(code==3)]
        receipt, _ = env.step(index,action)
        if code == 1 and receipt == 'bad':
            found += 1
        phases[index] = 4 if receipt=='ok' else code+1
        history.append([state,index,action,receipt])
    env.store.close()
    return [0,budget,1,history]


def schedules(out):
    states()
    report = json.loads((out/'training.json').read_text())
    assert all(digest(ROOT/key)==value for key,value in report['sources'].items())
    policies = {}
    for seed in SEEDS:
        path = out/f'{seed}-schedule.pt'
        assert digest(path)==report['pools'][str(seed)]['sha']
        policies[seed] = compile_policy(path)[0]
    return policies


def evaluate(out,models,policies,split,count,kind):
    started = time.perf_counter()
    rows = {name:np.zeros((6,count,4,3),dtype=int) for name in STRATEGIES}
    with gzip.open(out/f'cases{split}_{kind}.jsonl.gz','xt',encoding='utf8') as stream:
        for index in range(count):
            case, faults = generate(kind,split,index)
            plans = decisions(case[0],case[1],models)
            traces,refs = {},{}
            for slot,seed in enumerate(SEEDS):
                refs[seed] = {}
                for name in STRATEGIES:
                    mode = name[3:] if name.startswith('dp_') else 'rank4'
                    choices = plans[seed][mode]
                    policy = policies[seed] if name=='learned' else TEACHER
                    source = 'fixed' if name=='fixed' else 'dp' if policy==TEACHER else str(seed)
                    refs[seed][name] = []
                    for cell,(fault,budget) in enumerate(CELLS):
                        broken = faults if fault else []
                        key = source+'-'+str(cell)+''.join(str(choices[position]) for position in broken)
                        if key not in traces:
                            if source == 'fixed':
                                passed,calls,trace = run(kind,case,broken,budget,choices)
                                traces[key] = [passed,calls,0,trace]
                            else:
                                traces[key] = execute(kind,case,broken,budget,policy,choices)
                        refs[seed][name].append(key)
                        rows[name][slot,index,cell] = traces[key][:3]
            stream.write(json.dumps([index,faults,plans,traces,refs])+'\n')
    summary = {name:dict(rate=float(values[...,0].mean()),calls=int(values[...,1].sum()),
                         timeouts=int(values[...,2].sum()),cells=values[...,0].mean(axis=(0,1)).tolist(),
                         pools=values[...,0].mean(axis=(1,2)).tolist()) for name,values in rows.items()}
    print(kind,split,{name:round(row['rate'],5) for name,row in summary.items()},flush=True)
    return rows,dict(methods=summary,seconds=time.perf_counter()-started)


def assess(base,out):
    torch.set_num_threads(1)
    models = load(base)
    policies = schedules(out)
    selection = dict(script=digest(Path(__file__)),training=digest(out/'training.json'),
                     repair=digest(base/'training.json'),inputs=digest(ROOT/'assess18.py'),dev={},best={},alternate={})
    for kind in KINDS:
        _,report = evaluate(out,models,policies,2,120,kind)
        selection['dev'][kind] = report
        methods = report['methods']
        order = sorted((name for name in STRATEGIES if name not in ('learned','dp_oracle')),
                       key=lambda name:(-methods[name]['rate'],methods[name]['calls'],name))
        selection['best'][kind] = order[0]
        selection['alternate'][kind] = next(name for name in order if name not in ('fixed','dp_rank4'))
    save(out/'selection.json',selection)
    results = dict(selection=digest(out/'selection.json'),formal=False,held={},stress={})
    for split,count,section in [(3,600,'held'),(4,300,'stress')]:
        for kind in KINDS:
            rows,report = evaluate(out,models,policies,split,count,kind)
            best,alt = selection['best'][kind],selection['alternate'][kind]
            paired = compare(rows['learned'],rows[best])
            contrast = compare(rows['dp_rank4'],rows[alt])
            fixed = compare(rows['learned'],rows['fixed'])
            print(kind,best,paired['gain'],alt,contrast['gain'],fixed['gain'],flush=True)
            results[section][kind] = dict(best=best,paired=paired,alternate=alt,contrast=contrast,
                                          vs_fixed=fixed,**report)
    save(out/'results.json',results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    assess(args.base,args.out)
