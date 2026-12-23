import argparse
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import time

import torch
from torch import nn

from repair18 import SEEDS, ROOT, device, digest, save

TEACHER = {}


@lru_cache(None)
def solve(new, pending, bad, switch, found, left):
    unseen = new + pending
    fault_prob = 1. if found else comb(unseen,2)/(6+comb(unseen,2))
    success = 0. if new+bad+switch or (found and found<2) else 1.-fault_prob if not found else 1.
    choices = [(success, -1., 4)]
    def action(code, *branches):
        passed, cost = 0., 1.
        for probability, state in branches:
            if probability:
                value, calls = solve(*state, left-1)
                passed += probability*value
                cost += probability*calls
        choices.append((passed, -cost, code))
    if left > 1:
        if new:
            action(0,(1.,(new-1,pending+1,bad,switch,found)))
        if pending:
            risk = fault_prob*(2-found)/unseen
            action(1,(risk,(new,pending-1,bad+1,switch,found+1)),
                   (1.-risk,(new,pending-1,bad,switch,found)))
        if bad:
            action(2,(.75,(new,pending,bad-1,switch,found)),
                   (.25,(new,pending,bad-1,switch+1,found)))
        if switch:
            action(3,(1.,(new,pending,bad,switch-1,found)))
    value, negcost, code = max(choices, key=lambda row:(round(row[0],10),round(row[1],10),-row[2]))
    TEACHER[(new,pending,bad,switch,found,left)] = code
    return value, -negcost


def states():
    for budget in (11,12):
        solve(4,0,0,0,0,budget)
    keys = sorted(TEACHER)
    features = torch.tensor(keys,dtype=torch.float32)/torch.tensor([4.,4.,2.,2.,2.,12.])
    return keys, features, torch.tensor([TEACHER[key] for key in keys])


def network():
    return nn.Sequential(nn.Linear(6,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,5))


def optimize(net, features, labels, steps):
    optimizer = torch.optim.AdamW(net.parameters(),lr=.01,foreach=False,eps=1e-6)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(features),labels)
        loss.backward()
        optimizer.step()
        if step == 0:
            first = torch.cat([loss.detach().reshape(1).cpu()] +
                              [value.detach().cpu().flatten().clone() for param in net.parameters()
                               for value in (param.grad,param)])
    return first, float(loss.detach().cpu())


def compile_policy(path):
    keys, features, labels = states()
    model = network()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.no_grad():
        logits = model(features)
        assert torch.isfinite(logits).all()
        actions = logits.argmax(-1)
    return dict(zip(keys,actions.tolist())), int((labels!=actions).sum())


def fit(out, backend):
    dev, name = device(backend)
    out.mkdir(exist_ok=False)
    keys, features, labels = states()
    report = dict(device=name, states=len(keys), steps=600, pools={}, sources={
        file:digest(ROOT/file) for file in ('schedule19.py','dev19_plan.md')})
    for seed in SEEDS:
        started = time.perf_counter()
        torch.manual_seed(seed)
        net = network()
        reference = network()
        reference.load_state_dict(net.state_dict())
        expected, _ = optimize(reference,features,labels,1)
        net.to(dev)
        actual, loss = optimize(net,features.to(dev),labels.to(dev),600)
        error = float((actual-expected).abs().max())
        assert error < 1e-4, error
        path = out/f'{seed}-schedule.pt'
        torch.save({key:value.cpu() for key,value in net.state_dict().items()},path)
        policy, mistakes = compile_policy(path)
        with torch.no_grad():
            assert net(features.to(dev)).cpu().argmax(-1).tolist() == list(policy.values())
        report['pools'][str(seed)] = dict(sha=digest(path),errors=mistakes,loss=loss,first_error=error,
                                        seconds=time.perf_counter()-started)
        print(seed,len(keys),report['pools'][str(seed)],flush=True)
        save(out/'training.json',report)
    if backend == 'cuda':
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    save(out/'training.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--backend',required=True)
    args = parser.parse_args()
    fit(args.out,args.backend)
