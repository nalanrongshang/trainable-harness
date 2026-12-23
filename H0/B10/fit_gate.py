import json
import random

import torch
from torch import nn

from routes import ROOT, Router, candidates, routes
from gate import proposal, context, solver
from world import STOP_UNREACHABLE, execute, workload


def examples(cost_aware=False):
    rng = random.Random(1540000)
    inputs, labels, costs = [], [], []
    for seed in range(1540000,1543000):
        policy = Router('fixed')
        for job, _, outcomes in workload(seed, ('normal','local','global','mixed')[seed%4]):
            policy.begin(job)
            solve = job.planner(policy.rates)

            def choose(state,allowed):
                plans = routes(job,state,policy.rates)
                options = candidates(allowed,plans)
                if not options:
                    return STOP_UNREACHABLE
                fast = proposal(options,plans)
                if len(options) == 1 or len(plans)==1:
                    return fast
                best, values = solve(state)
                if cost_aware:
                    reference = solver(job,policy.rates)
                    if abs(reference(state)[0]-best) > 1e-10:
                        raise ValueError('Inconsistent planner')
                    costs.append(reference.cache_info().misses)
                    reference.cache_clear()
                inputs.append(context(job,state,policy.rates,plans,options,fast))
                labels.append(max(0.,best-dict(values)[fast]))
                return fast if rng.random() < .5 else max(values,key=lambda item:item[1])[0]

            row = execute(job,choose,outcomes.__getitem__)
            solve.cache_clear()
            policy.finish(row['events'])
    return torch.tensor(inputs),torch.tensor(labels),torch.tensor(costs,dtype=torch.float) if cost_aware else None


def train(seed, inputs, labels, costs=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(inputs.shape[1],12),nn.Tanh(),nn.Linear(12,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.005)
    for step in range(1800):
        indices = torch.randint(len(labels),(512,))
        target = labels[indices]
        pred = model(inputs[indices]).flatten()
        if costs is None:
            loss = nn.functional.binary_cross_entropy_with_logits(pred,target)
        else:
            weights = costs[indices]
            loss = nn.functional.binary_cross_entropy_with_logits(pred,target/weights,weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(inputs).flatten()
        if costs is None:
            threshold = torch.quantile(logits,2/3)
        else:
            order = logits.argsort(descending=True)
            index = torch.searchsorted(costs[order].cumsum(0),costs.sum()*.2)
            threshold = logits[order[index]]
        model[2].bias.sub_(threshold)
    layers = [[layer.weight.tolist(),layer.bias.tolist()] for layer in (model[0],model[2])]
    output = dict(seed=seed,steps=1800,count=len(labels),threshold=threshold.item(),layers=layers)
    path = ROOT/'rankers'/f'{seed}.json'
    path.write_text(json.dumps(output,allow_nan=False),encoding='utf8')
    print(seed,len(labels),threshold.item(),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = examples()
    for seed in range(63001,63004):
        train(seed,*data)
