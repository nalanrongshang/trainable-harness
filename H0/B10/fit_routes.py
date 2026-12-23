"""Imitate differences in expected final delivery probability on small graphs."""
import json
from itertools import combinations
import random

import torch
from torch import nn

from routes import ROOT, Router, routes, candidates, features
from world import workload, execute, STOP_UNREACHABLE


def dataset():
    rng = random.Random(1500000)
    pairs = []
    for seed in range(1500000,1502000):
        policy = Router('fixed')
        for job, _, outcomes in workload(seed, ('normal','local','global','mixed')[seed%4]):
            policy.begin(job)
            solve = job.planner(policy.rates)

            def choose(state, allowed):
                plans = routes(job,state,policy.rates)
                options = candidates(allowed,plans)
                if not options:
                    return STOP_UNREACHABLE
                if len(options) == 1:
                    return options[0]
                values = dict(solve(state)[1])
                vectors = {index:features(job,state,policy.rates,plans,index) for index in options}
                for left,right in combinations(options,2):
                    gap = values[left]-values[right]
                    if abs(gap) > 1e-7:
                        pairs.append((vectors[left], vectors[right], gap))
                return rng.choice(options) if rng.random() < .5 else max(options,key=values.get)

            row = execute(job,choose,outcomes.__getitem__)
            solve.cache_clear()
            policy.finish(row['events'])
    return [torch.tensor(values) for values in zip(*pairs)]


def train(seed, data):
    torch.manual_seed(seed)
    left,right,gap = data
    model = nn.Sequential(nn.Linear(left.shape[1],16),nn.Tanh(),nn.Linear(16,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
    losses = []
    for step in range(1800):
        indices = torch.randint(len(gap),(512,))
        delta = (model(left[indices])-model(right[indices])).flatten()
        target = gap[indices]
        loss = (nn.functional.softplus(-delta*target.sign())*target.abs()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step+1)%300 == 0:
            losses.append(loss.item())
    layers = [[layer.weight.tolist(),layer.bias.tolist()] for layer in (model[0],model[2])]
    output = dict(seed=seed,pairs=len(gap),steps=1800,losses=losses,layers=layers)
    path = ROOT/'rankers'/f'{seed}.json'
    path.write_text(json.dumps(output,allow_nan=False),encoding='utf8')
    print(seed,len(gap),losses,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    (ROOT/'rankers').mkdir(exist_ok=True)
    data = dataset()
    for seed in range(62001,62004):
        train(seed,data)
