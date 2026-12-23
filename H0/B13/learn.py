"""Shared pairwise action ranking from belief-state dynamic programming."""
import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

from cases import scenario,environment
from harness import ROOT,features


def sample(params):
    start,charge = params
    pairs = []
    rng = random.Random(start)
    for seed in range(start,start+256):
        job,hidden = scenario(seed)
        solve = job.planner(charge)
        state = job.start
        invoke = environment(hidden)
        while True:
            options,plans = job.choices(state)
            if not options:
                break
            if len(options)==1:
                action = options[0]
            else:
                values = solve(state)[1]
                vectors = {option:features(job,state,option,plans) for option in options}
                for left,right in combinations(options,2):
                    delta = values[left]-values[right]
                    if abs(delta)>1e-7:
                        pairs.append((vectors[left],vectors[right],delta))
                action = max(options,key=values.get) if rng.random()<.5 else rng.choice(options)
            state = job.transition(state,action,invoke(action.index,action.query,state.ready))
        solve.cache_clear()
    return pairs


def train(target,cost=False):
    import torch
    from torch import nn
    torch.set_num_threads(3)
    name = target
    if target=='amd':
        import torch_directml
        device = torch_directml.device(0)
        name = torch_directml.device_name(0).strip(chr(0))
        if 'AMD' not in name:
            raise RuntimeError(name)
    else:
        device = torch.device(target)
    print(name,flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks = [(start,.01 if cost else 0.) for start in range(2200000,2200000+32768,256)]
        rows = [pair for chunk in pool.map(sample,tasks) for pair in chunk]
    count = len(rows)
    left,right,delta = [torch.tensor(column,dtype=torch.float32) for column in zip(*rows)]
    del rows
    print('action pairs',count,flush=True)
    folder = ROOT/'models'
    folder.mkdir(exist_ok=True)

    def setup(seed,backend):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(left.shape[1],48),nn.Tanh(),nn.Linear(48,24),
                              nn.Tanh(),nn.Linear(24,1)).to(backend)
        return model,torch.optim.AdamW(model.parameters(),lr=.004,foreach=False)

    def update(model,opt,indices,backend):
        inputs = torch.cat([left.index_select(0,indices),right.index_select(0,indices)]).to(backend)
        margins = delta.index_select(0,indices)
        opt.zero_grad(set_to_none=True)
        first,second = model(inputs).flatten().chunk(2)
        loss = (nn.functional.softplus(-(first-second)*margins.sign().to(backend))*margins.abs().to(backend)).mean()
        loss.backward()
        opt.step()
        return loss.detach().cpu().item()

    first_seed = 69001 if cost else 68001
    for seed in range(first_seed,first_seed+4):
        model,opt = setup(seed,device)
        generator = torch.Generator().manual_seed(seed)
        losses = []
        for step in range(1,2401):
            indices = torch.randint(count,(4096,),generator=generator)
            value = update(model,opt,indices,device)
            if step==1:
                reference,adam = setup(seed,'cpu')
                base = update(reference,adam,indices,'cpu')
                error = max(float((actual.detach().cpu()-expected.detach()).abs().max())
                            for actual,expected in zip(model.parameters(),reference.parameters()))
                if not (abs(base-value)<1e-4 and error<.001):
                    raise ArithmeticError((error,base,value))
            if not math.isfinite(value):
                raise ArithmeticError('Nonfinite update')
            if step%600==0:
                losses.append(value)
                print(seed,step,value,flush=True)
        layers = [[item.weight.detach().cpu().tolist(),item.bias.detach().cpu().tolist()]
                  for item in (model[0],model[2],model[4])]
        result = dict(seed=seed,steps=step,device=name,pairs=count,first_error=error,losses=losses,layers=layers)
        path = folder/f'{seed}.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
        temp.replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu',choices=['cpu','amd','cuda'])
    parser.add_argument('--cost',action='store_true')
    args = parser.parse_args()
    train(args.device,args.cost)
