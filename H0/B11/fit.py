"""Train a shared scorer on small graphs and export standard-library inference weights."""
import argparse
import json
import math
import random
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor

from control import ROOT,features
from problems import problem,CASES,receipt


def block(start):
    rng = random.Random(start)
    pairs = []
    for seed in range(start,start+512):
        task,hidden = problem(seed,CASES[seed%4],'small')
        solve = task.planner()
        state = task.start
        while not state.ready & task.goal:
            choices,plans = task.options(state)
            if not choices:
                break
            if len(choices)==1:
                action = choices[0]
            else:
                values = solve(state)[1]
                vectors = {index:features(task,state,index,plans) for index in choices}
                for left,right in combinations(choices,2):
                    gap = values[left]-values[right]
                    if abs(gap)>1e-7:
                        pairs.append((vectors[left],vectors[right],gap))
                action = rng.choice(choices) if rng.random()<.5 else max(values,key=values.get)
            outcome = receipt(hidden,action,bool(state.pending>>action & 1))
            state = task.advance(state,action,outcome)
        solve.cache_clear()
    return pairs


def train(device_name):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    if device_name=='amd':
        import torch_directml
        device = torch_directml.device(0)
        device_name = torch_directml.device_name(0).strip(chr(0))
        if 'AMD' not in device_name:
            raise RuntimeError(device_name)
    else:
        device = torch.device(device_name)
    print('Device',device_name,flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for chunk in pool.map(block,range(1700000,1700000+32768,512)) for row in chunk]
    left,right,gap = [torch.tensor(values,dtype=torch.float32) for values in zip(*rows)]
    print('Training pairs',len(rows),flush=True)
    output = ROOT/'models'
    output.mkdir(exist_ok=True)

    def setup(seed,target):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(left.shape[1],48),nn.Tanh(),nn.Linear(48,24),
                              nn.Tanh(),nn.Linear(24,1)).to(target)
        return model,torch.optim.AdamW(model.parameters(),lr=.003,foreach=False)

    def update(model,optimizer,indices,target):
        pair = torch.cat([left.index_select(0,indices),right.index_select(0,indices)]).to(target)
        sign = gap.index_select(0,indices).sign().to(target)
        weight = gap.index_select(0,indices).abs().to(target)
        first,second = model(pair).flatten().chunk(2)
        margin = (first-second)*sign
        loss = (weight*nn.functional.softplus(-margin)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.detach()

    for seed in range(65001,65005):
        model,optimizer = setup(seed,device)
        generator = torch.Generator().manual_seed(seed)
        losses = []
        for step in range(1,3001):
            indices = torch.randint(len(rows),(4096,),generator=generator)
            loss = update(model,optimizer,indices,device)
            if step==1:
                reference,adam = setup(seed,'cpu')
                check = update(reference,adam,indices,'cpu')
                error = max(float((cpu.detach()-gpu.detach().cpu()).abs().max())
                            for cpu,gpu in zip(reference.parameters(),model.parameters()))
                if not (abs(loss.cpu().item()-check.item())<1e-4 and error<.0005):
                    raise ArithmeticError((error,loss.item(),check.item()))
            if step%500==0:
                losses.append(loss.cpu().item())
                if not math.isfinite(losses[-1]):
                    raise ArithmeticError('Training loss')
                print(seed,step,losses[-1],flush=True)
        layers = [[layer.weight.detach().cpu().tolist(),layer.bias.detach().cpu().tolist()]
                  for layer in (model[0],model[2],model[4])]
        result = dict(seed=seed,steps=step,device=device_name,first_step_error=error,
                      pairs=len(rows),losses=losses,layers=layers)
        path = output/f'{seed}.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
        temp.replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','amd','cuda'],default='cpu')
    train(parser.parse_args().device)
