import functools
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import torch

from artifacts import Store, fixture, grade, test
from model import device
from slack import check_replay, episode
from objects import execute
from train import cpu_state


ROOT = Path(__file__).resolve().parent
PRIOR = [.50,.275,.075,.05,.05,.05]
GRID = 16


def sample(rng):
    return rng.choices(range(6),weights=PRIOR)[0]


def model():
    return torch.nn.Sequential(torch.nn.Linear(1,16),torch.nn.Tanh(),torch.nn.Linear(16,6))


def learn(dev,seed,out):
    rng = random.Random(seed)
    lengths = []
    for _ in range(512):
        hidden = sample(rng)
        goal = rng.randrange(2)
        store = Store('sql',[goal if not hidden else 1-goal],[max(0,hidden-1)])
        tries = 0
        while store.step(0,0)!=goal+1:
            store.step(0,goal+1)
            tries += 1
            assert tries<=5
        assert grade('sql',store.artifact(),[goal])
        store.close()
        lengths.append(tries)
    freq = torch.bincount(torch.tensor(lengths),minlength=6).float()/len(lengths)
    torch.manual_seed(seed)
    net = model().to(dev)
    cpu = model()
    cpu.load_state_dict(cpu_state(net))
    args = dict(lr=.01,eps=1e-6,foreach=False)
    def step(network,opt,inputs,truth):
        opt.zero_grad(set_to_none=True)
        loss = -(truth*network(inputs).log_softmax(-1)).sum()
        loss.backward()
        opt.step()
        return loss.item()
    inputs = torch.ones(1,1)
    baseline = step(cpu,torch.optim.AdamW(cpu.parameters(),**args),inputs,freq)
    opt = torch.optim.AdamW(net.parameters(),**args)
    features,target = inputs.to(dev),freq.to(dev)
    for index in range(120):
        loss = step(net,opt,features,target)
        if index==0:
            errors = [abs(loss-baseline),
                      max((param.grad.cpu()-other.grad).abs().max().item()
                          for param,other in zip(net.parameters(),cpu.parameters())),
                      max((param.detach().cpu()-other.detach()).abs().max().item()
                          for param,other in zip(net.parameters(),cpu.parameters()))]
            assert all(error<1e-4 for error in errors),errors
    cpu.load_state_dict(cpu_state(net))
    with torch.no_grad():
        probs = cpu(inputs).softmax(-1)[0]
        assert (probs-net(features).softmax(-1)[0].cpu()).abs().max().item()<1e-4
    torch.save(cpu.state_dict(),out/f'pool{seed}.pt')
    return dict(freq=freq.tolist(),neural=probs.tolist(),errors=errors,loss=loss,lengths=lengths)


class Planner:
    def __init__(self,dist):
        self.cdf = [sum(dist[:index+1])/sum(dist) for index in range(6)]
        self.solve = functools.lru_cache(None)(self.decide)

    def transition(self,prior,failed,tries):
        clean = self.cdf[0] if not tries else 1.
        fault = self.cdf[tries]
        if failed>=0:
            clean = 1.
            fault = (fault-self.cdf[failed])/(1-self.cdf[failed])
        mass = (GRID-prior)*clean+prior*fault
        positive = round(GRID*prior*fault/mass) if mass else 0
        negative = round(GRID*prior*(1-fault)/(GRID-mass)) if mass<GRID else 0
        return mass/GRID,positive,negative

    def decide(self,size,budget,prior,failed):
        if not size:
            return 1.,0.,0,False
        prev = max(failed,0)
        candidates = []
        for extra in range(min(budget,5-prev)+1):
            tries = prev+extra
            if tries<=failed:
                continue
            prob,yes,no = self.transition(prior,failed,tries)
            value,cost,_,_ = self.solve(size-1,budget-extra,yes,-1)
            candidates.append((prob*value,-extra-cost,extra,False))
            if budget<=extra or tries==5 or prob>=1.:
                continue
            left = budget-extra-1
            good,goodcost,_,_ = self.solve(size-1,left,yes,-1)
            bad,badcost,_,_ = self.solve(size,left,no,tries)
            candidates.append((prob*good+(1-prob)*bad,-extra-1-prob*goodcost-(1-prob)*badcost,extra,True))
        if not candidates:
            return 0.,0.,0,False
        value,negative,extra,inspect = max(candidates,key=lambda row:(round(row[0],10),row[1]))
        return value,-negative,extra,inspect

    def act(self,goals,budget,call):
        left = budget-1
        prior = GRID//2
        for index,goal in enumerate(goals):
            failed = -1
            while left>0:
                _,_,extra,inspect = self.solve(len(goals)-index,left,prior,failed)
                if failed>=0 and extra==0:
                    return
                for _ in range(extra):
                    call(index,goal+1)
                left -= extra
                tries = max(failed,0)+extra
                _,yes,no = self.transition(prior,failed,tries)
                if not inspect:
                    prior = yes
                    break
                left -= 1
                if call(index,0)==goal+1:
                    prior = yes
                    break
                failed = tries
                prior = no


def make(kind,index,level,fault):
    size = 5+index%6
    rng = random.Random((640000 if kind=='sql' else 810000)+index)
    goals = [rng.randrange(2) for _ in range(size)]
    hidden = [sample(rng) for _ in goals]
    initial = [goal if value==0 else 1-goal for goal,value in zip(goals,hidden)]
    failures = [max(0,value-1) if fault else 0 for value in hidden]
    return goals,initial,failures,level*size+1


def control(task,kind,policy):
    goals,initial,failures,budget = task
    store = Store(kind,initial,failures)
    actions = []
    def call(index,operation):
        receipt = store.step(index,operation)
        actions.append([index*3+operation,receipt])
        return receipt
    if policy=='uniform':
        for step in range(budget-1):
            index = step%len(goals)
            call(index,goals[index]+1)
    else:
        policy.act(goals,budget,call)
    assert len(actions)<budget
    actions.append([-1,0])
    passed = grade(kind,store.artifact(),goals)
    store.close()
    return dict(actions=actions,timeout=False,passed=passed)


def run(out):
    test()
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    report = dict(device=name,pools={},summary={},hashes={
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
        for file in ('multi.py','multi.md','artifacts.py','slack.py','objects.py')})
    policies = dict(scan='scan',uniform='uniform',verify='verify',write_check='write_check',oracle=Planner(PRIOR))
    for seed in range(34101,34107):
        fit = learn(dev,seed,out)
        report['pools'][seed] = fit
        for method in ('neural','freq'):
            policies[method+str(seed)] = Planner(fit[method])
        print(seed,fit['neural'],flush=True)
    def save():
        (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    save()
    import gzip
    for key,policy in policies.items():
        scores = {}
        with gzip.open(out/f'{key}.jsonl.gz','wt',encoding='utf8') as stream:
            for kind in ('sql','zip'):
                cells = []
                for level,fault in itertools.product((1,2,3),(False,True)):
                    group = []
                    for index in range(300):
                        task = make(kind,index,level,fault)
                        if key=='scan':
                            row = episode(task,kind)
                        elif key in ('verify','write_check'):
                            row = execute(kind,task,key)
                        else:
                            row = control(task,kind,policy)
                        check_replay(task,row)
                        stream.write(json.dumps([kind,level,fault,index,row])+'\n')
                        group.append([int(row['passed']),len(row['actions']),int(row['timeout'])])
                    cells.append(group)
                scores[kind] = cells
        report['summary'][key] = scores
        print(key,[[sum(row[0] for row in cell) for cell in cells] for cells in scores.values()],flush=True)
        save()


if __name__=='__main__':
    run(ROOT/sys.argv[1])
