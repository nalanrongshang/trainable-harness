import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from artifacts import Store, fixture, grade, test

ROOT = Path(__file__).resolve().parent
CONDITIONS = ('clean','loss','tight')


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(8,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,3))

    def forward(self, features, valid):
        scores = self.scorer(features) - (1-valid.unsqueeze(2))*100.
        return torch.cat([scores.flatten(1),scores[:,0,:1]*0],dim=1)


def features(goals,events,last,budget,reset):
    rows = []
    for index,(goal,event) in enumerate(zip(goals,events)):
        if reset and index != last:
            event = 0
        rows.append([float(goal),1.-goal]+[float(event==value) for value in range(4)]
                    +[len(goals)/(budget-1),1.])
    return rows


def teacher(goals,events,tight):
    pending = []
    for index,(goal,event) in enumerate(zip(goals,events)):
        if tight:
            if not event:
                pending.append(3*index+1+goal)
        elif event in (0,3):
            pending.append(3*index)
        elif event != goal+1:
            pending.append(3*index+1+goal)
    return pending or [-1]


def dataset(reset):
    rng = random.Random(20320)
    data = []
    for index in range(108):
        condition = CONDITIONS[index%3]
        goals,initial,drops,budget = fixture(8000+index,2+index//3%3,condition)
        store = Store('sql',initial,drops)
        events = [0]*len(goals)
        last = -1
        for step in range(budget):
            choices = teacher(goals,events,condition=='tight')
            target = [0.]*13
            for action in choices:
                target[action] = 1/len(choices)
            state = features(goals,events,last,budget,reset)
            data.append((state+[[0.]*8]*(4-len(goals)),[1.]*len(goals)+[0.]*(4-len(goals)),target))
            code = rng.choice(choices)
            if code == -1:
                assert grade('sql',store.artifact(),goals)
                break
            last,operation = divmod(code,3)
            events[last] = store.step(last,operation)
        else:
            raise AssertionError('teacher timeout')
        store.close()
    return tuple(torch.tensor(item) for item in zip(*data))


def update(net,optimizer,batch):
    inputs,valid,labels = batch
    optimizer.zero_grad(set_to_none=True)
    loss = -(net(inputs,valid).log_softmax(-1)*labels).sum(1).mean()
    loss.backward()
    optimizer.step()
    return loss.detach()


def fit(dev,host,seed,constructor=Policy):
    torch.manual_seed(seed)
    model = constructor()
    ref = constructor()
    ref.load_state_dict(model.state_dict())
    model.to(dev)
    options = dict(lr=.006,eps=1e-6,weight_decay=.01,foreach=False)
    opt = torch.optim.AdamW(model.parameters(),**options)
    baseline = update(ref,torch.optim.AdamW(ref.parameters(),**options),host)
    batch = tuple(item.to(dev) for item in host)
    curve = []
    for index in range(240):
        loss = update(model,opt,batch)
        if index == 0:
            err = dict(loss=abs(loss.item()-baseline.item()),
                       grad=max((param.grad.cpu()-other.grad).abs().max().item()
                                for param,other in zip(model.parameters(),ref.parameters())),
                       update=max((param.detach().cpu()-other.detach()).abs().max().item()
                                  for param,other in zip(model.parameters(),ref.parameters())))
            assert all(value<1e-4 for value in err.values()),err
        if index%40 == 0 or index==239:
            curve.append((index,loss.item()))
    ref.load_state_dict({key:val.cpu().clone() for key,val in model.state_dict().items()})
    with torch.no_grad():
        err['final'] = (model(*batch[:2]).cpu()-ref(*host[:2])).abs().max().item()
        assert err['final']<1e-4 and torch.isfinite(loss).item()
    return ref,dict(curve=curve,errors=err)


@torch.no_grad()
def execute(kind,task,mode,model=None):
    goals,initial,drops,budget = task
    store = Store(kind,initial,drops)
    size = len(goals)
    events = [0]*size
    last = -1
    actions = []
    passed = False
    for step in range(budget):
        if model is not None:
            state = features(goals,events,last,budget,mode=='reset')
            scores = model(torch.tensor([state]),torch.ones(1,size))
            action = int(scores.argmax())
            if action == size*3:
                action = -1
        elif mode in ('overwrite','write_check') and step<size:
            action = step*3+1+goals[step]
        elif mode == 'overwrite':
            action = -1
        else:
            action = teacher(goals,events,mode=='switch' and budget==size+1)[0]
        if action == -1:
            actions.append([-1,0])
            passed = grade(kind,store.artifact(),goals)
            break
        last,operation = divmod(action,3)
        events[last] = store.step(last,operation)
        actions.append([action,events[last]])
    store.close()
    return dict(passed=passed,timeout=actions[-1][0]!=-1,actions=actions)


def evaluate(mode,model=None):
    summary = {}
    for kind,base in [('sql',31000),('zip',54000)]:
        for condition in CONDITIONS:
            rows = []
            for index in range(36):
                task = fixture(base+index,5+index%6,condition)
                rows.append(execute(kind,task,mode,model))
            summary[kind+'_'+condition] = dict(passed=sum(row['passed'] for row in rows),
                calls=sum(len(row['actions']) for row in rows),timeouts=sum(row['timeout'] for row in rows),rows=rows)
    return summary


def run(out,backend='amd'):
    test()
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    if backend == 'amd':
        from model import device
        dev,name = device()
    elif backend == 'cuda':
        if not torch.cuda.is_available() or '5080' not in torch.cuda.get_device_name(0):
            raise RuntimeError('RTX 5080 required')
        torch.backends.cuda.matmul.allow_tf32 = False
        dev,name = torch.device('cuda'),torch.cuda.get_device_name(0)
    else:
        raise ValueError(backend)
    report = dict(device=name,torch=str(torch.__version__),models={},hashes={
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in ['objects.py','objects.md','artifacts.py']})
    print(name,flush=True)
    def record(key,scores,**metadata):
        print(key,[case['passed'] for case in scores.values()],flush=True)
        report['models'][key] = dict(scores=scores,**metadata)
        (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    for mode in ('overwrite','verify','write_check','switch'):
        record(mode,evaluate(mode))
    for mode in ('table','reset'):
        host = dataset(mode=='reset')
        for seed in range(2107,2113):
            start = time.perf_counter()
            key = mode+str(seed)
            net,stats = fit(dev,host,seed)
            torch.save(net.state_dict(),out/f'{key}.pt')
            record(key,evaluate(mode,net),**stats,seconds=time.perf_counter()-start)


if __name__ == '__main__':
    run(ROOT/sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'amd')
