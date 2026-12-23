import hashlib
import itertools
import json
import sys
from collections import defaultdict

import torch

from audit_local import replay
from ledger import token
from mixed import ROOT, EventTable, assess, clock, totals
from model import device
from sync_env import ACTIONS, Sync, WORLDS
from sync_train import objective, update
from train import cpu_state


def build_data():
    env = Sync()
    rows = []
    counts = [0]*12
    original = [0]*12
    for budget,offset,drops in [(4,0,[0]),(6,4,[0,1])]:
        for length in range(budget):
            for actions in itertools.product(ACTIONS[:-1],repeat=length):
                branches = defaultdict(list)
                for drop,world in itertools.product(drops,WORLDS):
                    column = offset+4*drop+WORLDS.index(world)
                    env.reset(world,drop)
                    receipts = tuple(env.step(action) for action in actions)
                    passed = env.step(8)
                    assert replay(world,actions+(8,),drop)==(list(receipts),passed)
                    original[column] += int(passed)
                    branches[receipts].append((column,passed))
                for receipts,outcomes in branches.items():
                    if not all(passed for _,passed in outcomes):
                        continue
                    states = [token(None,0,budget,budget)]
                    for step,(action,receipt) in enumerate(zip(actions,receipts)):
                        states.append(token(action,receipt,budget-step-1,budget))
                    columns = [column for column,_ in outcomes]
                    rows.append((states,actions+(8,),columns))
                    for column in columns:
                        counts[column] += 1
    env.db.close()
    assert min(counts)>0
    assert original==json.loads((ROOT/'dev11/results.json').read_text(encoding='utf8'))['counts']
    inputs = torch.zeros(len(rows),6,16)
    labels = torch.zeros(len(rows),6,5)
    membership = torch.zeros(len(rows),12)
    for index,(states,actions,columns) in enumerate(rows):
        inputs[index,:len(states)] = torch.tensor(states)
        membership[index,columns] = 1.
        for step,action in enumerate(actions):
            labels[index,step,ACTIONS.index(action)] = 1.
    return clock(inputs,'table'),labels,membership,counts


def train(dev,seed,host,batch):
    torch.manual_seed(seed)
    model = EventTable().to(dev)
    reference = EventTable()
    reference.load_state_dict(cpu_state(model))
    options = dict(lr=.006,eps=1e-6,weight_decay=.01,foreach=False)
    opt = torch.optim.AdamW(model.parameters(),**options)
    baseline = update(reference,torch.optim.AdamW(reference.parameters(),**options),host,False)
    curve = []
    for step in range(240):
        loss = update(model,opt,batch,False)
        if step==0:
            errors = dict(loss=abs(baseline.item()-loss.item()),
                          grad=max((actual.grad.cpu()-other.grad).abs().max().item() for actual,other
                                   in zip(model.parameters(),reference.parameters())),
                          update=max((actual.detach().cpu()-other.detach()).abs().max().item()
                                     for actual,other in zip(model.parameters(),reference.parameters())))
            assert all(value<1e-4 for value in errors.values()),errors
        if step%40==0:
            curve.append([step,loss.item()])
    reference.load_state_dict(cpu_state(model))
    with torch.no_grad():
        final,rates = objective(reference,host,False)
        _,actual = objective(model,batch,False)
        errors['final'] = (actual.cpu()-rates).abs().max().item()
        assert errors['final']<1e-4 and torch.isfinite(final).item()
    curve.append([240,final.item()])
    return reference,dict(errors=errors,curve=curve,rates=rates[0].tolist())


def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    inputs,labels,membership,counts = build_data()
    report = dict(device=name,torch=str(torch.__version__),counts=counts,models={},hashes={
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
        ['robust_terminal.py','robust_terminal.md','mixed.py','sync_env.py','sync_train.py']})
    print(name,counts,flush=True)
    for mode,discount in [('robust',0.),('cost',.3)]:
        weights = membership * (-discount*labels.sum(2).sum(1)).exp()[:,None]
        host = (inputs,labels,weights)
        batch = tuple(item.to(dev) for item in host)
        for seed in range(2107,2113):
            key = mode+str(seed)
            net,info = train(dev,seed,host,batch)
            torch.save(net.state_dict(),out/f'{key}.pt')
            rows = assess(net,'table')
            summary = totals(rows)
            report['models'][key] = dict(summary=summary,rows=rows,**info)
            print(key,summary,flush=True)
            (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run(ROOT/sys.argv[1])
