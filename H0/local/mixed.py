import hashlib
import json
import sys
import time

import torch
from torch import nn
from model import Controller, Unrolled, device
from branch_train import ROOT, examples
from sync_env import ACTIONS, WORLDS, Sync, log_policy
from audit_local import replay
from ledger import token
from train import cpu_state, save


class EventTable(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(5, 8)
        self.readout = nn.Sequential(nn.Linear(88, 96), nn.Tanh(), nn.Linear(96, 64), nn.Tanh())
        self.operation = nn.Linear(64, 5)
        self.target = nn.Linear(64, 8)

    def forward(self, inputs, reset=False):
        table = inputs.new_zeros((inputs.shape[0], 9, 8))
        codes = self.encode(inputs[:, :, 9:14]).tanh()
        history = []
        for event, code in zip(inputs.unbind(1), codes.unbind(1)):
            address = event[:, :9, None]
            if reset:
                table = torch.zeros_like(table)
            table = table + address * (code[:, None, :] - table)
            history.append(table.flatten(1))
        hidden = self.readout(torch.cat([inputs, torch.stack(history, 1)], 2))
        return self.operation(hidden), self.target(hidden).reshape(*hidden.shape[:2],4,2), None


def build(kind, native=False):
    if kind in ('table','reset'):
        return EventTable()
    if kind in ('gru','inverse'):
        return Controller() if native else Unrolled()
    raise ValueError(kind)


def clock(inputs, kind):
    if kind == 'gru':
        return inputs
    result = inputs.clone()
    remaining = (inputs[..., 14]*inputs[..., 15]*16).round()
    result[..., 14] = (remaining > 0).float()/remaining.clamp(min=1)
    result[..., 15] = 0.
    return result


def learn(model, opt, tensors, reset):
    features, labels = tensors
    opt.zero_grad(set_to_none=True)
    loss = -(log_policy(model, features, reset)*labels).sum()/labels.sum()
    loss.backward()
    opt.step()
    return loss.detach()


def fit(kind, seed, dev, host, steps=240):
    torch.manual_seed(seed)
    net = build(kind).to(dev)
    cpu = build(kind, True)
    initial = cpu_state(net)
    cpu.load_state_dict(initial)
    args = dict(lr=.006,eps=1e-6,weight_decay=.01,foreach=False)
    opt = torch.optim.AdamW(net.parameters(), **args)
    refopt = torch.optim.AdamW(cpu.parameters(), **args)
    reset = kind == 'reset'
    ref = learn(cpu, refopt, host, reset)
    tensors = tuple(item.to(dev) for item in host)
    curve = []
    for step in range(steps):
        loss = learn(net, opt, tensors, reset)
        if step == 0:
            after = cpu_state(net)
            errors = dict(loss=abs(loss.item()-ref.item()),
                          update=max((after[key]-item).abs().max().item() for key,item in cpu.state_dict().items()),
                          grad=max((param.grad.cpu()-other.grad).abs().max().item() for param,other
                                   in zip(net.parameters(),cpu.parameters()) if param.grad is not None))
            assert max((after[key]-item).abs().max().item() for key,item in initial.items()) > 0
            assert all(value < 1e-4 for value in errors.values()), errors
        if step % 40 == 0 or step == steps-1:
            curve.append([step,loss.item()])
    cpu.load_state_dict(cpu_state(net))
    with torch.no_grad():
        final = log_policy(cpu,host[0],reset)
        errors['final'] = (final-log_policy(net,tensors[0],reset).cpu()).abs().max().item()
        assert errors['final'] < 1e-4 and torch.isfinite(final).all(), errors
    return cpu, dict(curve=curve, errors=errors, parameters=sum(item.numel() for item in cpu.parameters()))


@torch.no_grad()
def assess(net, kind):
    env = Sync()
    records = []
    for budget in (4,6,8,10,12,14,16,7,9,11,13):
        for drops in sorted({0,(budget-4)//2}):
            for first in (-1,0,1):
                for world in WORLDS:
                    env.reset(world,drops)
                    states = []
                    actions = []
                    receipts = []
                    receipt = 0
                    passed = False
                    for index in range(budget):
                        states.append(token(actions[-1] if actions else None, receipt,budget-index,budget))
                        if first >= 0 and index == 0:
                            code = first
                        else:
                            inputs = clock(torch.tensor([states]), kind)
                            logits = log_policy(net,inputs,kind=='reset')
                            code = ACTIONS[int(logits[0,-1].argmax())]
                        actions.append(code)
                        receipt = env.step(code)
                        if code == 8:
                            passed = receipt
                            break
                        receipts.append(receipt)
                    assert replay(world,actions,drops) == (receipts,passed)
                    records.append(dict(world=world,first=first,budget=budget,drops=drops,
                                        actions=actions,receipts=receipts,passed=passed))
    env.db.close()
    return records


def totals(rows):
    columns = {}
    for label, check in [('fit', lambda row: row['budget'] in (4,6)),
                         ('repair',lambda row: row['budget'] in (10,12,14,16) and row['drops'] and
                          row['world'][0]!=row['world'][1]),
                         ('clean',lambda row: row['budget'] in (10,12,14,16) and not row['drops']),
                         ('odd',lambda row: row['budget']%2)]:
        columns[label] = [sum(row['passed'] for row in rows if row['first']==first and check(row))
                          for first in (-1,0,1)]
    return columns


def run(out, seeds, kinds):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    base = ROOT/'dev05/branch/results.json'
    teachers = json.loads(base.read_text(encoding='utf8'))['teachers']
    inputs,labels = examples(teachers['asc'])
    other,extra = examples(teachers['desc'])
    inputs,labels = torch.cat([inputs,other]),torch.cat([labels,extra])
    report = dict(device=name,torch=str(torch.__version__),seeds=seeds,kinds=kinds,models={},
                  files={file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                         for file in [ROOT/'mixed.py',ROOT/'mixed.md',base]})
    print(name,flush=True)
    for seed in seeds:
        for kind in kinds:
            key = kind+str(seed)
            start = time.perf_counter()
            net,info = fit(kind,seed,dev,(clock(inputs,kind),labels))
            torch.save(net.state_dict(),out/f'{key}.pt')
            rows = assess(net,kind)
            summary = totals(rows)
            report['models'][key] = dict(**info,rows=rows,summary=summary,seconds=time.perf_counter()-start)
            print(key,summary,flush=True)
            save(out/'results.json',report)


if __name__ == '__main__':
    run(ROOT/sys.argv[1],list(range(2107,2110)),['gru','inverse','table','reset'])
