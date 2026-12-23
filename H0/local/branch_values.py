import hashlib
import json
import sys
from collections import Counter,defaultdict

import torch
from ledger import token
from mixed import ROOT, clock, fit, assess, totals
from sync_env import Sync, WORLDS, ACTIONS
from model import device


def dataset():
    store = Sync()
    rows = []

    def visit(worlds,budget,prefix,states):
        options = []
        for code in ACTIONS:
            groups = defaultdict(list)
            wins = 0
            calls = len(worlds)
            for world,drops in worlds:
                store.reset(world,drops)
                for prior in prefix:
                    store.step(prior)
                result = store.step(code)
                if code==8:
                    wins += int(result)
                elif len(states)<budget:
                    groups[result].append((world,drops))
            for receipt,children in groups.items():
                event = token(code,receipt,budget-len(states),budget)
                successes,cost = visit(children,budget,prefix+[code],states+[event])
                wins += successes
                calls += cost
            options.append((wins,-calls))
        optimum = max(options)
        if optimum[0]:
            labels = [float(option==optimum)/options.count(optimum) for option in options]
            rows.append((states,labels))
        return optimum[0],-optimum[1]

    for budget,modes in [(4,[0]),(6,[0,1])]:
        worlds = [(world,drop) for world in WORLDS for drop in modes]
        wins,cost = visit(worlds,budget,[],[token(None,0,budget,budget)])
        assert wins==len(worlds)
        print(budget,wins,cost,flush=True)
    store.db.close()
    counts = Counter(len(states) for states,_ in rows)
    print('depths',counts,flush=True)
    inputs = torch.zeros(len(rows),6,16)
    labels = torch.zeros(len(rows),6,5)
    for index,(states,target) in enumerate(rows):
        inputs[index,:len(states)] = torch.tensor(states)
        labels[index,len(states)-1] = torch.tensor(target)/counts[len(states)]
    return (clock(inputs,'table'),labels),dict(counts)


def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    host,counts = dataset()
    report = dict(device=name,counts=counts,torch=str(torch.__version__),models={},hashes={
        filename:hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
        for filename in ['branch_values.py','branch_values.md','mixed.py','sync_env.py']})
    for seed in range(2107,2113):
        key = 'table'+str(seed)
        net,stats = fit('table',seed,dev,host)
        torch.save(net.state_dict(),out/f'{key}.pt')
        rows = assess(net,'table')
        summary = totals(rows)
        report['models'][key] = dict(rows=rows,summary=summary,**stats)
        print(key,summary,flush=True)
        (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run(ROOT/sys.argv[1])
