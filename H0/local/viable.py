import hashlib
import json
import sys
from collections import defaultdict

import torch

from audit_local import replay
from ledger import token
from mixed import ROOT, assess, clock, totals
from model import device
from robust_terminal import train
from sync_env import ACTIONS, WORLDS, Sync


def dataset():
    env = Sync()
    def expand(group,prefix,states,budget):
        options = []
        for code in ACTIONS:
            if len(states)==budget and code!=8:
                continue
            split = defaultdict(list)
            for column,world,drops in group:
                env.reset(world,drops)
                for action in prefix:
                    env.step(action)
                split[env.step(code)].append((column,world,drops))
            if code==8:
                if False not in split:
                    options.append((states,prefix+(8,),group))
                continue
            supported = []
            for receipt,members in split.items():
                event = token(code,receipt,budget-len(states),budget)
                solutions = expand(members,prefix+(code,),states+[event],budget)
                if not solutions:
                    break
                supported.extend(solutions)
            else:
                options.extend(supported)
        return options

    rows = []
    for budget,modes,offset in [(4,[0],0),(6,[0,1],4)]:
        worlds = [(offset+4*drop+index,world,drop) for drop in modes for index,world in enumerate(WORLDS)]
        rows.extend(expand(worlds,(),[token(None,0,budget,budget)],budget))
    env.db.close()
    inputs = torch.zeros(len(rows),6,16)
    labels = torch.zeros(len(rows),6,5)
    membership = torch.zeros(len(rows),12)
    for index,(states,actions,group) in enumerate(rows):
        inputs[index,:len(states)] = torch.tensor(states)
        for step,code in enumerate(actions):
            labels[index,step,ACTIONS.index(code)] = 1.
        for column,world,drop in group:
            assert replay(world,actions,drop)[1]
            membership[index,column] = 1.
    return clock(inputs,'table'),labels,membership


def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    inputs,labels,membership = dataset()
    support = labels[:,0].T @ membership
    eligible = (support>0).all(1).nonzero().flatten().tolist()
    grouped = torch.cat([membership*labels[:,0,action,None] for action in eligible],dim=1)
    print(name,eligible,grouped.shape,flush=True)
    result = dict(device=name,eligible=eligible,support=support.tolist(),models={},
                  hashes={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
                          ['viable.py','viable.md','robust_terminal.py','sync_env.py','mixed.py','sync_train.py']})
    for label,group in [('joint',grouped),('mixed',torch.cat([membership,grouped],dim=1))]:
        host = (inputs,labels,group)
        batch = tuple(item.to(dev) for item in host)
        for seed in range(2107,2113):
            key = label+str(seed)
            model,stats = train(dev,seed,host,batch)
            torch.save(model.state_dict(),out/f'{key}.pt')
            rows = assess(model,'table')
            summary = totals(rows)
            result['models'][key] = dict(rows=rows,summary=summary,**stats)
            print(key,summary,flush=True)
            (out/'results.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run(ROOT/sys.argv[1])
