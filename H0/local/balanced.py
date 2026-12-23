import hashlib
import json
import sys
import torch
from mixed import ROOT, assess, totals
from model import device
from robust_terminal import build_data, train


def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name = device()
    inputs,labels,membership,counts = build_data()
    support = labels[:,0].T @ membership
    eligible = (support>0).all(1).nonzero().flatten().tolist()
    assert len(eligible)>0
    grouped = torch.cat([membership*labels[:,0,action,None] for action in eligible],dim=1)
    print(name,eligible,grouped.shape,flush=True)
    result = dict(device=name,counts=counts,eligible=eligible,support=support.tolist(),models={},
                  hashes={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
                          ['balanced.py','robust_terminal.py','sync_env.py','mixed.py','sync_train.py']})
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
