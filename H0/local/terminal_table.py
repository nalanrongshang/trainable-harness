import hashlib
import json
import sys
import time

import torch

from mixed import ROOT, EventTable, clock, assess, totals
from sync_env import CASES, training_set
from sync_train import objective, update
from train import cpu_state


def run(out,backend):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    if backend=='amd':
        from model import device
        dev,name = device()
    elif backend=='cuda' and torch.cuda.is_available() and '5080' in torch.cuda.get_device_name(0):
        torch.backends.cuda.matmul.allow_tf32 = False
        dev,name = torch.device('cuda'),torch.cuda.get_device_name(0)
    else:
        raise RuntimeError('device unavailable')
    report = dict(device=name,torch=str(torch.__version__),models={},hashes={
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
        for file in ['terminal_table.py','mixed.py','sync_env.py','sync_train.py','ledger.py']})
    (inputs,labels,membership),counts = training_set(list(CASES.values())[:3])
    report['counts'] = counts
    host = (clock(inputs,'table'),labels,membership)
    batch = tuple(item.to(dev) for item in host)
    print(name,counts,flush=True)
    for seed in range(2107,2113):
        for kind in ('table','reset'):
            start = time.perf_counter()
            key = kind+str(seed)
            reset = kind=='reset'
            torch.manual_seed(seed)
            model = EventTable().to(dev)
            ref = EventTable()
            ref.load_state_dict(cpu_state(model))
            options = dict(lr=.006,eps=1e-6,weight_decay=.01,foreach=False)
            opt = torch.optim.AdamW(model.parameters(),**options)
            baseline = update(ref,torch.optim.AdamW(ref.parameters(),**options),host,reset)
            curve = []
            for index in range(240):
                loss = update(model,opt,batch,reset)
                if index==0:
                    errors = dict(loss=abs(loss.item()-baseline.item()),
                                  grad=max((param.grad.cpu()-other.grad).abs().max().item()
                                           for param,other in zip(model.parameters(),ref.parameters())),
                                  update=max((param.detach().cpu()-other.detach()).abs().max().item()
                                             for param,other in zip(model.parameters(),ref.parameters())))
                    assert all(value<1e-4 for value in errors.values()),errors
                if index%40==0:
                    curve.append((index,loss.item()))
            ref.load_state_dict(cpu_state(model))
            with torch.no_grad():
                final,rates = objective(ref,host,reset)
                _,gpu_rates = objective(model,batch,reset)
                errors['final'] = (rates-gpu_rates.cpu()).abs().max().item()
                assert errors['final']<1e-4 and torch.isfinite(final).item()
            curve.append((240,final.item()))
            torch.save(ref.state_dict(),out/f'{key}.pt')
            rows = assess(ref,kind)
            summary = totals(rows)
            report['models'][key] = dict(summary=summary,rows=rows,curve=curve,rates=rates[0].tolist(),
                                         errors=errors,seconds=time.perf_counter()-start)
            print(key,summary,curve[-1],flush=True)
            (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run(ROOT/sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'amd')
