import hashlib
import json
import sys
import time

import torch

from artifacts import test
from objects import fit
from paired_audit import compare
from slack import BudgetPolicy, ROOT, check_replay, episode, make, training_data


class RelativePolicy(BudgetPolicy):
    def forward(self, features, valid):
        goal,other,written,zero,one,count,remaining,bias = features.unbind(2)
        match = other*zero+goal*one
        mismatch = goal*zero+other*one
        relative = torch.stack([bias,bias*0,written,match,mismatch,count,remaining,bias],dim=2)
        scores = self.scorer(relative)-(1-valid.unsqueeze(2))*100.
        inspect,same,different,submit = scores.unbind(2)
        write_zero = other*same+goal*different
        write_one = goal*same+other*different
        choices = torch.stack([inspect,write_zero,write_one],dim=2)
        return torch.cat([choices.flatten(1),submit.max(1,keepdim=True).values],dim=1)


def check_symmetry(net):
    features,valid,_ = training_data()
    opposite = features.clone()
    opposite[:,:,[0,1,3,4]] = features[:,:,[1,0,4,3]]
    with torch.no_grad():
        original = net(features,valid)
        flipped = net(opposite,valid)
        assert torch.equal(original[:,-1],flipped[:,-1])
        assert torch.equal(original[:,:-1].reshape(-1,3),flipped[:,:-1].reshape(-1,3)[:,[0,2,1]])


def assess(net,fresh):
    scores = {}
    for kind,base in [('sql',141000 if fresh else 71000),('zip',171000 if fresh else 91000)]:
        for slot in range(3):
            for fault in (False,True):
                rows = []
                for index in range(36):
                    size = index%6+5
                    task = make(index,kind,base,size,(0,size,size+4)[slot],fault)
                    row = episode(task,kind,net)
                    check_replay(task,row)
                    rows.append(row)
                label = f'{kind}_{slot}_{int(fault)}'
                scores[label] = dict(passed=sum(row['passed'] for row in rows),calls=sum(len(row['actions']) for row in rows),
                                     timeouts=sum(row['timeout'] for row in rows),rows=rows)
    return scores


def run(out,backend):
    test()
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
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
        ['symmetric.py','symmetric.md','objects.py','slack.py','artifacts.py','paired_audit.py']})
    def record(key,net,**stats):
        fresh = assess(net,True)
        previous = assess(net,False) if key.startswith('relative') else None
        report['models'][key] = dict(scores=fresh,previous=previous,**stats)
        if key != 'scan':
            stats = [compare(report['models'],kind,key,'scan') for kind in ('sql','zip')]
            report['models'][key]['comparisons'] = stats
        print(key,[(sum(value['passed'] for tag,value in source.items() if tag.startswith(kind)),
                     sum(value['calls'] for tag,value in source.items() if tag.startswith(kind)))
                    for source in (fresh,previous) if source for kind in ('sql','zip')],flush=True)
        (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    print(name,flush=True)
    record('scan',None)
    host = training_data()
    for seed in range(2107,2113):
        old = BudgetPolicy()
        old.load_state_dict(torch.load(ROOT/'dev09'/f'budget{seed}.pt',weights_only=True))
        record('budget'+str(seed),old)
        start = time.perf_counter()
        net,stats = fit(dev,host,seed,constructor=RelativePolicy)
        check_symmetry(net)
        torch.save(net.state_dict(),out/f'relative{seed}.pt')
        record('relative'+str(seed),net,seconds=time.perf_counter()-start,**stats)


if __name__ == '__main__':
    run(ROOT/sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'amd')
