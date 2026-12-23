import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch
from assess18 import CELLS, KINDS, load
from assess19 import SHIFT, STRATEGIES, generate, schedules, execute
from repair18 import SEEDS, Release, save, digest
from schedule19 import TEACHER


def online(kind,case,broken,budget,policy,model):
    env = Release(kind,case,broken)
    buckets = [list(range(4)),[],[],[]]
    early,late,attempts = {},{},{}
    found = 0
    actions = []
    for left in range(budget,0,-1):
        state = list(map(len,buckets))+[found,left]
        code = policy[tuple(state)]
        if code == 4:
            passed = int(env.submit())
            actions.append([state,-1,'submit',passed])
            return [passed,len(actions),0,actions]
        if not buckets[code]:
            actions.append([state,-1,code,'invalid'])
            continue
        index = min(buckets[code])
        buckets[code].remove(index)
        if code < 2:
            name = ('apply','inspect')[code]
        else:
            if code == 2:
                logit = model(torch.tensor(early[index]),torch.tensor(late[index]))
                attempts[index] = int(logit.item()>0)
            name = ('retry','refresh')[attempts[index] ^ int(code==3)]
        status,value = env.step(index,name)
        if code == 0:
            early[index] = value
        if code == 1:
            late[index] = value
            found += int(status=='bad')
        if status != 'ok':
            buckets[code+1].append(index)
        actions.append([state,index,name,status])
    env.store.close()
    return [0,budget,1,actions]


@torch.no_grad()
def audit(base,out):
    torch.set_num_threads(1)
    models = load(base)
    policies = schedules(out)
    result = json.loads((out/'results.json').read_text())
    assert result['selection']==digest(out/'selection.json')
    report = dict(causal=0,recount=0,corrected_stress_oracle={},traces={})
    for split,total,section in ((2,120,'dev'),(3,600,'held'),(4,300,'stress')):
        for kind in KINDS:
            path = out/f'cases{split}_{kind}.jsonl.gz'
            report['traces'][path.name] = digest(path)
            oracle = []
            scores = {name:[] for name in STRATEGIES}
            with gzip.open(path,'rt',encoding='utf8') as rows:
                for number,line in enumerate(rows):
                    index,faults,plans,traces,refs = json.loads(line)
                    case,check = generate(kind,split,index)
                    assert index==number and faults==check
                    for cell,(fault,budget) in enumerate(CELLS):
                        broken = faults if fault else []
                        if split==4:
                            choices = (((case[0] @ SHIFT)*case[1]).sum(1)>0).astype(int).tolist()
                            oracle.append(execute(kind,case,broken,budget,TEACHER,choices)[0])
                        for seed in SEEDS:
                            expected = online(kind,case,broken,budget,policies[seed],models[seed]['rank4'])
                            lookup = refs[str(seed)]
                            assert expected==traces[lookup['learned'][cell]],(split,kind,index,cell,seed)
                            report['causal'] += 1
                            for name in STRATEGIES:
                                scores[name].append(traces[lookup[name][cell]][:3])
                                report['recount'] += 1
                assert number+1==total
            if section=='dev':
                summary = json.loads((out/'selection.json').read_text())['dev'][kind]
            else:
                summary = result[section][kind]
            for name,items in scores.items():
                stats = summary['methods'][name]
                passed,calls,timeouts = np.array(items).T
                assert stats['rate']==passed.mean() and stats['calls']==calls.sum() and stats['timeouts']==timeouts.sum()
            if oracle:
                report['corrected_stress_oracle'][kind] = float(np.mean(oracle))
            print(split,kind,report['causal'],flush=True)
    save(out/'audit.json',report)
    print(report,flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
