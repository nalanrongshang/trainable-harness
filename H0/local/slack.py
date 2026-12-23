import json
import sys
import time
import hashlib

import torch
from artifacts import fixture, Store, grade, test
from objects import ROOT, Policy, execute, fit


def make(index, kind, offset, size, extra, fault):
    goals, initial, failures, _ = fixture(offset+index,size,'loss' if fault else 'clean')
    return goals,initial,failures,size+1+extra


def public(goals,history,remaining):
    result = []
    for goal,(written,checked,count) in zip(goals,history):
        result.append([float(goal),1.-goal,float(written),float(checked==1),float(checked==2),
                       count/4.,1./remaining,1.])
    return result


def scan(goals,history,remaining):
    if remaining == 1:
        return -1
    for index,(written,checked,count) in enumerate(history):
        if not written:
            return index*3+1+goals[index]
    for index,(written,checked,count) in enumerate(history):
        if checked == 0:
            return index*3
        if checked != goals[index]+1:
            return index*3+1+goals[index] if count<4 else -1
    return -1


@torch.no_grad()
def episode(task,kind,model=None,examples=None):
    goals,initial,failures,budget = task
    size = len(goals)
    store = Store(kind,initial,failures)
    history = [[False,0,0] for _ in goals]
    actions = []
    passed = False
    for step in range(budget):
        state = public(goals,history,budget-step)
        if model is None:
            action = scan(goals,history,budget-step)
        else:
            score = model(torch.tensor([state]),torch.ones(1,size))
            action = int(score.argmax())
            if action == size*3:
                action = -1
        if examples is not None:
            labels = [0.]*13
            if action < 0:
                labels[-1] = 1.
            else:
                selected,op = divmod(action,3)
                equivalent = [index for index,item in enumerate(history) if item==history[selected]]
                for index in equivalent:
                    labels[index*3+(goals[index]+1 if op else 0)] = 1/len(equivalent)
            examples.append((state+[[0.]*8]*(4-size),[1.]*size+[0.]*(4-size),labels))
        if action < 0:
            actions.append([-1,0])
            passed = grade(kind,store.artifact(),goals)
            break
        index,op = divmod(action,3)
        receipt = store.step(index,op)
        if op:
            history[index][0] = True
            if history[index][1]:
                history[index][2] += 1
        else:
            history[index][1:] = [receipt,0]
        actions.append([action,receipt])
    store.close()
    return dict(actions=actions,passed=passed,timeout=actions[-1][0]!=-1)


class BudgetPolicy(Policy):
    def __init__(self):
        super().__init__()
        self.scorer[-1] = torch.nn.Linear(48,4)

    def forward(self,features,valid):
        scores = self.scorer(features)-(1-valid.unsqueeze(2))*100.
        return torch.cat([scores[:,:,:3].flatten(1),scores[:,:,3].max(1,keepdim=True).values],dim=1)


def training_data():
    examples = []
    for index in range(144):
        size = 2+index%3
        task = make(index,'sql',12001,size,(0,size,size+4)[index//3%3],bool(index//9%2))
        episode(task,'sql',examples=examples)
    return tuple(torch.tensor(part) for part in zip(*examples))


def check_replay(task,row):
    goals,initial,failures,budget = task
    state = list(initial)
    drops = list(failures)
    assert len(row['actions'])<=budget
    for step,(code,receipt) in enumerate(row['actions']):
        if code == -1:
            assert receipt==0 and step+1==len(row['actions'])
            assert row['passed']==(state==goals) and not row['timeout']
            return
        obj,operation = divmod(code,3)
        if not operation:
            assert receipt==state[obj]+1
        else:
            assert receipt==3
            if drops[obj]:
                drops[obj]-=1
            else:
                state[obj]=operation-1
    assert row['timeout'] and not row['passed'] and len(row['actions'])==budget


def assess(mode,model=None):
    scores = {}
    for kind,base in [('sql',71000),('zip',91000)]:
        for slot in range(3):
            for fault in (False,True):
                rows = []
                for index in range(36):
                    size = index%6+5
                    task = make(index,kind,base,size,(0,size,size+4)[slot],fault)
                    if mode in ('scan','learned'):
                        row = episode(task,kind,model)
                    else:
                        row = execute(kind,task,mode,model)
                    check_replay(task,row)
                    rows.append(row)
                key = f'{kind}_{slot}_{int(fault)}'
                scores[key] = dict(passed=sum(row['passed'] for row in rows),calls=sum(len(row['actions']) for row in rows),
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
        file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
        for file in ['slack.py','slack.md','objects.py','artifacts.py']})
    def record(key,scores,**stats):
        print(key,[item['passed'] for item in scores.values()],flush=True)
        report['models'][key]=dict(scores=scores,**stats)
        (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    print(name,flush=True)
    for mode in ('switch','overwrite','write_check','scan'):
        record(mode,assess(mode))
    host = training_data()
    for seed in range(2107,2113):
        start = time.perf_counter()
        old = Policy()
        old.load_state_dict(torch.load(ROOT/'dev08'/f'table{seed}.pt',weights_only=True))
        record('frozen'+str(seed),assess('table',old))
        net,stats = fit(dev,host,seed,constructor=BudgetPolicy)
        torch.save(net.state_dict(),out/f'budget{seed}.pt')
        record('budget'+str(seed),assess('learned',net),seconds=time.perf_counter()-start,**stats)


if __name__ == '__main__':
    run(ROOT/sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'amd')
