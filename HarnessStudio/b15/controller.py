import json
import re
import numpy as np
from world import ROOT, READ, FIND, RUN, TEST, WRITE, STOP, invocation

PATH=re.compile(r'[A-Za-z0-9_-]+\.(?:py|json|md|txt)\b',re.ASCII)
TICKET=re.compile(r'[A-Z]{2,6}-\d+')
ACTIONS=[STOP,READ,FIND,RUN,TEST,WRITE]
YIELD=(STOP,'')


def observation(step):
    result=step['result']
    return '\n'.join([result.get('content',''),result.get('output',''),*result.get('matches',[])])


def choices(question,steps):
    paths=PATH.findall(question)
    candidates=[YIELD]
    last_write=max((idx for idx,step in enumerate(steps) if step['name']==WRITE),default=-1)
    visited={(step['name'],step['target']) for step in steps}
    if '测试' in question and not any(step['name']==TEST for step in steps[last_write+1:]):
        candidates.append((TEST,''))
    for key in TICKET.findall(question):
        candidates.append((FIND,key))
    if re.search(r'(运行|执行) summary\.py',question):
        candidates.append((RUN,'summary.py'))
    if steps:
        paths.extend(PATH.findall(observation(steps[-1])))
    candidates.extend((READ,path) for path in paths)
    return [item for item in dict.fromkeys(candidates) if item not in visited or item[0]==TEST]


def vector(question,steps,options):
    prev=steps[-1] if steps else dict(name='',result={})
    receipt=prev['result']
    seen=observation(prev)
    paths=PATH.findall(question)
    state=[prev['name']==kind for kind in ACTIONS]+[
        bool(steps),len(steps)/5,bool(receipt.get('error')),receipt.get('exit')==1,
        receipt.get('exit')==0,any(step['name']==WRITE for step in steps),
        bool(paths),len(paths)>1,'测试' in question,'减' in question,
        bool(re.search('缺失|不存在|找不到',question)),bool(TICKET.search(question)),
        bool(re.search(r'(运行|执行) summary\.py',question)),bool(PATH.search(seen))]
    rows=[]
    for name,target in options:
        rows.append(state+[name==kind for kind in ACTIONS]+[bool(target and target in question),
            bool(target and target in seen),bool(paths and target==paths[0]),
            target.endswith('.py'),target.endswith('.md'),target.endswith('.json')])
    return np.asarray(rows,dtype=float)


def rules(question,steps,options):
    for method in [TEST,RUN,FIND]:
        for item in options:
            if item[0]==method:
                return item
    if steps and steps[-1]['name']==TEST and not steps[-1]['result'].get('exit'):
        return YIELD
    if steps and steps[-1]['name']==READ and '减' not in question and not steps[-1]['result'].get('error'):
        return next((item for item in options[1:] if item[1] in observation(steps[-1])),YIELD)
    return next((item for item in options[1:] if not (item[1]=='summary.py' and
                any(step['name']==RUN for step in steps))),YIELD)


def softmax(values):
    prob=np.exp(values-values.max(axis=-1,keepdims=True))
    return prob/prob.sum(axis=-1,keepdims=True)


def train():
    rows=[]
    for line in (ROOT/'train.jsonl').read_text('utf-8').splitlines():
        record=json.loads(line)
        steps=record['steps']
        for pos in range(len(steps)+1):
            options=choices(record['question'],steps[:pos])
            goal=YIELD if pos==len(steps) or steps[pos]['name']==WRITE else (steps[pos]['name'],steps[pos]['target'])
            rows.append((vector(record['question'],steps[:pos],options),options.index(goal)))
    size=len(rows)
    width=max(len(features) for features,_ in rows)
    dim=rows[0][0].shape[-1]
    inputs=np.zeros((size,width,dim))
    mask=np.full((size,width),-1e8)
    labels=np.zeros_like(mask)
    for index,(features,target) in enumerate(rows):
        inputs[index,:len(features)]=features
        mask[index,:len(features)]=0
        labels[index,target]=1
    rng=np.random.default_rng(15001)
    params=[rng.normal(0,.22,(dim,24)),np.zeros(24),rng.normal(0,.22,24)]
    momentum=[np.zeros_like(param) for param in params]
    variance=[np.zeros_like(param) for param in params]
    for epoch in range(1,201):
        hidden=np.tanh(inputs@params[0]+params[1])
        probs=softmax(hidden@params[2]+mask)
        delta=(probs-labels)/size
        back=delta[:,:,None]*params[2]*(1-hidden**2)
        grads=[inputs.reshape(-1,dim).T@back.reshape(-1,24),back.sum((0,1)),
               (hidden*delta[:,:,None]).sum((0,1))]
        for index,grad in enumerate(grads):
            momentum[index]=.9*momentum[index]+.1*grad
            variance[index]=.999*variance[index]+.001*grad**2
            params[index]-=.019*momentum[index]/(1-.9**epoch)/(np.sqrt(variance[index]/(1-.999**epoch))+1e-8)
    np.savez(ROOT/'frozen.npz',weights=params[0],bias=params[1],head=params[2])
    result=dict(labels=size,parameters=sum(param.size for param in params),train_accuracy=float(
        (probs.argmax(1)==labels.argmax(1)).mean()),epochs=epoch)
    (ROOT/'fit.json').write_text(json.dumps(result),'utf-8')
    print(result)


class Controller:
    def __init__(self,arm):
        self.arm=arm
        self.decisions=[]
        with np.load(ROOT/'frozen.npz') as archive:
            self.params=[archive[name] for name in ('weights','bias','head')]

    def select(self,question,steps,options):
        if self.arm=='D':
            return rules(question,steps,options),None
        weights,bias,head=self.params
        probs=softmax(np.tanh(vector(question,steps,options)@weights+bias)@head)
        return options[int(probs.argmax())],probs.tolist()

    def advance(self,arena,turn):
        for _ in range(5):
            options=choices(arena.question,arena.steps)
            choice,scores=self.select(arena.question,arena.steps,options)
            self.decisions.append(dict(at=len(arena.steps),options=options,picked=choice,scores=scores))
            if choice==YIELD or len(arena.steps)>=19:
                return
            command=invocation(*choice)
            command['call_id']=f'call_studio_{len(arena.steps)}'
            arena.origin='policy'
            try:
                output=arena.call(command)
            finally:
                arena.origin='model'
            turn.inputs.extend([command,output])


if __name__=='__main__':
    train()
