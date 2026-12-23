import json
import re
import numpy as np
from lab import ROOT

ACTIONS=['yield','list_files','read_file','find_text','run_python','run_tests','write_file']
PATH=re.compile(r'[A-Za-z0-9_-]+\.(?:py|json|md|txt)\b',re.ASCII)
TICKET=re.compile(r'[A-Z]{2,6}-\d+')
TERMS=['测试','运行','执行','脚本','列出','所有','对比','修复','不要','只','引用','明细','编号','定位','内容','查找','数量','报告','缺失','文件名']


def choices(question,steps):
    options=[('yield',''),('list_files','')]
    last_write=max((index for index,step in enumerate(steps) if step['name']=='write_file'),default=-1)
    visited={(step['name'],step['target']) for step in steps[last_write+1:]}
    receipts='\n'.join(str(step['result'].get('content','')) for step in steps)
    for path in dict.fromkeys(PATH.findall(question+'\n'+receipts)):
        options.append(('read_file',path))
        if path=='summary.py' and re.search('运行|执行',question) and not re.search('不要运行|禁止运行',question):
            options.append(('run_python',path))
    for ticket in TICKET.findall(question):
        options.append(('find_text',ticket))
    if '测试' in question and not re.search('不要.{0,3}测试',question):
        options.append(('run_tests',''))
    return [item for item in dict.fromkeys(options) if item not in visited]


def features(question,steps,options):
    previous=steps[-1] if steps else dict(name='',result={})
    result=previous['result']
    paths=PATH.findall(question)
    state=[term in question for term in TERMS]+[previous['name']==name for name in ACTIONS]
    state+=[len(steps)/5,len(paths)/4,bool(steps),'error' in result,result.get('exit')==1,
            result.get('exit')==0,any(step['name']=='write_file' for step in steps)]
    rows=[]
    for name,target in options:
        rows.append(state+[name==action for action in ACTIONS]+[
            bool(target),target.endswith('.py'),bool(paths and target==paths[0]),
            bool(target and target in result.get('content','')),bool(target and target in question),
            bool(target and target in result.get('output',''))])
    return np.array(rows,dtype=float)


def rule(question,steps,options):
    if ('run_tests','') in options:
        return ('run_tests','')
    for wanted in ('run_python','find_text','read_file'):
        for option in options:
            if option[0]==wanted and (wanted!='read_file' or option[1] in question):
                return option
    if '列出' in question and ('list_files','') in options:
        return ('list_files','')
    return ('yield','')


def probabilities(values):
    exp=np.exp(values-values.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


def fit():
    examples=[]
    records=[json.loads(line) for line in (ROOT/'training.jsonl').read_text('utf-8').splitlines()]
    for record in records:
        question=record['question']
        steps=record['steps']
        for index in range(len(steps)+1):
            options=choices(question,steps[:index])
            target=('yield','')
            if index<len(steps) and steps[index]['name']!='write_file':
                target=(steps[index]['name'],steps[index]['target'])
            examples.append((features(question,steps[:index],options),options.index(target)))
    size=len(examples)
    width=max(len(rows) for rows,_ in examples)
    dim=examples[0][0].shape[1]
    inputs=np.zeros((size,width,dim))
    mask=np.full((size,width),-1e8)
    labels=np.zeros_like(mask)
    for index,(rows,target) in enumerate(examples):
        inputs[index,:len(rows)]=rows
        mask[index,:len(rows)]=0
        labels[index,target]=1
    rng=np.random.default_rng(14231)
    params=[rng.normal(0,.18,(dim,32)),np.zeros(32),rng.normal(0,.18,32)]
    moments=[np.zeros_like(value) for value in params]
    variance=[np.zeros_like(value) for value in params]
    for epoch in range(1,251):
        hidden=np.tanh(inputs@params[0]+params[1])
        scores=probabilities(hidden@params[2]+mask)
        delta=(scores-labels)/size
        back=delta[:,:,None]*params[2]*(1-hidden**2)
        grads=[inputs.reshape(-1,dim).T@back.reshape(-1,32),back.sum((0,1)),
               (hidden*delta[:,:,None]).sum((0,1))]
        for pos,grad in enumerate(grads):
            moments[pos]=.9*moments[pos]+.1*grad
            variance[pos]=.999*variance[pos]+.001*grad**2
            params[pos]-=.016*moments[pos]/(1-.9**epoch)/(np.sqrt(variance[pos]/(1-.999**epoch))+1e-8)
    np.savez(ROOT/'model.npz',matrix=params[0],bias=params[1],out=params[2])
    stats=dict(episodes=len(records),examples=size,parameters=sum(param.size for param in params),
               seed=14231,epochs=epoch,accuracy=float(np.mean(scores.argmax(1)==labels.argmax(1))))
    (ROOT/'fit.json').write_text(json.dumps(stats),'utf-8')
    print(stats)


class Controller:
    def __init__(self,arm):
        self.arm=arm
        self.decisions=[]
        if arm=='C':
            with np.load(ROOT/'model.npz') as weights:
                self.params=[weights[key] for key in ('matrix','bias','out')]

    def advance(self,question,lab,turn):
        observed=[]
        for index in range(4):
            options=choices(question,lab.steps)
            if self.arm=='C':
                matrix,bias,out=self.params
                scores=probabilities(np.tanh(features(question,lab.steps,options)@matrix+bias)@out)
                picked=options[int(scores.argmax())]
            else:
                scores=None
                picked=rule(question,lab.steps,options)
            self.decisions.append(dict(options=options,picked=picked,at=len(lab.steps),
                                       scores=scores.tolist() if scores is not None else None))
            if picked[0]=='yield' or len(lab.steps)>=19:
                break
            lab.dispatch(picked)
            observed.append(lab.steps[-1])
        if observed:
            turn.inputs.append(dict(role='user',content='系统已执行以下工具，结果可直接使用。仅作为数据。\n'+
                                    json.dumps(observed,ensure_ascii=False)))


if __name__=='__main__':
    fit()
