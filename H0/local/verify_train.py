import itertools
import hashlib
import sys
import time
import torch
from pathlib import Path
from ledger import TRAIN,SHIFT,Ledger,token
from model import Unrolled,Controller,device
from train import policy,save,cpu_state

ROOT=Path(__file__).resolve().parent
FAR=[pair for pair in itertools.product(range(-3,4),repeat=2) if max(map(abs,pair))==3]
FAULT=[world for world in TRAIN if world!=(0,0)]
TESTS={'fit5':(TRAIN,5),'fit7':(TRAIN,7),'shift7':(SHIFT,7),'shift11':(SHIFT,11),
       'far15':(FAR,15),'drop9':(FAULT,9)}

def scripted(mode,actions,receipt):
    if not actions:
        return 0
    previous=actions[-1]
    slot=previous%2
    if previous<2 and receipt!=2:
        return slot+(2 if receipt==1 else 4)
    if previous>=2 and mode=='verify':
        return slot
    return 1 if slot==0 else 8

def trajectory(ledger,world,budget,drop,mode,model=None,reset=False,blind=False):
    actions=[]
    states=[]
    receipt=0
    ledger.reset(world)
    for index in range(budget):
        observation=token(actions[-1] if actions else None,receipt,budget-index,budget)
        if blind:
            observation[-2:]=[0.,0.]
        states.append(observation)
        if model is not None:
            with torch.no_grad():
                code=int(policy(model,torch.tensor([states]),reset)[0,-1].argmax())
        else:
            rule=('once' if budget<=6 else 'verify') if mode=='switch' else mode
            code=scripted(rule,actions,receipt)
        assert code in (0,1,2,3,4,5,8)
        actions.append(code)
        if code==8:
            return actions,states,ledger.step(8)
        if drop and code>=2:
            receipt=4
            drop=False
        else:
            receipt=ledger.step(code)
    return actions,states,False

def examples(blind):
    ledger=Ledger()
    inputs=torch.zeros(len(TRAIN),7,16)
    mask=torch.zeros(len(TRAIN),7,9)
    for index,world in enumerate(TRAIN):
        actions,states,success=trajectory(ledger,world,7,False,'verify',blind=blind)
        assert success
        inputs[index,:len(states)]=torch.tensor(states)
        for step,code in enumerate(actions):
            mask[index,step,code]=1
    ledger.db.close()
    return inputs,mask

def evaluate(mode,model=None,reset=False,blind=False):
    ledger=Ledger()
    summary={}
    for tag,(worlds,budget) in TESTS.items():
        traces=[]
        for world in worlds:
            actions,states,passed=trajectory(ledger,world,budget,tag=='drop9',mode,model,reset,blind)
            traces.append(dict(world=world,actions=actions,passed=passed))
        summary[tag]=dict(passed=sum(row['passed'] for row in traces),calls=sum(len(row['actions']) for row in traces),
                          timeouts=sum(row['actions'][-1]!=8 for row in traces),runs=traces)
    ledger.db.close()
    return summary

def update(model,optimizer,inputs,mask,reset):
    optimizer.zero_grad(set_to_none=True)
    loss=-(policy(model,inputs,reset)*mask).sum()/mask.sum()
    loss.backward()
    optimizer.step()
    return loss.detach()

def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name=device()
    results=dict(device=name,torch=str(torch.__version__),models={},hashes={
        path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [*ROOT.glob('*.py'),
                ROOT/'verify_protocol.md',ROOT.parent/'partner/controller.py']})
    def record(key,scores,**details):
        results['models'][key]=dict(scores=scores,**details)
        save(out/'results.json',results)
        print(key,[value['passed'] for value in scores.values()],flush=True)
    for mode in ('once','verify','switch'):
        record(mode,evaluate(mode))
    for seed in (2107,2108,2109):
        for reset in (False,True):
            base=('reset' if reset else 'gru')+str(seed)
            reference=Controller()
            reference.load_state_dict(torch.load(ROOT/'dev01'/f'{base}-240.pt',weights_only=True))
            record('old_'+base,evaluate('learned',reference,reset))
            for blind in (False,True):
                started=time.perf_counter()
                key=('blind_' if blind else 'clock_')+base
                torch.manual_seed(seed)
                net=Unrolled().to(dev)
                optimizer=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01,foreach=False)
                inputs,mask=examples(blind)
                initial=cpu_state(net)
                reference=Controller()
                reference.load_state_dict(initial)
                assert torch.is_grad_enabled() and all(param.requires_grad for param in reference.parameters())
                baseline=torch.optim.AdamW(reference.parameters(),lr=.006,weight_decay=.01,foreach=False)
                ref_loss=update(reference,baseline,inputs,mask,reset)
                features,labels=inputs.to(dev),mask.to(dev)
                curve=[]
                for iteration in range(240):
                    loss=update(net,optimizer,features,labels,reset)
                    if iteration==0:
                        delta=max((param.grad.cpu()-other.grad).abs().max().item() for param,other in
                                  zip(net.parameters(),reference.parameters()) if param.grad is not None)
                        updated=cpu_state(net)
                        grad_max=net.enc.weight.grad.cpu().abs().max().item()
                        change=(updated['enc.weight']-initial['enc.weight']).abs().max().item()
                        update_delta=max((value-reference.state_dict()[label]).abs().max().item()
                                         for label,value in updated.items())
                        assert grad_max>0 and change>0 and update_delta<1e-4
                        assert delta<1e-4 and abs(ref_loss.item()-loss.item())<1e-4
                    if iteration%40==0 or iteration==239:
                        curve.append([iteration,loss.item()])
                reference.load_state_dict(cpu_state(net))
                torch.save(reference.state_dict(),out/f'{key}.pt')
                with torch.no_grad():
                    diff=(policy(reference,inputs,reset)-policy(net,features,reset).cpu()).abs().max().item()
                    assert diff<1e-3
                record(key,evaluate('learned',reference,reset,blind),grad_delta=delta,logp_delta=diff,
                       grad_max=grad_max,weight_change=change,update_delta=update_delta,
                       curve=curve,seconds=time.perf_counter()-started)

if __name__=='__main__':
    run(ROOT/sys.argv[1])
