"""Check exact expected success gradient against the actor surrogate. No updates."""
import json,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'partner'))
from controller import Controller,distribution,objective
from sql_probe import run,OPS,paths
torch.set_num_threads(1)
torch.manual_seed(2107)

def encode(e):
    v=[0.]*16
    if e['operation']!='submit':
        v[2*OPS.index(e['operation'])+e['target']]=1.
    else: v[8]=1.
    v[9+['none','match','mismatch','error','accepted'].index(e['receipt'])]=1.
    v[14]=e['remaining']/4
    v[15]=4/16
    return v

def test():
    rows=[]
    for m in (0,1):
        # Early submit and timeout paths are included. The first two actions are forced.
        tails=list(paths(2))+[(i,j) for i in range(8) for j in range(8)]
        for tail in tails:
            y,events=run(m,2,tail)
            xs=[encode(e) for e in events[:3]]
            rows.append((xs, [0,*tail]+[0]*(2-len(tail)),float(y),[0,1,int(len(tail)==2)]))
    x,act,y,mask=[torch.tensor(v,dtype=t) for v,t in zip(zip(*rows),
                         [torch.float64,torch.long,torch.float64,torch.float64])]
    model=Controller().double()
    params=list(model.parameters())
    def evaluate():
        op,tgt,pred=model(x)
        dist=distribution(op,tgt)
        selected=dist.gather(-1,act[...,None]).squeeze(-1)
        mass=(selected*mask).sum(-1).exp()
        return (mass*y).sum()/2,mass,selected,pred
    j,p,selected,pred=evaluate()
    for half in p.chunk(2):
        assert abs(half.sum().item()-1)<1e-12
    def grad(loss):
        return torch.cat([z.flatten() for z in torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True) if z is not None])
    # Compare all shared and actor parameters; unused value gradients equal zero.
    def actor_grad(loss):
        gs=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
        return torch.cat([(torch.zeros_like(q) if g is None else g).flatten() for q,g in zip(params,gs)])
    surrogate=(p.detach()*((y[:,None]-pred).detach()*selected*mask).sum(-1)).sum()/2
    diff=(actor_grad(surrogate)-actor_grad(j)).abs().max().item()
    assert diff<1e-12
    # Validate the shipped joint loss with a single finite backward pass.
    loss,_=objective(model,x,act,y,mask)
    assert torch.isfinite(grad(loss)).all()
    x.requires_grad_()
    dx=torch.autograd.grad(evaluate()[0],x)[0][:,0].norm().item()
    with torch.no_grad():
        op,tgt,_=model(x,reset=True)
        reset=distribution(op,tgt)[:,1].chunk(2)
        gap=(reset[0]-reset[1]).abs().max().item()
        assert gap<1e-12 and dx>0
    result=dict(kind='no update, forced two-step prefix, random weights',paths=len(rows),
                max_mass_error=max(abs(a.sum().item()-1) for a in p.chunk(2)),
                max_actor_gradient_error=diff,first_token_gradient_norm=dx,reset_logprob_gap=gap)
    print(result)
    (root/'checks/gradient.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__': test()
