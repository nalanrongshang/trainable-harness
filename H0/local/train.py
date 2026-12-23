import json,sys,time,hashlib
from pathlib import Path
import torch
from model import Unrolled,Controller,distribution,device,check
from ledger import TRAIN,SHIFT,Ledger,enumerate_paths,rule,token

ROOT=Path(__file__).resolve().parent
CASES={'fit5':(TRAIN,5),'budget6':(TRAIN,6),'budget7':(TRAIN,7),'shift7':(SHIFT,7)}

def policy(net,inputs,reset):
    operation,targets,_=net(inputs,reset)
    available=torch.cat([operation[:,:,:3],operation[:,:,3:4]-100.,operation[:,:,4:]],2)
    return distribution(available,targets)

def objective(net,batch,reset):
    inputs,mask,membership=batch
    selected=(policy(net,inputs,reset)*mask).sum(2).sum(1)
    success=selected.exp().reshape(1,-1)@membership
    return -success.log().mean(),success.mean()

def advance(net,optimizer,batch,reset):
    optimizer.zero_grad(set_to_none=True)
    loss,rate=objective(net,batch,reset)
    loss.backward()
    optimizer.step()
    return loss.detach(),rate.detach()

def cpu_state(net):
    return {key:value.detach().cpu().clone() for key,value in net.state_dict().items()}

def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')

@torch.no_grad()
def evaluate(net,reset):
    results={}
    ledger=Ledger()
    for label,(worlds,budget) in CASES.items():
        runs=[]
        for world in worlds:
            ledger.reset(world)
            seq=[token(None,0,budget,budget)]
            actions=[]
            success=False
            for index in range(budget):
                code=int(policy(net,torch.tensor([seq]),reset)[0,-1].argmax())
                assert code not in (6,7)
                actions.append(code)
                receipt=ledger.step(code)
                if code==8:
                    success=receipt
                    break
                seq.append(token(code,receipt,budget-index-1,budget))
            runs.append(dict(world=world,actions=actions,passed=success))
        results[label]=dict(passed=sum(row['passed'] for row in runs),runs=runs)
    ledger.db.close()
    return results

def main(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev,name=device()
    guard=check()
    host=enumerate_paths()
    batch=tuple(value.to(dev) for value in host)
    paths=[*ROOT.glob('*.py'),ROOT/'protocol.md',ROOT.parent/'partner/controller.py']
    report=dict(device=name,torch=str(torch.__version__),check=guard,
                sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                rules={mode:{tag:sum(rule(world,limit,mode) for world in worlds)
                             for tag,(worlds,limit) in CASES.items()}
                       for mode in ['inspect','submit','overwrite','repeat']},models={})
    save(out/'start.json',report)
    for seed in (2107,2108,2109):
        for reset in (False,True):
            start=time.perf_counter()
            key=('reset' if reset else 'gru')+str(seed)
            torch.manual_seed(seed)
            net=Unrolled().to(dev)
            cpu=Controller()
            cpu.load_state_dict(cpu_state(net))
            opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01,foreach=False)
            cpuopt=torch.optim.AdamW(cpu.parameters(),lr=.006,weight_decay=.01,foreach=False)
            ref=advance(cpu,cpuopt,host,reset)
            curve=[]
            for iteration in range(1,241):
                loss,rate=advance(net,opt,batch,reset)
                if iteration==1:
                    grad=max((actual.grad.cpu()-expected.grad).abs().max().item() for actual,expected in
                             zip(net.parameters(),cpu.parameters()) if actual.grad is not None)
                    update=max((value-cpu.state_dict()[label]).abs().max().item() for label,value in cpu_state(net).items())
                    delta=dict(loss=abs(loss.item()-ref[0].item()),grad=grad,update=update)
                    print(key,delta,flush=True)
                    if delta['loss']>1e-4 or grad>1e-4 or update>1e-4:
                        raise ArithmeticError('first step mismatch')
                if iteration==1 or iteration%20==0:
                    curve.append([iteration-1,loss.item(),rate.item()])
                    if not torch.isfinite(loss).item(): raise ArithmeticError('loss')
                if iteration in [120,240]:
                    torch.save(cpu_state(net),out/f'{key}-{iteration}.pt')
            cpu.load_state_dict(cpu_state(net))
            with torch.no_grad():
                cpu_loss,cpu_rate=objective(cpu,host,reset)
                gpu_loss,gpu_rate=objective(net,batch,reset)
                difference=abs(cpu_rate.item()-gpu_rate.item())
                if not difference<1e-4: raise ArithmeticError('final probability')
            curve.append([240,gpu_loss.item(),gpu_rate.item()])
            result=dict(seconds=time.perf_counter()-start,curve=curve,delta=delta,final_probability_error=difference,
                        greedy=evaluate(cpu,reset),cleared=evaluate(cpu,True) if not reset else None)
            report['models'][key]=result
            print(key,curve[-1],{tag:val['passed'] for tag,val in result['greedy'].items()},flush=True)
            save(out/'results.json',report)

if __name__=='__main__':
    main(ROOT/sys.argv[1])
