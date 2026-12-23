import sys
from pathlib import Path
import torch
from torch.nn import functional as functional

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'partner'))
from controller import Controller, distribution

class Unrolled(Controller):
    def forward(self, inputs, reset=False):
        hidden=inputs.new_zeros((inputs.shape[0],self.cell.hidden_size))
        states=[]
        for token in self.enc(inputs).tanh().unbind(1):
            prev=torch.zeros_like(hidden) if reset else hidden
            ir,iz,inn=functional.linear(token,self.cell.weight_ih,self.cell.bias_ih).chunk(3,1)
            hr,hz,hn=functional.linear(prev,self.cell.weight_hh,self.cell.bias_hh).chunk(3,1)
            proposal=(inn+(ir+hr).sigmoid()*hn).tanh()
            hidden=proposal+(iz+hz).sigmoid()*(prev-proposal)
            states.append(hidden)
        joined=torch.stack(states,dim=1)
        return self.operation(joined),self.target(joined).reshape(*joined.shape[:2],4,2),self.value(joined).squeeze(-1)

def log_policy(model,inputs,reset=False):
    op,tgt,_=model(inputs,reset)
    return distribution(op,tgt)

def device():
    import torch_directml as dml
    name=dml.device_name(0).strip('\0')
    if 'AMD' not in name:
        raise RuntimeError(name)
    return dml.device(0),name

def check():
    torch.manual_seed(608)
    dev,name=device()
    base=Controller()
    inputs=torch.randn(64,5,16)
    labels=functional.one_hot(torch.randint(0,9,(64,5)),9).float()
    results={}
    for key,net,target in [('cpu',Controller(),'cpu'),('amd',Unrolled(),dev)]:
        net.load_state_dict(base.state_dict())
        net.to(target)
        optim=torch.optim.AdamW(net.parameters(),lr=.003,foreach=False)
        probs=log_policy(net,inputs.to(target))
        loss=-(probs*labels.to(target)).sum(-1).mean()
        loss.backward()
        optim.step()
        results[key]=[loss.detach().cpu(),probs.detach().cpu(),torch.cat([param.grad.cpu().flatten() for param in net.parameters() if param.grad is not None]),torch.cat([param.detach().cpu().flatten() for param in net.parameters()])]
    diff=[(ref-candidate).abs().max().item() for ref,candidate in zip(*results.values())]
    report=dict(device=name,target=str(dev),loss_logp_grad_param_diff=diff)
    print(report,flush=True)
    assert all(value<1e-5 for value in diff)
    return report

if __name__=='__main__':
    check()
