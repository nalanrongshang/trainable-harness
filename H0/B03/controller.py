"""H0 development core. Each batch is a fresh set of tasks."""
import torch
from torch import nn
from torch.nn import functional as F

class Controller(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.enc=nn.Linear(16,width)
        self.cell=nn.GRUCell(width,width)
        self.operation=nn.Linear(width,5)
        self.target=nn.Linear(width,8)
        self.value=nn.Linear(width,1)

    def forward(self, x, reset=False):
        h=x.new_zeros((x.shape[0],self.cell.hidden_size))
        states=[]
        for token in self.enc(x).tanh().unbind(1):
            h=self.cell(token, torch.zeros_like(h) if reset else h)
            states.append(h)
        H=torch.stack(states,1)
        return self.operation(H),self.target(H).reshape(*H.shape[:2],4,2),self.value(H).squeeze(-1)

def distribution(op,tgt):
    # 4 operations with 2 targets each, plus submit without a target
    logp=op.log_softmax(-1)
    cond=logp[...,:4,None]+tgt.log_softmax(-1)
    return torch.cat((cond.flatten(-2),logp[...,4:]),-1)

def objective(model,x,actions,success,mask):
    op,tgt,value=model(x)
    logp=distribution(op,tgt)
    chosen=logp.gather(-1,actions.unsqueeze(-1)).squeeze(-1)
    residual=success[:,None]-value
    loss=(-chosen*residual.detach()+0.5*residual.square())*mask
    return loss.sum(dim=1).mean(),logp
