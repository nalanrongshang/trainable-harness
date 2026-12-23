"""End-to-end graph messages and recurrent evidence updates."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from sequence import make

ROOT = Path(__file__).resolve().parent


class StateNet(nn.Module):
    def __init__(self,bounded=False):
        super().__init__()
        self.bounded = bounded
        self.send = nn.Linear(4,8,bias=not bounded)
        self.update = nn.Sequential(nn.Linear(13,16),nn.Tanh(),nn.Linear(16,1))

    def forward(self,edges,events):
        batch,length,size,_ = events.shape
        source = self.send(events)
        source = source.clamp(0.,1.) if self.bounded else source.tanh()
        message = source
        graph = edges[:,None,:,:].expand(batch,length,size,size).reshape(batch*length,size,size)
        for _ in range(size-1):
            incoming = torch.bmm(graph,message.reshape(batch*length,size,8)).reshape(batch,length,size,8)
            message = (source+incoming).clamp(0.,1.) if self.bounded else (source+incoming).tanh()
        state = events[:,0,:,:1]*0
        inputs = torch.cat([events,message],dim=-1)
        outputs = []
        for current in inputs.unbind(1):
            state = self.update(torch.cat([current,state],dim=-1)).sigmoid()
            outputs.append(state)
        return torch.cat(outputs,dim=-1).transpose(1,2)


def setup(seed,device):
    torch.manual_seed(seed)
    model = StateNet(seed>=67000).to(device)
    return model,torch.optim.AdamW(model.parameters(),lr=.012,foreach=False)


def step(model,opt,items,device):
    edges,events,truth = [value.to(device) for value in items]
    opt.zero_grad(set_to_none=True)
    predicted = model(edges,events)
    loss = ((predicted-truth).square()*(1.5*truth+1)).mean()
    loss.backward()
    opt.step()
    return loss.detach()


def train(target,steps=1200,bounded=False):
    torch.set_num_threads(3)
    if target=='amd':
        import torch_directml
        device = torch_directml.device(0)
        name = torch_directml.device_name(0).strip(chr(0))
        if 'AMD' not in name:
            raise RuntimeError(name)
    else:
        device = torch.device(target)
        name = target
    print(name,flush=True)
    data = [torch.from_numpy(value) for value in make(1900000,16384,6,12)]
    folder = ROOT/'models'
    folder.mkdir(exist_ok=True)
    first_seed = 67001 if bounded else 66001
    for seed in range(first_seed,first_seed+4):
        model,opt = setup(seed,device)
        rng = torch.Generator().manual_seed(seed)
        losses = []
        for index in range(1,steps+1):
            select = torch.randint(16384,(1024,),generator=rng)
            items = [value.index_select(0,select) for value in data]
            loss = step(model,opt,items,device)
            if index==1:
                ref,adam = setup(seed,'cpu')
                base = step(ref,adam,items,'cpu')
                error = max(float((first.detach().cpu()-second.detach()).abs().max())
                            for first,second in zip(model.parameters(),ref.parameters()))
                if not (error<.001 and abs(loss.item()-base.item())<.0001):
                    raise ArithmeticError((error,loss.item(),base.item()))
            if index%200==0 or index==1:
                value = loss.item()
                if not math.isfinite(value):
                    raise ArithmeticError('Non-finite loss')
                losses.append(value)
                print(seed,index,value,flush=True)
        saved = dict(seed=seed,device=name,steps=steps,first_error=error,losses=losses,
                     net={key:value.cpu().tolist() for key,value in model.state_dict().items()})
        path = folder/f'{seed}.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(saved,allow_nan=False),encoding='utf8')
        temp.replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','amd','cuda'],default='cpu')
    parser.add_argument('--bounded',action='store_true')
    args = parser.parse_args()
    train(args.device,bounded=args.bounded)
