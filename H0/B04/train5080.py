import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

import torch
from torch import nn

from tasks import PrefixController, tokens, history, real, rollout, loss_for

ROOT = Path(__file__).resolve().parent
MODES = ('gru','prefix')
LENGTHS = (8,16,32,60,3,24,48,60)
SEEDS = range(54001,54007)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    temporary.replace(path)


class FusedController(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.enc = nn.Linear(16,width)
        self.cell = nn.GRU(width,width,batch_first=True)
        self.operation = nn.Linear(width,5)
        self.target = nn.Linear(width,8)
        self.value = nn.Linear(width,1)

    def forward(self,features):
        hidden,_ = self.cell(self.enc(features).tanh())
        return self.operation(hidden),self.target(hidden).unflatten(-1,(4,2)),self.value(hidden).squeeze(-1)


def make(mode,device):
    model = FusedController(192) if mode=='gru' else PrefixController(width=192)
    model.to(device)
    return model,torch.optim.AdamW(model.parameters(),lr=.0006,fused=device=='cuda')


def mixed(seed,size,length,device):
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (size,length+1)
    actions = torch.randint(8,shape,device=device,generator=generator)
    order = torch.randint(2,(size,),device=device,generator=generator)
    actions[:,0] = -1
    actions[:,1] = order
    actions[:,2] = 1-order
    draw = torch.rand(shape,device=device,generator=generator)
    initial = torch.rand((size,2),device=device,generator=generator)>.5
    success = draw>.3
    lost = draw<.15
    changed = success & (actions>=2)
    steps = torch.arange(length+1,device=device)[None,:]
    states = []
    for slot in (0,1):
        last = torch.where(changed & (actions%2==slot),steps,0).cummax(1).values
        states.append(torch.where(last==0,initial[:,slot,None],(actions//2!=2).gather(1,last)))
    state = torch.stack(states,-1)
    observed = state.gather(-1,(actions%2).unsqueeze(-1)).squeeze(-1)
    receipt = torch.where(actions<2,2-observed.long(),3+success.long())
    receipt = torch.where(lost & (steps>2),0,receipt)
    receipt[:,0] = 0
    budget = length+2+torch.randint(2,(size,1),device=device,generator=generator)
    return tokens(actions,receipt,steps,budget),state


def batch(seed,index,size,device,branch):
    length = LENGTHS[index%len(LENGTHS)]
    identifier = seed*10000+index
    if branch=='mixed' and (index//len(LENGTHS))%2==0:
        inputs,truth = mixed(identifier,size,length,device)
        mask = torch.ones_like(truth[...,0])
        mask[:,:2] = False
        mask[:,-1] = (inputs[:,-1,14]*inputs[:,-1,15]*16>2.5) | truth[:,-1].any(-1)
        return inputs,truth,mask
    inputs,truth = history(identifier,size,length,device)
    return inputs,truth,None


def update(net,opt,mode,example,device):
    features,truth,mask = example
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda' and mode=='prefix'):
        if mask is None:
            loss = loss_for(net,mode,features,truth)
        else:
            from tasks import log_policy
            scores = log_policy(net,mode,features).float()
            valid = torch.zeros_like(scores,dtype=torch.bool)
            valid[...,2:4] = ~truth
            valid[...,6:8] = ~truth
            valid[...,8] = truth.all(-1)
            risk = -scores.masked_fill(~valid,-torch.inf).logsumexp(-1)
            loss = (risk*mask).sum()/mask.sum()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def telemetry():
    line = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.free,temperature.gpu,power.draw',
                                   '--format=csv,noheader,nounits'],text=True,timeout=12).strip()
    util,free,temp,power = [value.strip() for value in line.split(',')]
    return dict(util_pct=int(util),free_MiB=int(free),temp_C=float(temp),power_W=power)


def tune():
    available,total = torch.cuda.mem_get_info()
    reserve = 2048*1024**2
    if available<reserve+1024**3:
        raise RuntimeError('Insufficient free memory')
    torch.cuda.set_per_process_memory_fraction(min(.88,(available-reserve)/total))
    scores = {}
    for mode in MODES:
        rates = {}
        for size in (256,512,1024,2048,4096,8192):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                model,optimizer = make(mode,'cuda')
                for index in range(7):
                    if index==2:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                    loss = update(model,optimizer,mode,batch(78000+index,3,size,'cuda','mixed'),'cuda')
                torch.cuda.synchronize()
                rate = 5*size/(time.perf_counter()-start)
                memory = torch.cuda.max_memory_allocated()
                if torch.cuda.mem_get_info()[0]<reserve or memory>.85*(available-reserve):
                    break
                rates[size] = rate
                print('probe',mode,size,round(rate),memory,float(loss),flush=True)
            except torch.cuda.OutOfMemoryError:
                print('probe limit',mode,size,flush=True)
                break
        del model,optimizer
        scores[mode] = rates
    gc.collect()
    torch.cuda.empty_cache()
    common = set(scores['prefix']).intersection(scores['gru'])
    if not common:
        raise RuntimeError('No safe batch size')
    best = max(common,key=lambda size:1/(1/scores['gru'][size]+1/scores['prefix'][size]))
    return best,scores


@torch.no_grad()
def evaluate(net,mode,device,smoke):
    net.eval()
    results = {}
    for length in (3,8,32,48,60):
        for stream in ('mixed','original','paired'):
            size = 16 if smoke else 1024
            seed = 971000+length
            if stream=='mixed':
                features,truth = mixed(seed,size,length,device)
                features[...,14] = (length+3-torch.arange(length+1,device=device))/(length+3)
                features[...,15] = (length+3)/16.
            else:
                features,truth = history(seed,size,length,device,stream=='paired')
            limit = 2 if stream=='paired' else 3
            results[f'{stream}_{length}'] = rollout(net,mode,features,truth[:,-1],limit)
    return results,real(net.cpu(),mode)


def train(out,config,mode,seed,branch,device):
    name = f'{seed}-{mode}-{branch}'
    checkpoint = out/(name+'.pt')
    report = out/(name+'.json')
    if report.exists():
        assert json.loads(report.read_text(encoding='utf8'))['checkpoint']==sha(checkpoint)
        return
    torch.manual_seed(seed)
    net,opt = make(mode,device)
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['name']==name and saved['config']==config
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        start = saved['step']
    size = config['batch']
    steps = config['steps']
    clock = time.perf_counter()
    last = start
    for index in range(start,steps):
        loss = update(net,opt,mode,batch(seed,index,size,device,branch),device)
        if (index+1)%100==0 or index+1==steps or index==start:
            number = float(loss)
            rate = size*(index+1-last)/(time.perf_counter()-clock)
            gpu = telemetry() if device=='cuda' else {}
            status = dict(model=name,step=index+1,loss=number,seq_s=rate,**gpu)
            print(status,flush=True)
            with (out/'metrics.jsonl').open('a',encoding='utf8') as stream:
                stream.write(json.dumps(status,allow_nan=False)+'\n')
            if (index+1)%400==0 or index+1==steps or (out/'STOP').exists() or gpu.get('temp_C',0)>=85:
                temporary = checkpoint.with_suffix('.partial')
                torch.save(dict(config=config,name=name,step=index+1,net=net.state_dict(),opt=opt.state_dict()),temporary)
                temporary.replace(checkpoint)
            if gpu.get('temp_C',0)>=85 or (out/'STOP').exists():
                raise SystemExit('Paused with checkpoint')
            clock = time.perf_counter()
            last = index+1
    tests,tools = evaluate(net,mode,device,config['smoke'])
    save(report,dict(config=config,model=name,checkpoint=sha(checkpoint),tests=tests,tools=tools))
    print('evaluated',name,{key:value['passed'] for key,value in tests.items()},flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Checks disabled')
    manifest = ROOT/'manifest.json'
    for name,checksum in json.loads(manifest.read_text()).items():
        assert sha(ROOT/name)==checksum,name
    torch.set_num_threads(2)
    device = 'cpu' if args.smoke else 'cuda'
    name = 'cpu' if args.smoke else torch.cuda.get_device_name(0)
    if not args.smoke:
        if '5080' not in name or not torch.cuda.is_bf16_supported():
            raise RuntimeError(name)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        print(name,telemetry(),flush=True)
    out = ROOT/('smoke' if args.smoke else 'run5080')
    config = dict(device=name,torch=str(torch.__version__),smoke=args.smoke,source=sha(manifest),
                  steps=4 if args.smoke else 4000)
    if args.resume:
        old = json.loads((out/'config.json').read_text())
        assert all(old[key]==value for key,value in config.items())
        config = old
        if not args.smoke:
            free,total = torch.cuda.mem_get_info()
            if free<3*1024**3:
                raise RuntimeError('Insufficient free memory')
            torch.cuda.set_per_process_memory_fraction(min(.88,(free-2*1024**3)/total))
    else:
        if out.exists():
            raise RuntimeError('Use --resume with existing run')
        size,speeds = (8,{}) if args.smoke else tune()
        config.update(batch=size,speeds=json.loads(json.dumps(speeds)))
        out.mkdir()
        save(out/'config.json',config)
    print(config,flush=True)
    for seed in list(SEEDS)[:1] if args.smoke else SEEDS:
        for branch in ('mixed','original'):
            for mode in MODES:
                train(out,config,mode,seed,branch,device)
                with zipfile.ZipFile(out/'results.tmp','w',zipfile.ZIP_DEFLATED) as archive:
                    for path in sorted(out.glob('*.json'))+[out/'metrics.jsonl']:
                        archive.write(path,path.name)
                (out/'results.tmp').replace(out/'results.zip')
    print('Completed',out,flush=True)


if __name__=='__main__':
    main()
