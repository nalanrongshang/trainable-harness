import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import torch

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    temporary.replace(path)


def verify():
    if not __debug__:
        raise RuntimeError('Do not use -O')
    manifest = ROOT/'manifest.json'
    for name,expected in json.loads(manifest.read_text(encoding='utf8')).items():
        if sha(ROOT/name)!=expected:
            raise RuntimeError('File changed '+name)
    return sha(manifest)


def step(net,optimizer,mode,seed,index,size,device):
    from tasks import history, loss_for
    features,state = history(seed*10000+index,size,(8,16,24,32)[index%4],device)
    optimizer.zero_grad(set_to_none=True)
    loss = loss_for(net,mode,features,state)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def train(out,config,seed,mode,device):
    from tasks import build, real, synthetic
    smoke = config['smoke']
    steps,size,interval = (4,16,2) if smoke else (4000,256,250)
    name = f'{seed}-{mode}'
    path = out/(name+'.pt')
    summary = out/(name+'.json')
    if summary.exists():
        stats = json.loads(summary.read_text(encoding='utf8'))
        assert stats['sha']==sha(path) and stats['config']==config
        return stats
    torch.manual_seed(seed)
    net = build(mode).to(device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001,foreach=False)
    start,log = 0,[]
    if path.exists():
        checkpoint = torch.load(path,weights_only=True,map_location='cpu')
        assert checkpoint['config']==config and checkpoint['name']==name
        net.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start,log = checkpoint['steps'],checkpoint['log']
        print('Resuming',name,start,flush=True)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    for index in range(start,steps):
        loss = step(net,optimizer,mode,seed,index,size,device)
        if (index+1)%interval:
            continue
        record = dict(step=index+1,loss=float(loss),seconds=time.perf_counter()-clock,
                      peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
        log.append(record)
        temporary = path.with_suffix('.partialpt')
        torch.save(dict(config=config,name=name,model=net.state_dict(),optimizer=optimizer.state_dict(),
                        steps=index+1,log=log),temporary)
        temporary.replace(path)
        print(name,record,flush=True)
        clock = time.perf_counter()
    net.eval()
    diagnostics = synthetic(net,mode,device,smoke)
    traces = real(net.cpu(),mode)
    result = dict(config=config,seed=seed,mode=mode,sha=sha(path),log=log,params=sum(
        parameter.numel() for parameter in net.parameters()),synthetic=diagnostics,real=traces)
    save(summary,result)
    return result


def check_resume(device):
    from tasks import build
    errors = {}
    for mode in ('prefix','gru','latest'):
        torch.manual_seed(810)
        net = build(mode).to(device)
        optimizer = torch.optim.AdamW(net.parameters(),lr=.001,foreach=False)
        step(net,optimizer,mode,810,0,16,device)
        import io
        memory = io.BytesIO()
        torch.save((net.state_dict(),optimizer.state_dict()),memory)
        memory.seek(0)
        params,opt = torch.load(memory,weights_only=True,map_location='cpu')
        copy = build(mode).to(device)
        copy.load_state_dict(params)
        other = torch.optim.AdamW(copy.parameters(),lr=.001,foreach=False)
        other.load_state_dict(opt)
        loss = step(net,optimizer,mode,810,1,16,device)
        second = step(copy,other,mode,810,1,16,device)
        diff = max([float((loss-second).abs())]+[float((original.detach()-restored.detach()).abs().max())
                   for original,restored in zip(net.parameters(),copy.parameters())])
        assert diff<=1e-6,(mode,diff)
        errors[mode] = diff
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    fingerprint = verify()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.device=='cpu' and not args.smoke:
        raise RuntimeError('CPU only for smoke')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = dict(manifest=fingerprint,torch=str(torch.__version__),cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',smoke=args.smoke)
    print(config,flush=True)
    out = args.out.resolve()
    if args.resume:
        if json.loads((out/'config.json').read_text())!=config:
            raise RuntimeError('Incompatible checkpoint')
    else:
        out.mkdir(exist_ok=False)
        save(out/'config.json',config)
    from partner.prefix_model import run_prefix_unit_tests
    checks = run_prefix_unit_tests(args.device)
    assert checks['all_passed']
    save(out/'checks.json',dict(prefix=checks,resume=check_resume(args.device)))
    table = []
    for seed in range(53001,53002 if args.smoke else 53007):
        for mode in ('prefix','gru','latest'):
            row = train(out,config,seed,mode,args.device)
            table.append(dict(seed=seed,mode=mode,seconds=sum(item['seconds'] for item in row['log']),
                tasks={key:entry[mode]['passed'] for key,entry in row['synthetic'].items()},
                real={start:sum(item['passed'] for item in row['real'] if item['start']==start)
                      for start in ('free','fault')}))
            print(table[-1],flush=True)
            save(out/'summary.json',table)
            archive = out/'return.partial'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                for file in sorted(out.glob('*.json')):
                    if file.stem in ('config','checks','summary') or file.stem in {
                        str(item['seed'])+'-'+item['mode'] for item in table}:
                        bundle.write(file,file.name)
            archive.replace(out/'return.zip')
    print('Completed',len(table),'models',out/'return.zip',flush=True)


if __name__=='__main__':
    main()
