import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O')
    expected = json.loads((ROOT/'manifest.json').read_text())
    for name, digest in expected.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('File changed: '+name)
    print('Verified',len(expected),'files',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--out',type=Path,default=Path('recheck01'))
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    verify()
    if args.verify_only:
        return
    from repair18 import device, train, save, SEEDS
    import schedule19
    import assess18
    import assess19
    import audit19
    import torch
    started = time.perf_counter()
    _,name = device(args.backend)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    base, controller = out/'dev18', out/'dev19'
    train(base,args.backend,False)
    schedule19.fit(controller,args.backend)
    assess18.assess(base)
    assess19.assess(base,controller)
    audit19.audit(base,controller)
    reference = json.loads((ROOT/'reference.json').read_text())
    training = json.loads((base/'training.json').read_text())
    same_data = all(training['pools'][str(seed)]['data']==reference['fingerprints'][str(seed)]
                    for seed in SEEDS)
    delta, selection, diagnostics = {}, {}, {}
    for stage,folder,method in [('dev18',base,'rank4'),('dev19',controller,'learned')]:
        report = json.loads((folder/'results.json').read_text())
        for kind,row in report['held'].items():
            key = stage+'_'+kind
            delta[key] = row['methods'][method]['rate']-reference[key]['rate']
            selection[key] = row['best']==reference[key]['best']
            diagnostics[key] = dict(gain=row['paired']['gain'],ci=row['paired']['ci'],
                                    same_budget_gain=assess18.local(row['paired']))
    audit = json.loads((controller/'audit.json').read_text())
    match = (same_data and all(selection.values()) and max(map(abs,delta.values()))<=.005
             and audit['causal']==48960 and audit['recount']==538560)
    status = dict(backend=args.backend,device=name,torch=str(torch.__version__),python=sys.version,
                  same_pools=same_data,selection_match=selection,rate_difference=delta,
                  local_checks=diagnostics,replication_match=match,
                  cuda_recheck_passed=args.backend=='cuda' and match,formal_authorized=False,
                  seconds=time.perf_counter()-started)
    save(out/'status.json',status)
    print(status,flush=True)
    if not match:
        raise SystemExit('Replication mismatch. Preserve files for review.')


if __name__=='__main__':
    main()
