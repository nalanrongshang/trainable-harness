import gzip
import hashlib
import itertools
import json
import sys
from pathlib import Path

from audit_multi import run as audit
from multi import Planner, PRIOR, ROOT, make, control, check_replay


def run(out):
    out.mkdir(exist_ok=False)
    base = ROOT/'dev15'
    report = json.loads((base/'results.json').read_text(encoding='utf8'))
    report['hashes']['cap.py'] = hashlib.sha256((ROOT/'cap.py').read_bytes()).hexdigest()
    for name in ('scan','uniform','verify','write_check'):
        original = base/f'{name}.jsonl.gz'
        (out/original.name).write_bytes(original.read_bytes())
    models = {'oracle':Planner(PRIOR)}
    for seed,fit in report['pools'].items():
        for method in ('neural','freq'):
            models[method+seed] = Planner(fit[method])
        original = base/f'pool{seed}.pt'
        (out/original.name).write_bytes(original.read_bytes())
    for policy,planner in models.items():
        scores = {}
        with gzip.open(out/f'{policy}.jsonl.gz','wt',encoding='utf8') as stream:
            for kind in ('sql','zip'):
                cells = []
                for level,fault in itertools.product((1,2,3),(False,True)):
                    group = []
                    for index in range(300):
                        task = make(kind,index,level,fault)
                        size = len(task[0])
                        budget = size+1 if level<3 else (14*size)//5+1
                        assert budget<=task[-1]
                        limited = (*task[:-1],budget)
                        row = control(limited,kind,planner)
                        check_replay(task,row)
                        stream.write(json.dumps([kind,level,fault,index,row])+'\n')
                        group.append([int(row['passed']),len(row['actions']),int(row['timeout'])])
                    cells.append(group)
                scores[kind] = cells
        report['summary'][policy] = scores
        print(policy,[tuple(sum(item[column] for cell in cells for item in cell)
                           for column in (0,1)) for cells in scores.values()],flush=True)
    (out/'results.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    audit(out)


if __name__=='__main__':
    run(ROOT/sys.argv[1])
