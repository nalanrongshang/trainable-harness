import hashlib
import json
import sys

import torch
from audit_local import ALL, audit, as_json
from branch_train import ROOT, examples, plan, train
from model import Controller, device
from sync_env import CASES, evaluate, training_set
from train import save

STRESS = ALL | {'clean14': (14, 0), 'five14': (14, 5), 'clean16': (16, 0), 'six16': (16, 6)}
REPAIR = ('double8', 'triple10', 'quad12', 'five14', 'six16')


def score(path, row):
    net = Controller()
    net.load_state_dict(torch.load(path, weights_only=True))
    scores = evaluate(net, cases=STRESS)
    audit(scores, STRESS)
    assert as_json({name:scores[name] for name in CASES}) == as_json(row['scores'])
    return scores


def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    dev, name = device()
    host, counts = training_set(list(CASES.values())[:3])
    batch = tuple(item.to(dev) for item in host)
    base = ROOT/'dev05'/'branch'
    previous = json.loads((base/'results.json').read_text(encoding='utf8'))
    assert previous['eps'] == 1e-6 and counts == previous['counts']
    files = [ROOT/file for file in ('sync_env.py', 'branch_train.py', 'sync_train.py', 'model.py',
             'train.py', 'ledger.py', '../partner/controller.py', 'repeat_train.py', 'repeat_protocol.md',
             'audit_local.py', 'dev05/branch/results.json')]
    report = dict(device=name, torch=str(torch.__version__), eps=1e-6, teachers={}, models={},
                  hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                  rule=evaluate(cases=STRESS))
    audit(report['rule'], STRESS)
    print(name, flush=True)
    for tag in ('asc', 'desc'):
        for mode, drops in [('base', None), ('long', [0,1,1]), ('repeat', [0,1,2])]:
            if drops is not None:
                rows = previous['teachers'][tag] + plan(8, drops, tag == 'desc')
                expert = examples(rows)
                report['teachers'][mode+'_'+tag] = rows
            for seed in (2107,2108,2109):
                source = tag+'_gru'+str(seed)
                key = mode+'_'+source
                if mode == 'base':
                    row = previous['models'][source]
                    path = base/f'{source}-240.pt'
                else:
                    row = train(out, key, seed, False, dev, host, batch, expert, eps=1e-6)
                    path = out/f'{key}-240.pt'
                scores = score(path, row)
                row['stress'] = scores
                report['models'][key] = row
                print(key, [scores[tag]['passed'] for tag in CASES],
                      [scores[tag]['repairs'] for tag in REPAIR],
                      [scores[tag]['passed'] for tag in ('clean10','clean12','clean14','clean16')], flush=True)
                save(out/'results.json', report)


if __name__ == '__main__':
    run(ROOT/sys.argv[1])
