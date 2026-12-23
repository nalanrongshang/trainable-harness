import hashlib
import itertools
import json
import sys

import torch
from model import Controller
from sync_env import ACTIONS, CASES, WORLDS, evaluate, reactive_bound
from sync_train import ROOT
from train import save


EXTRA = {'clean10':(10,0), 'triple10':(10,3), 'clean12':(12,0), 'quad12':(12,4)}
ALL = CASES | EXTRA


def replay(world, actions, drops):
    source, dest = world
    receipts = []
    for index, code in enumerate(actions):
        assert code in ACTIONS
        if code == 8:
            assert index == len(actions)-1
            return receipts, dest == source
        if code in (0,1):
            value = dest if code else source
            receipts.append(1 if value < 0 else 3 if value > 0 else 2)
        else:
            if drops > 0:
                drops -= 1
            else:
                dest += {3:1, 5:-1}[code]
            receipts.append(4)
    return receipts, False


def audit(scores, cases):
    for name, (budget, drops) in cases.items():
        entries = scores[name]['runs']
        assert [tuple(row['world']) for row in entries] == WORLDS
        for row in entries:
            actions = row['actions']
            assert 0 < len(actions) <= budget and (actions[-1] == 8 or len(actions) == budget)
            assert replay(row['world'], actions, drops) == (row['receipts'], row['passed'])
        assert sum(row['passed'] for row in entries) == scores[name]['passed']


def as_json(data):
    return json.loads(json.dumps(data))


def main(out):
    torch.set_num_threads(1)
    rule = evaluate(cases=ALL)
    audit(rule, ALL)
    assert all(case['passed'] == 4 for case in rule.values())
    bound = reactive_bound()
    assert bound == 3
    report = dict(rule=rule, reactive4=bound, models={}, hashes={})
    for folder, expected in [('terminal', 6), ('branch', 12)]:
        directory = out/folder
        source = directory/'results.json'
        results = json.loads(source.read_text(encoding='utf-8'))
        assert len(results['models']) == expected and results['eps'] == 1e-6
        counts = []
        for budget, drops in list(CASES.values())[:3]:
            for world in WORLDS:
                counts.append(sum(replay(world, prefix+(8,), drops)[1]
                                for length in range(budget)
                                for prefix in itertools.product(ACTIONS[:-1], repeat=length)))
        assert counts == results['counts'], (counts, results['counts'])
        for name, digest in results['hashes'].items():
            path = ROOT.parent/'partner'/name if name == 'controller.py' else ROOT/name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        for key, data in results['models'].items():
            reset = 'reset' in key
            model = Controller()
            if folder == 'branch':
                model.load_state_dict(torch.load(directory/f'{key}-80.pt', weights_only=True))
                early = evaluate(model, reset)
                assert as_json(early) == data['early']
                audit(early, CASES)
            suffix = '-240' if folder == 'branch' else ''
            model.load_state_dict(torch.load(directory/f'{key}{suffix}.pt', weights_only=True))
            scores = evaluate(model, reset, cases=ALL)
            assert as_json({name:scores[name] for name in CASES}) == data['scores']
            audit(scores, ALL)
            if not reset:
                cleared = evaluate(model, True)
                assert as_json(cleared) == data['cleared']
                audit(cleared, CASES)
            report['models'][key] = scores
            print(key, [case['passed'] for case in scores.values()],
                  'cleared', [case['passed'] for case in (data['cleared'] or {}).values()],
                  'early', [case['passed'] for case in (data.get('early') or {}).values()], flush=True)
        for path in [source, *directory.glob('*.pt')]:
            report['hashes'][str(path.relative_to(out))] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(out/'audit.json', report)
    print('OK', len(report['models']), len(report['hashes']))


if __name__ == '__main__':
    main(ROOT/sys.argv[1])
