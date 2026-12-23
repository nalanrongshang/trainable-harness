import csv
import json
from pathlib import Path
from audit_local import audit
from repeat_train import STRESS, REPAIR
from sync_train import ROOT


def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))


def main():
    records = []
    def append(stage, key, scores):
        for name, case in scores.items():
            records.append([stage, key, name, len(case['runs']), case['passed'], case.get('repairs',''),
                            case['calls'], case['timeouts'], len(case['runs'])-case['passed']-case['timeouts']])
    for key, model in load('dev02_retry1/results.json')['models'].items():
        append('dev02', key, model['scores'])
    for name in ('dev03', 'dev04', 'dev05/terminal', 'dev05/branch'):
        data = load(name+'/results.json')
        for key, model in data['models'].items():
            for field in ('early', 'scores', 'cleared'):
                if model.get(field):
                    append(name+'/'+field, key, model[field])
    for key, scores in load('dev05/audit.json')['models'].items():
        append('dev05/audit', key, scores)
    for key, model in load('dev05/clock_probe.json').items():
        for clock, scores in model.items():
            append('clock/'+clock, key, scores)
    data = load('dev06/results.json')
    assert len(data['models']) == 18
    append('dev06', 'rule', data['rule'])
    for key, row in data['models'].items():
        audit(row['stress'], STRESS)
        append('dev06', key, row['stress'])
    for mode in ('base','long','repeat'):
        for order in ('asc','desc','all'):
            group = [row['stress'] for key,row in data['models'].items() if key.startswith(mode+'_')
                     and (order == 'all' or order in key)]
            assert len(group) == (6 if order == 'all' else 3)
            def total(field, labels):
                return sum(scores[label][field] for scores in group for label in labels)
            print(mode, order, [total('repairs',[name]) for name in REPAIR],
                  'clean', total('passed',['clean10','clean12','clean14','clean16']),
                  'repair3+',total('repairs',REPAIR[1:]), 'timeouts',total('timeouts',REPAIR[1:]),
                  'calls',total('calls',REPAIR[1:]),'fit',total('passed',['clean4','clean6','drop6']))
    print('teacher8', {key:[len(row['actions']) for row in rows[12:]] for key,rows in data['teachers'].items()})
    with (ROOT/'all_scores.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stage','model','case','total','passed','repairs','calls','timeouts','wrong_submit'])
        writer.writerows(records)
    print(len(records), 'rows')


if __name__ == '__main__':
    main()
