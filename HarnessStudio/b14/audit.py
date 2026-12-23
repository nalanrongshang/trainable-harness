from pathlib import Path
import csv
import json
import statistics
import sys

ROOT=Path(__file__).resolve().parent
GROUPS='ABCD'


def metrics(row):
    steps=row['steps']
    requests=row['requests']
    prior=set()
    repeated=0
    policy_repeat=0
    failures=0
    auto=set()
    blocked=0
    for step in steps:
        action=step['name'],step['target']
        result=step['result']
        if step['name']=='write_file':
            prior.clear()
            auto.clear()
        else:
            if action in prior:
                repeated+=1
            if step['origin']=='model' and action in auto:
                policy_repeat+=1
            prior.add(action)
            if step['origin']=='policy':
                auto.add(action)
        if 'error' in result or result.get('exit',0)!=0:
            failures+=1
        blocked+=int(bool(result.get('denied')))
    def usage(key):
        return sum(entry[key] for entry in requests) if requests and all(
            isinstance(entry.get(key),int) for entry in requests) else None
    return dict(task=row['task'],arm=row['arm'],passed=int(row['passed']),rounds=len(requests),
                tools=len(steps),repeat=repeated,cross=policy_repeat,failed_tools=failures,
                blocked=blocked,decisions=len(row['decisions']),auto=sum(step['origin']=='policy' for step in steps),
                seconds=row['seconds'],tokens=usage('tokens'),input=usage('input'),output=usage('output'),
                issue=row['error'])


def audit(output='online'):
    rows=[json.loads(file.read_text('utf-8')) for file in sorted((ROOT/output).glob('*.json'))]
    samples=[metrics(row) for row in rows]
    if not samples:
        return
    print(len(rows),'records')
    if len(rows)==48:
        assert len(set((row['number'],row['arm']) for row in rows))==48
        assert all(len({row['question'] for row in rows if row['number']==index})==1 for index in range(12))
    with (ROOT/(output+'.csv')).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    summary={}
    for group in GROUPS:
        arm=[sample for sample in samples if sample['arm']==group]
        if not arm:
            continue
        totals={key:round(sum(sample[key] for sample in arm),3) if all(sample[key] is not None for sample in arm) else None
                for key in list(arm[0])[2:-1]}
        totals.update(n=len(arm),median=statistics.median(sample['seconds'] for sample in arm))
        summary[group]=totals
        print(group,totals)
    (ROOT/(output+'_summary.json')).write_text(json.dumps(summary,indent=2),'utf-8')
    for row in rows:
        if not row['passed']:
            print('FAIL',row['arm'],row['task'],row['error'],repr(row['answer'][:70]),
                  [(step['origin'],step['name'],step['target']) for step in row['steps']])
    for number in range(12):
        group=[sample for sample in samples if sample['task']==next(
            (row['task'] for row in rows if row['number']==number),None)]
        if len(group)==4:
            print(group[0]['task'],' '.join(str(entry['rounds'])+('!' if not entry['passed'] else '') for entry in group))


if __name__=='__main__':
    audit(*sys.argv[1:])
