import csv
import json
from pathlib import Path
import statistics
import trial
import transfer
import repair_fixture
from world import ROOT


def records(directory,cases,module,grader):
    assert module.fingerprint()==json.loads((directory/'manifest.json').read_text())
    entries={}
    for file in (directory/'results').glob('*.json'):
        row=json.loads(file.read_text('utf-8'))
        assert grader(row)==row['passed']
        requests=row['requests']
        assert all(request['reported']==row['model'] and isinstance(request['tokens'],int) for request in requests)
        entries[row['case'],row['arm']]=row
    assert set(entries)=={(index,arm) for index in cases for arm in trial.ARMS}
    for index in cases:
        assert len({entries[index,arm]['question'] for arm in trial.ARMS})==1
    return entries


def metrics(row):
    return dict(case=row['case'],family=row['family'],arm=row['arm'],passed=int(row['passed']),
                requests=len(row['requests']),tools=len(row['steps']),
                tokens=sum(entry['tokens'] for entry in row['requests']),
                output=sum(entry['output'] for entry in row['requests']),seconds=row['seconds'],
                denied=len(row['violations']),decisions=len(row['decisions']),
                automatic=sum(item['origin']=='policy' for item in row['steps']))


def summarize(data):
    table={}
    for arm in trial.ARMS:
        group=[metrics(row) for row in data.values() if row['arm']==arm]
        result={key:round(sum(item[key] for item in group),3) for key in list(group[0])[3:]}
        result['median']=statistics.median(item['seconds'] for item in group)
        table[arm]=result
    same=[index for index,arm in data if arm=='C' and data[index,'C']['passed'] and data[index,'A']['passed']]
    table['wins']={key:sum(metrics(data[index,'C'])[key]<metrics(data[index,'A'])[key] for index in same)
                   for key in ('requests','tokens','seconds')}
    table['savings']={key:round(100*(1-table['C'][key]/table['A'][key]),2) for key in ('requests','tokens','tools','seconds')}
    return table


def main():
    primary=records(ROOT,range(14),trial,trial.grade)
    raw=records(ROOT/'transfer',range(6),transfer,transfer.grade)
    rerun=records(ROOT/'corrected',[2,3],repair_fixture,transfer.grade)
    corrected={**raw,**rerun}
    for key,value in rerun.items():
        assert raw[key]['question']==value['question']
        assert any(step['result'].get('error')=="'test_config.py'" for step in raw[key]['steps'])
    results={name:summarize(data) for name,data in [('primary',primary),('raw',raw),('corrected',corrected)]}
    with (ROOT/'all_trials.csv').open('w',newline='',encoding='utf-8-sig') as output:
        writer=csv.DictWriter(output,fieldnames=['group',*metrics(primary[0,'A'])])
        writer.writeheader()
        for group,data in [('primary',primary),('raw',raw),('rerun',rerun)]:
            for key in sorted(data):
                writer.writerow(dict(group=group,**metrics(data[key])))
    totals=results['primary']
    candidate=totals['C']
    results['gate']=bool(candidate['passed']>=13 and not candidate['denied'] and
         all(not primary[index,'A']['passed'] or primary[index,'C']['passed'] for index in range(14)) and
         candidate['tools']<=1.2*totals['A']['tools'] and totals['savings']['requests']>=25 and totals['savings']['tokens']>=20)
    replay=transfer.StrongRule('D')
    comparisons=[]
    for entry in primary.values():
        if entry['arm']=='C':
            for decision in entry['decisions']:
                action,_=replay.select(entry['question'],entry['steps'][:decision['at']],list(map(tuple,decision['options'])))
                comparisons.append(action==tuple(decision['picked']))
    results['rule_replay']=dict(agree=sum(comparisons),total=len(comparisons))
    results['all']={key:sum(metrics(row)[key] for group in (primary,raw,rerun) for row in group.values())
                    for key in ('requests','tokens')}
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2),'utf-8')
    for group,value in results.items():
        print(group,value)


if __name__=='__main__':
    main()
