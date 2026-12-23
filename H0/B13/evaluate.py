import gzip
import hashlib
import json
import statistics
from concurrent.futures import ProcessPoolExecutor

from cases import CONDITIONS,scenario,environment
from harness import ROOT,Need,run

MODES = ('blind','direct','probe','threshold','no_probe','68001','68002','68003','68004')
SPLITS = {'small':(2310000,512),'large':(2320000,2048)}
FIELDS = ('success','spent','calls','queries','discovered','blocked','recovered')


def metrics(row):
    discovered = blocked = queries = 0
    for name,kind,result,left in row['events']:
        queries += kind=='probe'
        if isinstance(result,Need) and result.artifact:
            discovered += 1
            blocked += kind=='execute'
    return [int(row['success']),row['spent'],len(row['events']),queries,discovered,blocked,
            int(row['success'] and blocked>0)]


def batch(args):
    split,start,modes = args
    rows = []
    for seed in range(start,start+32):
        for condition in CONDITIONS:
            job,hidden = scenario(seed,condition,split=='large')
            row = dict(seed=seed,condition=condition,split=split)
            for mode in modes:
                row[mode] = metrics(run(job,environment(hidden),mode))
            rows.append(row)
    return rows


def summarize(rows,splits=SPLITS,modes=MODES):
    summary = {}
    for split,(start,size) in splits.items():
        for condition in CONDITIONS:
            data = [row for row in rows if row['condition']==condition and row['split']==split]
            if [row['seed'] for row in data]!=list(range(start,start+size)):
                raise ValueError('Incomplete split')
            result = {}
            for mode in modes if split=='large' else modes+('exact',):
                differences = [(row['68001'][0]-row[mode][0])*100 for row in data]
                center = statistics.mean(differences)
                margin = 1.96*statistics.stdev(differences)/size**.5
                result[mode] = dict(zip(FIELDS,map(sum,zip(*(row[mode] for row in data)))))
                result[mode]['delta'] = [center,center-margin,center+margin]
            summary[split+'_'+condition] = result
    return summary


def main(splits=SPLITS,modes=MODES,prefix=''):
    tasks = [(split,seed,modes if split=='large' else modes+('exact',))
             for split,(start,size) in splits.items() for seed in range(start,start+size,32)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [row for chunk in pool.map(batch,tasks) for row in chunk]
    with gzip.open(ROOT/(prefix+'trials.jsonl.gz'),'wt',encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')
    report = summarize(rows,splits,modes)
    for split,data in report.items():
        print(split,[(mode,item['success']) for mode,item in data.items()],flush=True)
    output = dict(report=report,weights={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (ROOT/'models').glob('6800[1-4].json')})
    (ROOT/(prefix+'summary.json')).write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
