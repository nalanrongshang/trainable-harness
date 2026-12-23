"""Paired comparisons across independent jobs. Rebuild summaries from raw rows."""
import gzip
import hashlib
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from control import ROOT,execute,weights
from files import run_files
from problems import CASES,problem,receipt

MODES = ('single','verify','abandon','exact','masked','65001','65002','65003','65004')
GROUPS = {'large':(1800000,2048),'small':(1810000,2048),'disk':(1820000,96)}
FIELDS = ('passed','calls','checks','spent','recovered','states','ns')


def batch(params):
    group,start,modes = params
    rows = []
    for seed in range(start,start+32):
        for case in CASES:
            task,hidden = problem(seed,case,group)
            record = dict(seed=seed,case=case)
            for mode in modes:
                if mode.isdigit():
                    weights(mode)
                before = time.perf_counter_ns()
                row = execute(task,lambda index,check:receipt(hidden,index,check),mode)
                elapsed = time.perf_counter_ns()-before
                if group=='disk' and run_files(task,hidden,mode,seed)!=row:
                    raise RuntimeError((seed,case,mode))
                events = row['events']
                record[mode] = [int(row['success']),len(events),sum(event[1] for event in events),
                    row['spent'],int(row['success'] and any(event[2] is None for event in events)),
                    row['states'],elapsed]
            solve = task.planner()
            record['estimated'] = solve(task.start)[0]
            solve.cache_clear()
            rows.append(record)
    return rows


def summarize(group,rows,groups=GROUPS,modes=MODES):
    start,size = groups[group]
    if [(row['seed'],row['case']) for row in rows]!=[(seed,case) for seed in range(start,start+size) for case in CASES]:
        raise ValueError('Incomplete coverage')
    result = dict(count=len(rows),estimated=sum(row['estimated'] for row in rows),data={})
    for mode in modes:
        totals = dict(zip(FIELDS,map(sum,zip(*(row[mode] for row in rows)))))
        by_case = [sum(row[mode][0] for row in rows if row['case']==case) for case in CASES]
        gaps = [sum(item['65001'][0]-item[mode][0] for item in rows[offset:offset+4])*25
                for offset in range(0,len(rows),4)]
        margin = (1.985 if size==96 else 1.961)*statistics.stdev(gaps)/size**.5
        delta = statistics.mean(gaps)
        result['data'][mode] = dict(totals,conditions=by_case,delta_pp=[delta,delta-margin,delta+margin])
    return result


def main(groups=GROUPS,modes=MODES,prefix=''):
    results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for group,(start,size) in groups.items():
            args = [(group,seed,modes) for seed in range(start,start+size,32)]
            rows = [row for chunk in pool.map(batch,args) for row in chunk]
            with gzip.open(ROOT/(prefix+group+'.jsonl.gz'),'wt',encoding='utf8') as stream:
                for item in rows:
                    stream.write(json.dumps(item)+'\n')
            results[group] = summarize(group,rows,groups,modes)
            print(group,[(mode,row['passed'],[round(value,3) for value in row['delta_pp']])
                         for mode,row in results[group]['data'].items()],flush=True)
    results['hashes'] = {path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted((ROOT/'models').glob('6500[1-4].json'))}
    (ROOT/(prefix+'summary.json')).write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
