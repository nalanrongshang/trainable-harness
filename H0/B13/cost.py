"""Shared-budget evaluation on matched blocks of consecutive jobs."""
import json
import statistics
from concurrent.futures import ProcessPoolExecutor

from cases import scenario,environment
from harness import ROOT,run,Job

METHODS = ('threshold','conservative','68001','69001','69002','69003','69004')


def block(start):
    data = {}
    tasks = [scenario(seed,'normal',True) for seed in range(start,start+64)]
    for mode in METHODS:
        data[mode] = {}
        for condition in ('limited','ordinary'):
            left = 480 if condition=='limited' else 64*22
            deliveries = paid = attempts = 0
            for task,hidden in tasks:
                if left==0:
                    break
                job = task if left>=task.start.left else Job(task.tools,task.goal,left)
                row = run(job,environment(hidden),mode)
                left -= row['spent']
                deliveries += int(row['success'])
                paid += row['spent']
                attempts += bool(row['events'])
            data[mode][condition] = [deliveries,paid,attempts]
    return data


def summary(rows):
    results = {}
    if len(rows)!=128:
        raise ValueError('Incomplete blocks')
    for condition in ('limited','ordinary'):
        entry = {}
        for mode in METHODS:
            deliveries,paid,attempts = map(sum,zip(*(row[mode][condition] for row in rows)))
            gaps = [(row['69001'][condition][0]-row[mode][condition][0])*100/64 for row in rows]
            center = statistics.mean(gaps)
            margin = 1.979*statistics.stdev(gaps)/len(gaps)**.5
            entry[mode] = dict(success=deliveries,spent=paid,attempts=attempts,
                               delta=[center,center-margin,center+margin])
        results[condition] = entry
    return results


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(block,range(2500000,2508192,64)))
    report = summary(rows)
    for condition,data in report.items():
        print(condition,[(name,item['success'],item['spent']) for name,item in data.items()])
    (ROOT/'cost.json').write_text(json.dumps(dict(blocks=rows,results=report),indent=2))
