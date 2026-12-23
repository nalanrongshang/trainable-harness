"""Paired out-of-sample evaluation. No deployment access to hidden rates."""
import hashlib
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from artifacts import LAYOUT, build
from routes import Router, ROOT
from world import execute, workload

MODES = ('fixed','single','floor','original','exact','reset','62001','62002','62003')
CONDITIONS = ('normal','local','global','mixed')


def batch(mode, group, seed, condition, gate=False):
    disk = group=='disk'
    if gate and mode not in ('single','62001'):
        from gate import Gate
        router = Gate(mode,seed)
    else:
        router = Router(mode)
    result = dict(passed=0, late=0, calls=0, spent=0, recovered=0, empty=0, ns=0)
    for step,(job, _, outcomes) in enumerate(workload(seed,condition,group=='large',LAYOUT if disk else None)):
        start = time.perf_counter_ns()
        router.begin(job)
        row = execute(job,router.choose,outcomes.__getitem__)
        result['ns'] += time.perf_counter_ns()-start
        if disk and mode in (('63001','64001','always') if gate else ('62001','exact')):
            if gate:
                verifier = Gate(mode,seed)
                verifier.begin(job)
                verifier.rates = router.rates.copy()
                from gate import solver
                verifier.solve = solver(job,verifier.rates)
            else:
                verifier = router
            if build(job,verifier.choose,outcomes,seed,step) != row:
                raise RuntimeError('Different file and simulated trajectories')
        router.finish(row['events'])
        result['passed'] += row['success']
        result['late'] += row['success'] and step>=12
        result['calls'] += len(row['events'])
        result['spent'] += row['spent']
        result['recovered'] += row['success'] and any(not event[1] for event in row['events'])
        result['empty'] += not row['events']
    if gate:
        for key in ('decisions','queries','states'):
            result[key] = getattr(router,key,0)
    return result


def score(args):
    group,offset,size,mode,*flags = args
    rows = {condition:[batch(mode,group,seed,condition,*flags) for seed in range(offset,offset+size)]
            for condition in CONDITIONS}
    totals = {field:sum(row[field] for entries in rows.values() for row in entries)
              for field in rows['normal'][0]}
    print(group,mode,totals,flush=True)
    return dict(rows=rows,totals=totals)


def compare(data, key='passed', main_mode='62001'):
    size = len(data[main_mode]['rows']['normal'])
    def counts(mode,index):
        return sum(entries[index][key] for entries in data[mode]['rows'].values())
    for mode,item in data.items():
        delta = [(counts(main_mode,index)-counts(mode,index))*100/96 for index in range(size)]
        margin = {8:2.365,12:2.201,48:2.012,64:1.998,128:1.979}[size]*statistics.stdev(delta)/size**.5
        center = statistics.mean(delta)
        item['delta_pp'] = [center,center-margin,center+margin]
        print(mode, [round(value,3) for value in item['delta_pp']],flush=True)


def main():
    digest = {str(seed):hashlib.sha256((ROOT/'rankers'/f'{seed}.json').read_bytes()).hexdigest()
              for seed in range(62001,62004)}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group,offset,size in [('large',1520100,48),('small',1510100,48),('disk',1530100,8)]:
            tasks = [(group,offset,size,mode) for mode in MODES]
            data = dict(zip(MODES,pool.map(score,tasks)))
            compare(data)
            report = dict(weights=digest,seed_start=offset,batches=size,group=group,data=data)
            path = ROOT/f'routes_{group}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(report,indent=2),encoding='utf8')
            temp.replace(path)


if __name__ == '__main__':
    main()
