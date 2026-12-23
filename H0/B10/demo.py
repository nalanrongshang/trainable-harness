"""Local, file-based example of a bounded action controller."""
import argparse
import json
import tempfile
from pathlib import Path

from artifacts import build, LAYOUT, NAMES
from gate import Gate
from routes import Router
from world import Edge, Job


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('Duplicate identifier')
    return result


def read(path):
    records = path.read_text(encoding='utf-8-sig')
    data = json.loads(records,object_pairs_hook=unique)
    if not isinstance(data,dict) or not all(key.strip() for key in data):
        raise ValueError('Expected a JSON object keyed by product ID')
    return data


def run(inputs, directory, mode, fault):
    layout,goal = LAYOUT
    priors = (.94,.97,.78,.82,.95,.93,.98,.84)
    job = Job([Edge(source,target,1,rate) for (source,target),rate in zip(layout,priors)],goal,6)
    router = Router(mode) if mode == '62001' else Gate(mode)
    router.begin(job)
    outcomes = [True]*len(layout)
    if fault:
        outcomes[router.choose(job.initial,job.actions(job.initial))] = False
        router = Router(mode) if mode == '62001' else Gate(mode)
        router.begin(job)
    output = directory/'bundle.zip'
    row = build(job,router.choose,outcomes,0,0,inputs=inputs,destination=output)
    router.finish(row['events'])
    trace = dict(mode=mode, simulated_first_failure=fault, success=row['success'],
                 events=[dict(tool=NAMES[index],verified=success,budget_left=left)
                         for index,success,left in row['events']],
                 searches=getattr(router,'queries',0),planner_states=getattr(router,'states',0))
    with (directory/'trace.json').open('x',encoding='utf8') as stream:
        json.dump(trace,stream,indent=2)
    for event in trace['events']:
        print(event['tool'], 'OK' if event['verified'] else 'FAILED (injected)',event['budget_left'])
    print('Trace:',directory/'trace.json')
    if not row['success']:
        raise RuntimeError('No verified archive')
    print('Verified:',output)
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stock',type=Path)
    parser.add_argument('--prices',type=Path)
    parser.add_argument('--mode',choices=['always','62001','63001','64001'])
    parser.add_argument('--fault',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    if bool(args.stock) != bool(args.prices):
        parser.error('Supply both --stock and --prices')
    demo = args.stock is None
    inputs = ({'A':2,'B':5},{'B':130,'A':250}) if demo else (read(args.stock),read(args.prices))
    root = args.out or Path.cwd()
    root.mkdir(exist_ok=True,parents=True)
    directory = Path(tempfile.mkdtemp(prefix='B10-',dir=root))
    run(inputs,directory,args.mode or ('64001' if demo else 'always'),args.fault or demo)


if __name__ == '__main__':
    main()
