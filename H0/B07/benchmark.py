import json
from demo import run, sample, scenario
from router import ROOT, Model


def main():
    methods = {name: name for name in ['fixed', 'cheap', 'ratio', 'reliable', 'oracle']}
    methods['57001'] = Model()
    results = {}
    for seed in range(930001, 930257):
        task, outcomes = scenario(seed)
        results[seed] = {name: run(task, method, outcomes, sample(seed)) for name, method in methods.items()}
    summary = {}
    for name in methods:
        rows = [record[name] for record in results.values()]
        wins = [row for row in rows if row['success']]
        failed_first = [row for row in rows if row['trace'] and not row['trace'][0][1]]
        summary[name] = dict(passed=len(wins), total=len(rows), spent=sum(row['spent'] for row in rows),
                             first_failure=len(failed_first), recovered=sum(row['success'] for row in failed_first),
                             empty=sum(not row['trace'] for row in rows),
                             calls=sum(len(row['trace']) for row in rows))
        print(name, summary[name], flush=True)
    (ROOT/'benchmark.json').write_text(json.dumps(dict(summary=summary, runs=results), indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
