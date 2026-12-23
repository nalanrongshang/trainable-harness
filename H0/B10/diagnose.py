import json
from statistics import mean
import torch
from evaluate import trial, methods, CONDITIONS
from policy import ROOT


def run():
    policies = methods()
    results = {}
    for large, offset in [(False,1130100),(True,1140100)]:
        for condition in CONDITIONS:
            summary = {}
            for name in ('fixed','60001','reset','prior','counts'):
                for feasible in ([False, True] if name in ('60001','fixed','reset') else [False]):
                    label = name+('_feasible' if feasible else '')
                    rows = [trial(seed, condition, policies[name], large=large, feasible=feasible)[0]
                            for seed in range(offset, offset+24)]
                    summary[label] = {key:sum(row[key] for row in rows) for key in rows[0]}
            results[str(large)+'_'+condition] = summary
            print(large, condition, {name:item['passed'] for name,item in summary.items()}, flush=True)
    (ROOT/'diagnostic.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    torch.set_num_threads(1)
    run()
