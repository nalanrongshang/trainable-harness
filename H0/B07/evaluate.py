import json
import random
import statistics
from functools import lru_cache

from router import ROOT, Model
from train import make_task, SEEDS


def probability(task, method):
    @lru_cache(None)
    def visit(state):
        action = task.choose(state, method)
        if action is None:
            return float(task.complete(state))
        chance = task.tools[action].probability
        return (chance*visit(task.advance(state, action, True))
                + (1-chance)*visit(task.advance(state, action, False)))
    result = visit(task.initial)
    visit.cache_clear()
    return result


def evaluate(large):
    rng = random.Random(834034 + int(large))
    methods = {key: key for key in ['fixed', 'cheap', 'reliable', 'ratio']}
    methods.update({str(seed): Model(seed) for seed in SEEDS})
    rows = []
    while len(rows) < 512:
        task = make_task(rng, large)
        if len(task.options(task.initial)) < 2:
            continue
        scores = {'optimal': task.oracle(task.initial)[0]}
        for name, method in methods.items():
            scores[name] = probability(task, method)
            if scores[name] > scores['optimal']+1e-7:
                raise ArithmeticError(name)
        rows.append(scores)
        task.options.cache_clear()
        task.oracle.cache_clear()
    summary = {}
    for name in rows[0]:
        delta = [row['57001']-row[name] for row in rows]
        summary[name] = dict(success=statistics.mean(row[name] for row in rows),
                             mean_difference=statistics.mean(delta),
                             paired_se=statistics.stdev(delta)/len(delta)**.5)
    print(large, summary, flush=True)
    return dict(summary=summary, rows=rows)


if __name__ == '__main__':
    results = dict(small=evaluate(False), large=evaluate(True))
    (ROOT/'held.json').write_text(json.dumps(results, indent=2), encoding='utf8')
