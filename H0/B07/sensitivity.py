"""Separate the public success estimates from the hidden probabilities."""
from functools import lru_cache
import json

from demo import scenario
from router import Model, Task, Tool, ROOT


def expected(task, truth, method):
    @lru_cache(None)
    def visit(state):
        index = task.choose(state, method)
        if index is None:
            return float(task.complete(state))
        probability = truth.tools[index].probability
        return sum(weight * visit(task.advance(state, index, outcome)) for outcome, weight in
                   [(True, probability), (False, 1-probability)])
    result = visit(task.initial)
    visit.cache_clear()
    return result


def main():
    methods = {key: key for key in ('fixed', 'cheap', 'reliable', 'ratio', 'oracle')}
    methods['57001'] = Model()
    report = {}
    for variant in ('known', 'uniform', 'reversed'):
        totals = dict.fromkeys(methods, 0.)
        for seed in range(940001, 940513):
            truth, _ = scenario(seed)
            probabilities = [tool.probability for tool in truth.tools]
            if variant == 'uniform':
                probabilities = [.715]*len(probabilities)
            if variant == 'reversed':
                probabilities = [1.43-probability for probability in probabilities]
            task = Task([Tool(tool.source, tool.target, tool.cost, probability)
                         for tool, probability in zip(truth.tools, probabilities)], truth.initial[2])
            for name, method in methods.items():
                totals[name] += expected(task, truth, method)/512
        report[variant] = totals
    print(report)
    (ROOT/'sensitivity.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
