"""Batch-isolated counterfactual trials with matched latent outcomes."""
import json
import random

from calibrate import ROOT, Model, controller, route
from feedback import Tool
from trials import ROUTES, artifact, sample

CONDITIONS = ('local_flip', 'local_drop', 'switch', 'accurate', 'uniform', 'reversed')


def stream(seed, condition):
    rng = random.Random(seed)
    rates = [rng.uniform(.45, .98) for _ in ROUTES]
    for step in range(24):
        tools, truth, outcomes = [], [], []
        for (source, target), base in zip(ROUTES, rates):
            prior = .715 if condition == 'uniform' else (1.43-base if condition == 'reversed' else base)
            actual = base
            if step >= 12:
                if condition == 'switch' or (condition == 'local_flip' and target == 2):
                    actual = 1.43-base
                if condition == 'local_drop' and target == 2:
                    actual = .1
            tools.append(Tool(source, target, rng.randint(1, 4), prior))
            truth.append(actual)
            outcomes.append(rng.random() < actual)
        yield tools, rng.randint(6, 10), outcomes, truth


def measure(seed, condition, policy, scorer, disk=False):
    result = dict(passed=0, second=0, spent=0, calls=0, affected=0., other=0.)
    traces = []
    for step, (tools, budget, outcomes, truth) in enumerate(stream(seed, condition)):
        if disk:
            report = artifact(policy, scorer, tools, budget, outcomes, sample(seed*100+step))
        else:
            report = route(policy, scorer, tools, budget, outcomes.__getitem__)
        result['passed'] += int(report['success'])
        result['calls'] += len(report['trace'])
        result['spent'] += report['spent']
        traces.append(report['trace'])
        if step >= 12:
            result['second'] += int(report['success'])
            for edge, probability, observed in zip(tools, truth, report['estimates']):
                group, count = ('affected', 2) if edge.target == 2 else ('other', 6)
                result[group] += (probability-observed)**2 / (12*count)
    return result, traces


def run_disk():
    scorer = Model()
    results = {}
    for condition in CONDITIONS[:3]:
        results[condition] = {}
        for mode in ('static','58001','59001'):
            records = []
            for seed in range(1019001, 1019005):
                actual = measure(seed, condition, controller(mode), scorer, True)
                expected = measure(seed, condition, controller(mode), scorer)
                if actual != expected:
                    raise RuntimeError((condition, mode, seed))
                records.append(actual)
            results[condition][mode] = records
            print(condition, mode, sum(row[0]['passed'] for row in records),
                  sum(row[0]['second'] for row in records), flush=True)
    (ROOT/'artifacts.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    run_disk()
