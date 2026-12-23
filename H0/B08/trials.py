"""Matched tests. Only attempted edges reveal outcomes to each controller."""
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from feedback import Feedback, Model, Tool, ROOT, route

if (ROOT/'converters.py').exists():
    from converters import NAMES, ROUTES, pack, read, sample, write
else:
    from demo import NAMES, ROUTES, pack, read, sample, write

CONDITIONS = ('accurate', 'uniform', 'reversed', 'switch')


def scenarios(seed, condition, count=24):
    generator = random.Random(seed)
    rates = [generator.uniform(.45, .98) for _ in ROUTES]
    for index in range(count):
        tools, outcomes, truth = [], [], []
        for (source, target), base in zip(ROUTES, rates):
            prior = .715 if condition == 'uniform' else (1.43-base if condition == 'reversed' else base)
            actual = 1.43-base if condition == 'switch' and index >= count//2 else base
            tools.append(Tool(source, target, generator.randint(1, 4), prior))
            outcomes.append(generator.random() < actual)
            truth.append(actual)
        yield tools, generator.randint(6, 10), outcomes, truth


def artifact(controller, model, tools, budget, outcomes, rows):
    with TemporaryDirectory() as directory:
        paths = [Path(directory)/name for name in NAMES]
        paths[0].write_text(''.join(pack(row)+'\n' for row in rows), encoding='utf8')

        def invoke(index):
            if not outcomes[index]:
                return False
            tool = tools[index]
            write(paths[tool.target], read(paths[tool.source]))
            if pack(read(paths[tool.target])) != pack(rows):
                raise ValueError('Invalid tool output')
            return True

        result = route(controller, model, tools, budget, invoke)
        if paths[-1].exists() != result['success']:
            raise ValueError('Wrong submission status')
        if result['success'] and pack(read(paths[-1])) != pack(rows):
            raise ValueError('Invalid archive')
        return result


def batch(seed, condition, controller, model, disk=False):
    summary = dict(passed=0, first=0, second=0, spent=0, calls=0, mse=0., first_mse=0.)
    outcomes_seen = []
    for number, (tools, budget, outcomes, truth) in enumerate(scenarios(seed, condition)):
        if disk:
            result = artifact(controller, model, tools, budget, outcomes, sample(seed*100+number))
        else:
            result = route(controller, model, tools, budget, outcomes.__getitem__)
        summary['passed'] += result['success']
        summary['first' if number < 12 else 'second'] += result['success']
        summary['spent'] += result['spent']
        summary['calls'] += len(result['trace'])
        error = sum((estimate-value)**2 for estimate, value in zip(result['estimates'], truth))/len(truth)
        summary['mse'] += error/24
        if not number:
            summary['first_mse'] = error
        outcomes_seen.append(result['trace'])
    return summary, outcomes_seen


def run_disk():
    model = Model()
    scores = {}
    for condition in CONDITIONS:
        scores[condition] = {}
        for mode in ('static', 'counts', 'bayes', '58001'):
            reports = []
            for seed in range(990120, 990124):
                observed = batch(seed, condition, Feedback(mode), model, True)
                predicted = batch(seed, condition, Feedback(mode), model)
                if observed != predicted:
                    raise AssertionError((seed, condition, mode))
                reports.append(observed)
            scores[condition][mode] = reports
            print(condition, mode, sum(row[0]['passed'] for row in reports), flush=True)
    (ROOT/'artifacts.json').write_text(json.dumps(scores, indent=2), encoding='utf8')


if __name__ == '__main__':
    run_disk()
