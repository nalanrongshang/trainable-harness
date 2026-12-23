"""Paired recovery-cost comparisons on new task seeds with file, SQLite and ZIP tools."""
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from pipeline import Baseline, trial
from recover import Controller, ROOT


class Adaptive:
    """Bayesian average of persistent, independent and alternating regimes."""
    def __init__(self):
        self.state = {}

    def current(self, tool):
        return self.state.get(tool, [(hazard, .5, 1/3) for hazard in (.08, .5, .92)])

    def predict(self, tool):
        return sum((.1+.8*prior)*weight for hazard, prior, weight in self.current(tool))

    def observe(self, tool, present):
        like = .9 if present else .1
        updated = []
        for hazard, prior, weight in self.current(tool):
            evidence = prior*like + (1-prior)*(1-like)
            posterior = prior*like/evidence
            updated.append((hazard, hazard+(1-2*hazard)*posterior, weight*evidence))
        total = sum(row[2] for row in updated)
        self.state[tool] = [(hazard, prior, weight/total) for hazard, prior, weight in updated]


def run():
    runs = {}
    for seed in range(915001, 915013):
        rows = {}
        for name in ('inspect', 'fixed', 'replay', 'ema', 'hmm', 'adaptive', '56101'):
            if name == 'adaptive':
                controller = Adaptive()
            elif name == '56101':
                controller = Controller(56101)
            else:
                controller = Baseline(name)
            with TemporaryDirectory() as folder:
                result = trial(controller, Path(folder), seed=seed)
            rows[name] = {key: value for key, value in result.items() if key != 'traces'}
        runs[seed] = rows
        print(seed, [item['cost'] for item in rows.values()], flush=True)
    report = {}
    for name in rows:
        delta = [scores['56101']['cost']-scores[name]['cost'] for scores in runs.values()]
        report[name] = dict(cost=sum(scores[name]['cost'] for scores in runs.values()),
                            calls=sum(scores[name]['calls'] for scores in runs.values()),
                            verified=sum(scores[name]['verified'] for scores in runs.values()),
                            model_wins=sum(value < 0 for value in delta),
                            model_ties=delta.count(0), mean_delta=mean(delta), se=stdev(delta)/len(delta)**.5)
        print(name, report[name])
    (ROOT/'replications.json').write_text(json.dumps(dict(report=report, runs=runs), indent=2), encoding='utf8')


if __name__ == '__main__':
    run()
