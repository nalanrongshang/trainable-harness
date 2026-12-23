import json
from statistics import mean, stdev

import numpy as np

from bench import CONDITIONS, ROOT, controller, measure, Model
from calibrate import Estimator


class FastModel:
    def __init__(self):
        self.layers = [(np.asarray(matrix), np.asarray(bias)) for matrix, bias in Model().layers]

    def __call__(self, features):
        values = features
        for matrix, bias in self.layers:
            values = matrix @ values + bias
            if len(values) > 1:
                values = np.tanh(values)
        return float(values[0])


class FastEstimator(Estimator):
    def __init__(self, mode):
        super().__init__(59001 if mode=='local' else int(mode), mode=='local')
        self.layers = [(np.asarray(matrix), np.asarray(bias)) for matrix, bias in self.layers]

    def predict(self, key, prior):
        values = self.features(key, prior)
        for matrix, bias in self.layers:
            values = matrix @ values + bias
            if len(values) > 1:
                values = np.tanh(values)
        return float(1/(1+np.exp(-values[0])))


def evaluate(condition, scorer):
    scores = {}
    for mode in ('static','counts','switching','58001','local','59001','59002','59003','59004'):
        records = []
        for seed in range(1009001, 1009097):
            policy = FastEstimator(mode) if mode.startswith('59') or mode == 'local' else controller(mode)
            row, trace = measure(seed, condition, policy, scorer)
            if seed == 1009001:
                check, history = measure(seed, condition, controller(mode), Model())
                assert trace == history and max(abs(row[key]-check[key]) for key in row) < 1e-7
            records.append(row)
        scores[mode] = records
    summary = {}
    for mode, records in scores.items():
        totals = {key: sum(row[key] for row in records) for key in ('passed','second','calls','spent')}
        for key in ('affected', 'other'):
            totals[key] = mean(row[key] for row in records)
        for key, count in [('passed',24),('second',12),('affected',100),('other',100)]:
            diffs = [(main[key]-row[key])*100/count for main, row in zip(scores['59001'], records)]
            totals[key+'_diff'] = mean(diffs)
            totals[key+'_se'] = stdev(diffs)/len(diffs)**.5
        summary[mode] = totals
    print(condition, {name: (row['passed'],row['second']) for name,row in summary.items()}, flush=True)
    return dict(summary=summary, batches=scores)


if __name__ == '__main__':
    results = {}
    scorer = FastModel()
    for condition in CONDITIONS:
        results[condition] = evaluate(condition, scorer)
        (ROOT/'held.json').write_text(json.dumps(results, indent=2), encoding='utf8')
