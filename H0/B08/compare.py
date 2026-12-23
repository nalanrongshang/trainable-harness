"""Held-out paired workload measurements with batch as the unit of analysis."""
import json
from statistics import mean, stdev

import numpy as np

from feedback import Feedback, Model, ROOT, load_weights
from trials import CONDITIONS, batch


class FastModel:
    def __init__(self):
        self.layers = [(np.asarray(weight), np.asarray(bias)) for weight, bias in Model().layers]

    def __call__(self, features):
        values = features
        for weight, bias in self.layers:
            values = weight @ values + bias
            if len(values) > 1:
                values = np.tanh(values)
        return float(values[0])


def main():
    output = {}
    scorer = FastModel()
    for condition in CONDITIONS:
        scores = {}
        for mode in ['static', 'B06', 'counts', 'bayes', '58001', '58002', '58003', '58004']:
            weights = load_weights(mode) if mode.isdigit() else None
            records = []
            for seed in range(993001, 993065):
                result, trace = batch(seed, condition, Feedback(mode, weights), scorer)
                if seed == 993001:
                    assert (result, trace) == batch(seed, condition, Feedback(mode, weights), Model())
                records.append(result)
            scores[mode] = records
        summary = {}
        for mode, rows in scores.items():
            delta = [main_row['passed']-row['passed'] for main_row, row in zip(scores['58001'], rows)]
            summary[mode] = {key: sum(row[key] for row in rows)
                             for key in ('passed','first','second','spent','calls')}
            summary[mode].update(mean_mse=mean(row['mse'] for row in rows),
                                 first_mse=mean(row['first_mse'] for row in rows),
                                 delta_pp=mean(delta)*100/24, se_pp=stdev(delta)*100/24/8)
        output[condition] = dict(summary=summary, batches=scores)
        print(condition, {mode: row['passed'] for mode, row in summary.items()}, flush=True)
        (ROOT/'held.json').write_text(json.dumps(output, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
