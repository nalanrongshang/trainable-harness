"""Offline audit. Training writes only to disposable directories."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import verify
import controller
from world import NAMES, ROOT


def inputs(question, steps):
    options = controller.choices(question, steps)
    return controller.vector(question, steps, options).tobytes()


def refit(lines):
    with tempfile.TemporaryDirectory() as temp, patch.object(controller, 'ROOT', Path(temp)):
        (Path(temp) / 'train.jsonl').write_text('\n'.join(lines), encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            controller.train()
        return controller.Controller('C')


def evaluate(policy, rows, seen):
    result = dict(same=0, total=0, seen=0, exact=0, cases=len(rows), differences=[])
    for row in rows:
        exact = True
        for decision in row['decisions']:
            steps = row['steps'][:decision['at']]
            question = row['question']
            options = controller.choices(question, steps)
            assert options == list(map(tuple, decision['options']))
            picked, scores = policy.select(question, steps, options)
            result['seen'] += int(inputs(question, steps) in seen)
            result['total'] += 1
            if picked == tuple(decision['picked']):
                result['same'] += 1
            else:
                exact = False
                result['differences'].append(dict(case=row['case'], at=len(steps),
                    original=decision['picked'], replay=picked, probability=round(max(scores), 5)))
        result['exact'] += int(exact)
    return result


def main():
    verify.main()
    lines = (ROOT / 'train.jsonl').read_text('utf-8').splitlines()
    assert len(lines) == 12 * 2 * len(NAMES)
    groups = {name: [] for name in NAMES}
    for index, line in enumerate(lines):
        record = json.loads(line)
        signatures = [inputs(record['question'], record['steps'][:pos])
                      for pos in range(len(record['steps']) + 1)]
        groups[NAMES[index % 14 // 2]].append((line, signatures))
    all_inputs = [item for group in groups.values() for _, items in group for item in items]
    seen = set(all_inputs)
    primary = []
    extra = {}
    for folder in (ROOT, ROOT / 'transfer', ROOT / 'corrected'):
        for path in sorted((folder / 'results').glob('*.json')):
            row = json.loads(path.read_text('utf-8'))
            assert len(row['requests']) <= 12 and len(row['steps']) <= 20
            assert row['model'] == 'gpt-6.3-astra' and row['effort'] == 'low'
            assert all(req['cached'] == 0 for req in row['requests'])
            if row['arm'] == 'C':
                if folder == ROOT:
                    primary.append(row)
                else:
                    extra[row['case']] = row
    frozen = controller.Controller('C')
    fitted = refit(lines)
    for old, new in zip(frozen.params, fitted.params):
        np.testing.assert_allclose(old, new, rtol=1e-8, atol=1e-8)
    report = dict(training=len(all_inputs), distinct=len(seen),
                  primary=evaluate(frozen, primary, seen),
                  extra=evaluate(frozen, list(extra.values()), seen), held_out={})
    for name in NAMES:
        retained = [line for index, line in enumerate(lines) if NAMES[index % 14 // 2] != name]
        remaining = {item for family, group in groups.items() if family != name
                     for _, items in group for item in items}
        target = [row for row in primary if row['family'] == name]
        report['held_out'][name] = evaluate(refit(retained), target, remaining)
    report['total_held_out'] = {key: sum(group[key] for group in report['held_out'].values())
                                for key in ('same', 'total', 'seen', 'exact', 'cases')}
    (ROOT / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf-8')
    print(report)


if __name__ == '__main__':
    main()
