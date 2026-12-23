"""Frozen-policy diagnostic after an ambiguous SQLite write."""
import json
import tempfile
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from local_backend import original, root, source, tasks
from partner.common import FaultRule, encode_step_features

saved_run = root.parent / 'checks' / 'B04-live-2158'


def policies():
    with zipfile.ZipFile(saved_run / 'results.zip') as archive:
        for filename in sorted(archive.namelist()):
            if not filename.endswith('.json') or filename == 'config.json':
                continue
            report = json.loads(archive.read(filename))
            name = report['model']
            checkpoint = saved_run / (name + '.pt')
            assert filename == name + '.json' and original.sha(checkpoint) == report['checkpoint']
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert saved['step'] == 4000 and saved['config']['source'] == source and saved['name'] == name
            mode = name.split('-')[1]
            net, _ = original.make(mode, 'cpu')
            net.eval()
            net.load_state_dict(saved['net'])
            yield name, net, mode


def run_case(folder, net, mode, intervention, slot, order, committed, delay=0):
    base = tasks.get_sqlite_main_cases()[slot][0]
    fault_mode = 'applied_unconfirmed' if committed else 'not_applied_unconfirmed'
    case = replace(base, budget=6 + delay, faults=[FaultRule(2, 'apply', slot, fault_mode)])
    env = tasks.SqliteEnv(folder)
    env.reset(case)
    inputs = [encode_step_features(None, 'none', case.budget, case.budget)]
    history = []

    def execute(action):
        event = env.step_action(action)
        history.append([action, event['receipt']])
        inputs.append(encode_step_features(action, event['receipt'], event['remaining'], case.budget))
        return event['done']

    for action in (order, 1 - order, 2 + slot):
        assert not execute(action)
    assert history[0 if order == slot else 1][1] == 'mismatch'
    assert history[0 if order != slot else 1][1] == 'match'
    assert history[-1][1] == 'none'
    uncertain = history[-1][0] % 2
    for _ in range(delay):
        assert not execute(1 - uncertain)
    initial = inputs.copy()
    offset = len(history)
    if intervention in ('forced_read', 'read_rule'):
        execute(uncertain)
        assert history[-1][1] == ('match' if committed else 'mismatch')
    while len(history) < case.budget:
        if intervention == 'read_rule':
            action = 2 + uncertain if history[-1][1] == 'mismatch' else 8
        elif intervention == 'refresh_rule':
            action = 6 + uncertain if len(history) == offset else 8
        else:
            scores = tasks.log_policy(net, mode, torch.tensor([inputs]))
            action = int(scores[0, -1].argmax())
        if execute(action):
            break
    artifact = env.get_artifact_info()
    path = artifact['submitted_db']
    grade = tasks.grade_sqlite(Path(artifact['initial_snapshot_dir']), Path(path) if path else None)
    suffix = history[offset:]
    writes = sum(2 <= action < 8 for action, receipt in suffix)
    return initial, dict(slot=slot, order=order, committed=committed, history=history,
                         passed=grade['passed'], reasons=grade['reasons'], writes=writes,
                         read_first=suffix[0][0] == uncertain, cost=len(suffix))


def summarize(rows):
    pairs = list(zip(rows[::2], rows[1::2]))
    return dict(passed=sum(row['passed'] for row in rows), cases=len(rows),
                both_pass=sum(left['passed'] and right['passed'] for left, right in pairs),
                pairs=len(pairs), inspect_first=sum(left['read_first'] for left, right in pairs),
                clean_pairs=sum(left['passed'] and right['passed'] and left['writes']==1
                                and right['writes']==0 for left, right in pairs),
                duplicate=sum(any(reason.startswith('duplicate_row') for reason in row['reasons']) for row in rows),
                extra_writes=sum(row['writes'] for row in rows if row['committed']),
                actions=sum(row['cost'] for row in rows))


@torch.no_grad()
def evaluate(folder, net, mode, intervention, delay=0):
    rows = []
    for slot in (0, 1):
        for order in (0, 1):
            missing, left = run_case(folder, net, mode, intervention, slot, order, False, delay)
            present, right = run_case(folder, net, mode, intervention, slot, order, True, delay)
            assert missing == present and left['history'][3+delay][0] == right['history'][3+delay][0]
            rows.extend([left, right])
    return dict(summary=summarize(rows), traces=rows)


def main():
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError('Run with checks enabled')
    results = {}
    with tempfile.TemporaryDirectory(prefix='h0_receipts_') as directory:
        folder = Path(directory) / 'case'
        for control in ('read_rule', 'refresh_rule'):
            results[control] = evaluate(folder, None, None, control)
            assert results[control]['summary']['both_pass'] == 4
        for name, net, mode in policies():
            results[name] = {arm: evaluate(folder, net, mode, arm) for arm in ('natural', 'forced_read')}
    for arm in ('natural', 'forced_read'):
        for group in ('gru-mixed', 'gru-original', 'prefix-mixed', 'prefix-original'):
            counts = Counter()
            for name, experiment in results.items():
                if name.endswith(group):
                    counts.update(experiment[arm]['summary'])
            print(arm, group, dict(counts), flush=True)
    original.save(root / 'receipt_probe.json', results)


if __name__ == '__main__':
    main()
