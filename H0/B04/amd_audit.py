"""Read completed local runs only. Replay tool cases and test ambiguous writes on CPU."""
import argparse
import json
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

from local_backend import original, root, source
from receipt_probe import evaluate


def verify_report(path):
    record = json.loads(path.read_text(encoding='utf8'))
    config = json.loads((path.parent / 'config.json').read_text(encoding='utf8'))
    checkpoint = path.with_suffix('.pt')
    assert record['model'] == path.stem and record['checkpoint'] == original.sha(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['name'] == path.stem and saved['config'] == record['config'] == config
    assert config['source'] == source and config['adapter'] == original.sha(root / 'local_backend.py')
    assert config['backend'] == 'DirectML' and saved['step'] == config['steps'] == 4000
    states = saved['opt']['state']
    assert states and all(state['step'].item() == 4000 for state in states.values())
    for tensors in [saved['net'], *states.values()]:
        assert all(torch.isfinite(tensor).all() for tensor in tensors.values())
    mode = path.stem.split('-')[1]
    net, _ = original.make(mode, 'cpu')
    net.load_state_dict(saved['net'])
    net.eval()
    tools = original.real(net, mode)
    assert len(tools) == 12 and tools == record['tools'], path.stem
    totals = Counter(models=1, tools=len(tools))
    for case in tools:
        totals['passed'] += case['passed']
        totals[case['case'].split('_')[0]] += case['passed']
        totals['timeout'] += case['timeout']
        totals['duplicates'] += any(reason.startswith('duplicate_row') for reason in case['reasons'])
    tests = record['tests']
    assert set(tests) == {f'{kind}_{length}' for kind in ('original', 'mixed', 'paired')
                          for length in (3, 8, 32, 48, 60)}
    summary = {}
    for key, test in tests.items():
        assert test['total'] == len(test['outcomes']) == 1024
        assert sum(test['outcomes']) == test['passed'] == 1024 - test['timeout'] - test['wrong_submit']
        summary[key] = {field: value for field, value in test.items() if field != 'outcomes'}
    return net, mode, dict(checkpoint=record['checkpoint'], totals=dict(totals), tests=summary)


def aggregate(records):
    totals = Counter()
    for record in records:
        totals.update(record['totals'])
        for key, test in record['tests'].items():
            if key.endswith(('_48', '_60')):
                totals.update({'long_' + field: count for field, count in test.items()})
        for key, probe in record['probes'].items():
            totals.update({key + '_' + field: count for field, count in probe['summary'].items()})
    return dict(totals)


def wait_for_queue():
    path = root / 'replication_window.json'
    window = json.loads(path.read_text(encoding='utf8'))
    deadline = datetime.fromisoformat(window['deadline']).timestamp()
    print('Waiting for supervisor', window['supervisor'], window['deadline'], flush=True)
    while time.time() <= deadline + 120:
        current = json.loads(path.read_text(encoding='utf8'))
        if current['start'] != window['start']:
            raise RuntimeError('Training window changed')
        if current['state'] == 'complete':
            if (current['main_reports'], current['replication_reports']) != (9, 15):
                raise RuntimeError('Incomplete reports')
            return
        if current['state'] != 'running' or time.time() - datetime.fromisoformat(current['checked']).timestamp() > 120:
            raise RuntimeError(current['state'] + ' at ' + current['checked'])
        time.sleep(20)
    raise TimeoutError(window['deadline'])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-queue', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Checks must be enabled')
    torch.set_num_threads(1)
    if args.after_queue:
        wait_for_queue()
    paths = sorted(path for folder in ('amd_run01', 'amd_replications01')
                   for path in (root / folder).glob('54*.json'))
    models = {}
    controls = {}
    with tempfile.TemporaryDirectory(prefix='b04_amd_') as temp:
        folder = Path(temp) / 'case'
        for delay in (0, 48):
            for control in ('read_rule', 'refresh_rule'):
                controls[f'{control}_{delay}'] = evaluate(folder, None, None, control, delay)
        for path in paths:
            assert path.stem not in models
            net, mode, record = verify_report(path)
            print(path.stem, record['totals'], flush=True)
            record['probes'] = {f'{arm}_{delay}': evaluate(folder, net, mode, arm, delay)
                                for delay in (0, 48) for arm in ('natural', 'forced_read')}
            models[path.stem] = record
    groups = ('gru-original', 'gru-mixed', 'prefix-original', 'prefix-mixed')
    seeds = [seed for seed in original.SEEDS if all(f'{seed}-{group}' in models for group in groups)]
    if args.after_queue:
        assert len(paths) == 24 and len(seeds) == 6
    matched = {group: aggregate(models[f'{seed}-{group}'] for seed in seeds) for group in groups}
    report = dict(models=models, controls=controls, all_results=aggregate(models.values()),
                  complete_seeds=seeds, matched=matched)
    original.save(root / f'amd_audit_{len(paths):02}.json', report)
    print('Complete seeds', seeds)
    for group, counts in matched.items():
        print(group, counts)


if __name__ == '__main__':
    main()
