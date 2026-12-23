"""Replay the long-delay probes on actual SQLite artifacts, without retraining."""
import tempfile
from pathlib import Path

import torch

from budget_probe import BudgetController
from learn_receipts import Combined, original, policies, root
from receipt_probe import evaluate


def main():
    torch.set_num_threads(1)
    folder = root / 'cpu_receipts03'
    results = {}
    with tempfile.TemporaryDirectory(prefix='b04_long_') as directory:
        work = Path(directory) / 'case'
        for delay in (24, 48):
            records = {}
            for rule in ('read_rule', 'refresh_rule'):
                records[rule] = evaluate(work, None, None, rule, delay)
            for name, base, mode in policies():
                if not name.endswith('mixed'):
                    continue
                seed = int(name.split('-')[0])
                for arm in ('base', 'joint', 'split'):
                    model = base
                    if arm != 'base':
                        split = arm == 'split'
                        control = BudgetController(split)
                        path = folder / f'{seed}-split{int(split)}.pt'
                        control.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                        model = Combined(base, control).eval()
                    records[arm+'_'+name] = evaluate(work, model, mode, 'natural', delay)
            original.save(folder/f'long_{delay}.json', records)
            results[str(delay)] = {}
            for arm in ('base', 'joint', 'split', 'read_rule', 'refresh_rule'):
                matched = [record['summary'] for key, record in records.items() if key.startswith(arm)]
                total = {key:sum(row[key] for row in matched) for key in matched[0]}
                results[str(delay)][arm] = total
                print(delay, arm, total, flush=True)
    original.save(folder/'long_summary.json', results)


if __name__ == '__main__':
    main()
