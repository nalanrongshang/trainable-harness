"""Compare otherwise identical prefixes after confirmed and unconfirmed writes."""
from collections import Counter
from itertools import product

import torch

from learn_receipts import Correction, DELEGATE, original, root, tasks


@torch.no_grad()
def audit(short, latest, seed, controller=None):
    if controller is None:
        directory = root / ('cpu_receipts02' if short else 'cpu_receipts01')
        label = 'latest' if latest else 'history'
        controller = Correction(latest, short)
        controller.load_state_dict(torch.load(directory / f'{label}-{seed}.pt', map_location='cpu', weights_only=True))
    controller.eval()
    records = {}
    for delay in (0, 4, 12, 24, 48):
        counters = Counter()
        for slot, order, remaining in product((0, 1), (0, 1), (2, 3, 4)):
            budget = 3 + remaining + delay
            prefix = [(None, 'none'), (order, 'mismatch' if order == slot else 'match'),
                      (1 - order, 'match' if order == slot else 'mismatch')]
            trials = []
            for status in ('none', 'accepted'):
                events = prefix + [(2 + slot, status)] + [(1-slot, 'match')] * delay
                trials.append([tasks.encode_step_features(action, receipt, budget-index, budget)
                               for index, (action, receipt) in enumerate(events)])
            assert trials[0][4:] == trials[1][4:]
            uncertain, acknowledged = controller(torch.tensor(trials)).argmax(-1).tolist()
            if remaining == 2:
                counters['short_overrides'] += int(uncertain != DELEGATE)
                counters['short_count'] += 1
            else:
                counters['both_right'] += int(uncertain == slot and acknowledged == DELEGATE)
                counters['read_uncertain'] += int(uncertain == slot)
                counters['false_alarm'] += int(acknowledged != DELEGATE)
                counters['pairs'] += 1
        records[str(delay)] = dict(counters)
    return records


if __name__ == '__main__':
    torch.set_num_threads(1)
    summary = {}
    for short, latest in product((False, True), repeat=2):
        label = ('second' if short else 'first') + ('_latest' if latest else '_history')
        results = [audit(short, latest, seed) for seed in range(54001, 54005)]
        summary[label] = {}
        for delay in results[0]:
            total = {key: sum(item[delay][key] for item in results) for key in results[0][delay]}
            summary[label][delay] = total
            print(label, delay, total)
    original.save(root / 'receipt_audit.json', summary)
