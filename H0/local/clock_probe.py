import json
import sys

import torch
from audit_local import ALL, audit
from model import Controller
from sync_env import evaluate
from sync_train import ROOT
from train import save


class ClockProbe(Controller):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, inputs, reset=False):
        inputs = inputs.clone()
        budget = inputs[..., 15] * 16
        remaining = torch.round(inputs[..., 14] * budget)
        if self.mode == 'cap':
            shown = budget.clamp(max=6)
            inputs[..., 14] = torch.minimum(remaining, shown)/shown
            inputs[..., 15] = shown/16
        elif self.mode == 'erase':
            inputs[..., 14:] = 0
        elif self.mode != 'raw':
            raise ValueError(self.mode)
        return super().forward(inputs, reset)


def run(folder):
    torch.set_num_threads(1)
    baseline = json.loads((folder/'audit.json').read_text(encoding='utf8'))
    results = {}
    cases = ALL | {f'b{budget}d{drops}':(budget,drops) for budget in (7,9,11,13)
                   for drops in range((budget-4)//2+1)}
    for key, previous in baseline['models'].items():
        if '_gru' not in key:
            continue
        results[key] = {}
        for mode in ('raw', 'cap', 'erase'):
            net = ClockProbe(mode)
            net.load_state_dict(torch.load(folder/'branch'/f'{key}-240.pt', weights_only=True))
            scores = evaluate(net, cases=cases)
            audit(scores, cases)
            if mode == 'raw':
                for name in ALL:
                    assert json.loads(json.dumps(scores[name])) == previous[name]
            results[key][mode] = scores
            print(key, mode, [scores[tag]['repairs'] for tag in ('double8','triple10','quad12')],
                  sum(scores[tag]['passed'] for tag in cases if tag not in ALL), flush=True)
    save(folder/'clock_probe.json', results)


if __name__ == '__main__':
    run(ROOT/sys.argv[1])
