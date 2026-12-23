"""Hold the budget readout fixed and ablate time information in recurrence."""
import tempfile
from pathlib import Path
import torch
from torch import nn

from learn_receipts import Combined, original, policies, root, test, training_batch
from receipt_audit import audit


class BudgetController(nn.Module):
    def __init__(self, split):
        super().__init__()
        self.split = split
        self.cell = nn.GRU(17, 32, batch_first=True)
        self.output = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 10))

    def forward(self, features):
        left = (features[..., 14] * features[..., 15] * 16).round().unsqueeze(-1) / 5
        tokens = torch.cat([features, left], -1)
        if self.split:
            tokens[..., 14:] = 0
        state = self.cell(tokens)[1][0]
        return self.output(torch.cat([state, left[:, -1]], -1))


def fit(seed, split, out):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1700 + seed)
    model = BudgetController(split)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for index in range(1000):
        features, labels = training_batch(index, 128, generator, short=True)
        loss = nn.functional.cross_entropy(model(features), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(seed, 'split', split, 'last loss', float(loss.detach()), flush=True)
    torch.save(model.state_dict(), out / f'{seed}-split{int(split)}.pt')
    return model.eval()


def main():
    torch.set_num_threads(1)
    out = root / 'cpu_receipts03'
    out.mkdir(exist_ok=False)
    arms = ('joint', 'split')
    seeds = range(54001, 54005)
    models = {arm: {seed: fit(seed, arm == 'split', out) for seed in seeds} for arm in arms}
    summary = {}
    for arm in arms:
        per_seed = [audit(True, False, seed, models[arm][seed]) for seed in seeds]
        original.save(out / (arm + '_audit.json'), per_seed)
        summary[arm] = {delay: {key: sum(item[delay][key] for item in per_seed)
                                for key in per_seed[0][delay]} for delay in per_seed[0]}
        print(arm, summary[arm], flush=True)
    with tempfile.TemporaryDirectory(prefix='b04_split_') as directory:
        for name, base, mode in policies():
            if not name.endswith('mixed'):
                continue
            seed = int(name.split('-')[0])
            records = {}
            for arm in arms:
                combined = Combined(base, models[arm][seed])
                results = test(Path(directory) / 'db', combined.eval(), mode)
                records[arm] = results
                total = summary[arm].setdefault('tools', dict(real=0, delay0=0, delay4=0, delay12=0))
                total['real'] += sum(case['passed'] for case in results['real'])
                for delay in ('0', '4', '12'):
                    total['delay'+delay] += results[delay]['summary']['passed']
            original.save(out / (name+'.json'), records)
    original.save(out / 'summary.json', summary)
    print({arm: summary[arm]['tools'] for arm in arms}, flush=True)


if __name__ == '__main__':
    main()
