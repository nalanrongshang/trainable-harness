"""Matched synthetic rollouts. Every action reveals the same resolved outcome."""
import argparse
import json
import torch
from train import SEEDS, Predictor
from recover import ROOT


def sequence(kind, generator):
    def uniform():
        return torch.rand(512, 96, generator=generator)
    if kind == 'independent':
        return (uniform() < .5).float()
    if kind == 'alternating':
        phase = (torch.arange(96) + (uniform()[:, :1] < .5).long()).remainder(2)
    elif kind == 'blocks':
        phase = ((torch.arange(96) + (uniform()[:, :1]*32).long()) // 16).remainder(2)
    else:
        flips = uniform() < .08
        flips[:, 0] = uniform()[:, 0] < .5
        phase = flips.long().cumsum(1).remainder(2)
    return (uniform() < (.1 + .8*phase)).float()


def baselines(data):
    constant = torch.full_like(data, .5)
    previous = torch.cat([constant[:, :1], data[:, :-1]], 1)
    outputs = dict(inspect=torch.ones_like(data), replay=torch.zeros_like(data),
                   last=previous, fixed=constant,
                   cumulative=(data.cumsum(1)-data+1)/(torch.arange(data.size(1))+2))
    for rate in (.2, .5, .8):
        ema = constant.clone()
        for step in range(1, data.size(1)):
            ema[:, step] = rate*previous[:, step]+(1-rate)*ema[:, step-1]
        outputs[f'ema{rate}'] = ema
    high = constant.clone()
    for step in range(1, data.size(1)):
        like = previous[:, step]*.8+.1
        joint = high[:, step-1]*like
        posterior = joint/(joint+(1-high[:, step-1])*(1-like))
        high[:, step] = .08 + .84*posterior
    outputs['hmm'] = .1 + .8*high
    return outputs


@torch.no_grad()
def compare(kind, generator, held=False):
    data = sequence(kind, generator)
    read = torch.randint(1, 4, data.shape, generator=generator).float()
    predictions = baselines(data)
    net = Predictor()
    for seed in (SEEDS + tuple(seed+100 for seed in SEEDS) if held else SEEDS):
        weights = json.loads((ROOT/'models'/f'{seed}.json').read_text())['weights']
        net.load_state_dict({key: torch.tensor(value) for key, value in weights.items()})
        predictions[str(seed)] = net(torch.eye(2)[data.long()])
    costs = {name: torch.where(4*probs >= read, read+4*(1-data), 4.).sum(1)
             for name, probs in predictions.items()}
    result = {}
    for name, values in costs.items():
        differences = values-costs['hmm']
        result[name] = dict(cost=int(values.sum()), brier=float((predictions[name]-data).square().mean()),
                            delta_hmm=float(differences.mean()), paired_se=float(differences.std()/len(data)**.5),
                            costs=values.int().tolist())
    print(kind, {name: item['cost'] for name, item in result.items()})
    return result


if __name__ == '__main__':
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument('--held', action='store_true')
    held = parser.parse_args().held
    generator = torch.Generator().manual_seed(945037 if held else 884501)
    results = {kind: compare(kind, generator, held) for kind in ('switch', 'blocks', 'independent', 'alternating')}
    (ROOT/('held.json' if held else 'sim.json')).write_text(json.dumps(results, indent=2), encoding='utf8')
