"""Additional exploratory test on new topologies with random affected destinations."""
import json
import random
from statistics import mean, stdev

from compare09 import FastModel, FastEstimator
from bench import controller, ROOT, Tool, route


def cases(seed, condition):
    rng = random.Random(seed)
    links = [(index, index+1) for index in range(6)]
    links += rng.sample([(start, end) for start in range(6) for end in range(start+2, 7)], 6)
    rng.shuffle(links)
    rates = [rng.uniform(.45, .98) for link in links]
    affected = rng.choice([node for node in range(2, 7) if sum(end == node for _, end in links) >= 2])
    for step in range(24):
        tools, outcomes = [], []
        for (start, end), prior in zip(links, rates):
            actual = prior
            if step >= 12:
                if condition == 'switch':
                    actual = 1.43-prior
                elif end == affected:
                    actual = .1 if condition == 'drop' else 1.43-prior
            tools.append(Tool(start, end, rng.randint(1, 4), prior))
            outcomes.append(rng.random() < actual)
        yield tools, rng.randint(8, 13), outcomes


def main():
    scorer = FastModel()
    results = {}
    for condition in ('drop', 'flip', 'switch'):
        scores = {}
        for mode in ('static', '58001', 'local', '59001'):
            totals = []
            for seed in range(1030001, 1030097):
                policy = FastEstimator(mode) if mode in ('local','59001') else controller(mode)
                successes = []
                for tools, budget, outcomes in cases(seed, condition):
                    row = route(policy, scorer, tools, budget, outcomes.__getitem__)
                    successes.append(row['success'])
                totals.append(sum(successes[12:]))
            scores[mode] = totals
        differences = [(new-old)*100/12 for new, old in zip(scores['59001'],scores['58001'])]
        results[condition] = dict(totals={mode: sum(rows) for mode, rows in scores.items()},
                                  paired_pp=mean(differences), se=stdev(differences)/len(differences)**.5,
                                  scores=scores)
        print(condition, results[condition]['totals'], mean(differences), results[condition]['se'], flush=True)
    (ROOT/'transfer.json').write_text(json.dumps(results,indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
