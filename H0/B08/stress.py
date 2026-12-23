"""Post-hoc, new seeds. Compare a change-aware filter and partial outages."""
import json
from statistics import mean

from compare import FastModel
from feedback import Feedback, ROOT
from trials import scenarios, route


class Switching(Feedback):
    def __init__(self):
        super().__init__('bayes')
        self.chance = .5

    def predict(self, key, prior):
        return self.chance*prior+(1-self.chance)*(1.43-prior)

    def observe(self, key, prior, success):
        likelihood = prior if success else 1-prior
        reverse = 1.43-prior if success else prior-.43
        yes = self.chance*likelihood
        self.chance = .02+.96*yes/(yes+(1-self.chance)*reverse)


def measure(seed, condition, mode, model):
    policy = Switching() if mode == 'switching' else Feedback(mode)
    scores = []
    clean = scenarios(seed, 'accurate')
    shifted = scenarios(seed, 'switch')
    for normal, flipped in zip(clean, shifted):
        tools, budget, outcomes, _ = normal
        for index, tool in enumerate(tools):
            if condition == 'switch' or tool.target == 2:
                outcomes[index] = flipped[2][index]
        row = route(policy, model, tools, budget, outcomes.__getitem__)
        scores.append(int(row['success']))
    return sum(scores), sum(scores[12:])


if __name__ == '__main__':
    model = FastModel()
    report = {}
    for condition in ('switch', 'partial'):
        report[condition] = {}
        for mode in ('static', 'counts', 'bayes', 'switching', '58001'):
            rows = [measure(seed, condition, mode, model) for seed in range(995901, 995965)]
            report[condition][mode] = dict(passed=sum(row[0] for row in rows),
                                           second=sum(row[1] for row in rows), batches=rows)
            print(condition, mode, report[condition][mode]['passed'], report[condition][mode]['second'])
    (ROOT/'stress.json').write_text(json.dumps(report, indent=2), encoding='utf8')
