import json
from statistics import mean, stdev

import torch

from policy import Agent, ROOT, load_model
from world import execute, workload

CONDITIONS = ('normal','local','global','mixed')


class Reference:
    def __init__(self, method, count):
        self.method = method
        self.stats = [[0, 0] for _ in range(count)]

    def begin(self, job, truth):
        priors = [edge.prior for edge in job.edges]
        if self.method == 'oracle':
            priors = truth
        if self.method == 'counts':
            priors = [(4*prior+hits)/(4+count) for prior, (hits, count) in zip(priors, self.stats)]
        self.solve = job.planner(priors)

    def choose(self, job, state, allowed):
        if self.method == 'fixed' or len(allowed) == 1:
            return allowed[0]
        return max(self.solve(state)[1], key=lambda row: row[1])[0]

    def finish(self, events):
        self.solve.cache_clear()
        for index, success, _ in events:
            self.stats[index][0] += int(success)
            self.stats[index][1] += 1


def trial(seed, condition, method, large=False, layout=None, artifact=None, count=24, feasible=False):
    policy = None
    result = dict(passed=0, late=0, calls=0, spent=0, recovered=0, empty=0)
    traces = []
    for step, (job, truth, outcomes) in enumerate(workload(seed, condition, large, layout, count)):
        if policy is None:
            policy = Reference(method, len(job.edges)) if isinstance(method, str) else Agent(*method)
        if isinstance(policy, Reference):
            policy.begin(job, truth)
        else:
            policy.begin(job)
        def choose(state, allowed):
            if feasible:
                allowed = job.feasible(state, allowed) or allowed
            return policy.choose(job, state, allowed)
        if artifact is None:
            row = execute(job, choose, outcomes.__getitem__)
        else:
            row = artifact(job, choose, outcomes, seed, step)
        policy.finish(row['events'])
        traces.append(row['events'])
        result['passed'] += row['success']
        if step >= count//2:
            result['late'] += row['success']
        result['spent'] += row['spent']
        result['calls'] += len(row['events'])
        result['recovered'] += row['success'] and any(not event[1] for event in row['events'])
        result['empty'] += not row['events']
    return result, traces


def assess(methods, seeds, large=False, count=24):
    results = {}
    for condition in CONDITIONS:
        data = {}
        for name, method in methods.items():
            rows = [trial(seed, condition, method, large, count=count)[0] for seed in seeds]
            data[name] = dict(batches=rows, **{key:sum(row[key] for row in rows) for key in rows[0]})
        if '60001' in data:
            for item in data.values():
                differences = [(main['late']-row['late'])*200/count
                               for main,row in zip(data['60001']['batches'],item['batches'])]
                item['late_delta_pp'] = mean(differences)
                item['paired_se'] = stdev(differences)/len(differences)**.5
        results[condition] = data
        print(condition, {name:(row['passed'],row['late']) for name,row in data.items()}, flush=True)
    return results


def methods():
    policies = {name:name for name in ('fixed','prior','counts','oracle')}
    for seed in range(60001,60005):
        path = ROOT/'main'/str(seed)/'model.pt'
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        assert checkpoint['step'] == checkpoint['config']['steps'] == 2400
        assert all(torch.isfinite(value).all() for value in checkpoint['net'].values())
        assert all(item['step'].item()==2400 for item in checkpoint['opt']['state'].values())
        policies[str(seed)] = (load_model(path), False)
    policies['reset'] = (policies['60001'][0], True)
    return policies


if __name__ == '__main__':
    torch.set_num_threads(1)
    policies = methods()
    for name, large, offset in [('held',False,1100100),('larger',True,1110100)]:
        data = assess(policies, range(offset, offset+40), large)
        (ROOT/(name+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
