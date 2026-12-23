"""Bounded route enumeration and shared learned action scorer."""
import json
import math
from functools import lru_cache
from pathlib import Path

from world import STOP_UNREACHABLE

ROOT = Path(__file__).resolve().parent


def routes(job, state, rates):
    ready, used, budget = state
    plans = []

    def expand(missing, selected, left, probability):
        if not missing:
            plans.append((selected, left, probability))
            return
        target = 1 << (missing.bit_length()-1)
        for index, edge in enumerate(job.edges):
            if edge.output == target and not used >> index & 1 and edge.cost <= left:
                expand(((missing ^ target) | edge.requires) & ~ready,
                       selected | (1 << index), left-edge.cost, probability*rates[index])

    expand(job.goal & ~ready, 0, budget, 1.)
    return plans


def candidates(allowed, plans):
    return [index for index in allowed if any(bits >> index & 1 for bits, _, _ in plans)]


def features(job, state, rates, plans, index):
    cost = job.edges[index].cost
    chance = rates[index]
    included = [plan for plan in plans if plan[0] >> index & 1]
    others = [plan for plan in plans if not plan[0] >> index & 1]
    backup = [plan for plan in others if plan[1] >= cost]
    best = max(plan[2] for plan in included)
    alternate = max((plan[2] for plan in backup), default=0.)
    competing = max((plan[2] for plan in others), default=0.)
    floor = max(best, chance*alternate)+(1-chance)*alternate
    values = [chance, cost/3, state[2]/12, best, alternate, competing, floor,
              best/max(best, competing), float(best >= competing), float(bool(backup))]
    for subset in (included, others, backup):
        values.extend([len(subset)/len(plans), max((left for _,left,_ in subset),default=-1)/12,
                       sum(score for _,_,score in subset)/len(plans)])
    return values


@lru_cache(None)
def weights(seed):
    return json.loads((ROOT/'rankers'/f'{seed}.json').read_text(encoding='utf8'))['layers']


def predict(layers, values):
    for matrix, offsets in layers:
        values = [bias+sum(map(float.__mul__, row, values)) for row,bias in zip(matrix,offsets)]
        if len(values) > 1:
            values = list(map(math.tanh, values))
    return values[0]


class Router:
    def __init__(self, mode='62001'):
        self.mode = mode
        self.signature = None
        self.solve = None
        if mode not in ('fixed', 'single', 'exact', 'original', 'floor'):
            self.layers = weights(int(mode) if mode != 'reset' else 62001)

    def begin(self, job):
        signature = tuple((edge.requires, edge.output) for edge in job.edges), job.goal
        if self.signature is None:
            self.signature = signature
            self.stats = [[0,0] for edge in job.edges]
        if self.signature != signature:
            raise ValueError('Start a new batch when dependencies change')
        self.job = job
        self.rates = [edge.prior if self.mode == 'reset' else (4*edge.prior+hits)/(4+count)
                      for edge,(hits,count) in zip(job.edges,self.stats)]
        if self.mode in ('original','exact'):
            self.solve = job.planner(self.rates)

    def choose(self, state, allowed):
        if self.mode == 'original':
            options = allowed
        else:
            plans = routes(self.job, state, self.rates)
            options = candidates(allowed, plans)
            if not options:
                return STOP_UNREACHABLE
        if len(options) == 1 or self.mode == 'fixed':
            return options[0]
        if self.solve is not None:
            return max(options, key=dict(self.solve(state)[1]).__getitem__)
        if self.mode == 'single':
            best = max(plans, key=lambda plan:plan[2])[0]
            return next(index for index in options if best >> index & 1)
        def score(index):
            values = features(self.job,state,self.rates,plans,index)
            if self.mode == 'floor':
                return values[6]
            return predict(self.layers, values)
        return max(options, key=score)

    def finish(self, events):
        if self.solve is not None:
            self.solve.cache_clear()
        if any(type(success) is not bool for _,success,_ in events):
            raise ValueError('Unknown outcome')
        for index, success, _ in events:
            self.stats[index][0] += int(success)
            self.stats[index][1] += 1
