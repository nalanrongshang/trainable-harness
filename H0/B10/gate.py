"""Learn when a single-path choice warrants additional search."""
import random
from functools import lru_cache

from routes import Router, candidates, features, predict, routes, weights
from world import STOP_UNREACHABLE


def solver(job, rates):
    @lru_cache(None)
    def solve(state):
        if state[0] & job.goal:
            return 1., ()
        plans = routes(job, state, rates)
        options = candidates(job.actions(state), plans)
        values = []
        for index in options:
            chance = rates[index]
            yes = solve(job.advance(state,index,True))[0]
            no = solve(job.advance(state,index,False))[0]
            values.append((index, chance*yes+(1-chance)*no))
        return max((value for _,value in values),default=0.),values
    return solve


def proposal(options, plans):
    best = max(plans, key=lambda plan:plan[2])[0]
    return next(index for index in options if best >> index & 1)


def context(job, state, rates, plans, options, index):
    values = features(job,state,rates,plans,index)
    masks = [bits for bits,_,_ in plans]
    common = masks[0]
    for bits in masks:
        common &= bits
    values.extend((len(plans)/5,len(options)/4,common.bit_count()/5,
                   min(bits.bit_count() for bits in masks)/5,
                   max(bits.bit_count() for bits in masks)/5))
    return values


class Gate(Router):
    def __init__(self, mode='63001', seed=0):
        super().__init__('fixed')
        self.mode = mode
        if mode.startswith(('63','64')):
            self.layers = weights(int(mode))
        self.rng = random.Random(seed+723100)
        self.decisions = self.queries = self.states = 0

    def begin(self, job):
        super().begin(job)
        self.solve = solver(job,self.rates)

    def choose(self, state, allowed):
        plans = routes(self.job,state,self.rates)
        options = candidates(allowed,plans)
        if not options:
            return STOP_UNREACHABLE
        if len(options) == 1:
            return options[0]
        fast = proposal(options,plans)
        if len(plans) == 1:
            return fast
        self.decisions += 1
        if self.mode.startswith(('63','64')):
            values = context(self.job,state,self.rates,plans,options,fast)
            search = predict(self.layers,values) >= 0
        elif self.mode == 'random':
            search = self.rng.random() < 1/3
        elif self.mode == 'random20':
            search = self.rng.random() < .2
        elif self.mode == 'rule':
            search = len(plans) >= 3
        elif self.mode == 'always':
            search = True
        else:
            raise ValueError(self.mode)
        if not search:
            return fast
        self.queries += 1
        return max(self.solve(state)[1],key=lambda pair:pair[1])[0]

    def finish(self,events):
        self.states += self.solve.cache_info().misses
        super().finish(events)
