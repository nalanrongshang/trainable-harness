"""Bounded AND/OR workflows. Edges can fail once and share intermediate artifacts."""
import random
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Edge:
    requires: int
    output: int
    cost: int
    prior: float


class Job:
    def __init__(self, edges, goal, budget):
        self.edges = tuple(edges)
        self.goal = goal
        self.initial = (1, 0, budget)
        if not edges or budget <= 0 or any(edge.cost <= 0 or edge.output.bit_count() != 1
                or edge.requires < 1 or edge.requires >= edge.output or not 0 < edge.prior <= 1
                for edge in edges):
            raise ValueError('Invalid acyclic tool graph')

    def actions(self, state):
        ready, used, budget = state
        if ready & self.goal:
            return ()
        return tuple(index for index, edge in enumerate(self.edges)
                     if not (used >> index & 1 or edge.output & ready) and
                     (edge.requires & ready) == edge.requires and edge.cost <= budget)

    def advance(self, state, index, outcome):
        if type(outcome) is not bool:
            raise ValueError('Unknown side effect requires verification')
        ready, used, budget = state
        edge = self.edges[index]
        return ready | (edge.output if outcome else 0), used | (1 << index), budget-edge.cost

    def feasible(self, state, allowed):
        @lru_cache(None)
        def possible(ready, used, budget):
            if ready & self.goal:
                return True
            current = (ready, used, budget)
            return any(possible(*self.advance(current, index, True)) for index in self.actions(current))
        options = tuple(index for index in allowed if possible(*self.advance(state,index,True)))
        possible.cache_clear()
        return options

    def planner(self, probabilities):
        @lru_cache(None)
        def solve(state):
            if state[0] & self.goal:
                return 1., ()
            values = []
            for index in self.actions(state):
                success = self.advance(state, index, True)
                failure = self.advance(state, index, False)
                chance = probabilities[index]
                values.append((index, chance*solve(success)[0]+(1-chance)*solve(failure)[0]))
            return max((value for _, value in values), default=0.), values
        return solve


def topology(rng, large=False, width=None):
    nodes = width or (7 if large else rng.randint(4, 5))
    edges = []
    for target in range(1, nodes+1):
        if target <= 2:
            parents = 1
        elif target == nodes:
            parents = (1 << (target-1)) | (1 << (target-2))
        else:
            parents = 1 << rng.randrange(1, target)
            if rng.random() < .55:
                parents |= 1 << rng.randrange(1, target)
        edges.append((parents, 1 << target))
    for _ in range(4 if large else 3):
        target = rng.randrange(1, nodes+1)
        parents = 1 << rng.randrange(target)
        if target == nodes:
            parents |= 1 << rng.randrange(1, target)
        edges.append((parents, 1 << target))
    rng.shuffle(edges)
    return edges, 1 << nodes


def workload(seed, condition, large=False, layout=None, count=24):
    rng = random.Random(seed)
    layout, goal = topology(rng, large) if layout is None else layout
    priors = [rng.uniform(.38, .97) for _ in layout]
    selected = rng.choice([dst for _, dst in layout if dst != goal])
    selected_set = rng.sample(range(len(layout)), len(layout)//2)
    for step in range(count):
        edges, hidden, outcomes = [], [], []
        for index, ((requires, output), prior) in enumerate(zip(layout, priors)):
            true = prior
            if condition == 'mixed' and index in selected_set:
                true = 1.35-prior
            if step >= count//2:
                if condition == 'local' and output == selected:
                    true = .06
                if condition == 'global':
                    true = 1.35-prior
            edges.append(Edge(requires, output, rng.randint(1, 3), prior))
            hidden.append(true)
            outcomes.append(rng.random() < true)
        budget = rng.randint(8, 12) if large else rng.randint(6, 10)
        yield Job(edges, goal, budget), hidden, outcomes


STOP_UNREACHABLE = object()


def execute(job, choose, invoke):
    state = job.initial
    events = []
    while allowed := job.actions(state):
        index = choose(state, allowed)
        if index is STOP_UNREACHABLE:
            if job.feasible(state, allowed):
                raise ValueError('Cannot abandon a reachable goal')
            break
        if index not in allowed:
            raise ValueError('Action outside budget or dependency contract')
        outcome = invoke(index)
        state = job.advance(state, index, outcome)
        events.append((index, outcome, state[2]))
    return dict(success=bool(state[0] & job.goal), spent=job.initial[2]-state[2], events=events)
