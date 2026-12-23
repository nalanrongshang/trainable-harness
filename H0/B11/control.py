"""Finite-budget control for isolated, discardable candidate artifacts."""
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent


class Tool(NamedTuple):
    needs: int
    output: int
    cost: int
    check: int
    chance: float
    loss: float


class State(NamedTuple):
    ready: int
    used: int
    pending: int
    left: int


class Task:
    def __init__(self, tools, goal, budget):
        self.tools = tuple(tools)
        self.goal = goal
        self.start = State(1,0,0,budget)
        if not tools or goal < 2 or goal.bit_count()!=1 or budget<=0:
            raise ValueError('Invalid task')
        self.sources = {}
        for index, tool in enumerate(self.tools):
            if (not 0 < tool.needs < tool.output or tool.output.bit_count()!=1 or
                    min(tool.cost,tool.check)<=0 or not 0<tool.chance<=1 or not 0<=tool.loss<1):
                raise ValueError('Invalid tool')
            self.sources.setdefault(tool.output,[]).append((index,1<<index,tool))

    def options(self, state, ignore_checks=False):
        plans = []
        allowed = set()

        def visit(missing, selected, left, score, risk, actions):
            if not missing:
                plans.append((selected,left,score,risk))
                allowed.update(actions)
                return
            target = 1 << (missing.bit_length()-1)
            for index,bit,tool in self.sources.get(target,()):
                check = state.pending & bit
                if check:
                    if ignore_checks:
                        continue
                elif state.used & bit:
                    continue
                price = tool.check if check else tool.cost
                if price > left:
                    continue
                needs = tool.needs & ~state.ready
                visit((missing^target)|needs, selected|bit, left-price,
                      score*tool.chance, risk+(0 if check else tool.check*tool.loss),
                      actions if needs else actions+(index,))

        visit(self.goal & ~state.ready,0,state.left,1.,0.,())
        return sorted(allowed),plans

    def advance(self,state,index,result):
        tool = self.tools[index]
        bit = 1<<index
        check = state.pending & bit
        price = tool.check if check else tool.cost
        if (price>state.left or tool.needs & ~state.ready or state.ready & (tool.output|self.goal)
                or (state.used & bit and not check)):
            raise ValueError('Invalid action')
        if type(result) is not bool and (result is not None or check):
            raise ValueError('Unresolved inspection or invalid receipt')
        pending = state.pending | bit if result is None else state.pending & ~bit
        return State(state.ready | (tool.output if result else 0),state.used|bit,pending,state.left-price)

    def planner(self):
        @lru_cache(None)
        def solve(state):
            if state.ready & self.goal:
                return 1.,{}
            values = {}
            for index in self.options(state)[0]:
                tool = self.tools[index]
                lost = 0. if state.pending >> index & 1 else tool.loss
                expected = 0.
                for result,prob in ((True,(1-lost)*tool.chance),(False,(1-lost)*(1-tool.chance)),(None,lost)):
                    if prob:
                        expected += prob*solve(self.advance(state,index,result))[0]
                values[index] = expected
            return max(values.values(),default=0.),values
        return solve


def features(task,state,index,plans,mask=False):
    bit = 1<<index
    tool = task.tools[index]
    check = bool(state.pending & bit)
    price = tool.check if check else tool.cost
    loss = 0. if check else tool.loss
    inside = [plan for plan in plans if plan[0] & bit]
    outside = [plan for plan in plans if not plan[0] & bit]
    backup = [plan for plan in outside if plan[1]>=price]
    best = max(plan[2] for plan in inside)
    alternative = max((plan[2] for plan in outside),default=0.)
    values = [state.left/16,price/4,tool.chance,tool.check/4,loss,
              float(check and not mask),float(task.goal==tool.output),
              best,alternative,best/max(best,alternative),float(best>=alternative),
              float(bool(backup)),len(plans)/8]
    for group in (inside,outside,backup):
        values.extend([len(group)/len(plans),max((plan[2] for plan in group),default=0.),
                       max((plan[1] for plan in group),default=-1)/16,
                       max((plan[1]-plan[3] for plan in group),default=-4)/16,
                       max((plan[2] for plan in group if plan[1]>=plan[3]),default=0.),
                       sum(plan[2] for plan in group)/len(plans)])
    return values


@lru_cache(None)
def weights(seed):
    return json.loads((ROOT/'models'/f'{seed}.json').read_text())['layers']


def score(layers, values):
    for matrix, offsets in layers:
        values = [bias+sum(map(float.__mul__, row,values)) for row,bias in zip(matrix,offsets)]
        if len(values)>1:
            values = list(map(math.tanh,values))
    return values[0]


def on_budget(task,state,plan):
    bits,slack,probability,_ = plan
    costs = [1.]+[0.]*slack
    for index,tool in enumerate(task.tools):
        if bits>>index & 1 and not state.pending>>index & 1:
            for extra in range(slack,-1,-1):
                costs[extra] = (costs[extra]*(1-tool.loss) +
                                (costs[extra-tool.check]*tool.loss if extra>=tool.check else 0.))
    return probability*sum(costs)


def execute(task, invoke, mode='65001'):
    solve = task.planner() if mode=='exact' else None
    layers = weights('65001' if mode=='masked' else mode) if mode.isdigit() or mode=='masked' else None
    state = task.start
    events = []
    while not state.ready & task.goal:
        choices,plans = task.options(state,mode=='abandon')
        if not choices:
            break
        if len(choices)==1:
            index = choices[0]
        elif solve:
            values = solve(state)[1]
            index = max(choices,key=values.get)
        elif layers:
            index = max(choices,key=lambda action:score(layers,features(task,state,action,plans,mode=='masked')))
        elif mode=='budget':
            probabilities = [(plan[0],on_budget(task,state,plan)) for plan in plans]
            index = max(choices,key=lambda action:max(value for bits,value in probabilities if bits>>action & 1))
        elif mode in ('single','verify','abandon'):
            if mode=='verify':
                choices = [action for action in choices if state.pending>>action & 1] or choices
            index = max(choices,key=lambda action:max(plan[2] for plan in plans if plan[0]>>action & 1))
        else:
            raise ValueError(mode)
        checking = bool(state.pending >> index & 1)
        result = invoke(index,checking)
        state = task.advance(state,index,result)
        events.append((index,checking,result,state.left))
    expanded = solve.cache_info().misses if solve else 0
    if solve:
        solve.cache_clear()
    return dict(success=bool(state.ready & task.goal),spent=task.start.left-state.left,
                states=expanded,events=events)
