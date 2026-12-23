"""Budgeted tools with queryable, initially incomplete requirements."""
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent


class Tool(NamedTuple):
    name: str
    needs: int
    output: int
    cost: int
    success: float
    risk: float = 0.
    probe: int = 1


class State(NamedTuple):
    ready: int
    used: int
    discovered: tuple
    left: int


class Action(NamedTuple):
    index: int
    query: bool


class Need(NamedTuple):
    artifact: int


class Job:
    def __init__(self,tools,goal,budget):
        self.tools = tuple(tools)
        self.goal = goal
        self.producers = {}
        if not self.tools or goal<2 or goal.bit_count()!=1 or type(budget)!=int or budget<1:
            raise ValueError('Invalid goal or budget')
        if len({tool.name for tool in self.tools})!=len(self.tools):
            raise ValueError('Duplicate tool name')
        for index,tool in enumerate(self.tools):
            if (not 0<tool.needs<tool.output or tool.output.bit_count()!=1
                    or any(type(value)!=int or value<1 for value in (tool.cost,tool.probe))
                    or not 0<tool.success<=1 or not 0<=tool.risk<=1):
                raise ValueError(tool)
            self.producers.setdefault(tool.output,[]).append((index,tool))
        self.possible = [tuple(bit for bit in sorted(self.producers)
                         if bit<tool.output and not bit & tool.needs) for tool in self.tools]
        self.start = State(1,0,tuple(-1 if tool.risk else 0 for tool in self.tools),budget)
        if any(tool.risk and not self.possible[index] for index,tool in enumerate(self.tools)):
            raise ValueError('Uncertain input has no possible producer')

    def chance(self,state,index):
        if state.discovered[index]!=-1:
            return 0.
        options = self.possible[index]
        return self.tools[index].risk*sum(not bit & state.ready for bit in options)/len(options)

    def choices(self,state):
        plans = []
        actions = set()
        def walk(missing,left,mask,prob,available):
            if not missing:
                plans.append((mask,left,prob))
                actions.update(available)
                return
            output = 1<<(missing.bit_length()-1)
            for index,tool in self.producers.get(output,()):
                if state.used>>index & 1 or tool.cost>left:
                    continue
                needs = (tool.needs | max(0,state.discovered[index])) & ~state.ready
                extra = ()
                if not needs:
                    extra = (Action(index,False),)
                    if self.chance(state,index)>0 and tool.probe<=state.left:
                        extra += (Action(index,True),)
                walk((missing^output)|needs,left-tool.cost,mask|(1<<index),prob*tool.success,available+extra)
        if not state.ready & self.goal:
            walk(self.goal,state.left,0,1.,())
        return sorted(actions),plans

    def transition(self,state,action,result):
        index,query = action
        tool = self.tools[index]
        remaining = state.left-(tool.probe if query else tool.cost)
        if remaining<0 or state.used>>index & 1 or state.ready & (self.goal|tool.output) or (
                tool.needs | max(0,state.discovered[index])) & ~state.ready:
            raise ValueError('Inadmissible action')
        if isinstance(result,Need):
            bit = result.artifact
            possible_mask = sum(self.possible[index])
            if (state.discovered[index]!=-1 or type(bit)!=int or bit<0
                    or bit & ~possible_mask or (not query and (not bit or bit & state.ready))):
                raise ValueError('Inconsistent dependency receipt')
            known = list(state.discovered)
            known[index] = bit
            return State(state.ready,state.used,tuple(known),remaining)
        if query or type(result)!=bool:
            raise ValueError('Unverified receipt')
        return State(state.ready|(tool.output if result else 0),state.used|(1<<index),state.discovered,remaining)

    def planner(self,charge=0.):
        @lru_cache(None)
        def solve(state):
            if state.ready & self.goal:
                return 1.,{}
            values = {}
            for action in self.choices(state)[0]:
                index,query = action
                tool = self.tools[index]
                branches = []
                risk = self.chance(state,index)
                if risk:
                    mass = tool.risk/len(self.possible[index])
                    branches.extend((mass,Need(bit)) for bit in self.possible[index] if not bit & state.ready)
                if query:
                    branches.append((1-risk,Need(0)))
                else:
                    branches.extend([((1-risk)*tool.success,True),((1-risk)*(1-tool.success),False)])
                values[action] = sum(prob*solve(self.transition(state,action,outcome))[0]
                                     for prob,outcome in branches if prob>0)
                if charge:
                    values[action] -= charge*(tool.probe if query else tool.cost)
            return max(0.,max(values.values(),default=0.)),values
        return solve


def features(job,state,action,plans):
    index,query = action
    tool = job.tools[index]
    risk = job.chance(state,index)
    price = tool.probe if query else tool.cost
    inside = [plan for plan in plans if plan[0]>>index & 1]
    outside = [plan for plan in plans if not plan[0]>>index & 1]
    best = max(plan[2] for plan in inside)
    alternative = max((plan[2] for plan in outside),default=0.)
    unknown = [bit for bit in job.possible[index] if not bit & state.ready]
    costs = [min((producer.cost for pos,producer in job.producers[bit]
                  if not state.used>>pos & 1),default=12) for bit in unknown]
    values = [float(query),risk,tool.cost/5,tool.probe/3,price/5,tool.success,state.left/16,
              float(tool.output==job.goal),risk*tool.cost/5,best,alternative,
              float(best>=alternative),min(costs,default=0)/5,sum(costs)/max(1,len(costs))/5,
              float(state.discovered[index]>0),len(plans)/8]
    for group in (inside,outside):
        values += [len(group)/len(plans),max((plan[1] for plan in group),default=-1)/16,
                   max((plan[2] for plan in group if plan[1]>=price),default=0.),
                   max((plan[2] for plan in group if plan[1]>=tool.probe),default=0.),
                   max((plan[2] for plan in group if plan[1]>=tool.cost),default=0.),
                   sum(plan[2] for plan in group)/len(plans)]
    return values


@lru_cache(None)
def weights(seed):
    if hasattr(__loader__,'archive'):
        import zipfile
        with zipfile.ZipFile(__loader__.archive) as bundle:
            return json.loads(bundle.read(f'models/{seed}.json'))['layers']
    return json.loads((ROOT/'models'/f'{seed}.json').read_text())['layers']


def score(layers,vector):
    for matrix,offsets in layers:
        vector = [bias+sum(map(float.__mul__,row,vector)) for bias,row in zip(offsets,matrix)]
        if len(vector)>1:
            vector = list(map(math.tanh,vector))
    return vector[0]


def conservative(job,state,options,plans):
    def affordable(plan,focus=None,query=False):
        mask,slack,success = plan
        costs = {0:1.}
        for index,tool in enumerate(job.tools):
            if not mask>>index & 1 or job.chance(state,index)==0:
                continue
            probe = query if index==focus else job.chance(state,index)*tool.cost>tool.probe
            fixed = tool.probe if probe else 0
            extras = [(fixed,1-job.chance(state,index))]
            for bit in job.possible[index]:
                if bit & state.ready:
                    continue
                price = 0 if any(mask>>pos & 1 for pos,_ in job.producers[bit]) else min(
                    (item.cost for pos,item in job.producers[bit] if not state.used>>pos & 1),default=slack+1)
                extras.append((price+(tool.probe if probe else tool.cost),tool.risk/len(job.possible[index])))
            updated = {}
            for cost,mass in costs.items():
                for extra,probability in extras:
                    total = cost+extra
                    if total<=slack:
                        updated[total] = updated.get(total,0.)+mass*probability
            costs = updated
        return success*sum(costs.values())
    selected = max(plans,key=affordable)
    candidates = [action for action in options if selected[0]>>action.index & 1]
    return max(candidates,key=lambda action:(affordable(selected,*action),-job.chance(state,action.index)))


def choose(job,state,options,plans,mode,solve):
    if mode=='conservative':
        return conservative(job,state,options,plans)
    if mode=='shared':
        index = choose(job,state,options,plans,'no_probe',None).index
        tool = job.tools[index]
        query = Action(index,True)
        if query in options and job.chance(state,index)*tool.cost>tool.probe:
            return query
        return Action(index,False)
    if mode in ('direct','blind','no_probe'):
        options = [action for action in options if not action.query]
    if len(options)==1:
        return options[0]
    if solve:
        return max(options,key=solve(state)[1].get)
    if mode.isdigit() or mode=='no_probe':
        layers = weights(mode if mode.isdigit() else '68001')
        return max(options,key=lambda action:score(layers,features(job,state,action,plans)))
    best = max(plans,key=lambda plan:plan[2])[0]
    index = next(action.index for action in options if not action.query and best>>action.index & 1)
    tool = job.tools[index]
    query = Action(index,True)
    if query in options and (mode=='probe' or mode=='threshold' and job.chance(state,index)*tool.cost>tool.probe):
        return query
    return Action(index,False)


def run(job,invoke,mode='68001',revision=None):
    if mode not in ('direct','blind','no_probe','probe','threshold','exact','68001','68002','68003','68004',
                    '69001','69002','69003','69004','conservative','shared'):
        raise ValueError(mode)
    initial = revision() if revision else None
    state = job.start
    events = []
    solve = job.planner() if mode=='exact' else None
    reason = 'unreachable'
    try:
        while not state.ready & job.goal:
            options,plans = job.choices(state)
            if not options:
                break
            action = choose(job,state,options,plans,mode,solve)
            if revision and revision()!=initial:
                reason = 'changed'
                break
            tool = job.tools[action.index]
            result = invoke(action.index,action.query,state.ready)
            charged = tool.probe if action.query else tool.cost
            label = 'probe' if action.query else 'execute'
            events.append((tool.name,label,result,state.left-charged))
            if revision and revision()!=initial:
                reason = 'changed'
                break
            if result is None:
                reason = 'unknown'
                break
            if mode=='blind' and isinstance(result,Need):
                job.transition(state,action,result)
                result = False
            state = job.transition(state,action,result)
        else:
            reason = 'verified'
    finally:
        if solve:
            solve.cache_clear()
    return dict(success=reason=='verified',reason=reason,events=events,
                spent=job.start.left-(events[-1][3] if events else job.start.left))
