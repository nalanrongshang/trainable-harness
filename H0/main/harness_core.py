"""H0 unit-cost protocol. Re-execution always requires a fresh tool instance."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from hashlib import sha256

@dataclass(frozen=True)
class Action:
    operation: str
    arguments: dict = field(default_factory=dict)

@dataclass(frozen=True)
class Event:
    index: int
    action: Action
    observation: dict
    cost: int
    remaining_budget: int
    ended: bool

@dataclass
class StateSnapshot:
    task_id: str
    public_state: dict
    remaining_budget: int
    events: list[Event] = field(default_factory=list)
    submitted: bool = False

    def canonical(self):
        return json.dumps(asdict(self),sort_keys=True,separators=(',',':'),ensure_ascii=False)
    def digest(self):
        return sha256(self.canonical().encode()).hexdigest()

class HarnessRuntime:
    def __init__(self,snapshot,executor):
        if type(snapshot.remaining_budget)!=int or snapshot.remaining_budget<=0 or snapshot.events or snapshot.submitted:
            raise ValueError('fresh initial snapshot required')
        self.initial=deepcopy(snapshot)
        self.snapshot=deepcopy(snapshot)
        self.executor=executor
        self.blocked=False

    def step(self,action):
        s=self.snapshot
        if self.blocked or s.submitted or s.remaining_budget<=0 or (s.events and s.events[-1].ended):
            raise RuntimeError('submitted, expired or interrupted')
        submit=action.operation=='submit'
        if submit:
            if action.arguments: raise ValueError('submit takes no target')
        elif (action.operation not in ('inspect','apply','undo','refresh')
              or set(action.arguments)!={'target'} or type(action.arguments['target'])!=int
              or action.arguments['target'] not in (0,1)):
            raise ValueError('invalid action signature')
        self.blocked=True  # never retry silently after a possible side effect
        receipt=self.executor(action.operation,deepcopy(action.arguments))
        if receipt not in ('none','match','mismatch','error','accepted'):
            raise ValueError('unexpected receipt')
        s.remaining_budget-=1
        s.submitted=submit
        done=submit or s.remaining_budget==0
        obs={'operation':action.operation,'target':action.arguments.get('target'),
             'receipt':receipt,'cost':1,'remaining':s.remaining_budget,'done':done}
        s.public_state=deepcopy(obs)
        event=Event(len(s.events),deepcopy(action),obs,1,s.remaining_budget,done)
        s.events.append(event)
        self.blocked=False
        return deepcopy(event)

    def submit(self):
        self.step(Action('submit'))
        return deepcopy(self.snapshot)

    def replay(self,events,fresh_executor):
        other=HarnessRuntime(self.initial,fresh_executor)
        for expected in events:
            if other.step(expected.action)!=expected:
                raise ValueError('replay mismatch')
        return other.snapshot
