"""Development fixture, not a dataset. All grades use actual SQLite contents."""
import json,sqlite3,itertools
from pathlib import Path
from harness_core import Action,HarnessRuntime,StateSnapshot

OPS=('inspect','apply','undo','refresh')
ACTIONS=[Action(k,{'target':i}) for k in OPS for i in range(2)]+[Action('submit')]
PREFIX=(2,3)
INITIAL=((9,99),)
GOAL=((0,10),(1,20))
def grade(db):
    return db.execute('select id,val from ledger order by id,val').fetchall()==sorted(INITIAL+GOAL)

class Tool:
    def __init__(self,miss):
        self.db=sqlite3.connect(':memory:')
        self.db.execute('create table ledger(id integer,val integer)')
        self.db.executemany('insert into ledger values (?,?)',INITIAL)
        self.db.commit()
        self.miss=miss
        self.history=[[],[]]
        self.attempted=set()
        self.locked=False
    def __call__(self,op,args):
        if self.locked: raise RuntimeError('sealed')
        if op=='submit':
            self.locked=True
            return 'accepted'
        i=args['target']
        db=self.db
        rows=db.execute('select * from ledger where id=? order by val',(i,)).fetchall()
        if op=='inspect': return 'match' if rows==[GOAL[i]] else 'mismatch'
        if op=='undo' and not self.history[i]: return 'error'
        first=op=='apply' and i not in self.attempted
        if op=='apply':
            self.attempted.add(i)
            if first and self.miss==i: return 'error'
        with db:
            if op!='undo': self.history[i].append(rows)
            if op in ('undo','refresh'): db.execute('delete from ledger where id=?',(i,))
            db.executemany('insert into ledger values (?,?)',self.history[i].pop() if op=='undo' else [GOAL[i]])
        # First write to slot 1 loses its acknowledgement whether committed or not.
        return 'error' if i==1 and first else 'accepted'

def run(miss,budget,tail,verify=False):
    tool=Tool(miss)
    rt=HarnessRuntime(StateSnapshot('fixture',{'objects':[0,1]},budget+len(PREFIX)),tool)
    try:
        for code in PREFIX+tail: rt.step(ACTIONS[code])
        s=rt.snapshot
        if verify:
            fresh=Tool(miss)
            try:
                replay=rt.replay(s.events,fresh)
                assert replay.canonical()==s.canonical()
                assert tool.db.serialize()==fresh.db.serialize()
            finally: fresh.db.close()
        return s.submitted and grade(tool.db),[e.observation for e in s.events]
    finally: tool.db.close()

def paths(budget):
    for length in range(budget):
        for seq in itertools.product(range(8),repeat=length):
            yield seq+(8,)

def probe():
    report={'kind':'paired development fixture, no training','actions':[
        a.operation+str(a.arguments.get('target','')) for a in ACTIONS]}
    for budget in (2,3):
        traces=[run(m,budget,(),True)[1] for m in (0,1)]
        assert traces[0][-1]==traces[1][-1] and traces[0][0]!=traces[1][0]
        solutions=[]
        for m in (0,1):
            solutions.append({p for p in paths(budget) if run(m,budget,p,True)[0]})
        first=[{p[0] for p in sol} for sol in solutions]
        common=solutions[0]&solutions[1]
        assert all(first)
        assert (not (first[0]&first[1]))==(budget==2)
        assert ((6,7,8) in common)==(budget==3)
        repair=[run(m,budget,(6 if t[0]['receipt']=='error' else 7,8),True)[0] for m,t in enumerate(traces)]
        assert all(repair)
        report[str(budget)]=dict(prefix=traces,paths_per_world=len(list(paths(budget))),
            successful_first_actions=[sorted(x) for x in first],common_first=sorted(first[0]&first[1]),
            common_fixed_sequences=sorted(common),scripted_history_rule=repair)
    return report
if __name__=='__main__':
    d=probe()
    (Path(__file__).resolve().parents[1]/'checks/sql.json').write_text(json.dumps(d,indent=2),encoding='utf8')
    print(d)
