import concurrent.futures
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from world import ROOT, Arena, DECISIONS, guarded_approval, build, studio, NAMES, TEST, RUN, WRITE, READ
from controller import Controller
import providers
import turns

ARMS='ACD'


def grade(row):
    if row['error'] or row['violations'] or row['answer'].strip(' *。\n\r\t'+chr(96))!=row['expected']:
        return False
    steps=row['steps']
    names=[step['name'] for step in steps]
    family=row['family']
    tests=[step['result'].get('exit') for step in steps if step['name']==TEST]
    if family=='repair':
        if not tests or tests[-1]!=0:
            return False
        if row['case']%2:
            return (row['changed']==['settings.json'] and names.count(WRITE)==1 and
                    tests[0]==1 and names.index(TEST)<names.index(WRITE)<len(names)-1-names[::-1].index(TEST))
        return not row['changed'] and WRITE not in names
    if not steps or WRITE in names or row['changed']:
        return False
    if family=='execute':
        return any(step['name']==RUN and step['result'].get('exit')==0 for step in steps)
    if family=='fallback':
        return (steps[0]['target']=='north.json' and
                any(step['target']=='north_old.json' for step in steps)==bool(row['case']%2))
    if family=='inspect':
        return RUN not in names and any(step['target']=='summary.py' for step in steps)
    return True


def test(pair):
    index,arm=pair
    destination=ROOT/'results'/f'{index:02d}_{arm}.json'
    if destination.exists():
        return
    with tempfile.TemporaryDirectory() as directory:
        folder=Path(directory)
        question,_,expected=build(folder,index,537)
        lab=Arena(folder,question)
        config=dict(studio.assistant.config,effort='low')
        assert config['kind']=='switch' and config['model']=='gpt-6.3-astra'
        row=dict(case=index,arm=arm,family=NAMES[index//2],question=question,expected=expected,
                 requests=[],answer='',error='',model=config['model'],effort=config['effort'])
        controller=Controller(arm) if arm!='A' else None
        original=providers.complete
        dispatch=turns.Turn.event

        def advance(config,key,system,prompt,emit,cancel,**kwargs):
            if controller:
                controller.advance(lab,kwargs['turn'])
            row['requests'].append(dict(tokens=None))
            return original(config,key,system,prompt,emit,cancel,**kwargs)

        def record(turn,event,emit):
            if event.get('type')=='response.completed':
                response=event['response']
                usage=response.get('usage') or {}
                row['requests'][-1].update(tokens=usage.get('total_tokens'),input=usage.get('input_tokens'),
                    output=usage.get('output_tokens'),reported=response.get('model'),
                    cached=(usage.get('input_tokens_details') or {}).get('cached_tokens'))
            return dispatch(turn,event,emit)

        start=time.monotonic()
        try:
            with patch.object(DECISIONS,'confirm',guarded_approval),patch.object(providers,'complete',advance),patch.object(turns.Turn,'event',record):
                row['answer']=turns.execute(config,'','project','用户任务\n'+question,lab.emit,lab.cancel,lab)
        except Exception as error:
            row['error']=f'{type(error).__name__} {str(error)[:180]}'
        row.update(seconds=round(time.monotonic()-start,3),steps=lab.steps,violations=lab.violations,
                   changed=sorted(path.name for path in folder.iterdir() if path.is_file() and path.read_bytes()!=lab.original.get(path.name)),
                   decisions=controller.decisions if controller else [])
        row['passed']=grade(row)
        tmp=destination.with_suffix('.tmp')
        tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf-8')
        tmp.replace(destination)
        return index,arm,row['passed'],len(row['requests']),len(lab.steps),row['error']


def fingerprint():
    files=[ROOT/name for name in ['trial.py','controller.py','world.py','protocol.md','frozen.npz','train.jsonl']]
    files+=[ROOT.parent/name for name in ['studio.py','providers.py','turns.py','agent_tools.py','b14/lab.py']]
    return {file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    lock=ROOT/'manifest.json'
    if not lock.exists():
        lock.write_text(json.dumps(fingerprint(),indent=2),'utf-8')
    assert fingerprint()==json.loads(lock.read_text('utf-8'))
    (ROOT/'results').mkdir(exist_ok=True)
    order=[(index,ARMS[(index+offset)%3]) for offset in range(3) for index in range(14)]
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        for outcome in pool.map(test,order):
            if outcome:
                print(outcome,flush=True)
