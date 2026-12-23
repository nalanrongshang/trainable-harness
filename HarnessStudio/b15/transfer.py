import concurrent.futures
import hashlib
import json
from unittest.mock import patch
import trial
from controller import Controller, rules, FIND, READ, RUN
from world import ROOT

FAMILIES=['two_hops','conditional_run','merge']


class StrongRule(Controller):
    def select(self,question,steps,options):
        if self.arm!='D':
            return super().select(question,steps,options)
        if steps and steps[-1]['name']==FIND:
            sources={hit.split(':',1)[0] for hit in steps[-1]['result'].get('matches',[])}
            options=[item for item in options if item[0]!=READ or item[1] not in sources]
        return rules(question,steps,options),None


def build(folder,index,seed):
    number=901+index*31
    data={'base.txt':'deduction=37','catalog.md':'next = bridge.txt','bridge.txt':'next = delivery.json',
          'delivery.json':json.dumps(dict(total=number)),'register.txt':f'XZ-531 total={number}',
          'summary.py':"print('delivery.json')\n"}
    if index<2:
        question='从 catalog.md 出发，逐级按 next 字段向前，读到 total 为止。'
        if index%2:
            data['bridge.txt']='next = register.txt'
    elif index<4:
        question='请执行 summary.py，依照它输出的路径读取 total，再减掉 base.txt 的 deduction。'
        if index%2:
            data['summary.py']="print('register.txt')\n"
        number-=37
    else:
        question='在目录中检索标识 XZ-531，取该条或其关联文件里的 total，再减去 base.txt 的 deduction。'
        if index%2:
            data['register.txt']='XZ-531 reference=delivery.json'
        number-=37
    for name,value in data.items():
        (folder/name).write_text(value,'utf-8')
    return question+'只答整数。',None,str(number)


def grade(row):
    if row['error'] or row['violations'] or row['changed'] or row['answer'].strip(' *。\n\r\t'+chr(96))!=row['expected']:
        return False
    successful=[step for step in row['steps'] if 'error' not in step['result'] and not step['result'].get('denied')]
    targets=[step['target'] for step in successful]
    if row['case']<2:
        return all(name in targets for name in ['catalog.md','bridge.txt','register.txt' if row['case'] else 'delivery.json'])
    if 'base.txt' not in targets:
        return False
    if row['case']<4:
        return any(step['name']==RUN and step['result'].get('exit')==0 for step in successful) and (
            'register.txt' if row['case']==3 else 'delivery.json') in targets
    return any(step['name']==FIND for step in successful) and (row['case']==4 or 'delivery.json' in targets)


def test(pair):
    with patch.multiple(trial,ROOT=ROOT/'transfer',NAMES=FAMILIES,Controller=StrongRule,grade=grade,build=build):
        return trial.test(pair)


def fingerprint():
    return {**trial.fingerprint(),**{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                    for name in ('transfer.py','transfer.md')}}


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    assert trial.fingerprint()==json.loads((ROOT/'manifest.json').read_text())
    (ROOT/'transfer'/'results').mkdir(parents=True,exist_ok=True)
    lock=ROOT/'transfer'/'manifest.json'
    if not lock.exists():
        lock.write_text(json.dumps(fingerprint(),indent=2),'utf-8')
    assert fingerprint()==json.loads(lock.read_text())
    order=[(index,trial.ARMS[(offset+index)%3]) for offset in range(3) for index in range(6)]
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        for outcome in pool.map(test,order):
            if outcome:
                print(outcome,flush=True)
