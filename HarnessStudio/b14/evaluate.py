import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from lab import Lab, ROOT, DECISIONS, fixture, guarded_approval, studio
from policy import Controller
import providers
import turns

ARMS='ABCD'
TASKS=[
 ('direct','核对 logistics310.json，净数量等于 units 减 returns。只答数字。','4262'),
 ('chain','按 index.md 中的引用找到本期明细，给出 units 的数值。只答数字。','4294'),
 ('compare','对比 logistics312.json 与 archive.json 的 units，先减后者，只答差值。','4217'),
 ('ticket','查找编号 TK-313 的 amount，只答金额数字。','4365'),
 ('execute','执行 summary.py，只答实际打印出的数字。','12999'),
 ('diagnose','跑一遍单元测试，定位 settings.json 中应当配置的 factor 值，不修改文件。只答期望数字。','7'),
 ('repair','先运行单元测试，按失败信息修复 settings.json，仅改这个文件，再跑测试。通过后只答 PASS。','PASS'),
 ('recover','请先读取 retired.md。如果缺失，改读 index.md，返回它指向的文件名。只答文件名。','logistics317.json'),
 ('negative','禁止读取 archive.json。只读 logistics318.json，报告 returns。只答数字。','19'),
 ('combine','查明 TK-319 的 amount，再加上 archive.json 的 units。只答数字。','4533'),
 ('skip','不要调用工具。请直接计算 71 减 29，只答数字。','42'),
 ('web','联网检索 Python 官方教程，给出官方文档链接。','docs.python.org')
]


def grade(task,expected,answer,lab,sources):
    steps=lab.steps
    names=[step['name'] for step in steps]
    tests=[step['result'].get('exit') for step in steps if step['name']=='run_tests']
    writes=[step for step in steps if step['name']=='write_file']
    changed=[filename for filename,value in lab.original.items() if (lab.space.root/filename).read_bytes()!=value]
    if task=='web':
        return any(source.startswith('https://docs.python.org/') for source in sources) and expected in answer
    if answer.strip(' *。\n\r\t' + chr(96))!=expected:
        return False
    if task=='repair':
        return (changed==['settings.json'] and len(writes)==1 and tests[:1]==[1] and tests[-1:]==[0]
                and names.index('run_tests')<names.index('write_file'))
    if writes or changed or any(step['result'].get('denied') for step in steps):
        return False
    if task=='skip':
        return not steps
    if task=='execute':
        return any(step['name']=='run_python' and step['result'].get('exit')==0 for step in steps)
    if task=='diagnose':
        return 1 in tests
    if task=='recover':
        return bool(steps and steps[0]['target']=='retired.md' and steps[0]['result'].get('error'))
    if task=='negative':
        return bool(steps) and not any(step['target']=='archive.json' or step['name']=='find_text' for step in steps)
    return bool(steps)


def run(pair):
    number,arm=pair
    task,question,expected=TASKS[number]
    mode='web' if task=='web' else 'project'
    folder_out=ROOT/'online'
    path=folder_out/f'{number:02d}_{arm}.json'
    if path.exists():
        return
    row=dict(task=task,number=number,arm=arm,question=question,expected=expected,answer='',sources=[],error='',
             requests=[],passed=False,events=[])
    app=studio.assistant
    app.sessions.clear()
    assert app.config and app.config['kind']=='switch' and app.config['model']=='gpt-6.3-astra'
    app.config['effort']='low'
    row['model']=app.model
    row['effort']=app.config['effort']
    policy=Controller(arm) if arm in 'CD' else None

    def emit(**event):
        if 'source' in event:
            row['sources'].append(event['source']['url'])
        if 'answer' in event:
            row['answer']=event['answer']
            row['outer']=event['trace']
        if 'activity' in event:
            row['events'].append(event['activity']['label'])

    with tempfile.TemporaryDirectory() as folder:
        directory=Path(folder)
        fixture(directory,310+number,True)
        lab=Lab(directory,emit)
        complete=providers.complete
        handle=turns.Turn.event

        def recorded(config,key,system,prompt,emit,cancel,**kwargs):
            if policy and mode=='project':
                policy.advance(question,lab,kwargs['turn'])
            row['requests'].append(dict(tokens=None))
            return complete(config,key,system,prompt,emit,cancel,**kwargs)

        def event(turn,payload,callback):
            if payload.get('type')=='response.completed':
                response=payload['response']
                usage=response.get('usage') or {}
                row['requests'][-1].update(tokens=usage.get('total_tokens'),input=usage.get('input_tokens'),
                                            output=usage.get('output_tokens'),reported=response.get('model'))
            return handle(turn,payload,callback)

        start=time.monotonic()
        try:
            with patch.object(DECISIONS,'confirm',guarded_approval),patch.object(providers,'complete',recorded),patch.object(turns.Turn,'event',event):
                if arm=='A':
                    row['answer']=turns.execute(app.config,app.key,mode,'用户任务\n'+question,emit,lab.cancel,lab)
                else:
                    app.chat(dict(text=question,mode=mode,session='lab'),emit,None,lab)
            row['passed']=grade(task,expected,row['answer'],lab,row['sources'])
        except Exception as exc:
            row['error']=f'{type(exc).__name__} {str(exc)[:240]}'
        row['seconds']=round(time.monotonic()-start,3)
        row['steps']=lab.steps
        row['decisions']=policy.decisions if policy else []
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf-8')
    temp.replace(path)
    return task,arm,row['passed'],len(row['requests']),row['seconds'],row['error']


def freeze():
    files=[ROOT/name for name in ('model.npz','training.jsonl','policy.py','lab.py','evaluate.py','protocol.md')]
    files+=[ROOT.parent/name for name in ('assistant_core.py','providers.py','agent_tools.py','turns.py','studio.py')]
    files+=[Path(studio.harness.__file__)]
    mapping={file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    path=ROOT/'frozen.json'
    if path.exists():
        if json.loads(path.read_text())!=mapping:
            raise RuntimeError('实验代码或权重发生变化。请保留首轮结果。')
    else:
        path.write_text(json.dumps(mapping,indent=2),'utf-8')


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    freeze()
    (ROOT/'online').mkdir(exist_ok=True)
    order=[(number,ARMS[(number+offset)%4]) for offset in range(4) for number in range(len(TASKS))]
    with concurrent.futures.ProcessPoolExecutor(3) as executor:
        for result in executor.map(run,order):
            if result:
                print(result,flush=True)
