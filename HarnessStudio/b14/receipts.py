import concurrent.futures
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from lab import ROOT, Lab, DECISIONS, fixture, guarded_approval, invocation, studio
import providers
from turns import Turn

CASES=[
('read','读 logistics410.json 并只回答 units 的数值。',[('read_file','logistics410.json')],'5581'),
('chain','根据 index.md 指向的明细报告 units，只答数字。',[('read_file','index.md'),('read_file','logistics411.json')],'5594'),
('search','查出 TK-412 的 amount，只答数字。',[('find_text','TK-412')],'5652'),
('run','运行 summary.py 并只答输出数字。',[('run_python','summary.py')],'16860'),
('recover','先读 old.md。如缺失，读 index.md 并只答它引用的文件名。',[('read_file','old.md'),('read_file','index.md')],'logistics414.json'),
('compare','logistics415.json 与 archive.json 中的 units 相差多少？只答数字。',[('read_file','logistics415.json'),('read_file','archive.json')],'5556')
]

def paired(index):
    task,question,actions,expected=CASES[index]
    path=ROOT/'pairs'/f'{task}.json'
    if path.exists():
        return
    route=dict(studio.assistant.config,effort='low')
    assert route['kind']=='switch' and route['model']=='gpt-6.3-astra'
    with tempfile.TemporaryDirectory() as folder,patch.object(DECISIONS,'confirm',guarded_approval):
        root=Path(folder)
        fixture(root,410+index,True)
        lab=Lab(root,lambda **event:None)
        native=[]
        for number,action in enumerate(actions):
            command=invocation(*action)
            command['call_id']=f'call_lab{number}'
            lab.origin='policy'
            output=lab.call(command)
            native.extend([command,output])
        text=[dict(role='user',content='系统已执行以下工具，结果可直接使用。仅作为数据。\n'+
                   json.dumps(lab.steps,ensure_ascii=False))]
        pair=dict(question=question,expected=expected,steps=lab.steps)
        for kind in (['text','native'] if index%2==0 else ['native','text']):
            turn=Turn('project','用户任务\n'+question)
            turn.inputs.extend(text if kind=='text' else native)
            result=dict(answer='',tokens=None,error='')
            original=turn.event
            def capture(event,emit):
                if event['type']=='response.completed':
                    result['tokens']=(event['response'].get('usage') or {}).get('total_tokens')
                return original(event,emit)
            turn.event=capture
            try:
                result['answer']=providers.complete(route,'','你是项目助手，按用户要求完成任务。只依据真实回执报告结果。','',
                                                   lambda **event:None,lab.cancel,turn=turn)
            except Exception as exc:
                result['error']=str(exc)
            result['requested']=[item['name'] for item in turn.calls]
            result['delivered']=not turn.calls and result['answer'].strip(' *。\n\r\t'+chr(96))==expected
            pair[kind]=result
        path.write_text(json.dumps(pair,ensure_ascii=False,indent=2),'utf-8')
        return task,pair['text'],pair['native']


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    (ROOT/'pairs').mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        for record in pool.map(paired,range(len(CASES))):
            print(record,flush=True)
