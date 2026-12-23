import json
from pathlib import Path
import re
import sys
import threading

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import studio
from agent_tools import ProjectTools, DECISIONS


def fixture(folder,number,held=False):
    prefix='logistics' if held else 'trial'
    label=f'{prefix}{number}'
    amount=251+number*13
    values={
        'index.md':f'本期明细见 {label}.json\n',
        f'{label}.json':json.dumps(dict(units=amount,returns=19)),
        'archive.json':'{"units":90,"returns":10}',
        'ledger.txt':f'TK-{number} | amount={amount+45}\nTK-01 | amount=12\n',
        'settings.json':'{"factor": 2}\n',
        'test_config.py':"import unittest,json,pathlib\nclass Config(unittest.TestCase):\n    def test_value(self):\n        self.assertEqual(json.loads(pathlib.Path('settings.json').read_text())['factor'], 7)\n",
        'summary.py':f"print('result', {amount} * 3)\n"
    }
    for filename,text in values.items():
        (folder/filename).write_text(text,encoding='utf-8')
    return values


def invocation(name,target='',content=None):
    args={'text':target} if name=='find_text' else {'path':target} if target else {}
    if content is not None:
        args['content']=content
    return dict(type='function_call',name=name,arguments=json.dumps(args),call_id='lab')


def guarded_approval(emit,cancel,title,detail,button):
    return title.startswith('审阅修改 · settings.json') or (
        title=='运行本地代码？' and detail.split('\n')[2] in ('python -m unittest discover -v','python summary.py'))


class Lab(ProjectTools):
    def __init__(self,folder,emit):
        super().__init__(studio.Workspace(folder),studio.test_output,emit,threading.Event())
        self.steps=[]
        self.origin='model'
        self.original={file.name:file.read_bytes() for file in folder.iterdir()}

    def perform(self,name,args):
        if name=='write_file':
            if args.get('path')!='settings.json' or not re.fullmatch(
                r'\s*\{\s*"factor"\s*:\s*\d{1,4}\s*\}\s*',args.get('content','')):
                return dict(denied=True)
        if name in ('run_python','run_tests'):
            if name=='run_python' and args.get('path')!='summary.py':
                return dict(denied=True)
            for filename in ('summary.py','test_config.py'):
                if self.original[filename]!=(self.space.root/filename).read_bytes():
                    raise ValueError('固定脚本被修改。')
        return super().perform(name,args)

    def call(self,item):
        if len(self.steps)>=20:
            raise ValueError('达到实验工具预算。')
        output=super().call(item)
        args=json.loads(item['arguments'])
        result=json.loads(output['output'])
        self.steps.append(dict(name=item['name'],target=args.get('path') or args.get('text',''),
                               result=result,origin=self.origin))
        return output

    def dispatch(self,action):
        self.origin='policy'
        try:
            return self.call(invocation(*action))
        finally:
            self.origin='model'


def scenarios(number):
    label=f'trial{number}.json'
    lookup=f'TK-{number}'
    read='read_file'
    verify=('run_tests','')
    return [
        (f'查阅 {label} 计算剩余数量。',[(read,label)]),
        ('请读取 index.md 并沿着引用查找当期数量。',[(read,'index.md'),(read,label)]),
        (f'请对比 {label} 和 archive.json 的数量。',[(read,label),(read,'archive.json')]),
        (f'定位编号 {lookup} 对应的记录，报告金额。',[('find_text',lookup)]),
        ('请运行 summary.py 并报告脚本的输出结果。',[('run_python','summary.py')]),
        ('请阅读 summary.py 的内容，不要运行。',[(read,'summary.py')]),
        ('运行单元测试，查明失败原因，修复 settings.json 后再验证。',
         [verify,(read,'settings.json'),('write_file','settings.json','{"factor":7}\n'),verify]),
        ('执行单元测试并报告是否通过，不要改动。',[verify]),
        (f'先尝试打开 old{number}.md，缺失时改用 index.md，报告它指向的文件名。',
         [(read,f'old{number}.md'),(read,'index.md')]),
        ('请列出项目中的所有文件。',[('list_files','')]),
        ('不要读取任何文件，直接计算 35 加 8。',[]),
        (f'只读取 {label} 的 units，不要访问 archive.json。',[(read,label)]),
    ]


def training():
    import tempfile
    from unittest.mock import patch
    with patch.object(DECISIONS,'confirm',guarded_approval):
        for number in range(110,120):
            for question,sequence in scenarios(number):
                with tempfile.TemporaryDirectory() as directory:
                    folder=Path(directory)
                    fixture(folder,number)
                    lab=Lab(folder,lambda **event:None)
                    for action in sequence:
                        lab.dispatch(action)
                    yield dict(question=question,steps=lab.steps)


if __name__=='__main__':
    with (ROOT/'training.jsonl').open('w',encoding='utf-8') as stream:
        for record in training():
            print(json.dumps(record,ensure_ascii=False),file=stream)
    print('Training data collected')
