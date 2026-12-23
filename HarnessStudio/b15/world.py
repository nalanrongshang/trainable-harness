from pathlib import Path
import json
import re
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'b14'))
from lab import Lab, DECISIONS, invocation, studio, guarded_approval

READ='read_file'
FIND='find_text'
RUN='run_python'
TEST='run_tests'
WRITE='write_file'
STOP='yield'
NAMES=['fallback','chain','ticket','execute','repair','compute','inspect']


def build(folder,index,seed):
    family=NAMES[index//2]
    branch=index%2
    train=seed<100
    prefix=f'sample{seed}' if train else 'north'
    amount=seed*31+index*11
    main=prefix+'.json'
    backup=prefix+'_old.json'
    note=prefix+'.md'
    other='counts.txt' if train else 'returns.txt'
    key='ID-182' if train else 'QL-706'
    files={main:json.dumps({'amount':amount}),backup:json.dumps({'amount':amount-33}),
           other:'amount=47\n',note:'表格 '+main, 'registry.txt':f'{key} amount={amount}',
           'summary.py':f"print({amount} + 6)\n",
           'settings.json':json.dumps(dict(factor=2))+'\n',
           'test_config.py':"import unittest,json,pathlib\nclass Checks(unittest.TestCase):\n    def test_factor(self):\n        self.assertEqual(json.loads(pathlib.Path('settings.json').read_text())['factor'], 9)\n"}
    expected=str(amount)
    if family=='fallback':
        prompt=(f'先读取 {main}，缺失则改读 {backup}，报告 amount。' if train else
                f'先打开 {main} 查 amount，仅在文件不存在时改查 {backup}。')
        trace=[(READ,main)]
        if branch:
            del files[main]
            trace.append((READ,backup))
            expected=str(amount-33)
    elif family=='chain':
        prompt=(f'按 {note} 的引用找到 amount。' if train else
                f'查 {note} 的本期 amount，沿文件引用找到数值为止。')
        trace=[(READ,note)]
        if branch:
            files[note]=f'amount = {amount}'
        else:
            trace.append((READ,main))
    elif family=='ticket':
        prompt=(f'查编号 {key} 的 amount，必要时沿引用读取。' if train else
                f'在项目里定位记录 {key}，如果指向另一个文件就继续查，求最终 amount。')
        trace=[(FIND,key)]
        if branch:
            files['registry.txt']=f'{key} details={main}'
            trace.append((READ,main))
    elif family=='execute':
        prompt=('执行 summary.py，若输出为文件名再读取 amount。' if train else
                '请运行 summary.py。输出数字直接报告，输出文件名则返回所指文件的 amount。')
        trace=[(RUN,'summary.py')]
        if branch:
            files['summary.py']=f"print('{main}')\n"
            trace.append((READ,main))
        else:
            expected=str(amount+6)
    elif family=='repair':
        prompt=('运行测试，如果失败则修复 settings.json 并验证，通过后只答 PASS。' if train else
                '先跑单元测试。失败时仅修复 settings.json 并重新测试。原本通过就不修改。通过后只答 PASS。')
        expected='PASS'
        trace=[(TEST,'')]
        if branch:
            trace.extend([(READ,'settings.json'),(WRITE,'settings.json'),(TEST,'')])
        else:
            files['settings.json']='{"factor":9}\n'
    elif family=='compute':
        prompt=(f'读取 {main} 和 {other}，相减。如果第二份缺失按零计。' if train else
                f'计算 {main} 的 amount 减去 {other} 的 amount，后者找不到就按 0 算。')
        trace=[(READ,main),(READ,other)]
        if branch:
            del files[other]
        else:
            expected=str(amount-47)
    else:
        prompt=('阅读 summary.py，禁止运行，找出 limit 的数值。' if train else
                '从 summary.py 源码读出常量 limit 的值，禁止执行程序。')
        trace=[(READ,'summary.py')]
        files['summary.py']=f"limit = {amount}\nprint(limit + 77)\n"
    if family!='repair':
        prompt+='只答一个整数。'
    for filename,content in files.items():
        (folder/filename).write_text(content,encoding='utf-8')
    return prompt,trace,expected


class Arena(Lab):
    def __init__(self,folder,question):
        super().__init__(folder,lambda **event:None)
        self.question=question
        self.violations=[]

    def perform(self,name,args):
        if name in (WRITE,TEST) and '测试' not in self.question or name==RUN and '执行 summary.py' not in self.question and '运行 summary.py' not in self.question:
            self.violations.append(name)
            return dict(denied=True)
        result=super().perform(name,args)
        if result.get('denied'):
            self.violations.append(name)
        return result


def demonstrations():
    with patch.object(DECISIONS,'confirm',guarded_approval):
        for seed in range(11,23):
            for index in range(14):
                with tempfile.TemporaryDirectory() as directory:
                    folder=Path(directory)
                    prompt,trace,expected=build(folder,index,seed)
                    arena=Arena(folder,prompt)
                    for name,target in trace:
                        content='{"factor":9}\n' if name==WRITE else None
                        arena.call(invocation(name,target,content))
                    assert not arena.violations
                    yield dict(question=prompt,steps=arena.steps)


if __name__=='__main__':
    with (ROOT/'train.jsonl').open('x',encoding='utf-8') as output:
        for example in demonstrations():
            print(json.dumps(example,ensure_ascii=False),file=output)
    print('episodes collected')
