"""Run mutations in separate directories. Reveal only selected receipts to each tracker."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from sequence import closure
from tracker import ROOT,Session

BASE = ROOT.parent/'B11'
FIXTURES = ['control.py','problems.py','files.py','test_control.py','models/65001.json']
CHANGES = [
    ('control.Task.options.<locals>.visit','if price > left:', 'if price >= left:'),
    ('control.Task.advance','tool.needs & ~state.ready or state.ready','False or state.ready'),
    ('control.Task.advance','result is None else state.pending','False else state.pending'),
    ('control.Task.advance','state.left-price)', 'state.left-price-1)'),
    ('control.Task.planner.<locals>.solve','expected += prob*','expected += 0.9*prob*'),
    ('control.score','return values[0]', 'return values[0]+0.1'),
    ('control.features','return values','return values[:-1]'),
    ('control.execute','checking = bool(state.pending >> index & 1)','checking = False'),
    ('files.run_files.<locals>.invoke',"archive.writestr('totals.json'", "archive.writestr('amounts.json'"),
    ('files.run_files','if output is not None:', 'if False:'),
    ('problems.graph','size = 7 if large else rng.randint(4,5)','size = 7 if large else 4'),
    ('problems.problem','prior = rng.uniform(.45,.98)','prior = .75'),
    ('problems.receipt','success if checking or not lost else None','success if checking else None'),
    ('control.Task.__init__','budget<=0:', 'budget<=4:'),
]


def collect(change=None,trace=False):
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder/'models').mkdir()
        for name in FIXTURES:
            shutil.copyfile(BASE/name,folder/name)
        shutil.copyfile(ROOT/'probe.py',folder/'probe.py')
        if change:
            node,before,after = change
            source = folder/(node.split('.')[0]+'.py')
            text = source.read_text(encoding='utf8')
            if node=='control.features':
                before,after = before+'\n',after+'\n'
            if text.count(before)!=1:
                raise ValueError(change)
            source.write_text(text.replace(before,after),encoding='utf8')
        command = [sys.executable,'-E','-S','-B','probe.py']
        if trace:
            command.append('--trace')
        result = subprocess.run(command,cwd=folder,capture_output=True,text=True,timeout=30,check=True)
        return json.loads(result.stdout)


def replay(clean,versions,hidden=False):
    tests = sorted(clean['tests'])
    nodes = sorted(set(tests+[item for pair in clean['edges'] for item in pair]+[change[0] for change in CHANGES]))
    graph = np.zeros((len(nodes),len(nodes)),np.float32)
    removed = []
    for index,(caller,callee) in enumerate(clean['edges']):
        if hidden and index%4==0:
            removed.append((caller,callee))
        else:
            graph[nodes.index(caller),nodes.index(callee)] = 1.
    reach = closure(graph)
    results = {}
    for mode in ('full','one','exact','66001','67001'):
        session = Session(graph,int(mode)) if mode.isdigit() else None
        valid = np.zeros(len(nodes),bool)
        for test in tests:
            if session:
                session.observe(nodes.index(test),'pass')
            valid[nodes.index(test)] = True
        records = []
        for version in versions:
            changed = nodes.index(version['node'])
            if session:
                valid = session.observe(changed,'edit')>=.5
            elif mode=='full':
                valid[:] = False
            else:
                affected = graph[:,changed] if mode=='one' else reach[:,changed]
                valid[affected.astype(bool)] = False
            selected = [test for test in tests if not valid[nodes.index(test)]]
            observed = {}
            for test in selected:
                passed = version['tests'][test]
                observed[test] = passed
                valid[nodes.index(test)] = passed
                if session:
                    session.observe(nodes.index(test),'pass' if passed else 'fail')
            failed = [test for test in tests if not version['tests'][test]]
            missed = [test for test in failed if test not in selected]
            records.append(dict(selected=selected,missed=missed,false_release=bool(failed) and all(observed.values())))
        results[mode] = dict(runs=sum(len(row['selected']) for row in records),
            missed=sum(len(row['missed']) for row in records),
            unsafe=sum(row['false_release'] for row in records),records=records)
    return dict(nodes=nodes,removed=removed,results=results)


def main():
    clean = collect(trace=True)
    if len(clean['tests'])!=7 or not all(clean['tests'].values()):
        raise RuntimeError('Unexpected baseline')
    versions = []
    for change in CHANGES:
        for restore in (False,True):
            actual = collect(None if restore else change)['tests']
            if restore and actual!=clean['tests']:
                raise RuntimeError('Baseline drift')
            versions.append(dict(node=change[0],restore=restore,tests=actual))
    report = dict(clean=clean,versions=versions)
    print('edges',len(clean['edges']),'failed versions',sum(not all(row['tests'].values()) for row in versions),
          'failed checks',sum(not value for row in versions for value in row['tests'].values()))
    for label in ('observed','partial'):
        report[label] = replay(clean,versions,label=='partial')
        for mode,item in report[label]['results'].items():
            print(label,mode,item['runs'],item['missed'],item['unsafe'])
    (ROOT/'software.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
