"""Fail fast, accept only with fresh receipts from every required test."""
import json
import numpy as np

from sequence import closure
from tracker import ROOT,Session


def validate(order, suite, invoke):
    if not suite or len(set(suite))!=len(suite) or not set(order).issubset(suite):
        raise ValueError('Invalid suite or priority set')
    checked = []
    for test in dict.fromkeys([*order,*suite]):
        result = invoke(test)
        checked.append(test)
        if result is not True:
            return False,checked
    return True,checked


def compare(report):
    tests = sorted(report['clean']['tests'])
    summary = {}
    for variant in ('observed','partial'):
        summary[variant] = {}
        nodes = report[variant]['nodes']
        graph = np.zeros((len(nodes),len(nodes)),np.float32)
        for pair in report['clean']['edges']:
            if pair not in report[variant]['removed']:
                graph[nodes.index(pair[0]),nodes.index(pair[1])] = 1.
        reach = closure(graph)
        for mode in ('alphabetic','exact','66001','67001'):
            rows = []
            session = Session(graph,int(mode)) if mode.isdigit() else None
            valid = np.zeros(len(nodes),bool)
            def observe(test,passed):
                position = nodes.index(test)
                valid[position] = passed
                if session:
                    session.observe(position,'pass' if passed else 'fail')
            for test in tests:
                observe(test,report['clean']['tests'][test])
            for version in report['versions']:
                node = nodes.index(version['node'])
                if session:
                    valid[:] = session.observe(node,'edit')>=.5
                elif mode=='exact':
                    valid[reach[:,node]] = False
                selected = [] if mode=='alphabetic' else [test for test in tests if not valid[nodes.index(test)]]
                def invoke(test):
                    outcome = version['tests'][test]
                    observe(test,outcome)
                    return outcome
                passed,checked = validate(selected,tests,invoke)
                if passed!=all(version['tests'].values()):
                    raise RuntimeError('False decision')
                rows.append(dict(passed=passed,checked=checked))
            summary[variant][mode] = dict(calls=sum(len(row['checked']) for row in rows),
                                         blocked=sum(not row['passed'] for row in rows),rows=rows)
    return summary


if __name__=='__main__':
    data = compare(json.loads((ROOT/'software.json').read_text()))
    for key,entries in data.items():
        print(key,[(mode,item['calls'],item['blocked']) for mode,item in entries.items()])
    (ROOT/'guard.json').write_text(json.dumps(data,indent=2))
