"""Run the frozen H0 tools and independent artifact graders on temporary copies."""
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from policy import CostPolicy, Policy, root

sys.path.insert(0, str(root.parent / 'B04'))
from local_backend import tasks, source
from partner.common import FaultRule, encode_action


class Rule:
    def __init__(self):
        self.state = {}

    def action(self, key):
        return self.state.get(key, 'inspect')

    def observe(self, key, event):
        if event in ('match', 'committed'):
            self.state[key] = 'ready'
        elif event == 'absent':
            self.state[key] = 'apply'
        elif event == 'write_unknown' and self.action(key) != 'ready':
            self.state[key] = 'inspect'


class Latest(Policy):
    def observe(self, key, event):
        self.forget(key)
        super().observe(key, event)


def run(folder, adapter, grader, case, prefix, controller, allow_refresh):
    env = adapter(folder)
    env.reset(case)
    trace = []
    for step in range(case.budget):
        if step < len(prefix):
            operation, slot = prefix[step]
        else:
            actions = [controller.action(key) for key in (0, 1)]
            pending = [key for key in (0, 1) if actions[key] != 'ready']
            if not pending:
                operation, slot = 'submit', None
            elif isinstance(controller, CostPolicy):
                slot = actions.index('inspect') if 'inspect' in actions else pending[0]
                operation = controller.decide(slot, case.budget-step-len(pending),
                                              allow_refresh=allow_refresh)
                if operation in ('defer', 'ready'):
                    break
            elif 'inspect' in actions:
                slot = actions.index('inspect')
                operation = 'refresh' if allow_refresh and case.budget-step <= 1+len(pending) else 'inspect'
            else:
                operation, slot = 'apply', pending[0]
        event = env.step_action(encode_action(operation, slot))
        receipt = event['receipt']
        trace.append([operation, slot, receipt])
        if event['done'] or operation == 'submit':
            break
        if operation == 'inspect':
            token = {'match': 'match', 'mismatch': 'absent'}.get(receipt, 'read_unknown')
        else:
            token = 'committed' if receipt == 'accepted' else 'write_unknown'
        controller.observe(slot, token)
    info = env.get_artifact_info()
    path = info.get('submitted_zip') or info.get('submitted_db')
    grade = grader(Path(info['initial_snapshot_dir']), Path(path) if path else None)
    suffix = trace[len(prefix):]
    return dict(case=case.case_id, prefix=len(prefix), passed=grade['passed'], reasons=grade['reasons'],
                trace=trace, writes=sum(item[0] in ('apply', 'refresh') for item in suffix),
                refresh=sum(item[0]=='refresh' for item in suffix), steps=len(suffix))


def benchmark(folder, make, refresh):
    rows = []
    for adapter, grader, cases, prefix in (
            (tasks.ZipEnv, tasks.grade_zip, tasks.get_zip_main_cases(), tasks.get_zip_fault_prefix()),
            (tasks.SqliteEnv, tasks.grade_sqlite, tasks.get_sqlite_main_cases(), tasks.get_sqlite_fault_prefix())):
        for case, kind, _ in cases:
            for forced in ([[], prefix] if kind == 'fault' else [[]]):
                rows.append(run(folder / str(len(rows)), adapter, grader, case, forced, make(), refresh))
    return rows


def probe(folder, make, delay):
    rows = []
    for slot in (0, 1):
        for order in (0, 1):
            prefix = [('inspect', order), ('inspect', 1-order), ('apply', slot)] + [('inspect', 1-slot)]*delay
            for committed in (False, True):
                mode = 'applied_unconfirmed' if committed else 'not_applied_unconfirmed'
                case = replace(tasks.get_sqlite_main_cases()[slot][0], budget=6+delay,
                               faults=[FaultRule(2, 'apply', slot, mode)])
                row = run(folder / str(len(rows)), tasks.SqliteEnv, tasks.grade_sqlite, case, prefix, make(), False)
                row['clean'] = row['passed'] and row['writes'] == int(not committed)
                rows.append(row)
            left, right = rows[-2]['trace'], rows[-1]['trace']
            assert left[:len(prefix)] == right[:len(prefix)]
            assert left[len(prefix)][:2] == right[len(prefix)][:2]
    return rows


def summarize(rows):
    return dict(passed=sum(row['passed'] for row in rows), total=len(rows),
                duplicates=sum(any(reason.startswith('duplicate_row') for reason in row['reasons'])
                               for row in rows),
                steps=sum(row['steps'] for row in rows), refresh=sum(row['refresh'] for row in rows),
                clean=sum(row['clean'] for row in rows) if 'clean' in rows[0] else None)


def main():
    output = {}
    with tempfile.TemporaryDirectory() as temp:
        seeds = [str(seed) for seed in range(55001, 55005)]
        for name in ['rule', 'latest', *seeds, *['cost'+seed for seed in seeds]]:
            if name == 'rule':
                make = Rule
            elif name == 'latest':
                make = Latest
            elif name.startswith('cost'):
                def make(seed=int(name[4:])):
                    return CostPolicy(seed)
            else:
                def make(seed=name):
                    return Policy(root/'run01'/f'{seed}.json')
            folder = Path(temp)/name
            rows = dict(plain=benchmark(folder/'plain', make, False),
                        assisted=benchmark(folder/'assisted', make, True))
            for delay in (0, 48):
                rows[str(delay)] = probe(folder/str(delay), make, delay)
            summary = {key: summarize(value) for key, value in rows.items()}
            output[name] = dict(summary=summary, traces=rows)
            print(name, summary, flush=True)
    (root/'tools.json').write_text(json.dumps(dict(source=source, results=output), indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
