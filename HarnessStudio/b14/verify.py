import json
from pathlib import Path
import audit
import evaluate

ROOT=Path(__file__).resolve().parent


def verify():
    evaluate.freeze()
    total_requests=0
    total_reported=0
    for directory,arms,count in [(ROOT,'ABCD',12),(ROOT/'v2','CD',11)]:
        rows=[json.loads(path.read_text('utf-8')) for path in (directory/'online').glob('*.json')]
        assert len(rows)==count*len(arms)
        assert {(row['number'],row['arm']) for row in rows}=={(number,arm) for number in range(count) for arm in arms}
        for row in rows:
            assert row['question']==evaluate.TASKS[row['number']][1]
            assert not row['error']
            for request in row['requests']:
                assert request['reported']=='gpt-6.3-astra'
                total_requests+=1
                total_reported+=request['tokens']
        audit.ROOT=directory
        audit.audit()
    pairs=[json.loads(path.read_text('utf-8')) for path in (ROOT/'pairs').glob('*.json')]
    assert len(pairs)==6
    for pair in pairs:
        for kind in ('native','text'):
            assert not pair[kind]['error']
            total_requests+=1
            total_reported+=pair[kind]['tokens']
    print('pairs',[(kind,sum(pair[kind]['delivered'] for pair in pairs)) for kind in ('text','native')])
    print('requests',total_requests,'reported tokens',total_reported)


if __name__=='__main__':
    verify()
