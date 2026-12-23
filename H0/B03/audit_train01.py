import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import zipfile
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT/'checks'/'b03release'
sys.path.insert(0,str(RELEASE))
from partner.common import encode_action
from partner.fixtures.cases import get_zip_main_cases, get_zip_fault_prefix
from partner.fixtures.cases import get_sqlite_main_cases, get_sqlite_fault_prefix
from partner.zip_adapter import ZipEnv
from partner.sqlite_adapter import SqliteEnv
from partner.grader import grade_zip, grade_sqlite

MODES = ('prefix','gru','latest')
LENGTHS = ('8','32','48','60','paired48')
SEEDS = range(53001,53007)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(folder, spec, record):
    adapter, grader, case, prefix = spec
    env = adapter(folder/'tool')
    env.reset(case)
    events = record['events']
    assert 0 < len(events) <= case.budget and record['costs']==len(events)
    assert record['post_prefix']==len(events)-len(prefix)
    actions = []
    for index,event in enumerate(events):
        pair = event['operation'],event['target']
        if index<len(prefix):
            assert pair==prefix[index]
        action = encode_action(*pair)
        assert env.step_action(action)==event
        actions.append(action)
        if event['done']:
            assert index==len(events)-1
    info = env.get_artifact_info()
    path = info.get('submitted_zip') or info.get('submitted_db')
    result = grader(Path(info['initial_snapshot_dir']),Path(path) if path else None)
    assert result['passed']==record['passed'] and result['reasons']==record['reasons']
    assert record['timeout']==(actions[-1]!=8)
    assert not record['timeout'] or len(events)==case.budget
    return ','.join(map(str,actions[len(prefix):]))


def fixtures(folder):
    specs = {}
    native = Counter()
    for adapter,grader,cases,prefix in (
        (ZipEnv,grade_zip,get_zip_main_cases(),get_zip_fault_prefix()),
        (SqliteEnv,grade_sqlite,get_sqlite_main_cases(),get_sqlite_fault_prefix())):
        for case,kind,_ in cases:
            for start in (['free','fault'] if kind=='fault' else ['free']):
                forced = prefix if start=='fault' else []
                specs[case.case_id,start] = adapter,grader,case,forced
                env = adapter(folder/'native')
                env.reset(case)
                for operation,target in forced:
                    env.step(operation,target)
                if adapter==ZipEnv:
                    artifact,cost = env.native_full_rebuild_and_submit()
                else:
                    artifact,cost = env.native_idempotent_batch_and_submit()
                assert cost+len(forced)<=case.budget
                native[start] += int(grader(Path(env.initial_snapshot_dir),artifact)['passed'])
                native[start+'_cost'] += cost
    return specs,native


def audit(path):
    assert __debug__
    manifest = RELEASE/'manifest.json'
    for name,checksum in json.loads(manifest.read_text()).items():
        assert digest(RELEASE/name)==checksum
    output = dict(sha256=digest(path),modes={},replayed=0)
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as directory:
        assert archive.testzip() is None and len(archive.namelist())==21
        def load(name):
            return json.loads(archive.read(name+'.json'))
        config = load('config')
        assert config['manifest']==digest(manifest) and not config['smoke']
        output['config'] = config
        checks = load('checks')
        assert checks['prefix']['all_passed'] and max(checks['resume'].values())<=1e-6
        summary = load('summary')
        index = {(row['mode'],row['seed']):row for row in summary}
        assert len(index)==len(summary)==18
        folder = Path(directory)
        specs,native = fixtures(folder)
        output['native'] = native
        for mode in MODES:
            synthetic = {key:Counter() for key in LENGTHS}
            cases = {key:Counter() for key in ('zip_free','zip_fault','sqlite_free','sqlite_fault')}
            actions = {}
            pools = []
            peak = 0
            for seed in SEEDS:
                row = load(f'{seed}-{mode}')
                ref = index[mode,seed]
                assert row['config']==config and row['mode']==mode and row['seed']==seed
                assert [point['step'] for point in row['log']]==list(range(250,4001,250))
                assert all(math.isfinite(point['loss']) for point in row['log'])
                assert math.isclose(sum(point['seconds'] for point in row['log']),ref['seconds'])
                peak = max(peak,max(point['peak_bytes'] for point in row['log']))
                for key in LENGTHS:
                    for method,data in row['synthetic'][key].items():
                        results = data['outcomes']
                        assert len(results)==data['total']==1024 and set(results)<={0,1}
                        assert sum(results)==data['passed']==1024-data['wrong_submit']-data['timeout']
                        if method==mode:
                            assert data['passed']==ref['tasks'][key]
                            synthetic[key].update({field:data[field] for field in
                                                   ('total','passed','cost','timeout','wrong_submit')})
                            if key=='paired48':
                                pairs = [left+right for left,right in zip(results[::2],results[1::2])]
                                synthetic[key].update({'both':pairs.count(2),'one':pairs.count(1),'neither':pairs.count(0)})
                        else:
                            assert data['passed']==(0 if method=='fixed' and key=='paired48' else 1024)
                assert len(row['real'])==12
                assert {(item['case'],item['start']) for item in row['real']}==set(specs)
                totals = Counter()
                for item in row['real']:
                    name,start = item['case'],item['start']
                    suffix = replay(folder,specs[name,start],item)
                    output['replayed'] += 1
                    table = cases[name.split('_')[0]+'_'+start]
                    table.update(dict(total=1,passed=int(item['passed']),cost=item['post_prefix'],
                                      timeout=int(item['timeout']),wrong_submit=int(not item['passed'] and not item['timeout'])))
                    actions.setdefault(name+'_'+start,Counter())[suffix] += 1
                    totals[start] += int(item['passed'])
                assert dict(totals)==ref['real']
                pools.append(ref)
            output['modes'][mode] = dict(synthetic=synthetic,tools=cases,actions=actions,pools=pools,
                                         peak_bytes=peak,params=row['params'],seconds=sum(pool['seconds'] for pool in pools))
    return output


if __name__=='__main__':
    report = audit(Path(sys.argv[1]))
    (ROOT/'checks'/'B03-train01-audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report['replayed'],report['native'])
    for mode,stats in report['modes'].items():
        print(mode,stats['params'],stats['seconds'],stats['peak_bytes'])
        for key,values in {**stats['synthetic'],**stats['tools']}.items():
            print(key,dict(values))
        print({key:dict(value) for key,value in stats['actions'].items() if key.endswith('_fault')})
