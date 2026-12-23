import concurrent.futures
import json
import hashlib
from unittest.mock import patch
import transfer
import trial
from world import ROOT


def build(folder,index,seed):
    question,trace,answer=transfer.build(folder,index,seed)
    (folder/'test_config.py').write_text('',encoding='utf-8')
    return question,trace,answer


def test(pair):
    with patch.multiple(trial,ROOT=ROOT/'corrected',NAMES=transfer.FAMILIES,
                        Controller=transfer.StrongRule,grade=transfer.grade,build=build):
        return trial.test(pair)


def fingerprint():
    return {**transfer.fingerprint(),'repair_fixture.py':hashlib.sha256((ROOT/'repair_fixture.py').read_bytes()).hexdigest()}


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    assert transfer.fingerprint()==json.loads((ROOT/'transfer/manifest.json').read_text())
    (ROOT/'corrected/results').mkdir(parents=True,exist_ok=True)
    lock=ROOT/'corrected/manifest.json'
    if not lock.exists():
        lock.write_text(json.dumps(fingerprint(),indent=2),'utf-8')
    assert fingerprint()==json.loads(lock.read_text())
    order=[(index,trial.ARMS[(index+offset)%3]) for offset in range(3) for index in (2,3)]
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        for outcome in pool.map(test,order):
            print(outcome,flush=True)
