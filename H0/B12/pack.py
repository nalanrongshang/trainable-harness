"""Write only explicit research artifacts and verify a clean rerun."""
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from software import FIXTURES
from tracker import ROOT

SOURCES = ['README.md','results.md','bounded.md','protocol.md','fit.py','guard.py','tracker.py',
           'sequence.py','software.py','test_tracker.py','probe.py','report.py','evaluate.py','pack.py']
RECORDS = ['software.json','guard.json','held.json','extra.json']
MODELS = [f'models/{base+index}.json' for base in (66000,67000) for index in range(1,5)]


def build(target):
    names = ['B11/'+name for name in FIXTURES]+['B12/'+name for name in SOURCES+RECORDS+MODELS]
    temp = target.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        checks = []
        for name in names:
            data = (ROOT.parent/name).read_bytes()
            archive.writestr(name,data)
            checks.append(hashlib.sha256(data).hexdigest()+'  '+name)
        archive.writestr('SHA256SUMS','\n'.join(checks)+'\n')
    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() or archive.namelist()!=names+['SHA256SUMS']:
                raise ValueError('Invalid entries')
            archive.extractall(directory)
        folder = Path(directory)/'B12'
        for args in (['-m','unittest','-q','test_tracker'],['evaluate.py'],['software.py'],['guard.py'],['report.py']):
            subprocess.run([sys.executable,'-E','-B',*args],cwd=folder,check=True,stdout=subprocess.DEVNULL)
        for name in RECORDS:
            if json.loads((folder/name).read_text())!=json.loads((ROOT/name).read_text()):
                raise ValueError(name)
        if (folder/'results.md').read_bytes()!=(ROOT/'results.md').read_bytes():
            raise ValueError('Table changed')
    temp.replace(target)
    print('Reproduced all four datasets',target.name,target.stat().st_size)


if __name__=='__main__':
    build(Path.cwd()/'Harness-B12-preview.zip')
