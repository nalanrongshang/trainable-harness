"""Create a standard-library executable and a reproducible source snapshot."""
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from harness import ROOT

FILES = ['README.md','protocol.md','challenge.md','cost.md','harness.py','bundle.py','cases.py',
         'learn.py','evaluate.py','challenge.py','cost.py','software.py','test_harness.py','entry.py',
         'demo.py','demo.cmd','report.py','release.py','results.md','trials.jsonl.gz','extra_trials.jsonl.gz',
         'summary.json','extra_summary.json','cost.json','software.json']
FILES += [f'models/{seed+offset}.json' for seed in (68000,69000) for offset in (1,2,3,4)]


def package(destination):
    runner = destination/'Harness-B13.pyz'
    research = destination/'Harness-B13-preview.zip'
    portable = runner.with_suffix('.tmp')
    source = research.with_suffix('.partial')
    with zipfile.ZipFile(portable,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT/'entry.py','__main__.py')
        for name in ('harness.py','bundle.py','demo.py','models/68001.json','models/69001.json'):
            archive.write(ROOT/name,name)
    hashes = {}
    with zipfile.ZipFile(source,'w',zipfile.ZIP_DEFLATED) as archive:
        names = ['B13/'+name for name in FILES]+['B11/control.py','B11/problems.py']
        for name in names:
            data = (ROOT.parent/name).read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(name,data)
        archive.writestr('SHA256SUMS',''.join(f'{digest}  {name}\n' for name,digest in hashes.items()))
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        with zipfile.ZipFile(source) as archive:
            if archive.testzip() or archive.namelist()!=names+['SHA256SUMS']:
                raise ValueError('Archive verification failed')
            archive.extractall(folder)
        for name,digest in hashes.items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(name)
        app = folder/runner.name
        app.write_bytes(portable.read_bytes())
        subprocess.run([sys.executable,'-I','-S',str(app)],cwd=folder,check=True)
        example, = folder.glob('Harness-*/trace.json')
        subprocess.run([sys.executable,'-I','-S',str(app),'quantity.py','calculation.py','entry.py',
                        '--out','again.pyz','--mode','69001'],cwd=example.parent,check=True,stdout=subprocess.DEVNULL)
        result = subprocess.check_output([sys.executable,'-I','-S','again.pyz'],cwd=example.parent,text=True)
        if result.strip()!='1260':
            raise ValueError('Portable CLI failed')
        work = folder/'B13'
        for args in (['-m','unittest','-q','test_harness'],['evaluate.py'],['challenge.py'],
                     ['cost.py'],['software.py'],['report.py']):
            subprocess.run([sys.executable,'-E','-S','-B',*args],cwd=work,check=True,stdout=subprocess.DEVNULL)
            print('Verified',args[-1],flush=True)
        for name in ('summary.json','extra_summary.json','cost.json','software.json'):
            if json.loads((work/name).read_text())!=json.loads((ROOT/name).read_text()):
                raise ValueError(name)
        if (work/'results.md').read_bytes()!=(ROOT/'results.md').read_bytes():
            raise ValueError('Report differed')
    portable.replace(runner)
    source.replace(research)
    print('Verified both releases',flush=True)


if __name__=='__main__':
    package(Path.cwd())
