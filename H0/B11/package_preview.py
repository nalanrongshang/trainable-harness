"""Build a self-contained local research preview from explicitly named files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = ['README.md','protocol.md','challenge.md','results.md','control.py','problems.py',
         'files.py','demo.py','demo.cmd','evaluate.py','fit.py','challenge.py','verify.py',
         'test_control.py','summary.json','extra_summary.json','package_preview.py']
FILES += [f'models/{seed}.json' for seed in range(65001,65005)]
FILES += [name+'.jsonl.gz' for name in ('large','small','disk','extra_large','extra_disk')]


def preview(destination):
    target = destination/'Harness-B11-preview.zip'
    temp = target.with_suffix('.partial')
    manifest = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT/name,name)
        archive.writestr('SHA256SUMS',''.join(f'{digest}  {name}\n' for name,digest in manifest.items()))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() or archive.namelist()!=FILES+['SHA256SUMS']:
                raise ValueError('Invalid archive')
            archive.extractall(path)
        def check():
            for name,digest in manifest.items():
                if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:
                    raise ValueError(name)
        check()
        for args in (['-m','unittest','-q','test_control'],['verify.py'],['demo.py']):
            subprocess.run([sys.executable,'-E','-S','-B',*args],cwd=folder,check=True)
        check()
        bundle, = path.glob('B11-*/verified.zip')
        with zipfile.ZipFile(bundle) as result:
            if json.loads(result.read('totals.json'))!={'A':1256,'B':2160}:
                raise ValueError('Unexpected output')
    temp.replace(target)
    print(target.name,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    preview(Path.cwd())
