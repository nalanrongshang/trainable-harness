import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parents[2]/'output'/'H0-5080-复验包-20261221.zip'


def build():
    files = {name: (ROOT/name).read_bytes() for name in [
        'objects.py','objects.md','slack.py','slack.md','paired_audit.py','artifacts.py',
        'symmetric.py','symmetric.md','README_5080.md','verify_bundle.py']}
    for name in ('device_check.py','controller.py'):
        files[name] = (ROOT.parent/'partner'/name).read_bytes()
    for folder,prefix in [('dev08','table'),('dev09','budget')]:
        for seed in range(2107,2113):
            name = f'{folder}/{prefix}{seed}.pt'
            files[name] = (ROOT/name).read_bytes()
    for name in ['dev09/summary.csv','dev09/contrast.json','dev10/results.json']:
        files['reference/'+name] = (ROOT/name).read_bytes()
    files['manifest.json'] = json.dumps({key:hashlib.sha256(value).hexdigest() for key,value in files.items()},
                                        indent=2).encode('utf8')
    data = io.BytesIO()
    with zipfile.ZipFile(data,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for key,value in files.items():
            archive.writestr(key,value)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        with zipfile.ZipFile(io.BytesIO(data.getvalue())) as archive:
            assert archive.testzip() is None
            archive.extractall(folder)
        subprocess.run([sys.executable,'verify_bundle.py'],cwd=folder,check=True)
        subprocess.run([sys.executable,'device_check.py','--device','cpu','--out','cpu_smoke'],cwd=folder,check=True)
    with OUTPUT.open('xb') as handle:
        handle.write(data.getvalue())
    print(OUTPUT,OUTPUT.stat().st_size,hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__=='__main__':
    build()
