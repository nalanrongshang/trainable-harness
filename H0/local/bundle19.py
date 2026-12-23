import hashlib
import json
from pathlib import Path
import zipfile
from repair18 import ROOT, digest

sources = ('launch19.py','artifacts.py','repair18.py','assess18.py','schedule19.py','assess19.py',
           'audit19.py','dev18_plan.md','dev19_plan.md','README19.md')
reference = {}
for stage,method in [('dev18','rank4'),('dev19','learned')]:
    results = json.loads((ROOT/stage/'results.json').read_text())
    for kind,row in results['held'].items():
        reference[stage+'_'+kind] = dict(rate=row['methods'][method]['rate'],best=row['best'])
pools = json.loads((ROOT/'dev18/training.json').read_text())['pools']
reference['fingerprints'] = {key:value['data'] for key,value in pools.items()}
content = {name:(ROOT/name).read_bytes() for name in sources}
content['reference.json'] = json.dumps(reference,indent=2).encode()
content['manifest.json'] = json.dumps({name:hashlib.sha256(value).hexdigest()
                                       for name,value in content.items()},indent=2).encode()
path = ROOT.parents[2]/'output'/'H0-dev19-5080-recheck.zip'
with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as archive:
    for name,value in content.items():
        archive.writestr(name,value)
path.with_suffix('.zip.sha256').write_text(digest(path)+'  '+path.name+'\n')
print(path,digest(path))
with zipfile.ZipFile(path) as archive:
    clean = ROOT/'recheck19_cpu'
    clean.mkdir(exist_ok=False)
    archive.extractall(clean)
