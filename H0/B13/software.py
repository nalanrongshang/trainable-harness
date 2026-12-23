"""Exercise real source files via isolated packaging and independent verification."""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from bundle import build
from demo import EXAMPLE
from harness import ROOT

METHODS = ('direct','threshold','probe','conservative','68001','69001')


def fixtures():
    base = ROOT.parent/'B11'
    return [
        ('linear',EXAMPLE,['calculation.py','quantity.py'],'1260'),
        ('join',{'unused.py':'raise AssertionError()\n','left.py':'value = 6\n',
                 'right.py':'value = 7\n','entry.py':'import left, right\nprint(left.value * right.value)\n'},
         ['left.py','right.py'],'42'),
        ('project',{'control.py':(base/'control.py').read_text(encoding='utf8'),
                    'problems.py':(base/'problems.py').read_text(encoding='utf8'),
                    'entry.py':"from problems import problem\nprint(len(problem(33,'normal','large')[0].tools))\n"},
         ['control.py','problems.py'],'11'),
        ('independent',{'unused.py':'raise AssertionError()\n','start.py':'print(2026)\n'},[],'2026')]


def exercise():
    records = []
    for name,sources,expected,value in fixtures():
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for filename,source in sources.items():
                path = root/filename
                path.write_text(source,encoding='utf8')
                paths.append(path)
            for mode in METHODS:
                for budget in (None,10,12):
                    output = root/f'{mode}-{budget}.pyz'
                    row = build(paths,output,budget,mode)
                    if row['success']!=output.exists():
                        raise ValueError('Unverified delivery')
                    if row['success']:
                        with zipfile.ZipFile(output) as archive:
                            if sorted(archive.namelist())!=sorted(expected+['__main__.py']):
                                raise ValueError((name,mode,'wrong dependency closure'))
                        child = subprocess.run([sys.executable,'-I','-S','-B',str(output)],
                                               capture_output=True,text=True,check=True,timeout=15,cwd=root)
                        if child.stdout.strip()!=value:
                            raise ValueError('Application output')
                    records.append(dict(project=name,mode=mode,budget=budget,**row))
    return records


if __name__=='__main__':
    records = exercise()
    (ROOT/'software.json').write_text(json.dumps(records,indent=2))
    for mode in METHODS:
        print(mode,[sum(row['success'] for row in records if row['mode']==mode and row['budget']==budget)
                    for budget in (None,10,12)])
