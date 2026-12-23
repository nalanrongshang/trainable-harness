"""Only the fixed sources below are run as part of the demonstration."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from bundle import build

EXAMPLE = {'unused.py':'def unused(): return 50\n',
           'quantity.py':'def units(): return 7\n',
           'calculation.py':'from quantity import units\ndef total(): return units()*180\n',
           'entry.py':'from calculation import total\nprint(total())\n'}


def inputs(folder):
    paths = []
    for name,source in EXAMPLE.items():
        path = folder/name
        with path.open('x',encoding='utf8') as stream:
            stream.write(source)
        paths.append(path)
    return paths


def check(target):
    reply = subprocess.run([sys.executable,'-E','-S','-B',str(target)],cwd=target.parent,
                           capture_output=True,text=True,timeout=10,check=True)
    if reply.stdout.strip()!='1260':
        raise ValueError('Unexpected app result')


def demo():
    folder = Path(tempfile.mkdtemp(prefix='Harness-',dir=Path.cwd()))
    paths = inputs(folder)
    target = folder/'verified.pyz'
    result = build(paths,target)
    if not result['success'] or 'unused.py' in result['members']:
        raise ValueError('Failed to discover the local closure')
    check(target)
    (folder/'trace.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for event in result['events']:
        print(*event)
    print('Verified application:',target)
    print('Result: 1260')


if __name__=='__main__':
    demo()
