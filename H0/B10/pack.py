"""Build a bounded standard-library demo and verify outside the source tree."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = ['使用说明.md','world.py','artifacts.py','routes.py','gate.py','demo.py','demo.cmd','test_b10.py',
         'rankers/62001.json','rankers/63001.json','rankers/64001.json']


def check():
    path = ROOT/'B10-local.zip'
    temp = path.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as output:
        for name in FILES:
            output.write(ROOT/name,name)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() or archive.namelist()!=FILES:
                raise ValueError('Damaged archive')
            archive.extractall(folder)

        def run(*args):
            subprocess.run([sys.executable,'-E','-S','-B',*args],cwd=folder,check=True)

        run('-m','unittest','-q','test_b10')
        run('demo.py')
        (root/'stock.json').write_text('{"A":7,"B":8}',encoding='utf8')
        (root/'prices.json').write_text('{"B":130,"A":250}',encoding='utf8')
        run('demo.py','--stock','stock.json','--prices','prices.json','--out','custom')
        for base, expected in [(root,{'A':500,'B':650}),(root/'custom',{'A':1750,'B':1040})]:
            result, = base.glob('B10-*/bundle.zip')
            with zipfile.ZipFile(result) as bundle:
                if json.loads(bundle.read('totals.json')) != expected:
                    raise ValueError('Unexpected demo totals')
    temp.replace(path)
    print('OK',path.name,path.stat().st_size)


if __name__ == '__main__':
    check()
