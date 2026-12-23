"""Execute isolated writes. Only a verified candidate may become a dependency."""
import csv
import json
import tempfile
import zipfile
from pathlib import Path

from control import execute
from problems import FILES, receipt


def read(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as archive:
            if archive.namelist()!=['totals.json']:
                raise ValueError('Unexpected bundle')
            return json.loads(archive.read('totals.json'))
    if path.suffix=='.csv':
        with path.open(encoding='utf8',newline='') as stream:
            return {key:int(value) for key,value in csv.reader(stream)}
    return json.loads(path.read_text(encoding='utf8'))


def run_files(task, hidden, mode, seed, output=None):
    if ([(tool.needs,tool.output) for tool in task.tools],task.goal)!=FILES:
        raise ValueError('Unknown layout')
    stock = {'A':seed%97+1,'B':8}
    prices = {'B':270,'A':150+seed%13}
    expected = {2:stock,4:prices,8:{key:stock[key]*prices[key] for key in stock}}
    expected[16] = expected[8]
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder)/(str(index)+suffix) for index,suffix in enumerate(
            ('.csv','.csv','.json','.json','.csv','.json','.zip','.zip'))]
        visible = {}

        def join():
            left,right = read(visible[2]),read(visible[4])
            return {key:value*right[key] for key,value in left.items()}

        def invoke(index,checking):
            target = task.tools[index].output
            path = paths[index]
            if not checking:
                if hidden[index][0]:
                    if target in (2,4):
                        records = stock if target==2 else prices
                    else:
                        records = read(visible[8]) if index==6 else join()
                    if path.suffix=='.zip':
                        with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as archive:
                            archive.writestr('totals.json',json.dumps(records))
                    elif path.suffix=='.csv':
                        with path.open('x',encoding='utf8',newline='') as stream:
                            csv.writer(stream).writerows(records.items())
                    else:
                        with path.open('x',encoding='utf8') as stream:
                            json.dump(records,stream)
                if hidden[index][1]:
                    return None
            if not path.exists():
                return False
            if read(path)!=expected[target]:
                raise ValueError('Corrupt candidate')
            visible[target] = path
            return True

        row = execute(task,invoke,mode)
        if row['success'] != (16 in visible):
            raise ValueError('Verification mismatch')
        if row['success']:
            bundle = visible[16]
            if read(bundle)!=expected[16]:
                raise ValueError('Archive contents mismatch')
            if output is not None:
                with Path(output).open('xb') as stream:
                    stream.write(bundle.read_bytes())
        return row
