"""Demonstrate missing receipts on an isolated two-input workflow."""
import json
import tempfile
from pathlib import Path

from control import Task, Tool
from files import run_files
from problems import FILES


def demo():
    task = Task([Tool(needs,output,1,1,.85,.30) for needs,output in FILES[0]],16,10)
    hidden = [(index!=0,True) for index in range(len(task.tools))]
    folder = Path(tempfile.mkdtemp(dir=Path.cwd(),prefix='B11-'))
    row = run_files(task,hidden,'65001',7,folder/'verified.zip')
    (folder/'trace.json').write_text(json.dumps(row,indent=2),encoding='utf8')
    for index,check,result,left in row['events']:
        print('CHECK' if check else 'CALL',index,'unknown' if result is None else result,'remaining',left)
    if not row['success']:
        raise ValueError('Delivery failed')
    print('Verified output:',folder/'verified.zip')


if __name__=='__main__':
    demo()
