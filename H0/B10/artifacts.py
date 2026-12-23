"""Two-input build: independent inventory and price data, then a checked join and ZIP."""
import csv
import json
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from world import execute

LAYOUT = ([(1,2),(1,4),(1,2),(1,4),(6,8),(6,8),(8,16),(6,16)],16)
NAMES = ('stock.csv','prices.sqlite','stock.json','prices.json','join-python',
         'join-sqlite','pack-joined','join-and-pack')


def build(job, choose, outcomes, seed, number, *, inputs=None, destination=None):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        stock = {f'item-{index}':(seed+index*number)%43+1 for index in range(7)}
        prices = {key:(number+offset+1)*101 for offset,key in enumerate(reversed(stock))}
        if inputs is not None:
            stock, prices = inputs
            if not stock or stock.keys() != prices.keys() or any(
                    type(value) is not int or not 0 <= value < 2**31
                    for records in inputs for value in records.values()):
                raise ValueError('Invalid or mismatched input records')
        expected = {key:stock[key]*prices[key] for key in stock}
        source = root/'source.json'
        source.write_text(json.dumps([stock, prices]), encoding='utf8')
        output = root/'bundle.zip'
        combined = root/'joined.json'
        produced = {}

        def get_data(target):
            path = produced[target]
            if path.suffix == '.csv':
                with path.open(encoding='utf8', newline='') as stream:
                    return {key:int(value) for key, value in csv.reader(stream)}
            if path.suffix == '.sqlite':
                with closing(sqlite3.connect(path)) as database:
                    return dict(database.execute('SELECT id,amount FROM prices'))
            return json.loads(path.read_text(encoding='utf8'))

        def join(sql):
            left, right = get_data(2), get_data(4)
            if not sql:
                return {key:value*right[key] for key,value in left.items()}
            with closing(sqlite3.connect(':memory:')) as db:
                for table, records in [('stock',left),('prices',right)]:
                    db.execute(f'CREATE TABLE {table}(id TEXT PRIMARY KEY,amount INTEGER)')
                    db.executemany(f'INSERT INTO {table} VALUES (?,?)', records.items())
                return dict(db.execute('SELECT stock.id, stock.amount*prices.amount FROM stock JOIN prices USING(id)'))

        def invoke(index):
            if not outcomes[index]:
                return False
            if index < 4:
                records = json.loads(source.read_text(encoding='utf8'))[index%2]
                target = 2 if index%2 == 0 else 4
                path = root/NAMES[index]
                if index == 0:
                    with path.open('x', newline='', encoding='utf8') as stream:
                        csv.writer(stream).writerows(records.items())
                elif index == 1:
                    with closing(sqlite3.connect(path)) as db:
                        with db:
                            db.execute('CREATE TABLE prices(id TEXT PRIMARY KEY, amount INTEGER)')
                            db.executemany('INSERT INTO prices VALUES (?,?)', records.items())
                else:
                    path.write_text(json.dumps(records), encoding='utf8')
                produced[target] = path
                if get_data(target) != records:
                    raise ValueError('Invalid intermediate data')
            elif index < 6:
                combined.write_text(json.dumps(join(index == 5)), encoding='utf8')
                produced[8] = combined
                if get_data(8) != expected:
                    raise ValueError('Incorrect join')
            else:
                records = get_data(8) if index == 6 else join(True)
                with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as bundle:
                    bundle.writestr('totals.json', json.dumps(records))
            return True

        row = execute(job, choose, invoke)
        if row['success'] != output.exists():
            raise ValueError('Missing or unexpected artifact')
        if output.exists():
            with zipfile.ZipFile(output) as bundle:
                if bundle.namelist() != ['totals.json'] or json.loads(bundle.read('totals.json')) != expected:
                    raise ValueError('Invalid archive')
            if destination is not None:
                with Path(destination).open('xb') as stream:
                    stream.write(output.read_bytes())
        return row


def benchmark():
    from evaluate import CONDITIONS, methods, trial
    from policy import ROOT
    policies = methods()
    results = {}
    for name in ('fixed','prior','counts','oracle','60001','reset'):
        policy = policies[name]
        records = {}
        for condition in CONDITIONS:
            pairs = []
            for seed in range(1120100,1120104):
                disk = trial(seed,condition,policy,layout=LAYOUT,artifact=build)
                if disk != trial(seed,condition,policy,layout=LAYOUT):
                    raise RuntimeError('Trace mismatch')
                pairs.append(disk)
            records[condition] = pairs
        results[name] = records
        print(name, {key:sum(item[0]['passed'] for item in pairs) for key,pairs in records.items()}, flush=True)
    (ROOT/'artifacts.json').write_text(json.dumps(results,indent=2), encoding='utf8')


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    benchmark()
