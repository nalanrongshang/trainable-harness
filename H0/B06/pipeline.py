"""Recover interrupted file, ledger and ZIP creation in a temporary task folder."""
import io
import json
import os
import random
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from recover import Controller, recover, ROOT


def file_ops(path, contents):
    def inspect():
        try:
            return 'match' if path.read_bytes() == contents else 'conflict'
        except FileNotFoundError:
            return 'absent'

    def create():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(contents)
            staging = Path(stream.name)
        try:
            os.link(staging, path)
            return 'created'
        except FileExistsError:
            return 'existing' if inspect() == 'match' else 'conflict'
        finally:
            staging.unlink()
    return inspect, create


def db_ops(connection, key, contents):
    def inspect():
        row = connection.execute('SELECT value FROM jobs WHERE id=?', (key,)).fetchone()
        if row is None:
            return 'absent'
        return 'match' if row[0] == contents else 'conflict'

    def create():
        with connection:
            result = connection.execute('INSERT INTO jobs VALUES (?, ?) ON CONFLICT(id) DO NOTHING',
                                        (key, contents))
        if result.rowcount == 1:
            return 'created'
        return 'existing' if inspect() == 'match' else 'conflict'
    return inspect, create


class Baseline:
    def __init__(self, method):
        self.method = method
        self.state = {}

    def predict(self, tool):
        if self.method in ('inspect', 'fixed', 'replay'):
            return {'inspect': 1., 'fixed': .5, 'replay': 0.}[self.method]
        value = self.state.get(tool, .5)
        return .1+.8*value if self.method == 'hmm' else value

    def observe(self, tool, present):
        prior = self.state.get(tool, .5)
        if self.method == 'hmm':
            like = .9 if present else .1
            self.state[tool] = .08+.84*prior*like/(prior*like+(1-prior)*(1-like))
        else:
            self.state[tool] = .5*prior+.5*present


def trial(controller, folder, seed=914002, count=48):
    generator = random.Random(seed)
    path = folder/'jobs.sqlite'
    traces = []
    expected = {}
    with closing(sqlite3.connect(path)) as connection:
        connection.execute('CREATE TABLE jobs(id INTEGER PRIMARY KEY, value BLOB)')
        for index in range(count):
            value = json.dumps({'job': index, 'run': seed}).encode()
            expected[index] = value
            source = folder/f'{index}.json'
            archive = folder/f'{index}.zip'
            for tool, high in [('file', (index//12)%2), ('sqlite', index%2), ('zip', (index//8+1)%2)]:
                if tool == 'file':
                    operations = file_ops(source, value)
                elif tool == 'sqlite':
                    operations = db_ops(connection, index, source.read_bytes())
                else:
                    row = connection.execute('SELECT value FROM jobs WHERE id=?', (index,)).fetchone()
                    payload = io.BytesIO()
                    with zipfile.ZipFile(payload, 'w') as bundle:
                        bundle.writestr(zipfile.ZipInfo(source.name), row[0])
                    operations = file_ops(archive, payload.getvalue())
                inspect, create = operations
                committed = generator.random() < (.9 if high else .1)
                if committed and create() != 'created':
                    raise RuntimeError('Unexpected pre-existing artifact')
                read_cost = generator.randint(1, 3)
                result = recover(controller, tool, inspect, create, read_cost=read_cost,
                                 write_cost=4, replay_safe=True)
                traces.append(dict(index=index, tool=tool, applied=committed, read=read_cost, **result))
                if result['status'] != 'confirmed':
                    raise RuntimeError(result)
    with closing(sqlite3.connect(path)) as db:
        if db.execute('SELECT * FROM jobs ORDER BY id').fetchall() != list(expected.items()):
            raise ValueError('Ledger mismatch')
    for index, value in expected.items():
        source = folder/f'{index}.json'
        with zipfile.ZipFile(folder/f'{index}.zip') as bundle:
            if source.read_bytes() != value or bundle.namelist() != [source.name] or bundle.read(source.name) != value:
                raise ValueError(index)
    return dict(verified=count, cost=sum(row['cost'] for row in traces),
                calls=sum(len(row['calls']) for row in traces), traces=traces)


def evaluate():
    results = {}
    for name in ['inspect', 'replay', 'fixed', 'ema', 'hmm', '56001', '56101', '56102', '56103', '56104']:
        controller = Controller(int(name)) if name.isdigit() else Baseline(name)
        with tempfile.TemporaryDirectory() as temp:
            item = trial(controller, Path(temp))
        print(name, item['verified'], item['cost'], item['calls'], flush=True)
        results[name] = item
    (ROOT/'artifacts.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    evaluate()
