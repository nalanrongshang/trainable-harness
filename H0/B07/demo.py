"""File conversion under injected tool outages. All intermediate artifacts are temporary."""
import argparse
import csv
import gzip
import json
import random
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from router import Model, Task, Tool, execute

NAMES = ('input.jsonl', 'staging.csv', 'rows.sqlite', 'data.json.gz', 'result.zip')
ROUTES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 3), (2, 4), (3, 4)]


def pack(rows):
    return json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def write(path, rows):
    if path.suffix == '.csv':
        with path.open('x', newline='', encoding='utf8') as stream:
            csv.writer(stream).writerows([[pack(row)] for row in rows])
    elif path.suffix == '.sqlite':
        with closing(sqlite3.connect(path)) as database:
            with database:
                database.execute('CREATE TABLE items (payload TEXT NOT NULL)')
                database.executemany('INSERT INTO items VALUES (?)', [(pack(row),) for row in rows])
    elif path.suffix == '.gz':
        with gzip.open(path, 'xt', encoding='utf8') as stream:
            stream.write(pack(rows))
    elif path.suffix == '.zip':
        with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('records.json', pack(rows))
    else:
        raise ValueError(path)


def read(path):
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if path.suffix == '.csv':
        with path.open(encoding='utf8', newline='') as stream:
            return [json.loads(row[0]) for row in csv.reader(stream)]
    if path.suffix == '.sqlite':
        with closing(sqlite3.connect(path)) as database:
            return [json.loads(row[0]) for row in database.execute('SELECT payload FROM items ORDER BY rowid')]
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            return json.load(stream)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['records.json'] or archive.testzip() is not None:
            raise ValueError('Archive validation failed')
        return json.loads(archive.read('records.json'))


def run(task, method, outcomes, rows, destination=None):
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder)/name for name in NAMES]
        paths[0].write_text(''.join(pack(row)+'\n' for row in rows), encoding='utf8')

        def invoke(index):
            tool = task.tools[index]
            if not outcomes[index]:
                return False
            data = read(paths[tool.source])
            target = paths[tool.target]
            write(target, data)
            if pack(read(target)) != pack(rows):
                raise RuntimeError('Incorrect intermediate artifact')
            return True

        result = execute(task, method, invoke)
        if result['success'] != paths[-1].exists():
            raise RuntimeError('Inconsistent submission')
        if result['success']:
            if pack(read(paths[-1])) != pack(rows):
                raise RuntimeError('Incorrect final records')
            if destination:
                with destination.open('xb') as stream:
                    stream.write(paths[-1].read_bytes())
        return result


def scenario(seed):
    generator = random.Random(seed)
    tools = [Tool(start, end, generator.randint(1, 4), generator.uniform(.45, .98))
             for start, end in ROUTES]
    generator.shuffle(tools)
    task = Task(tools, generator.randint(6, 10))
    outcomes = [generator.random() < tool.probability for tool in tools]
    return task, outcomes


def sample(seed):
    return [dict(item=index, batch=seed, text='测试, "sample"\nline', active=index % 2 == 1)
            for index in range(5)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path, nargs='?')
    parser.add_argument('destination', type=Path, nargs='?')
    args = parser.parse_args()
    model = Model()
    if args.source or args.destination:
        if not (args.source and args.destination and args.source.suffix == '.jsonl'
                and args.destination.suffix == '.zip'):
            parser.error('Expected input.jsonl output.zip')
        task, outcomes = scenario(920001)
        outcomes = [True]*len(outcomes)
        rows = read(args.source)
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError('Expected JSON objects')
        result = run(task, model, outcomes, rows, args.destination)
        if not result['success']:
            raise RuntimeError('No feasible route')
        print('Verified and exported', len(rows), 'records')
    else:
        task, outcomes = scenario(920001)
        state = task.initial
        first = task.choose(state, model)
        outcomes = [index != first for index in range(len(task.tools))]
        print('Demo: first selected converter is unavailable.')
        result = run(task, model, outcomes, sample(1))
    for index, ok, remaining in result['trace']:
        tool = task.tools[index]
        print(NAMES[tool.source], '->', NAMES[tool.target], 'OK' if ok else 'FAILED', 'budget left', remaining)
    print('Verified ZIP:', result['success'])


if __name__ == '__main__':
    main()
