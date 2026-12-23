"""Import JSONL records into a private SQLite store, using the B05 controller."""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from harness import ensure
from policy import CostPolicy

SCHEMA = 'CREATE TABLE harness_records (id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL)'
APP_ID = 0x48304235


def parse_rows(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'].strip():
                raise ValueError(f'Invalid id on line {number}')
            yield row['id'], json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)


def open_store(path):
    path = Path(path).resolve()
    try:
        with path.open('xb'):
            pass
        new = True
    except FileExistsError:
        new = False
    connection = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True)
    try:
        if new:
            connection.execute('BEGIN IMMEDIATE')
            connection.execute(SCHEMA)
            connection.execute(f'PRAGMA application_id = {APP_ID}')
            connection.commit()
        if (connection.execute('PRAGMA application_id').fetchone() != (APP_ID,) or
                connection.execute("SELECT sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
                != [(SCHEMA,)]):
            raise ValueError('Use a new file or a store created by B05')
        return connection
    except BaseException:
        connection.close()
        raise


def put(connection, policy, key, payload, fault=None):
    def inspect(item):
        row = connection.execute('SELECT payload FROM harness_records WHERE id=?', (item,)).fetchone()
        if row is None:
            return 'absent'
        return 'match' if row[0] == payload else 'conflict'

    def create(item):
        nonlocal fault
        if fault == 'before':
            fault = None
            raise TimeoutError
        with connection:
            result = connection.execute(
                'INSERT INTO harness_records VALUES (?, ?) ON CONFLICT(id) DO NOTHING', (item, payload))
        if fault == 'after':
            fault = None
            raise TimeoutError
        return 'committed' if result.rowcount == 1 else 'rejected'

    return ensure(key, inspect, create, policy=policy)


def demo():
    policy = CostPolicy()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'demo.sqlite'
        with closing(open_store(path)) as connection:
            for key, payload, fault in [('one', '1', 'after'), ('two', '2', 'before'),
                                        ('one', '1', None), ('one', '3', None)]:
                print(json.dumps(put(connection, policy, key, payload, fault)))
        with closing(open_store(path)) as connection:
            saved = connection.execute('SELECT * FROM harness_records ORDER BY id').fetchall()
            if saved != [('one', '1'), ('two', '2')]:
                raise RuntimeError('Artifact check failed')
            print('Verified 2 rows. Repeating an ID did not overwrite its value.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path, nargs='?')
    parser.add_argument('store', type=Path, nargs='?')
    args = parser.parse_args()
    if args.source is None and args.store is None:
        demo()
        return
    if not args.source or not args.store or args.source.resolve() == args.store.resolve():
        parser.error('Provide input.jsonl and a distinct output.sqlite')
    policy = CostPolicy()
    failed = 0
    with closing(open_store(args.store)) as connection:
        for key, payload in parse_rows(args.source):
            result = put(connection, policy, key, payload)
            failed += result['status'] != 'confirmed'
            print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
