import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from agent_store import open_store, put
from harness import ensure
from policy import CostPolicy, root


class LocalTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder/'store.sqlite'

    def test_restart(self):
        source = self.folder/'input.jsonl'
        source.write_text(''.join(json.dumps(dict(id=str(index), seq=index))+'\n'
                                  for index in range(100)), encoding='utf8')
        cmd = [sys.executable, str(root/'agent_store.py'), str(source), str(self.path)]
        for loop in range(2):
            results = subprocess.check_output(cmd, text=True).splitlines()
            self.assertEqual(len(results), 100)
            for line in results:
                item = json.loads(line)
                self.assertEqual(item['status'], 'confirmed')
                if loop:
                    self.assertEqual(item['calls'], [['inspect', 'match']])
        with closing(open_store(self.path)) as db:
            rows = db.execute('SELECT * FROM harness_records').fetchall()
            self.assertEqual(len(rows), 100)
            self.assertTrue(all(json.loads(value)['seq'] == int(key) for key, value in rows))

    def test_race(self):
        open_store(self.path).close()

        def worker(index):
            with closing(open_store(self.path)) as db:
                return put(db, CostPolicy(), 'item', str(index))['status']
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(worker, range(12)))
        self.assertEqual(statuses.count('confirmed'), 1)
        self.assertEqual(statuses.count('conflict'), 11)

    def test_uncertain(self):
        policy = CostPolicy()
        with closing(open_store(self.path)) as db:
            for fault in ('before', 'after'):
                for index in range(50):
                    key = fault + str(index)
                    result = put(db, policy, key, '1', fault)
                    self.assertEqual(result['status'], 'confirmed')
                    writes = sum(action == 'apply' for action, event in result['calls'])
                    self.assertEqual(writes, 1 if fault == 'after' else 2)
                    self.assertEqual(put(db, policy, key, '2')['status'], 'conflict')
        with closing(open_store(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM harness_records WHERE payload='1'").fetchone(), (100,))

    def test_unavailable(self):
        def missing(key):
            raise TimeoutError
        result = ensure('x', missing, self.fail)
        self.assertIn(result['status'], ('deferred', 'blocked'))
        self.assertLessEqual(len(result['calls']), 6)
        self.assertEqual(ensure('x', self.fail, self.fail, budget=1)['status'], 'deferred')

    def test_existing_database(self):
        with closing(sqlite3.connect(self.path)) as other:
            other.execute('CREATE TABLE existing (id TEXT)')
        prior = self.path.read_bytes()
        with self.assertRaises(ValueError):
            open_store(self.path)
        self.assertEqual(self.path.read_bytes(), prior)

    def test_no_evidence_no_write(self):
        class Unsafe:
            def decide(self, *args):
                return 'apply'

            def forget(self, key):
                pass
        result = ensure('x', self.fail, self.fail, policy=Unsafe())
        self.assertEqual(result['status'], 'blocked')


if __name__ == '__main__':
    unittest.main()
