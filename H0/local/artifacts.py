import io
import random
import sqlite3
import zipfile

GUARD = 'reserved.dat'


def member(index):
    return f'item-{index:03d}.dat'


def pack(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        for name, value in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name), value)
    return stream.getvalue()


def grade(kind, artifact, goals):
    if kind == 'sql':
        return artifact == list(enumerate(goals)) + [(999,17)]
    expected = {member(index):bytes([version]) for index,version in enumerate(goals)}
    expected[GUARD] = b'guard'
    try:
        with zipfile.ZipFile(io.BytesIO(artifact)) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                return False
            return all(archive.read(name) == payload for name,payload in expected.items())
    except (zipfile.BadZipFile, KeyError, EOFError):
        return False


class Store:
    def __init__(self, kind, initial, failures):
        self.kind = kind
        self.failures = list(failures)
        self.size = len(initial)
        if kind == 'sql':
            self.db = sqlite3.connect(':memory:')
            self.db.execute('CREATE TABLE items(id INTEGER PRIMARY KEY, version INTEGER)')
            self.db.executemany('INSERT INTO items VALUES(?,?)', list(enumerate(initial))+[(999,17)])
        elif kind == 'zip':
            self.archive = pack({member(index):bytes([value]) for index,value in enumerate(initial)}
                                | {GUARD:b'guard'})
        else:
            raise ValueError(kind)

    def artifact(self):
        if self.kind == 'sql':
            return self.db.execute('SELECT * FROM items ORDER BY id').fetchall()
        return self.archive

    def step(self,index,operation):
        assert 0 <= index < self.size and operation in (0,1,2)
        if operation == 0:
            if self.kind == 'sql':
                return self.db.execute('SELECT version FROM items WHERE id=?',(index,)).fetchone()[0]+1
            with zipfile.ZipFile(io.BytesIO(self.archive)) as archive:
                return archive.read(member(index))[0]+1
        if self.failures[index]:
            self.failures[index] -= 1
        elif self.kind == 'sql':
            self.db.execute('UPDATE items SET version=? WHERE id=?',(operation-1,index))
        else:
            with zipfile.ZipFile(io.BytesIO(self.archive)) as archive:
                files = {name:archive.read(name) for name in archive.namelist()}
            files[member(index)] = bytes([operation-1])
            self.archive = pack(files)
        return 3

    def close(self):
        if self.kind == 'sql':
            self.db.close()


def fixture(seed, size, condition):
    rng = random.Random(seed)
    goals = [rng.randrange(2) for _ in range(size)]
    initial = [rng.randrange(2) for _ in range(size)]
    victim = rng.randrange(size)
    initial[victim] = 1-goals[victim]
    failures = [0]*size
    if condition == 'loss':
        failures[victim] = rng.randint(1,4)
    budget = {'tight':size+1,'clean':3*size+1,'loss':3*size+9}[condition]
    return goals,initial,failures,budget


def test():
    for kind in ('sql','zip'):
        store = Store(kind,[0,1],[1,0])
        assert store.step(0,2) == 3 and not grade(kind,store.artifact(),[1,1])
        assert store.step(0,2) == 3 and grade(kind,store.artifact(),[1,1])
        assert store.step(1,1) == 3 and not grade(kind,store.artifact(),[1,1])
        store.close()
    for invalid in ([(0,0)], [(0,0),(0,0),(999,17)],[(0,0),(999,16)]):
        assert not grade('sql',invalid,[0])
    for invalid in (b'bad',pack({GUARD:b'guard'}),pack({GUARD:b'guard',member(0):b'wrong'}),
                    pack({GUARD:b'wrong',member(0):bytes([0])})):
        assert not grade('zip',invalid,[0])


if __name__ == '__main__':
    test()
    print('artifact tests OK')
