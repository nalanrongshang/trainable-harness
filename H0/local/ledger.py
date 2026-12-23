import itertools
import sqlite3
import torch

ACTIONS = (0,1,2,3,4,5,8)
TRAIN = list(itertools.product(range(-1,2), repeat=2))
SHIFT = [pair for pair in itertools.product(range(-2,3), repeat=2) if pair not in TRAIN]

class Ledger:
    def __init__(self):
        self.db=sqlite3.connect(':memory:',isolation_level=None)
        self.db.execute('CREATE TABLE ledger(account INTEGER PRIMARY KEY, amount INTEGER)')
        self.db.executemany('INSERT INTO ledger VALUES (?,?)', [(0,0),(1,0),(2,17)])

    def reset(self,world):
        self.db.executemany('UPDATE ledger SET amount=? WHERE account=?',
                            [(100+world[0],0),(100+world[1],1)])

    def step(self,code):
        slot=code%2
        if code==8:
            rows=self.db.execute('SELECT * FROM ledger ORDER BY account').fetchall()
            return rows==[(0,100),(1,100),(2,17)]
        if code in (0,1):
            amount=self.db.execute('SELECT amount FROM ledger WHERE account=?',(slot,)).fetchone()[0]
            return 2+int(amount>100)-int(amount<100)
        if code in (2,3,4,5):
            delta=1 if code<4 else -1
            self.db.execute('UPDATE ledger SET amount=amount+? WHERE account=?',(delta,slot))
        elif code in (6,7):
            self.db.execute('UPDATE ledger SET amount=100 WHERE account=?',(slot,))
        else:
            raise ValueError(code)
        return 4

def token(last,receipt,remaining,budget):
    row=[0.]*16
    if last is not None:
        row[last]=1.
    row[9+receipt]=1.
    row[14:]=[remaining/budget,budget/16]
    return row

def enumerate_paths():
    ledger=Ledger()
    rows=[]
    counts=[]
    terminals=0
    for world in TRAIN:
        start=len(rows)
        for length in range(5):
            for prefix in itertools.product(ACTIONS[:-1],repeat=length):
                ledger.reset(world)
                tokens=[token(None,0,5,5)]
                for index,code in enumerate(prefix):
                    receipt=ledger.step(code)
                    tokens.append(token(code,receipt,4-index,5))
                terminals+=1
                if ledger.step(8):
                    rows.append((world,prefix+(8,),tokens))
        counts.append(len(rows)-start)
    ledger.db.close()
    print('submitted paths',terminals,'successful counts',counts,flush=True)
    inputs=torch.zeros(len(rows),5,16)
    mask=torch.zeros(len(rows),5,9)
    membership=torch.zeros(len(rows),len(TRAIN))
    for index,(world,actions,tokens) in enumerate(rows):
        inputs[index,:len(tokens)]=torch.tensor(tokens)
        for time,action in enumerate(actions):
            mask[index,time,action]=1
        membership[index,TRAIN.index(world)]=1.
    return inputs,mask,membership

def rule(world,budget,mode):
    ledger=Ledger()
    ledger.reset(world)
    actions=[]
    if mode=='overwrite':
        actions=[6,7]
        for code in actions:
            ledger.step(code)
    elif mode=='inspect':
        for slot in range(2):
            actions.append(slot)
            result=ledger.step(slot)
            if result!=2:
                code=slot+(2 if result==1 else 4)
                actions.append(code)
                ledger.step(code)
    elif mode=='repeat':
        for slot in range(2):
            while len(actions)<budget-1:
                actions.append(slot)
                result=ledger.step(slot)
                if result==2 or len(actions)>=budget-1:
                    break
                code=slot+(2 if result==1 else 4)
                actions.append(code)
                ledger.step(code)
    elif mode!='submit':
        raise ValueError(mode)
    success=len(actions)<budget and ledger.step(8)
    ledger.db.close()
    return int(success)
