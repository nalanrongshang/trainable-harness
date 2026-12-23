import functools
import itertools
import json
import statistics
from pathlib import Path

from ceiling import best


@functools.lru_cache(None)
def exhaustive(worlds, size, remaining):
    result = sum(weight for state,victim,drop,weight in worlds if state==0)
    if remaining==0:
        return result
    for index in range(size):
        bit = 1<<index
        observed = [tuple(world for world in worlds if bool(world[0]&bit)==answer) for answer in (True,False)]
        if all(observed):
            result = max(result,sum(exhaustive(group,size,remaining-1) for group in observed))
        for wrong in (True,False):
            advanced = []
            for state,victim,drop,weight in worlds:
                if index==victim and drop:
                    advanced.append((state,victim,drop-1,weight))
                else:
                    advanced.append(((state|bit) if wrong else (state&~bit),victim,drop,weight))
            if tuple(advanced)!=worlds:
                result = max(result,exhaustive(tuple(advanced),size,remaining-1))
    return result


def verify():
    for size in range(1,4):
        worlds = tuple((state,victim,drop,4 if drop==0 else 1)
                       for state,victim,drop in itertools.product(range(1<<size),range(size),range(5))
                       if state&(1<<victim))
        for budget in range(2*size+1):
            raw = exhaustive(worlds,size,budget)/sum(world[-1] for world in worlds)
            reduced = best(size,0,(),0,budget)/(8*size)
            assert raw==reduced,(size,budget,raw,reduced)
        print('exhaustive',size,exhaustive.cache_info().currsize)
        exhaustive.cache_clear()
    root = Path(__file__).resolve().parent
    small,full = [json.loads((root/tag/'values.json').read_text(encoding='utf8')) for tag in ('bound01','bound02')]
    assert small==full
    values = [row for rows in full.values() for row in rows]
    optimal = statistics.mean(row[1] for row in values)
    scan = statistics.mean(row[2] for row in values)
    print('optimal, scan, gap pp',optimal,scan,100*(optimal-scan))
    assert abs((optimal-scan)-statistics.mean(1/(24*size) for size in range(5,11)))<1e-10


if __name__=='__main__':
    verify()
