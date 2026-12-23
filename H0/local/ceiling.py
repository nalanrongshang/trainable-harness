import functools
import json
import sys
import time
from pathlib import Path


def known(unknown,stale,span,budget):
    if budget<=stale:
        return 0.
    return max(min(span,budget-stale-writes)*2.**(writes-unknown)
               for writes in range(min(unknown,budget-stale-1)+1))


known = functools.lru_cache(None)(known)


@functools.lru_cache(None)
def best(unknown,stale,pending,safe,budget):
    if budget<stale:
        return 0.
    stop = 0. if stale else safe*2.**(-unknown)
    if budget==0 or unknown+stale+len(pending)==0:
        return stop
    remaining = budget-1
    profit = stop
    if stale:
        profit = best(unknown,stale-1,tuple(sorted(pending+(8,))),safe+8,remaining)
    if unknown:
        profit = max(profit,best(unknown-1,stale,tuple(sorted(pending+(4,))),safe+4,remaining))
    for index,entry in enumerate(pending):
        if index and entry==pending[index-1]:
            continue
        rest = pending[:index]+pending[index+1:]
        weight = 1 if entry<=4 else 2
        span = (entry-1)%4+1
        observed = best(unknown,stale,rest,safe,remaining)+weight*known(unknown,stale,span,remaining)
        after = tuple(sorted(rest+(entry-1,))) if span>1 else rest
        repeated = best(unknown,stale,after,safe+weight,remaining)
        profit = max(profit,observed,repeated)
    if unknown:
        probe = (best(unknown-1,stale,pending,safe,remaining)+
                 best(unknown-1,stale+1,pending,safe,remaining))/2
        profit = max(profit,probe)
    return profit


def evaluate(size):
    start = time.perf_counter()
    best.cache_clear()
    scores = []
    for budget in [size,2*size,2*size+4]:
        scan = .5+sum(min(4,max(0,budget-size-position))
                      for position in range(1,size+1))/(8*size)
        value = best(size,0,(),0,budget)/(8*size)
        scores.append([budget,value,scan])
        print(size,budget,value,scan,best.cache_info().currsize,round(time.perf_counter()-start,2),flush=True)
    return scores


if __name__=='__main__':
    out = Path(__file__).resolve().parent/sys.argv[1]
    out.mkdir(exist_ok=False)
    stats = {}
    for size in range(5,11):
        stats[size] = evaluate(size)
        (out/'values.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
