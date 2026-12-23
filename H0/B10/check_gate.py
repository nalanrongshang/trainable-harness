import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

from check_routes import compare, score
from routes import ROOT

MODES = ('single','always','rule','random','62001','63001','63002','63003')


def main(cost_aware=False):
    modes = MODES
    seeds = (62001,63001,63002,63003)
    prefix = 'gate'
    primary = '63001'
    groups = [('large',1550100,128),('small',1560100,64),('disk',1570100,12)]
    if cost_aware:
        modes = ('single','always','random20','62001','63001','64001','64002','64003')
        seeds = (62001,63001,64001,64002,64003)
        prefix = 'cost'
        primary = '64001'
        groups = [('large',1580100,128),('small',1590100,64),('disk',1600100,12)]
    digest = {str(seed):hashlib.sha256((ROOT/'rankers'/f'{seed}.json').read_bytes()).hexdigest()
              for seed in seeds}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group,offset,size in groups:
            tasks = [(group,offset,size,mode,True) for mode in modes]
            data = dict(zip(modes,pool.map(score,tasks)))
            compare(data,main_mode=primary)
            report = dict(weights=digest,seed_start=offset,batches=size,group=group,data=data)
            path = ROOT/f'{prefix}_{group}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(report,indent=2),encoding='utf8')
            temp.replace(path)


if __name__ == '__main__':
    main()
