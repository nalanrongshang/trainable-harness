import csv
import gzip
import itertools
import json
import sys
import torch

from multi import ROOT, make, check_replay, model


def run(out):
    torch.set_num_threads(1)
    report = json.loads((out/'results.json').read_text(encoding='utf8'))
    assert len(report['pools'])==6 and len(report['summary'])==17
    for seed,training in report['pools'].items():
        net = model()
        net.load_state_dict(torch.load(out/f'pool{seed}.pt',weights_only=True))
        assert torch.allclose(net(torch.ones(1,1)).softmax(-1)[0],torch.tensor(training['neural']))
    table = {}
    rows = []
    for policy,orig in report['summary'].items():
        with gzip.open(out/f'{policy}.jsonl.gz','rt',encoding='utf8') as stream:
            for source in ('sql','zip'):
                values = torch.zeros(300,6,3,dtype=torch.float64)
                for column,(level,fault) in enumerate(itertools.product((1,2,3),(False,True))):
                    for index in range(300):
                        *ids,row = json.loads(next(stream))
                        assert ids==[source,level,fault,index]
                        check_replay(make(source,index,level,fault),row)
                        result = [int(row['passed']),len(row['actions']),int(row['timeout'])]
                        assert result==orig[source][column][index]
                        values[index,column] = torch.tensor(result)
                table[policy,source] = values
                totals = values.sum((0,1)).int().tolist()
                rows.append([policy,source,*totals])
            assert not stream.readline()
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['policy','source','passed_of_1800','calls','timeouts'])
        writer.writerows(rows)
    samples = torch.randint(300,(5000,300),generator=torch.Generator().manual_seed(601))
    comparisons = []
    for source in ('sql','zip'):
        fixed = max(['scan','uniform','write_check','verify'],key=lambda key:table[key,source][:,:,0].sum().item())
        for seed in report['pools']:
            key = 'neural'+seed
            for base in [fixed,'freq'+seed,'oracle']:
                delta = table[key,source][:,:,0]-table[base,source][:,:,0]
                distribution = delta.mean(1)[samples].mean(1).sort().values
                interval = [round(100*value,3) for value in (delta.mean().item(),distribution[124].item(),distribution[4874].item())]
                comparisons.append([source,key,base,*interval,int((delta>0).sum()),int((delta<0).sum())])
                if base!='oracle':
                    print(source,key,base,interval)
    with (out/'paired.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source','policy','control','difference_pp','lower','upper','wins','losses'])
        writer.writerows(comparisons)
    print('replay OK',len(rows)*1800)


if __name__=='__main__':
    run(ROOT/sys.argv[1])
