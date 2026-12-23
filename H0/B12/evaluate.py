import json
import numpy as np

from sequence import make,reference,SPLITS
from tracker import Tracker,ROOT


def independent(edges,events):
    current = np.zeros(edges.shape[:2],bool)
    records = []
    for step in events.transpose(1,0,2,3):
        edits = step[...,0].astype(bool)
        for _ in range(edges.shape[1]):
            edits |= (edges.astype(bool) & edits[:,None,:]).any(-1)
        current[edits | step[...,2:].any(-1)] = False
        current[step[...,1].astype(bool)] = True
        records.append(current.copy())
    return np.stack(records,axis=1)


def evaluate(extra=False):
    report = {}
    splits = dict(SPLITS)
    if extra:
        splits = {name:(start+40000,size,length) for name,(start,size,length) in splits.items()}
        splits['stress'] = (2090000,32,128)
    for name,(start,size,length) in splits.items():
        count = 128 if name=='stress' else 512
        graph,events,truth = make(start,count,size,length,name in ('chain','stress'))
        truth = truth.astype(bool)
        exact = independent(graph,events)
        if not np.array_equal(exact,truth):
            raise ValueError('Reference mismatch')
        predictions = {'exact':exact,'one':reference(graph,events,direct=True)}
        modes = ('66001','67001','67002','67003','67004') if extra else ('66001','66002','66003','66004','zero_graph','reset')
        for mode in modes:
            model = Tracker(int(mode) if mode.isdigit() else 66001)
            edges = graph if mode!='zero_graph' else np.zeros_like(graph)
            predictions[mode] = np.concatenate([model.forward(edges[offset:offset+32],
                events[offset:offset+32],reset=mode=='reset') for offset in range(0,count,32)])
        records = {}
        for mode,probs in predictions.items():
            if not np.isfinite(probs).all():
                raise ArithmeticError(mode)
            valid = probs>=.5
            unsafe = valid & ~truth
            waste = ~valid & truth
            records[mode] = dict(unsafe=int(unsafe.sum()),missed=int(waste.sum()),
                unsafe_runs=int(unsafe.any((1,2)).sum()),error_runs=int((unsafe|waste).any((1,2)).sum()),
                final_reusable=int((valid[:,-1]&truth[:,-1]).sum()))
        report[name] = dict(positions=truth.size,valid=int(truth.sum()),results=records)
        print(name,[(mode,data['unsafe_runs'],data['missed']) for mode,data in records.items()],flush=True)
    (ROOT/('extra.json' if extra else 'held.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    evaluate()
    evaluate(True)
