import concurrent.futures
import hashlib
import json
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate
from lab import ROOT, Lab, invocation
from policy import Controller, choices, features, rule, probabilities
import numpy as np


class LimitedLab(Lab):
    def perform(self,name,args):
        if self.limits=='negative' and (name!='read_file' or args.get('path')!='logistics318.json'):
            return dict(denied=True)
        if self.limits=='skip':
            return dict(denied=True)
        return super().perform(name,args)


class Native(Controller):
    def advance(self,question,lab,turn):
        for index in range(4):
            options=choices(question,lab.steps)
            if lab.limits=='negative':
                options=[item for item in options if item in [('yield',''),('read_file','logistics318.json')]]
            elif lab.limits=='skip':
                options=[('yield','')]
            if self.arm=='C':
                matrix,bias,out=self.params
                scores=probabilities(np.tanh(features(question,lab.steps,options)@matrix+bias)@out)
                picked=options[int(scores.argmax())]
            else:
                scores=None
                picked=rule(question,lab.steps,options)
            self.decisions.append(dict(options=options,picked=picked,at=len(lab.steps),
                                       scores=scores.tolist() if scores is not None else None))
            if picked[0]=='yield' or len(lab.steps)>=19:
                break
            command=invocation(*picked)
            command['call_id']=f'call_studio_{len(lab.steps)}'
            lab.origin='policy'
            try:
                result=lab.call(command)
            finally:
                lab.origin='model'
            turn.inputs.extend([command,result])


def run(pair):
    number,arm=pair
    def create(folder,emit):
        lab=LimitedLab(folder,emit)
        lab.limits=evaluate.TASKS[number][0]
        return lab
    with patch.object(evaluate,'ROOT',ROOT/'v2'),patch.object(evaluate,'Lab',create),patch.object(evaluate,'Controller',Native):
        return evaluate.run(pair)


if __name__=='__main__':
    import os
    if os.environ.get('HARNESS_ALLOW_ONLINE') != '1':
        raise SystemExit('Online trials can send synthetic data and incur charges. Read the README first.')
    evaluate.freeze()
    directory=ROOT/'v2'
    (directory/'online').mkdir(parents=True,exist_ok=True)
    source=hashlib.sha256((ROOT/'recheck.py').read_bytes()).hexdigest()
    lock=directory/'frozen_import_fixed.txt'
    if lock.exists() and lock.read_text()!=source:
        raise ValueError('复验代码改变。')
    lock.write_text(source)
    order=[(number,'CD'[(number+offset)%2]) for offset in range(2) for number in range(11)]
    with concurrent.futures.ProcessPoolExecutor(3) as executor:
        for result in executor.map(run,order):
            if result:
                print(result,flush=True)
