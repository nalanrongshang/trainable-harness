from pathlib import Path
import tempfile

import torch
from controller import Controller, distribution
from partner.common import encode_action, encode_step_features
from partner.prefix_model import PrefixController
from partner.fixtures.cases import get_zip_main_cases, get_zip_fault_prefix
from partner.fixtures.cases import get_sqlite_main_cases, get_sqlite_fault_prefix
from partner.zip_adapter import ZipEnv
from partner.sqlite_adapter import SqliteEnv
from partner.grader import grade_sqlite, grade_zip


def build(mode):
    return PrefixController(width=96) if mode == 'prefix' else Controller(width=96)


def log_policy(net, mode, features):
    operation, target, _ = net(features, reset=True) if mode == 'latest' else net(features)
    return distribution(operation, target)


def tokens(action, receipt, used, budget):
    features = torch.zeros(*action.shape, 16, device=action.device)
    features.scatter_(-1, action.clamp_min(0).unsqueeze(-1), 1.)
    features[..., 0] *= action >= 0
    features.scatter_(-1, (receipt+9).unsqueeze(-1), 1.)
    features[..., 14] = (budget-used)/budget
    features[..., 15] = budget/16.
    return features


def history(seed, size, length, device, pairs=False):
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (size//2 if pairs else size, length+1)
    actions = torch.randint(8, shape, device=device, generator=generator)
    ok = torch.rand(shape, device=device, generator=generator) >= .25
    if pairs:
        actions = (actions % 2).repeat_interleave(2, 0)
        actions[:, 1] = 2
        actions[:, 2] = 3
        ok = torch.zeros_like(actions, dtype=torch.bool)
        ok[::2, 1] = True
        ok[1::2, 2] = True
    actions[:, 0] = -1
    step = torch.arange(length+1, device=device)[None, :]
    changed = ok & (actions >= 2)
    good = actions//2 != 2
    slots = []
    for slot in (0,1):
        last = torch.where(changed & (actions%2==slot), step, 0).cummax(1).values
        slots.append((last>0) & good.gather(1,last))
    state = torch.stack(slots,-1)
    read = state.gather(-1,(actions%2).unsqueeze(-1)).squeeze(-1)
    receipt = torch.where(actions<2, torch.where(ok, 2-read.long(), 0), 3+ok.long())
    receipt[:, 0] = 0
    features = tokens(actions,receipt,step,length+(2 if pairs else 3))
    return features, state


def loss_for(net, mode, features, state):
    scores = log_policy(net,mode,features)
    valid = torch.zeros_like(scores,dtype=torch.bool)
    valid[...,2:4] = ~state
    valid[...,6:8] = ~state
    valid[...,8] = state.all(-1)
    return -scores.masked_fill(~valid,-torch.inf).logsumexp(-1).mean()


@torch.no_grad()
def rollout(net, mode, features, initial, limit):
    length = features.size(1)-1
    state = initial.clone()
    active = torch.ones_like(state[:,0])
    passed = torch.zeros_like(active)
    costs = torch.zeros_like(active,dtype=torch.long)
    for index in range(limit):
        if mode == 'rule':
            action = torch.where(~state[:,0],6,torch.where(~state[:,1],7,8))
        elif mode == 'fixed':
            action = torch.full_like(costs,6+index)
        else:
            action = log_policy(net,mode,features)[:,-1].argmax(-1)
        costs += active.long()
        submitted = active & (action==8)
        passed |= submitted & state.all(-1)
        active &= ~submitted
        selected = (action%2).unsqueeze(-1)
        before = state.gather(1,selected).squeeze(-1)
        change = active & (action>=2)
        state.scatter_(1,selected,torch.where(change,action//2!=2,before).unsqueeze(-1))
        receipt = torch.where(action<2,2-before.long(),4)
        token = tokens(action,receipt,length+index+1,length+limit)
        features = torch.cat((features,token[:,None,:]),1)
    return dict(total=len(passed),passed=int(passed.sum()),cost=int(costs.sum()),
                timeout=int(active.sum()),wrong_submit=int((~passed & ~active).sum()),
                outcomes=passed.int().tolist())


def tracking(features):
    state = torch.zeros(len(features),2,device=features.device,dtype=torch.bool)
    for token in features[:,1:].unbind(1):
        action = token[:,:9].argmax(1)
        accepted = token[:,13] == 1
        for slot in (0,1):
            state[:,slot] = torch.where(accepted & (action%2==slot),action//2!=2,state[:,slot])
    return state


def synthetic(net,mode,device,smoke):
    size = 16 if smoke else 1024
    results = {}
    for length, pairs in ((8,False),(32,False),(48,False),(60,False),(48,True)):
        key = 'paired48' if pairs else str(length)
        features, states = history(850000+length+100*int(pairs),size,length,device,pairs)
        public = tracking(features)
        assert torch.equal(public,states[:,-1])
        if pairs:
            assert torch.equal(features[::2,3:],features[1::2,3:])
            assert torch.equal(public[::2],~public[1::2])
        limit = 2 if pairs else 3
        results[key] = {method:rollout(net,method,features,public,limit) for method in (mode,'rule','fixed')}
        assert results[key]['rule']['passed']==size
        assert results[key]['fixed']['passed']==(0 if pairs else size)
    return results


@torch.no_grad()
def real(net,mode):
    reports = []
    with tempfile.TemporaryDirectory(prefix='h0b03_') as folder:
        for adapter,grader,cases,prefix in (
            (ZipEnv,grade_zip,get_zip_main_cases(),get_zip_fault_prefix()),
            (SqliteEnv,grade_sqlite,get_sqlite_main_cases(),get_sqlite_fault_prefix())):
            for case, kind, _ in cases:
                for start in (['free','fault'] if kind=='fault' else ['free']):
                    env = adapter(Path(folder)/str(len(reports)))
                    env.reset(case)
                    inputs = [encode_step_features(None,'none',case.budget,case.budget)]
                    events = []
                    forced = prefix if start=='fault' else []
                    for index in range(case.budget):
                        if index<len(forced):
                            action = encode_action(*forced[index])
                        else:
                            action = int(log_policy(net,mode,torch.tensor([inputs]))[0,-1].argmax())
                        event = env.step_action(action)
                        events.append(event)
                        if event['done'] or action==8:
                            break
                        inputs.append(encode_step_features(action,event['receipt'],event['remaining'],case.budget))
                    artifact = env.get_artifact_info()
                    path = artifact.get('submitted_zip') or artifact.get('submitted_db')
                    grade = grader(Path(artifact['initial_snapshot_dir']),Path(path) if path else None)
                    reports.append(dict(case=case.case_id,start=start,passed=grade['passed'],events=events,
                                        costs=len(events),post_prefix=len(events)-len(forced),
                                        timeout=action!=8,reasons=grade['reasons']))
    assert len(reports)==12
    return reports
