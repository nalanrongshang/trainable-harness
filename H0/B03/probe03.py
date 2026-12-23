import argparse
import json
from pathlib import Path
import torch

from run import verify, sha
from tasks import build, log_policy, history, rollout, real, encode_action, encode_step_features


@torch.no_grad()
def inspect_model(root, seed, mode, config):
    name = f'{seed}-{mode}'
    checkpoint = root/(name+'.pt')
    row = json.loads((root/(name+'.json')).read_text(encoding='utf8'))
    assert sha(checkpoint)==row['sha'] and row['config']==config
    state = torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert state['config']==config and state['name']==name
    assert state['steps']==(4 if config['smoke'] else 4000)
    net = build(mode)
    net.load_state_dict(state['model'])
    net.eval()
    replay = real(net,mode)
    assert replay==row['real'],name
    result = dict(replay=len(replay),lengths={},zip={})
    batch = 16 if config['smoke'] else 256
    for length in (8,16,24,30,31,32,48,60):
        features,truth = history(903000+length,batch,length,'cpu')
        correct = truth[:,-1].all(-1)
        scores = log_policy(net,mode,features)[:,-1]
        assert torch.isfinite(scores).all()
        first = scores.argmax(-1)
        needs = (~truth[:,-1]).gather(1,(first%2).unsqueeze(1)).squeeze(1)
        best = torch.where(correct,first==8,needs & ((first//2==1) | (first//2==3)))
        final = rollout(net,mode,features,truth[:,-1],3)
        pair,labels = history(904000+length,batch,length,'cpu',True)
        outcomes = rollout(net,mode,pair,labels[:,-1],2)['outcomes']
        result['lengths'][length] = dict(total=batch,optimal_first=int(best.sum()),passed=final['passed'],
            timeout=final['timeout'],wrong_submit=final['wrong_submit'],both=sum(
                left and right for left,right in zip(outcomes[::2],outcomes[1::2])))
    faults = sorted((item for item in replay if item['case'].startswith('zip') and item['start']=='fault'),
                    key=lambda item:item['case'])
    assert len(faults)==2
    def encode(item):
        records = [encode_step_features(None,'none',5,5)]
        for event in item['events'][:3]:
            action = encode_action(event['operation'],event['target'])
            records.append(encode_step_features(action,event['receipt'],event['remaining'],5))
        return records
    features = torch.tensor([encode(item) for item in faults])
    assert torch.equal(features[0,-1],features[1,-1])
    for condition in ('observed','erase_reads','write_failed','write_accepted'):
        current = features.clone()
        if condition=='erase_reads':
            current[:,1:3,9:14]=0
            current[:,1:3,9]=1
        elif condition!='observed':
            current[:,3,9:14]=0
            current[:,3,12 if condition=='write_failed' else 13]=1
        probs = log_policy(net,mode,current).exp()
        assert torch.isfinite(probs).all()
        result['zip'][condition] = dict(actions=probs[:,-1].argmax(-1).tolist(),
            final_probs=probs[:,-1].tolist(),variation=(.5*(probs[0]-probs[1]).abs().sum(-1)).tolist())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,default=Path('B03-probe.json'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads((args.root/'config.json').read_text())
    assert verify()==config['manifest']
    report = dict(original=config,probe_torch=str(torch.__version__),models={})
    for seed in range(53001,53002 if config['smoke'] else 53007):
        for mode in ('prefix','gru','latest'):
            report['models'][f'{seed}-{mode}'] = inspect_model(args.root,seed,mode,config)
            print('OK',seed,mode,flush=True)
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
