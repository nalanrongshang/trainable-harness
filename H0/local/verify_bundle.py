import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    for name,expected in manifest.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
    import torch
    import artifacts
    import objects
    import slack
    import symmetric
    torch.set_num_threads(1)
    artifacts.test()
    for folder,prefix,constructor in [('dev08','table',objects.Policy),('dev09','budget',slack.BudgetPolicy)]:
        for seed in range(2107,2113):
            net = constructor()
            net.load_state_dict(torch.load(root/folder/f'{prefix}{seed}.pt',weights_only=True))
    sample = slack.make(0,'zip',171000,5,9,True)
    slack.check_replay(sample,slack.episode(sample,'zip',net))
    symmetric.check_symmetry(symmetric.RelativePolicy())
    print('OK',len(manifest),'files, 12 reference models')


if __name__=='__main__':
    verify()
