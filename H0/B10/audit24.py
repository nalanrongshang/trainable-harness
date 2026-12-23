"""Check saved weights and recompute the six paired campaign means."""
import json
from statistics import mean
from collections import defaultdict

from campaign import OUT, CONDITIONS, check, plan

MODES = ('learner','reset','feasible','prior','counts')


def audit():
    groups = defaultdict(list)
    references = {}
    steps = 0
    for name, config in plan():
        folder = OUT/name
        model, digest = check(folder,config)
        record = json.loads((folder/'complete.json').read_text())
        assert record['sha256'] == digest and record['config'] == config
        assert set(record['conditions']) == set(CONDITIONS)
        assert record['conditions'] == json.loads((folder/'evaluation.json').read_text())['conditions']
        for condition, data in record['conditions'].items():
            for mode in MODES:
                rows = data[mode]['batches']
                assert len(rows)==16 and all(0<=row['late']<=min(12,row['passed']) and row['passed']<=24 for row in rows)
                for key in ('passed','late','calls','spent'):
                    assert sum(row[key] for row in rows)==data[mode][key]
                if mode in ('prior','counts'):
                    assert rows == references.setdefault((condition, mode),rows)
        totals = [sum(item[mode]['passed'] for item in record['conditions'].values()) for mode in MODES]
        stage, seed, variant = name.split('-')
        groups[stage,variant].append(totals)
        steps += config['steps']
    assert len(groups)==6 and all(len(group)==4 for group in groups.values())
    lines = ['# B10 扩展训练结项', '', f'已核验 24 份检查点、优化器步数、权重摘要、评测明细和对照一致性。累计 {steps} 步。每行四个训练种子，各重复同一套 1536 个作业，报告平均成功次数。', '',
             '|规模|监督与层数|模型|无历史|加预算检查|静态规划|计数规划|',
             '|---|---|---:|---:|---:|---:|---:|']
    for (stage,variant), rows in groups.items():
        lines.append('|'+stage+'|'+variant+'|'+'|'.join(f'{mean(values):.2f}' for values in zip(*rows))+'|')
    summary = '\n'.join(lines)+'\n'
    print(summary)
    (OUT/'audit.md').write_text(summary,encoding='utf8')


if __name__=='__main__':
    audit()
