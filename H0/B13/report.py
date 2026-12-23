"""Audit per-job records, batch comparisons and model identifiers."""
import gzip
import hashlib
import json
from challenge import EXTRA,METHODS
from cost import summary
from evaluate import MODES,SPLITS,summarize
from harness import ROOT


def table(lines,name,rows):
    lines.extend([f'## {name}','','|方法|交付|总费用|费用/交付|探查|受阻|受阻后成功|主模型差值与区间|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for mode,item in rows.items():
        average = item['spent']/max(1,item['success'])
        delta,low,high = item['delta']
        counts = '|'.join(str(item.get(key,'—')) for key in ('queries','blocked','recovered'))
        lines.append(f"|{mode}|{item['success']}|{item['spent']}|{average:.2f}|{counts}|{delta:+.3f} [{low:+.3f}, {high:+.3f}]|")
    lines.append('')


def verify():
    lines = ['# B13 全部对照结果','',
             '正值表示该表主种子高于对应方法，单位为百分点，括号内为近似 95% 配对区间。费用为模拟值。受阻为调用次数，受阻后成功为作业数。表中横线表示没有记录。','']
    for prefix,groups,modes in [('',SPLITS,MODES),('extra_',EXTRA,METHODS)]:
        data = json.loads((ROOT/(prefix+'summary.json')).read_text())
        for name,digest in data['weights'].items():
            if hashlib.sha256((ROOT/'models'/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(name)
        with gzip.open(ROOT/(prefix+'trials.jsonl.gz'),'rt',encoding='utf8') as stream:
            rows = [json.loads(line) for line in stream]
        result = summarize(rows,groups,modes)
        if result!=data['report']:
            raise ValueError('Summary mismatch')
        for group,entries in result.items():
            count = groups[group.split('_')[0]][1]
            table(lines,f'{prefix}{group}，主种子 68001，每行 {count} 项',entries)
    data = json.loads((ROOT/'cost.json').read_text())
    if summary(data['blocks'])!=data['results']:
        raise ValueError('Cost summary mismatch')
    for group,entries in data['results'].items():
        table(lines,f'{group}，主种子 69001，每行 8192 项',entries)
    disk = json.loads((ROOT/'software.json').read_text())
    lines.extend(['## 实际打包验收','','每格 4 个工程。每个工程都按三种预算重新构建。','',
                  '|方法|默认预算|预算 10|预算 12|','|---|---:|---:|---:|'])
    for mode in dict.fromkeys(row['mode'] for row in disk):
        totals = []
        for budget in (None,10,12):
            matches = [row for row in disk if row['mode']==mode and row['budget']==budget]
            if len(matches)!=4:
                raise ValueError('Incomplete disk test')
            totals.append(sum(row['success'] for row in matches))
        lines.append('|'+mode+'|'+'|'.join(map(str,totals))+'|')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    (ROOT/'results.md').write_text(verify(),encoding='utf8')
    print('Verified paired results')
