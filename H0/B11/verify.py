"""Recompute tables from individual records and check exported weight digests."""
import gzip
import hashlib
import json

from challenge import EXTRA,CONTROLS
from control import ROOT
from evaluate import GROUPS,MODES,summarize


def check():
    lines = ['# B11 实验明细','',
             '每行对应相同作业。四条件依次为正常、高丢失、核验偏贵、报价失准。差值为 65001 减该行的成功率，括号内为按独立种子配对的近似 95% 区间，单位为百分点。秒数是各进程累计模拟执行时间，未计磁盘读写。','']
    for prefix,groups,modes in [('',GROUPS,MODES),('extra_',EXTRA,CONTROLS)]:
        report = json.loads((ROOT/(prefix+'summary.json')).read_text())
        for seed in range(65001,65005):
            path = ROOT/'models'/f'{seed}.json'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=report['hashes'][path.name]:
                raise ValueError(path)
        for name in groups:
            with gzip.open(ROOT/(prefix+name+'.jsonl.gz'),'rt',encoding='utf8') as stream:
                rows = [json.loads(line) for line in stream]
            record = summarize(name,rows,groups,modes)
            if record!=report[name]:
                raise ValueError(name)
            predicted = sum(row['estimated'] for row in rows if row['case']!='shift')
            realized = sum(row['exact'][0] for row in rows if row['case']!='shift')
            lines += [f"## {prefix}{name} 每行 {len(rows)} 次", '',
                      f'排除报价失准条件时，规划器的初始成功概率合计 {predicted:.2f}，实测成功 {realized} 次。','',
                      '|方法|四条件|成功|配对差值|调用含核验|核验|模拟成本|发生未知后交付|规划状态|秒|',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for mode,data in record['data'].items():
                center,low,high = data['delta_pp']
                counts = '/'.join(map(str,data['conditions']))
                numbers = '|'.join(str(data[field]) for field in ('calls','checks','spent','recovered','states'))
                lines.append(f"|{mode}|{counts}|{data['passed']}|{center:+.3f} ({low:+.3f}, {high:+.3f})|{numbers}|{data['ns']/1e9:.3f}|")
            lines.append('')
    return '\n'.join(lines)


if __name__=='__main__':
    (ROOT/'results.md').write_text(check(),encoding='utf8')
    print('Verified all paired rows and 4 weight files')
