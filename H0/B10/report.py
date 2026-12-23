"""Generate all comparison tables from the recorded results."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))


def table(head, rows):
    lines = ['| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)]
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    return '\n'.join(lines)+'\n'


def write():
    text = ['# B10 逐组复核结果','所有成功数以完整作业为单位。表中四种环境依次为正常、局部骤降、全局反转、部分先验错误。后半程是每批第 13 至 24 个作业。']
    def summarize(name,data,denominator):
        text.append(f'## {name}，每种条件 {denominator} 次')
        rows = []
        for key in next(iter(data.values())):
            entries = [value[key] for value in data.values()]
            rows.append([key,*[entry['passed'] for entry in entries],
                         *[sum(entry[field] for entry in entries) for field in ('late','calls','spent','recovered')]])
        text.append(table(['方法','正常','局部','全局','混合','后半程合计','调用','模拟成本','失败后交付'],rows))
    for name, label in [('held','主留出'),('larger','大图')]:
        summarize(label,read(name),960)
    artifacts = read('artifacts')
    converted = {}
    for key,conditions in artifacts.items():
        for condition,records in conditions.items():
            converted.setdefault(condition,{})[key] = {field:sum(pair[0][field] for pair in records)
                                                     for field in records[0][0]}
    summarize('文件验证',converted,96)
    diagnostic = read('diagnostic')
    for size,label in [('False','小图'),('True','大图')]:
        summarize(label+'预算诊断',{key:value for key,value in diagnostic.items() if key.startswith(size)},576)
    text += ['# 后续独立对照',
             '不同系列使用独立种子，不能跨表按成功数排名。差值按主种子减该行，单位为百分点，括号内为按批次种子配对的近似 95% 区间。未做多重比较校正。耗时为执行模拟作业的进程内计时之和，含策略计算和环境检查，不含文件读写。状态数只计剪枝规划缓存未命中，不计路线枚举和不可达复核。横线表示未收集。']
    for family,main in [('routes','62001'),('gate','63001'),('cost','64001')]:
        for group,label in [('large','大图'),('small','小图'),('disk','文件图')]:
            record = read(f'{family}_{group}')
            for model,digest in record['weights'].items():
                if hashlib.sha256((root/'rankers'/(model+'.json')).read_bytes()).hexdigest() != digest:
                    raise ValueError(model)
            count = record['batches']*96
            text.append(f'## {family} {label}，主种子 {main}，每行 {count} 次')
            rows = []
            for name,item in record['data'].items():
                totals = item['totals']
                for key,value in totals.items():
                    if value != sum(entry[key] for group_rows in item['rows'].values() for entry in group_rows):
                        raise ValueError((name,key))
                center,low,high = item['delta_pp']
                passed = [sum(entry['passed'] for entry in entries) for entries in item['rows'].values()]
                rows.append([name,' / '.join(map(str,passed)),totals['passed'],totals['late'],
                             f'{center:+.3f} ({low:+.3f}, {high:+.3f})',
                             *[totals.get(key,'—') for key in ('queries','states','calls','spent','recovered')],
                             f"{totals['ns']/1e9:.3f}"])
            text.append(table(['方法','四条件成功','成功','后半程','主模型差值','规划调用','规划状态','工具调用','模拟成本','失败后交付','秒'],rows))
    (root/'results.md').write_text('\n\n'.join(text)+'\n',encoding='utf8')


if __name__ == '__main__':
    write()
