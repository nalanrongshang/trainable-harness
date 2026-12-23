import json
from tracker import ROOT


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))


def write():
    lines = ['# B12 分组复核表','',
             '每组 512 条轨迹，stress 为 128 条。错误沿用指把无效记录判为有效。漏用指把有效记录判为无效。前者有错误放行风险，后者产生额外核验。节点位置数是全部轨迹所有时刻的节点总数。','']
    for name in ('held','extra'):
        lines += ['## '+('原留出' if name=='held' else '追加独立留出'),'',
                  '|条件|方法|节点位置数|错误沿用位置|漏用位置|错误沿用轨迹|任一错误轨迹|末步有效且沿用|',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for split,group in read(name).items():
            for mode,data in group['results'].items():
                values = '|'.join(str(data[key]) for key in ('unsafe','missed','unsafe_runs','error_runs','final_reusable'))
                lines.append(f"|{split}|{mode}|{group['positions']}|{values}|")
        lines.append('')
    software = read('software')
    lines += ['## 软件回归','',
              '|依赖观测|方法|测试次数|漏掉的失败测试|误放行版本|',
              '|---|---|---:|---:|---:|']
    for label in ('observed','partial'):
        for mode,data in software[label]['results'].items():
            lines.append(f"|{label}|{mode}|{data['runs']}|{data['missed']}|{data['unsafe']}|")
    lines += ['','## 前置排序后补验，遇到第一次失败就停止','',
              '|依赖观测|排序策略|测试次数|阻断版本数|','|---|---|---:|---:|']
    for label,entries in read('guard').items():
        for mode,item in entries.items():
            lines.append(f"|{label}|{mode}|{item['calls']}|{item['blocked']}|")
    (ROOT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    write()
