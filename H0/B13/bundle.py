"""Create a verified zip application from explicitly listed flat Python sources."""
import argparse
import ast
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from harness import Job,Need,Tool,run


def imports(raw,filename):
    tree = ast.parse(raw,filename=filename)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node,ast.ImportFrom):
            if node.level:
                raise ValueError('Relative imports are unsupported')
            names.add(node.module.split('.')[0])
        elif isinstance(node,ast.Call) and (getattr(node.func,'id',None)=='__import__'
                or getattr(node.func,'attr',None)=='import_module'):
            raise ValueError('Dynamic imports are unsupported')
    return names-set(sys.stdlib_module_names)


def archive_bytes(records):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for filename,data in sorted(records.items()):
            archive.writestr(filename,data)
    return buffer.getvalue()


def validate(payload,expected):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() or sorted(archive.namelist())!=sorted(expected):
            raise ValueError('Archive members mismatch')
        for name,source in expected.items():
            if archive.read(name)!=source:
                raise ValueError('Content mismatch')
            compile(source,name,'exec',dont_inherit=True)
            if any(module+'.py' not in expected for module in imports(source,name)):
                raise ValueError('Incomplete local dependencies')


def build(paths,destination,budget=None,mode='68001'):
    paths = [Path(item) for item in paths]
    target = Path(destination)
    if target.exists():
        raise FileExistsError(target)
    if not paths or any(path.suffix!='.py' or not path.stem.isidentifier() or
                        path.stem in sys.stdlib_module_names or path.stem=='__init__' for path in paths):
        raise ValueError('Use flat .py sources with distinct non-standard module names')
    names = [path.stem for path in paths]
    if len(set(names))!=len(paths) or '__main__' in names[:-1]:
        raise ValueError('Ambiguous source names')
    raw = [path.read_bytes() for path in paths]
    digest = tuple(hashlib.sha256(data).digest() for data in raw)

    def revision():
        return tuple(hashlib.sha256(path.read_bytes()).digest() for path in paths)

    locations = {name:index for index,name in enumerate(names)}
    tools = [Tool(name,1,1<<(index+1),3,.98,.65 if index else 0.)
             for index,name in enumerate(names)]
    job = Job(tools,tools[-1].output,6*len(paths) if budget is None else budget)
    verified = {}

    def invoke(index,query,ready):
        needed = imports(raw[index],paths[index].name)
        if not needed.issubset(locations):
            raise ValueError('Missing local source: '+str(sorted(needed-set(locations))))
        if any(locations[name]>=index for name in needed):
            raise ValueError('Order local modules before their dependents')
        missing = [locations[name] for name in sorted(needed) if name not in verified]
        if missing or query:
            return Need(sum(1<<(item+1) for item in missing))
        compile(raw[index],paths[index].name,'exec',dont_inherit=True)
        verified[names[index]] = raw[index]
        return True

    if revision()!=digest:
        raise RuntimeError('Input changed before execution')
    result = run(job,invoke,mode,revision)
    if result['success']:
        records = {('__main__.py' if name==names[-1] else name+'.py'):data for name,data in verified.items()}
        payload = archive_bytes(records)
        validate(payload,records)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            candidate = Path(folder)/'bundle.pyz'
            candidate.write_bytes(payload)
            validate(candidate.read_bytes(),records)
            if revision()!=digest:
                raise RuntimeError('Input changed during packaging')
            os.link(candidate,target)
        result['members'] = sorted(records)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sources',nargs='+',type=Path,help='Flat modules in dependency order, entry last')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--budget',type=int)
    parser.add_argument('--mode',choices=['68001','69001','direct','probe','threshold','conservative'],default='68001')
    args = parser.parse_args()
    result = build(args.sources,args.out,args.budget,args.mode)
    print(json.dumps(result,indent=2))
    return 0 if result['success'] else 2


if __name__=='__main__':
    raise SystemExit(main())
