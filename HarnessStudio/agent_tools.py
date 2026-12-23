import codecs
import difflib
import json
import secrets
import threading
import time


def function(name, description, **fields):
    return dict(type='function', name=name, description=description,
                parameters=dict(type='object', properties={
                    field:dict(type='string',description=hint) for field,hint in fields.items()
                }, required=list(fields), additionalProperties=False))


PROJECT = [
    function('list_files','List text files in the authorized workspace.'),
    function('find_text','Search for a literal substring across project files.',text='Text to find'),
    function('read_file','Read a UTF-8 text file before editing it.',path='Relative path with forward slashes'),
    function('write_file','Propose creating or replacing a file. User reviews the diff before writing.',
             path='Relative path',content='Complete file text without markdown fences'),
    function('run_tests','Ask permission to run python -m unittest discover -v in this project.'),
    function('run_python','Ask permission to execute one existing Python file.',path='Relative .py path')
]
LABELS=dict(list_files='列出项目文件',find_text='搜索项目',read_file='读取文件',
            write_file='修改文件',run_tests='运行单元测试',run_python='运行 Python')


class Decisions:
    def __init__(self):
        self.lock=threading.Lock()
        self.pending={}

    def resolve(self,token,allow):
        with self.lock:
            state=self.pending.pop(token,None)
            if state is None:
                raise ValueError('此确认请求已结束。')
            state['allow']=allow is True
            state['event'].set()

    def confirm(self,emit,cancel,title,detail,button):
        token=secrets.token_hex(20)
        state=dict(event=threading.Event(),allow=False)
        with self.lock:
            self.pending[token]=state
        try:
            emit(approval=dict(token=token,title=title,detail=detail,button=button))
            deadline=time.monotonic()+300
            while not state['event'].wait(0.2):
                if cancel.is_set() or time.monotonic()>deadline:
                    return False
            return state['allow'] and not cancel.is_set()
        finally:
            with self.lock:
                self.pending.pop(token,None)


DECISIONS=Decisions()


class ProjectTools:
    def __init__(self,space,run,emit,cancel):
        self.space=space
        self.run=run
        self.emit=emit
        self.cancel=cancel
        self.read_versions={}
        self.blocked=set()

    def call(self,item):
        name=item.get('name')
        if name not in LABELS:
            raise ValueError('请求的工具不可用。')
        try:
            args=json.loads(item['arguments'])
            if not isinstance(args,dict) or any(not isinstance(value,str) for value in args.values()):
                raise ValueError('无效参数。')
            target=args.get('path','') or args.get('text','')
            self.emit(status=LABELS[name])
            if (name,target) in self.blocked:
                result={'denied':True}
            else:
                result=self.perform(name,args)
            if result.get('denied'):
                self.blocked.add((name,target))
            summary='已拒绝' if result.get('denied') else result.get('summary','已完成')
            self.emit(activity=dict(label=LABELS[name],target=target,summary=summary,
                                    detail=result.get('output') or result.get('diff') or ''))
        except (OSError,ValueError,KeyError,SyntaxError,TypeError) as error:
            result={'error':str(error).replace(str(self.space.root),'.')[:500]}
            self.emit(activity=dict(label=LABELS[name],target='',summary='失败',detail=result['error']))
        return dict(type='function_call_output',call_id=item['call_id'],
                    output=json.dumps(result,ensure_ascii=False))

    def perform(self,name,args):
        space=self.space
        if name=='list_files':
            files=space.files()
            return dict(files=files[:300],summary=f'列出 {min(300,len(files))} 个文件')
        if name=='find_text':
            needle=args['text'].casefold()
            if not needle or len(needle)>300:
                raise ValueError('搜索词需为 1 到 300 个字符。')
            hits=[]
            for filename in space.files():
                if self.cancel.is_set():
                    raise ValueError('已停止。')
                try:
                    lines=space.read(filename)['content'].splitlines()
                except (ValueError,OSError):
                    continue
                for number,line in enumerate(lines,1):
                    if needle in line.casefold():
                        hits.append(f'{filename}:{number} {line[:300]}')
                        if len(hits)>=40:
                            return dict(matches=hits,summary='前 40 处匹配')
            return dict(matches=hits,summary=f'{len(hits)} 处匹配')
        path=args.get('path','')
        if name=='read_file':
            data=space.read(path)
            text=data['content']
            if len(text)<=40000:
                self.read_versions[path]=data['version']
            return dict(content=text[:40000],truncated=len(text)>40000,
                        summary=f'读取 {min(len(text),40000)} 字符')
        if name=='write_file':
            return self.write(path,args['content'])
        if name=='run_tests':
            command=['-m','unittest','discover','-v']
            label='python -m unittest discover -v'
        elif name=='run_python' and path.lower().endswith('.py'):
            script=space.path(path)
            version=space.read(path)['version']
            command=[str(script)]
            label='python '+path
        else:
            raise ValueError('只允许运行项目中的 Python 文件或单元测试。')
        if not DECISIONS.confirm(self.emit,self.cancel,'运行本地代码？',
            f'{space.root}\n\n{label}\n\n将以你的系统权限运行，没有沙箱。输出会返回给当前模型。仅运行可信代码。','确认运行'):
            return dict(denied=True)
        if name=='run_python' and version!=space.read(path)['version']:
            raise ValueError('文件已变化，已取消运行。')
        result=self.run(command,space.root)
        output=result['output'].replace(str(space.root),'.')
        status=result['exit']
        space.logs=label+'\n'+output
        return dict(command=label,output=output,exit=status,summary='超时' if status is None else f'退出码 {status}')

    def write(self,name,text):
        space=self.space
        path=space.path(name)
        before=None
        old=''
        if path.exists():
            before=path.read_bytes()
            import hashlib
            if self.read_versions.get(name)!=hashlib.sha256(before).hexdigest():
                raise ValueError('请先完整读取当前版本的文件。')
            old=before.decode('utf-8-sig').replace('\r\n','\n')
        if not text.strip() or len(text)>40000:
            raise ValueError('不接受空文件或超过 4 万字符的写入。')
        text=text.replace('\r\n','\n')
        if old==text:
            return dict(summary='文件没有变化')
        if path.suffix.lower()=='.py':
            compile(text,name,'exec')
        if path.suffix.lower()=='.json':
            json.loads(text)
        after=text.encode()
        if before and b'\r\n' in before:
            after=after.replace(b'\n',b'\r\n')
        if before and before.startswith(codecs.BOM_UTF8):
            after=codecs.BOM_UTF8+after
        diff='\n'.join(difflib.unified_diff(old.split('\n'),text.split('\n'),
                                            fromfile=name,tofile=name,lineterm=''))
        if not DECISIONS.confirm(self.emit,self.cancel,'审阅修改 · '+name,diff,'应用修改'):
            return dict(denied=True)
        space.replace(name,before,after)
        space.undo=(space.undo+[(name,before,after)])[-20:]
        space.logs=''
        space.draft=None
        self.read_versions.pop(name,None)
        self.emit(changed=name)
        return dict(summary='已写入',diff=diff)
