import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx


BRIDGE = 'http://127.0.0.1:15721/v1'
OFFICIAL = 'https://api.openai.com/v1'
SETTINGS = Path(os.environ.get('LOCALAPPDATA',Path.home()))/'HarnessStudio'/'route.json'
CATALOG = Path.home()/'.codex'/'cc-switch-model-catalog.json'
EFFORTS = ('none','minimal','low','medium','high','xhigh','max','ultra','persistent')


def models():
    try:
        entries = json.loads(CATALOG.read_text('utf-8-sig'))['models']
        return [dict(id=entry['slug'],title=entry.get('display_name') or entry['slug'],
                     window=entry.get('context_window') or 0,
                     levels=[item['effort'] for item in entry.get('supported_reasoning_levels',[])
                             if item.get('effort') in EFFORTS]) for entry in entries[:300]]
    except (OSError,KeyError,ValueError,TypeError,AttributeError):
        return []


def endpoint(address):
    address = address.strip().rstrip('/')
    parsed = urlsplit(address)
    local = parsed.hostname in ('localhost','127.0.0.1','::1')
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or '\\' in address or any(char.isspace() for char in address)
            or parsed.scheme!='https' and not (local and parsed.scheme=='http')):
        raise ValueError('请填写 HTTPS 接口根地址。本机代理也可使用 HTTP。')
    if address.endswith(('/responses','/chat/completions','/models')):
        raise ValueError('请填写接口根地址，移除末尾的具体请求路径。')
    return address


def route(data):
    kind=data.get('kind','direct')
    if kind not in ('switch','direct'):
        raise ValueError('请选择 CC Switch 或自定义接口。')
    bridge=kind=='switch'
    base=BRIDGE if bridge else endpoint(data.get('base',OFFICIAL))
    protocol='responses' if bridge else data.get('protocol','responses')
    model=data['model'].strip()
    effort=data.get('effort','')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9:_.@/+-]{0,159}',model):
        raise ValueError('请填写有效的实际请求模型 ID。')
    if protocol not in ('responses','chat') or effort and effort not in EFFORTS:
        raise ValueError('请检查请求协议和思考等级。')
    return dict(kind=kind,base=base,protocol=protocol,model=model,effort=effort,
                name='CC Switch' if bridge else data.get('name','').strip()[:70] or urlsplit(base).hostname,
                title=data.get('title','').strip()[:80] or model,
                window=max(0,min(int(data.get('window') or 0),10000000)))


def persist(config):
    SETTINGS.parent.mkdir(parents=True,exist_ok=True)
    temp=SETTINGS.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(config,ensure_ascii=False),'utf-8')
    temp.replace(SETTINGS)


def restore():
    try:
        saved=json.loads(SETTINGS.read_text('utf-8'))
        if saved.get('kind')=='switch':
            return route(saved)
    except (OSError,ValueError,AttributeError,KeyError,TypeError):
        pass
    return None


def headers(config,key):
    if config['kind']=='switch':
        return {}
    if not key or not key.isascii() or any(char.isspace() for char in key):
        raise ValueError('请填写此地址对应的 API Key。')
    return {'Authorization':'Bearer '+key}


def check_status(response):
    if response.is_success:
        return
    hints={401:'请核对 API Key。',403:'请检查供应商权限。',404:'请检查接口根地址和模型 ID。',
           429:'请检查可用额度和频率。',400:'请检查模型名称、协议和思考等级。'}
    raise ValueError(f'请求失败（{response.status_code}）'+hints.get(response.status_code,'请检查服务状态。'))


def available(config,key):
    if config['kind']=='switch':
        return models()
    with httpx.Client(follow_redirects=False,timeout=15) as client:
        response=client.get(config['base']+'/models',headers=headers(config,key))
        check_status(response)
        try:
            return [dict(id=item['id'],title=item['id'],window=0,levels=[])
                    for item in response.json()['data'][:500] if isinstance(item.get('id'),str)]
        except (ValueError,KeyError,TypeError,AttributeError):
            raise ValueError('供应商未提供标准模型列表，请手动添加。') from None


def complete(config,key,system,prompt,emit,cancel,testing=False,turn=None):
    chat=config['protocol']=='chat'
    url=config['base']+('/chat/completions' if chat else '/responses')
    request=dict(model=config['model'],stream=True)
    question=dict(role='user',content=prompt)
    if chat:
        request['messages']=[dict(role='system',content=system),question]
        if config['effort']:
            request['reasoning_effort']=config['effort']
    else:
        request.update(instructions=system,input=[question],store=False)
        if turn is not None:
            request.update(input=turn.inputs,tools=turn.tools,tool_choice=turn.choice)
        if config['effort']:
            request['reasoning']=dict(effort=config['effort'])
    pieces=[]
    finished=False
    reported=''
    if not testing:
        emit(status='正在连接 '+config['name'])
    try:
        with httpx.Client(follow_redirects=False,trust_env=config['kind']!='switch',
                          timeout=httpx.Timeout(120,connect=15)) as client:
            with client.stream('POST',url,headers=headers(config,key),json=request) as response:
                check_status(response)
                for line in response.iter_lines():
                    if not testing and cancel.is_set():
                        raise ValueError('生成已停止。')
                    if not line.startswith('data:'):
                        continue
                    raw=line[5:].strip()
                    if raw=='[DONE]':
                        break
                    event=json.loads(raw)
                    if event.get('error') or event.get('type') in ('error','response.incomplete','response.failed'):
                        raise ValueError('供应商没有完整返回内容，请检查模型和请求参数。')
                    chunk=''
                    if turn is not None:
                        turn.event(event,emit)
                    if chat:
                        reported=event.get('model') or reported
                        choices=event.get('choices')
                        if not choices:
                            continue
                        choice=choices[0]
                        chunk=choice.get('delta',{}).get('content')
                        finished=choice.get('finish_reason')=='stop'
                    elif event.get('type')=='response.output_text.delta':
                        chunk=event.get('delta')
                    elif event.get('type')=='response.completed':
                        result=event.get('response') or {}
                        reported=result.get('model','')
                        finished=result.get('status','completed')=='completed'
                    if chunk:
                        pieces.append(chunk)
                        if not testing:
                            emit(chunk=chunk)
                    if finished:
                        break
        answer=''.join(pieces)
        if turn is not None and finished and turn.calls:
            return answer
        if not finished or not answer.strip():
            raise ValueError('没有收到完整的流式回复，请核对接口协议。')
        return (reported or config['model']) if testing else answer
    except httpx.HTTPError:
        raise ValueError('无法连接 CC Switch，请确认本机代理已启动。' if config['kind']=='switch'
                         else '接口连接失败，请核对请求地址和网络。') from None
    except (json.JSONDecodeError,TypeError,KeyError,AttributeError):
        raise ValueError('无法解析回复，请检查所选协议。') from None
