import base64
import io
import json
from unittest.mock import patch

import httpx
from docx import Document
import studio
from assistant_core import Assistant, extract

client=httpx.Client
requests=[]


def reply(request):
    assert str(request.url)=='https://api.openai.com/v1/responses'
    payload=json.loads(request.content)
    requests.append(payload)
    assert payload['store'] is False
    if request.headers['authorization']=='Bearer invalid':
        return httpx.Response(401,json={'error':{'message':'secret-redacted'}})
    if not payload.get('stream'):
        return httpx.Response(200,json={'id':'resp_test','status':'completed','model':payload['model'],
            'output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':'OK'}]}]})
    events=[dict(type='response.output_text.delta',delta='回复'),dict(type='response.completed',response={})]
    return httpx.Response(200,headers={'content-type':'text/event-stream'},
                          content=''.join('data: '+json.dumps(item)+'\n\n' for item in events).encode())


class MockClient(client):
    def __init__(self,**kwargs):
        super().__init__(transport=httpx.MockTransport(reply),**kwargs)


with patch('httpx.Client',MockClient), patch('providers.persist'), patch('providers.restore',return_value=None):
    app=Assistant()
    config=dict(cloud=True,key='invalid',model=app.model)
    try:
        app.configure(config)
        raise AssertionError()
    except ValueError as error:
        assert '401' in str(error) and 'secret-redacted' not in str(error)
    assert not app.cloud
    config['key']='test-only'
    assert app.configure(config)['cloud']
    records=[]
    app.chat(dict(text='问题',session='abc',docs=[dict(name='附件',text='内容')]),
             lambda **event:records.append(event),None)
    assert records[-1]['answer']=='回复' and any(event.get('chunk')=='回复' for event in records)
    assert '附件' in requests[-1]['input'][0]['content'] and 'calculator.py' not in requests[-1]['input'][0]['content']
    app.chat(dict(text='其他',session='xyz'),lambda **event:None,None)
    assert '附件' not in requests[-1]['input'][0]['content']
    assert app.credentials({'base':'https://example.org/v1','kind':'direct'}, {})==''
    assert app.credentials({'kind':'switch'}, {'key':'test-only'})==''
    assert not app.configure(dict(cloud=False))['hasKey']

document=Document()
document.add_paragraph('第一段')
document.add_table(1,1).cell(0,0).text='第二段'
buffer=io.BytesIO()
document.save(buffer)
assert '第二段' in extract(dict(name='test.docx',bytes=base64.b64encode(buffer.getvalue())))['text']
print('Mock Responses API, error handling, isolation and DOCX passed')
