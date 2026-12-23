'use strict'
let active
const threads=[]
const config=el('config')
let bridge=true, catalog=[], revision=0
function displayModel(info){
  provider=info
  const capable=info.cloud && info.config.protocol==='responses'
  for(const option of el('toolMode').options)option.disabled=!capable&&option.value!=='plain'
  el('toolMode').value=capable?'auto':'plain'
  el('modelName').textContent=info.label
  el('codeProvider').textContent=info.label
  el('connection').textContent=info.cloud?info.provider+' · 转发至供应商':'本机推理 · CPU'
  el('gpt').lastChild.textContent='供应商与模型'
  el('privacy').textContent=info.cloud?'当前对话和附加内容通过 '+info.provider+' 发送给供应商 · 请留意隐私及用量':'仅在本机处理 · 不会自动读取项目文件'
  controls()
}
function fields(){
  return {kind:bridge?'switch':'direct',base:el('base').value.trim(),protocol:el('protocol').value,
    name:el('providerName').value,key:bridge?'':el('secret').value,model:el('model').value.trim(),
    effort:el('effort').value,title:el('alias').value,window:el('window').value}
}
function choose(item){
  el('model').value=item.id||''
  el('alias').value=item.title||''
  el('window').value=item.window||''
  const levels=item.levels?.length?item.levels:['none','minimal','low','medium','high','xhigh','max']
  el('effort').replaceChildren(new Option('供应商默认',''),...levels.map(level=>new Option(level,level)))
  el('effort').value=item.effort||''
  for(const button of el('choices').children)button.classList.toggle('selected',button.title===item.id)
}
function renderChoices(){
  el('choices').replaceChildren()
  el('count').textContent=catalog.length?catalog.length+' 个可选':''
  for(const item of catalog){
    const button=node('button','',item.title)
    button.title=item.id
    button.onclick=()=>choose(item)
    el('choices').append(button)
  }
}
async function refreshCatalog(){
  const current=++revision
  el('feedback').textContent='正在读取模型列表…'
  try{
    const result=await api('catalog',fields())
    if(current!==revision)return
    catalog=result.models
    renderChoices()
    const entry=catalog.find(item=>item.id===el('model').value)
    if(entry)choose({...entry,effort:el('effort').value,title:el('alias').value||entry.title})
    else if(!el('model').value && catalog.length)choose(catalog[0])
    el('feedback').textContent=catalog.length?'':'暂无模型，请手动添加。'
  }catch(error){if(current===revision)el('feedback').textContent=error.message}
}
function selectRoute(useBridge){
  revision++
  bridge=useBridge
  const saved=provider.config?.kind===(bridge?'switch':'direct')?provider.config:null
  el('bridge').classList.toggle('selected',bridge)
  el('direct').classList.toggle('selected',!bridge)
  el('secret').value=''
  el('keyLabel').hidden=bridge
  el('feedback').textContent=''
  el('hint').textContent=bridge?'使用 CC Switch 当前的 Codex 供应商，无需复制密钥。模型选择会在本机保留。':'填写兼容接口的地址和专用密钥。自定义连接仅在本次服务运行期间有效。'
  el('base').value=bridge?'http://127.0.0.1:15721/v1':saved?.base||''
  el('providerName').value=bridge?'CC Switch':saved?.name||''
  el('protocol').value=saved?.protocol||'responses'
  for(const id of ['base','providerName','protocol'])el(id).disabled=bridge
  el('secret').placeholder=saved?'留空沿用该地址本次配置的密钥':'请填写此地址的 API Key'
  catalog=[]
  renderChoices()
  choose(saved?{...saved,id:saved.model}:{})
  if(bridge)refreshCatalog()
}
function modelDialog(){
  config.showModal()
  selectRoute(provider.config?.kind!=='direct')
}
async function configure(cloud){
  const feedback=el('feedback')
  const request=fields()
  if(cloud&&!bridge&&!request.key&&!(provider.config?.kind==='direct'&&provider.config.base===request.base)){
    feedback.textContent='请填写此供应商的 API Key。'
    return
  }
  revision++
  feedback.textContent=cloud?'正在测试 '+request.model+' …':'正在切换…'
  config.oncancel=event=>event.preventDefault()
  const enabled=config.querySelectorAll('button:enabled,input:enabled,select:enabled')
  for(const control of enabled)control.disabled=true
  try{
    const result=await api('configure',cloud?{...request,cloud}:{cloud})
    displayModel(result)
    newThread()
    config.close()
    toast(cloud?'连接成功 · '+result.tested:'已切换到本地模型')
  }catch(error){feedback.textContent=error.message}
  finally{
    config.oncancel=null
    for(const control of enabled)control.disabled=false
  }
}
el('base').oninput=()=>{
  revision++
  el('secret').value=''
  el('secret').placeholder='请填写新地址对应的 API Key'
  catalog=[]
  renderChoices()
  choose({})
}
el('model').oninput=()=>{
  el('alias').value=el('model').value
  el('window').value=''
  el('effort').value=''
  for(const button of el('choices').children)button.classList.toggle('selected',button.title===el('model').value)
}
el('bridge').onclick=()=>selectRoute(true)
el('direct').onclick=()=>selectRoute(false)
el('refreshCatalog').onclick=refreshCatalog
el('manual').onclick=()=>{choose({});el('model').focus()}
el('offline').onclick=()=>configure(false)
el('connect').onclick=()=>configure(true)
el('settings').onclick=el('gpt').onclick=modelDialog
el('cancelConfig').onclick=()=>config.close()
config.onclose=()=>{revision++;el('secret').value=''}
el('generalTab').onclick=()=>document.body.classList.add('general')
el('codeTab').onclick=()=>document.body.classList.remove('general')
function listThreads(){
  el('threads').replaceChildren()
  for(const thread of threads){
    const button=node('button',thread===active?'active':'',thread.title)
    button.onclick=()=>{if(!busy)showThread(thread)}
    el('threads').append(button)
  }
}
function showThread(thread){
  if(active) active.input=el('question').value
  active=thread
  el('turns').replaceChildren(thread.log)
  el('question').value=thread.input
  el('toolMode').value=el('toolMode').querySelector('[value="'+thread.mode+'"]').disabled?'plain':thread.mode
  modeChanged()
  el('welcome').hidden=!!thread.log.childNodes.length
  listThreads()
  renderDocs()
  bottom()
}
function newThread(){
  const thread={id:crypto.randomUUID(),input:'',mode:provider.config?.protocol==='responses'?'auto':'plain',docs:[],title:'新对话',log:node('div')}
  threads.unshift(thread)
  showThread(thread)
}
el('newChat').onclick=newThread
function modeChanged(){
  active.mode=el('toolMode').value
  el('projectPick').hidden=active.mode!=='project'
  el('question').placeholder=({auto:'询问问题，助手会按需联网…',web:'输入要联网核实的问题…',project:'描述要在当前项目中完成的任务…',plain:'输入问题，或将文件拖到这里…'})[active.mode]
}
el('toolMode').onchange=modeChanged
el('projectPick').onclick=()=>el('open').click()
function bottom(){el('feed').scrollTop=el('feed').scrollHeight}
function renderDocs(){
  const container=el('attachments')
  container.replaceChildren()
  for(const doc of active.docs){
    const item=node('div','row')
    const preview=node('button','',doc.name+' · '+doc.text.length+' 字符')
    preview.onclick=()=>modal(doc.name,doc.text,'关闭')
    const remove=node('button','','×')
    remove.title='移除资料'
    remove.onclick=()=>{if(!busy){active.docs=active.docs.filter(value=>value!==doc);renderDocs()}}
    item.append(preview,remove)
    container.append(item)
  }
}
function attach(files){
  task(async()=>{
    for(const file of files){
      if(active.docs.length>=5) throw Error('每个对话最多 5 份资料。')
      if(file.size>10*1024*1024) throw Error('每份资料最多 10 MB。')
      const bytes=await new Promise((resolve,reject)=>{
        const reader=new FileReader()
        reader.onload=()=>resolve(reader.result.split(',')[1])
        reader.onerror=()=>reject(Error('文件读取失败。'))
        reader.readAsDataURL(file)
      })
      const doc=await api('extract',{name:file.name,bytes})
      active.docs.push(doc)
      renderDocs()
    }
  })
}
el('attach').onclick=()=>el('upload').click()
el('upload').onchange=event=>{attach([...event.target.files]);event.target.value=''}
el('general').ondragover=event=>event.preventDefault()
el('general').ondrop=event=>{event.preventDefault();attach([...event.dataTransfer.files])}
for(const button of el('actions').children){
  button.onclick=()=>{
    if(busy)return
    if(button.dataset.mode){
      if(provider.config?.protocol!=='responses')return toast('此工具需要支持 Responses 的供应商，请切换模型。')
      el('toolMode').value=button.dataset.mode
      modeChanged()
    }
    el('question').value=button.dataset.text+'\n'+el('question').value
    el('question').focus()
  }
}
function outputTools(text){
  const row=node('div','row')
  const copy=node('button','','复制回答')
  copy.onclick=async()=>{await navigator.clipboard.writeText(text);toast('已复制回答')}
  const download=node('button','','导出 Markdown')
  download.onclick=()=>{
    const url=URL.createObjectURL(new Blob([text],{type:'text/markdown;charset=utf-8'}))
    const a=node('a')
    a.href=url
    a.download='Harness-'+Date.now()+'.md'
    a.click()
    setTimeout(()=>URL.revokeObjectURL(url),3000)
  }
  row.append(copy,download)
  return row
}
function renderAnswer(content,text){
  content.replaceChildren()
  const format=/\x60{3}[\w-]*\n([\s\S]*?)\x60{3}|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|\*\*([^*\n]+)\*\*|\x60([^\n\x60]+)\x60|^#{1,4} (.+)$/gm
  let offset=0
  for(const part of text.matchAll(format)){
    content.append(text.slice(offset,part.index))
    if(part[1]!==undefined)content.append(node('pre','snippet',part[1]))
    else if(part[3]){
      const link=node('a','inlineLink',part[2])
      link.href=part[3]
      link.target='_blank'
      link.rel='noopener noreferrer'
      content.append(link)
    }else if(part[5])content.append(node('code','',part[5]))
    else content.append(node('strong','',part[4]||part[6]))
    offset=part.index+part[0].length
  }
  content.append(text.slice(offset))
}
function chat(){
  if(generating){api('stop').catch(error=>toast(error.message));return}
  const text=el('question').value.trim()
  if(!text||busy)return
  task(async()=>{
    const {docs,log,id,mode}=active
    if(mode==='project'&&!await modal('允许本次任务访问项目？',project.root+'\n\n授权助手列出、搜索和读取项目中的文本文件。结果将通过 '+provider.provider+' 发送给模型。每次写入或运行代码前都会单独确认。','允许本次'))return
    if(provider.cloud&&docs.length&&!await modal('通过 '+provider.provider+' 发送资料？',docs.map(doc=>doc.name+'  ·  '+doc.text.length+' 字符').join('\n')+'\n\n本次会发送以上资料提取的文字、你的问题和近期对话。','确认发送'))return
    if(!log.childNodes.length){
      active.title=text.slice(0,26)
      listThreads()
    }
    el('question').value=''
    el('welcome').hidden=true
    generating=true
    controls()
    log.append(node('div','user',text))
    if(docs.length)log.append(node('div','fileNote',docs.map(doc=>doc.name).join(' · ')))
    const reply=node('div','reply')
    const caption=node('div','caption')
    const img=node('img')
    img.src='mark.svg'
    const status=node('small','','准备中…')
    caption.append(img,'Harness',node('small','',provider.label),status)
    const content=node('div','answer')
    const steps=node('div','steps')
    const sources=node('div','sources')
    reply.append(caption,steps,content,sources)
    log.append(reply)
    bottom()
    const references=[]
    let modified=''
    try{
      const result=await api('chat',{provider:provider.identity,text,docs,session:id,mode,authorized:mode==='project'},async event=>{
        if(event.status)status.textContent=event.status+'…'
        if(event.approval){
          const request=event.approval
          status.textContent='等待你确认…'
          const allow=await modal(request.title,request.detail,request.button)
          await api('decision',{token:request.token,allow})
        }
        if(event.activity){
          const {label,target,summary,detail}=event.activity
          const item=node(detail?'details':'div','step')
          item.append(node(detail?'summary':'span','',[label,target,summary].filter(Boolean).join(' · ')))
          if(detail)item.append(node('pre','',detail))
          steps.append(item)
          bottom()
        }
        if(event.roundDone)content.textContent=''
        if(event.changed)modified=event.changed
        if(event.source){
          const {title,url}=event.source
          const address=new URL(url)
          if(['https:','http:'].includes(address.protocol)){
            references.push(title+' — '+url)
            const link=node('a','source',references.length+' · '+title)
            link.href=url
            link.title=address.hostname
            link.rel='noreferrer noopener'
            link.target='_blank'
            sources.append(link)
          }
        }
        if(event.chunk){
          const feed=el('feed')
          const follow=feed.scrollHeight-feed.scrollTop-feed.clientHeight<80
          content.append(event.chunk)
          if(follow)bottom()
        }
      })
      status.remove()
      renderAnswer(content,result.answer)
      const details=node('details')
      details.append(node('summary','','B13 · 执行记录'),result.trace.events.map(step=>step[0]).join(' → '))
      reply.append(outputTools(result.answer+(references.length?'\n\n## 来源\n\n'+references.join('\n\n'):'')),details)
    }catch(error){
      status.remove()
      reply.append(node('div','bad','未完成 · '+error.message))
      el('question').value=text
    }finally{
      if(modified){
        discard('项目已修改，请重新生成提案')
        await load(await api('info'),modified)
        el('outcome').textContent='项目已修改'
        const undo=node('button','','撤销上次修改')
        undo.onclick=()=>el('undo').click()
        reply.append(undo)
      }
    }
    bottom()
  })
}
el('submit').onclick=chat
el('question').onkeydown=event=>{
  if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();chat()}
}
el('help').onclick=()=>modal('使用 Harness Studio','输入框下方可切换工具模式。「自动联网」允许模型按需搜索。「联网搜索」要求返回搜索记录。「纯对话」关闭工具。\n\n「项目任务」可点击项目名切换目录，授权后模型能检索和读取文件，写入和运行前另行确认。Python 在当前用户权限下执行，没有沙箱。项目任务不启用网页搜索。\n\n工具需要支持相应能力的 Responses 接口。上传的附件会随当前对话发送。刷新前请导出重要回答。','知道了')
newThread()
task(async()=>{
  displayModel(await api('settings'))
  modeChanged()
  await load(await api('info'),'calculator.py')
})
