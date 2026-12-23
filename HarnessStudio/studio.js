'use strict'
const el = id => document.getElementById(id)
const icons = {
 folder:'M3 6V4h7l3 3h8v13H3V6M3 10h18', down:'m6 9 6 6 6-6', arrow:'M4 12h16m-6-6 6 6-6 6',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3l-1 1v1m0 3h.01',
 plus:'M5 12h14M12 5v14', refresh:'M20 10a8 8 0 1 0-1 7M20 4v6h-6',
 undo:'M9 5 3 11l6 6M3 11h12a6 6 0 0 1 6 6v2',panel:'M2 4h20v16H2zM9 4v16',
 code:'m6 7-5 5 5 5m12-10 5 5-5 5M14 4l-4 16',copy:'M8 8h12v13H8zM15 8V3H3v13h5',
 run:'M6 4v16l14-8z',term:'m4 5 7 7-7 7m9-1h7',test:'M9 3h6m-5 0v7L4 20h16l-6-10V3M8 14h8',
 spark:'M10 3Q9 12 2 13q7 1 8 9 1-8 8-9-7-1-8-10ZM18 2v6m-3-3h6',
 write:'M12 5H4v15h15v-8M9 15l1-4L19 2l3 3-9 9z',send:'M12 20V4m-7 7 7-7 7 7',
 cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14',stop:'M6 6h12v12H6z'
}
function node(tag, cls='', content=''){
  const elem=document.createElement(tag)
  elem.className=cls
  elem.textContent=content
  return elem
}
function icon(name){
  const holder=node('b')
  holder.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>'
  return holder
}
document.querySelectorAll('[data-icon]').forEach(elem=>elem.replaceWith(icon(elem.dataset.icon)))
const token = location.hash.slice(1) || sessionStorage.getItem('studio')
sessionStorage.setItem('studio',token)
history.replaceState(null,'','/')
let project={}, file='', current={}, isNew=false, mode='edit', busy=false, generating=false, draft=null, toastTimer, provider={}
function toast(text){
  clearTimeout(toastTimer)
  el('toast').textContent=text
  el('toast').hidden=false
  toastTimer=setTimeout(()=>el('toast').hidden=true,4500)
}
function modal(title,description,yes='确定',input=false){
  const box=el('modal')
  box.querySelector('h2').textContent=title
  box.querySelector('p').textContent=description
  box.querySelector('.primary').textContent=yes
  el('newname').hidden=!input
  el('newname').value=''
  box.returnValue=''
  box.showModal()
  if(input) el('newname').focus()
  return new Promise(resolve=>box.onclose=()=>resolve(box.returnValue==='ok'))
}
async function api(action,data={},progress=()=>{}){
  const response=await fetch('/api',{method:'POST',headers:{'X-Studio':token,'Content-Type':'application/json'},
    body:JSON.stringify({uid:project.uid,action,...data})})
  if(!response.ok) throw Error('连接失效，请重新启动工作台。')
  let buffer='',last
  for await(const part of response.body.pipeThrough(new TextDecoderStream())){
    const lines=(buffer+part).split('\n')
    buffer=lines.pop()
    for(const line of lines){
      last=JSON.parse(line)
      if(last.error) throw Error(last.error)
      await progress(last)
    }
  }
  if(!last) throw Error('服务连接已中断。')
  return last
}
function controls(){
  for(const button of document.querySelectorAll('#tree button,#suggestions button,#actions button,#threads button'))button.disabled=busy
  for(const id of ['open','create','refresh','edit','ask','reset','prompt','test','fix']){
    el(id).disabled=busy
  }
  el('run').disabled=busy||isNew||!file.endsWith('.py')
  el('fix').disabled=el('run').disabled
  el('undo').disabled=busy||!project.undo
  el('undo').title=project.undo||'仅保留当前项目本次会话的修改'
  el('send').disabled=busy&&!generating
  el('send').title=generating?'停止生成':'发送任务'
  el('send').replaceChildren(icon(generating?'stop':'send'))
  el('state').textContent=generating?'生成中':busy?'处理中':provider.cloud?'云端运行':'本地运行'
  for(const id of ['settings','generalTab','codeTab','gpt','newChat','attach','question','projectPick','toolMode']) el(id).disabled=busy
  el('submit').disabled=busy&&!generating
  el('submit').replaceChildren(icon(generating?'stop':'send'))
}
async function task(fn){
  if(busy) return
  busy=true
  controls()
  try{await fn()}catch(error){toast(error.message)}
  finally{busy=false;generating=false;controls()}
}
function syntax(code){
  const root=el('source')
  root.replaceChildren()
  const pattern=/(#.*|\/\/.*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|function|import|if|elif|else|return|from|in|not|for|while|try|except|raise|as|with|const|let|var|async|await|export|new|true|false|null|None|True|False)\b|\b\d+(?:\.\d+)?\b|\b\w+(?=\())/g
  const fragment=document.createDocumentFragment()
  code.split('\n').forEach((line,index)=>{
    const row=node('div')
    row.append(node('label','',index+1))
    let pos=0
    for(const match of line.matchAll(pattern)){
      const item=match[0]
      const cls=/^[#/]/.test(item)?'comment':/^["']/.test(item)?'str':/^\d/.test(item)?'num':line[match.index+item.length]==='('?'fn':'kw'
      row.append(line.slice(pos,match.index),node('span',cls,item))
      pos=match.index+item.length
    }
    row.append(line.slice(pos))
    fragment.append(row)
  })
  root.append(fragment)
  root.scrollTo(0,0)
}
function setMode(value){
  mode=value
  for(const id of ['edit','ask']) el(id).classList.toggle('selected',mode===id)
}
function suggestions(){
  const list=el('suggestions')
  list.replaceChildren()
  function offer(symbol,label,text,kind){
    const button=node('button')
    button.append(icon(symbol),node('span','',label),icon('arrow'))
    button.onclick=()=>{if(!busy){setMode(kind);el('prompt').value=text;send()}}
    list.append(button)
  }
  if(!file){
    const button=node('button','','＋ 新建一个代码文件')
    button.onclick=()=>el('create').click()
    list.append(button)
    setMode('ask')
    return
  }
  if(isNew){
    offer('write','生成一个最小可运行示例','请为当前文件写一个简单的 Hello World 示例。','edit')
    return
  }
  if(file==='calculator.py' && current.content.includes('sum(numbers) / len(numbers)') && !current.content.includes('return 0')){
    offer('write','修复空列表导致的除零错误','修复 average 函数，让空列表返回 0，保留原有功能。','edit')
  }else offer('write','为当前代码添加注释','给关键逻辑添加简短中文注释，保留原有功能。','edit')
  offer('book','解释这个文件的工作原理','用中文简要说明这个文件的作用、输入和输出。','ask')
  offer('test','检查可能遗漏的边界情况','检查代码可能遗漏的边界情况，举出一组具体的测试输入。','ask')
}
async function select(name,newFile=false){
  const next=name&&!newFile?await api('read',{file:name}):{content:''}
  current=next
  file=name
  isNew=newFile
  el('filename').textContent=name||'未选择文件'
  el('filename').title=name
  el('target').textContent=name?(isNew?'＋ 新建  ':'@  ')+name:'未附加文件'
  el('target').title=name
  el('copy').disabled=!current.content
  syntax(!name?'请打开项目或新建文件':isNew?'请在右侧描述要生成的代码':current.content)
  for(const button of el('tree').children) button.classList.toggle('active',button.title===name)
  suggestions()
  if(isNew) setMode('edit')
}
async function load(info,preferred){
  project=info
  el('project').textContent=info.name||info.root
  el('open').title='打开项目  ·  '+info.root
  el('projectPick').textContent=info.name||info.root
  el('projectPick').title='选择项目 · '+info.root
  el('tree').replaceChildren()
  for(const name of info.files){
    const button=node('button')
    button.title=name
    button.append(icon('code'),node('span','',name))
    button.onclick=()=>task(()=>select(name))
    el('tree').append(button)
  }
  await select(info.files.includes(preferred)?preferred:info.files[0]||'')
}
function scroll(){el('chat').scrollTop=el('chat').scrollHeight}
function reset(){
  el('fix').hidden=true
  draft=null
  el('messages').replaceChildren()
  el('intro').hidden=false
  el('prompt').value=''
  el('log').textContent='等待运行。可运行当前 Python 文件或项目单元测试。'
  el('outcome').textContent=''
  setMode(file?'edit':'ask')
  suggestions()
}
function discard(text){
  if(draft) draft.replaceWith(node('div','notice',text))
  draft=null
}
function showDraft(box,proposal){
  box.replaceChildren(node('strong','',proposal.file))
  const diff=node('div','diff')
  for(const line of proposal.diff){
    const cls={'+':'plus','-':'minus','@':'range'}[line[0]]||''
    diff.append(node('div',cls,line||' '))
  }
  const row=node('div','row')
  const accept=node('button','primary','应用修改')
  const reject=node('button','','放弃')
  draft=row
  row.append(accept,reject)
  box.append(diff,row)
  reject.onclick=()=>{if(!busy)discard('已放弃，文件未变更')}
  accept.onclick=()=>task(async()=>{
    const info=await api('apply',{id:proposal.id})
    discard('已写入 '+proposal.file+'，可从左下角撤销。')
    await load(info,proposal.file)
    el('fix').hidden=true
    el('outcome').className=''
    el('outcome').textContent='代码已变更，待验证'
    if(file.endsWith('.py')){
      const verify=node('button','','运行项目测试 →')
      verify.onclick=()=>el('test').click()
      box.append(verify)
    }
    scroll()
  })
}
function send(){
  if(generating){api('stop').catch(error=>toast(error.message));return}
  const text=el('prompt').value.trim()
  if(!text||busy) return
  if(mode==='edit'&&!file) return toast('请先选择或新建文件。')
  if(isNew && mode==='ask') return toast('请使用修改模式创建文件。')
  task(async()=>{
    if(provider.cloud&&!await modal('通过 '+provider.provider+' 发送？','将发送任务、近期编程对话、当前文件 '+file+'、匹配的测试文件片段和最近的运行输出。请先确认没有敏感信息。','发送'))return
    if(draft && !await modal('开始新任务？','当前待审阅的提案将失效。','继续')) return
    discard('已被新任务替代')
    generating=true
    controls()
    el('intro').hidden=true
    el('prompt').value=''
    const caption=node('div','caption')
    const brand=node('img')
    brand.src='mark.svg'
    caption.append(brand,'Harness',node('small','',file))
    const reply=node('div','reply')
    const status=node('div','notice','准备中…')
    const content=node('div')
    reply.append(caption,status,content)
    el('messages').append(node('div','user',text),reply)
    scroll()
    try{
      const result=await api('ask',{provider:provider.identity,mode,file,new:isNew,text,version:current.version},event=>{
        if(event.status) status.textContent=event.status+'…'
        if(event.chunk){
          status.textContent=provider.label+' 生成中…'
          content.append(event.chunk)
          scroll()
        }
      })
      const trace=node('details')
      trace.append(node('summary','','B13 · '+result.trace.events.length+' 步 · 查看执行记录'))
      for(const [name,action,ok,left] of result.trace.events){
        trace.append(node('div','',name+'  ·  剩余预算 '+left))
      }
      status.replaceWith(trace)
      if(result.proposal) showDraft(content,result.proposal)
      else content.textContent=result.answer
    }catch(error){
      status.className='bad'
      status.textContent='未完成 · '+error.message
      el('prompt').value=text
    }
    scroll()
  })
}
function execute(action){
  return task(async()=>{
    const label=action==='test'?'项目内的 unittest 测试':file
    if(!await modal('运行本地代码？',project.root+'\n\n将以当前 Windows 用户的权限执行'+label+'。程序没有沙箱，请只运行你信任的代码。','确认运行')) return
    el('console').classList.remove('closed')
    el('fix').hidden=true
    el('outcome').textContent=''
    el('log').textContent='运行中…'
    const result=await api(action,{file,version:current.version,confirmed:true})
    el('log').textContent='> '+result.command+'\n\n'+result.output
    el('fix').hidden=result.exit===0
    el('outcome').className=result.exit===0?'':'bad'
    el('outcome').textContent=result.exit===null?'超时':result.exit?'失败 · '+result.exit:action==='test'&&/Ran 0 tests/.test(result.output)?'未找到测试':'成功'
    el('log').scrollTop=el('log').scrollHeight
  })
}
el('open').onclick=()=>task(async()=>{
  if((project.undo||draft)&&!await modal('切换项目？','切换后将清除对话、提案和本次撤销记录。已写入的文件会保留。','继续'))return
  const info=await api('open')
  if(!info.cancelled){reset();await load(info)}
})
el('create').onclick=()=>task(async()=>{
  if(!await modal('新建文件','填写项目内的文件名。生成代码并应用后才会写入磁盘。','开始',true))return
  const name=el('newname').value.trim().replaceAll('\\','/')
  if(!name||project.files.includes(name)) return toast('请输入尚未使用的文件名。')
  await select(name,true)
})
el('refresh').onclick=()=>task(async()=>load(await api('info'),file))
el('undo').onclick=()=>task(async()=>{
  if(!await modal('撤销上次修改？','将还原 '+project.undo+'。若该文件由助手新建，撤销会删除它。','撤销'))return
  const info=await api('undo',{file:project.undo})
  discard('已失效')
  await load(info,info.changed)
  el('fix').hidden=true
  el('outcome').className=''
  el('outcome').textContent='已撤销，待验证'
  toast('已撤销 '+info.changed)
})
el('reset').onclick=()=>task(async()=>{await api('reset');reset()})
el('edit').onclick=()=>setMode('edit')
el('ask').onclick=()=>setMode('ask')
el('send').onclick=send
el('prompt').onkeydown=event=>{
  if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();send()}
}
el('run').onclick=()=>execute('run')
el('fix').onclick=()=>{
  setMode('edit')
  el('prompt').value='根据最近的运行报错和测试要求，修复当前文件，保留原有功能。'
  send()
}
el('test').onclick=()=>execute('test')
el('copy').onclick=async()=>{await navigator.clipboard.writeText(current.content);toast('已复制源代码')}
el('toggle').onclick=()=>{
  const main=document.querySelector('main')
  const hide=getComputedStyle(document.querySelector('aside')).display!=='none'
  main.className=hide?'hide':'show'
}
el('collapse').onclick=()=>el('console').classList.toggle('closed')
setInterval(()=>api('ping').catch(()=>el('state').textContent='已断开，请重启'),20000)
