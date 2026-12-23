const {chromium}=require('playwright-core')
const {spawn}=require('node:child_process')
const {once}=require('node:events')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const os=require('node:os')
async function check(){
  const folder=fs.mkdtempSync(path.join(os.tmpdir(),'harness-tools-'))
  const target=path.join(folder,'addition.py')
  const original='def add(a, b):\n    return a - b\n'
  fs.writeFileSync(target,original)
  fs.writeFileSync(path.join(folder,'test_add.py'),'import unittest\nfrom addition import add\nclass Tests(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(8, 2), 10)\n')
  const server=spawn('python',['-X','utf8','-c',"import studio,sys; original=studio.Workspace; studio.Workspace=lambda _:original(studio.Path(sys.argv[1]));studio.main()",folder,'--server'],{stdio:['ignore','pipe','inherit']})
  let browser,page
  try{
    const url=String((await once(server.stdout,'data'))[0]).trim()
    browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true})
    page=await browser.newPage({viewport:{width:1366,height:840}})
    page.setDefaultTimeout(100000)
    page.on('pageerror',error=>console.error(error))
    await page.goto(url)
    await page.locator('#toolMode:enabled').waitFor()
    await page.screenshot({path:'home-tools.png'})
    if(!process.argv.includes('--project')){
      await page.selectOption('#toolMode','web')
      await page.fill('#question','联网查找 Python 官方教程，给出来源链接并用一句话说明。')
      await page.click('#submit')
      await page.locator('#question:enabled').waitFor()
      console.log(await page.locator('#turns').innerText())
      assert(await page.locator('#turns a.source').count()>0)
      await page.screenshot({path:'web-live.png'})
      await page.click('#newChat')
    }
    await page.selectOption('#toolMode','project')
    await page.fill('#question','请先运行单元测试。根据错误读取需要的文件，只修改 addition.py，做最小修复。然后再次运行测试验证。')
    await page.click('#submit')
    await page.click('#modal .primary')
    for(let step=0;step<9;step++){
      await page.locator('#modal[open], #question:enabled').first().waitFor()
      if(!await page.locator('#modal').isVisible())break
      const title=await page.locator('#modal h2').innerText()
      const detail=await page.locator('#modal p').innerText()
      console.log(title,detail.slice(0,200))
      if(title.includes('审阅')){
        assert(title.endsWith('addition.py'))
        assert(detail.includes('+    return a + b'))
        assert(detail.split('\n').filter(line=>line.startsWith('+')&&!line.startsWith('+++')).length===1)
      }else{
        assert(detail.includes('python -m unittest discover -v'))
        assert([original,original.replace('a - b','a + b')].includes(fs.readFileSync(target,'utf8')))
      }
      await page.click('#modal .primary')
      await page.locator('#modal').waitFor({state:'hidden'})
    }
    console.log(await page.locator('#turns').innerText())
    await page.screenshot({path:'project-live.png'})
    const steps=await page.locator('#turns .steps').innerText()
    assert(steps.includes('退出码 1')&&steps.includes('退出码 0'))
    assert.equal(fs.readFileSync(target,'utf8'),original.replace('a - b','a + b'))
    await page.locator('#turns').getByText('撤销上次修改').click()
    await page.click('#modal .primary')
    await page.locator('#toast').filter({hasText:'已撤销'}).waitFor()
    assert.equal(fs.readFileSync(target,'utf8'),original)
    console.log('Passed')
  }catch(error){
    if(page)console.log((await page.locator('body').innerText()).slice(-1400))
    throw error
  }finally{
    if(browser)await browser.close()
    server.kill()
    fs.rmSync(folder,{recursive:true,force:true})
  }
}
check().catch(error=>{console.error(error);process.exitCode=1})
