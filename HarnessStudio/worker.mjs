import {pathToFileURL} from 'node:url'
import {join} from 'node:path'
import {createInterface} from 'node:readline'
const runtime = process.argv[2]
const {getLlama,LlamaChatSession} = await import(pathToFileURL(join(runtime,'node_modules/node-llama-cpp/dist/index.js')))
const llama = await getLlama({gpu:false, build:'never'})
const model = await llama.loadModel({modelPath:join(runtime,'coder.gguf')})
const context = await model.createContext({contextSize:6144,threads:6})
const sequence = context.getSequence()
const send = data => process.stdout.write(JSON.stringify(data)+'\n')
send({ready:true})
for await (const line of createInterface({input:process.stdin})) {
    let session
    try {
        const request=JSON.parse(line)
        await sequence.clearHistory()
        session=new LlamaChatSession({contextSequence:sequence,systemPrompt:request.system})
        if(model.tokenize(request.prompt).length>4250) throw Error('文件过长，请选择较短的文件，或精简指令。')
        const answer=await session.prompt(request.prompt,{
            temperature:0,maxTokens:1500,onTextChunk:chunk=>send({chunk})
        })
        send({answer})
    } catch(error) {send({error:error.message})}
    finally {session?.dispose({disposeSequence:false})}
}
await llama.dispose()
