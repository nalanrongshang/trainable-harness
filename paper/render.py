import os
import re
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

base = Path(__file__).resolve().parent
body = '\n'.join(path.read_text('utf8') for path in sorted(base.glob('0*.md')))
body = body.translate(str.maketrans({'ᵀ':'^T','−':'-','₁':'1','₂':'2','₃':'3'}))
pages = re.split('^## ',body,flags=re.M)[1:]
assert len(pages)==35
for face, name in [('body','Deng.ttf'),('bold','Dengb.ttf')]:
    pdfmetrics.registerFont(TTFont(face,os.environ.get('TH_'+face.upper(),'C:/Windows/Fonts/'+name)))
bodyfont = pdfmetrics.getFont('body').face.charToGlyph
missing = sorted({ch for ch in body if ord(ch) not in bodyfont and not ch.isspace()})
print('missing',missing)
width,height=A4
doc=canvas.Canvas(str(base/'trainable-harness.pdf'),pagesize=A4)
doc.setTitle('可独立训练的智能体执行控制器')
doc.setAuthor('Trainable Harness contributors')
ink='#102B40'
blue='#006C73'
muted='#52697A'
pale='#E9F4F2'
white='#FFFFFF'
margin=49
area=width-2*margin
def box(x,top,w,h,color):
    doc.setFillColor(HexColor(color))
    doc.rect(x,height-top-h,w,h,fill=1,stroke=0)
def draw(x,top,txt,size=11,face='body',color=ink,right=False):
    doc.setFillColor(HexColor(color))
    doc.setFont(face,size)
    method=doc.drawRightString if right else doc.drawString
    method(x,height-top,txt)
def line(x,top,end,y,color=blue,weight=1):
    doc.setStrokeColor(HexColor(color))
    doc.setLineWidth(weight)
    doc.line(x,height-top,end,height-y)
def group(num):
    return next(label for end,label in [(8,'研究问题与原理'),(16,'状态与动作价值'),(24,'在线实验与迁移'),(32,'证据边界与实验设计'),(35,'附录与文献')] if num<=end)
def footer(number):
    line(49,792,width-49,792,'#BECFD4',.6)
    draw(49,810,'TRAINABLE HARNESS     /     RESEARCH REPORT                                      2026.12',8,'bold',muted)
    draw(width-49,811,f'{number:02d}   /   37',10,'bold',blue,True)
box(0,0,width,height,ink)
box(48,54,5,42,'#62D1BE')
draw(66,70,'TRAINABLE HARNESS',15,'bold',white)
draw(66,92,'RESEARCH REPORT    /    01',10,'bold','#82D9C8')
draw(48,209,'可独立训练的',37,'bold',white)
draw(48,265,'智能体执行控制器',42,'bold',white)
draw(49,321,'从状态更新、预算规划到真实工具调用的对照研究',18,'body','#AFE4DC')
for i,name in enumerate(['公开状态','候选动作','共享评分','工具回执']):
    x=50+i*130
    if i<3:
        line(x+101,477,x+130,477,'#62D1BE',1.6)
    box(x,443,102,68,'#1C4559')
    draw(x+12,463,'0'+str(i+1),10,'bold','#62D1BE')
    draw(x+12,492,name,14,'bold',white)
line(491,511,491,550,'#62D1BE')
line(491,550,101,550,'#62D1BE')
line(101,550,101,511,'#62D1BE')
line(95,520,101,511,'#62D1BE')
line(107,520,101,511,'#62D1BE')
draw(238,575,'根据执行证据更新状态',11,'body','#AFE4DC')
draw(49,724,'Trainable Harness 研究项目',15,'bold',white)
draw(49,755,'2026 年 12 月 23 日     /     开源技术报告     /     MIT',11,'body','#AFE4DC')
doc.showPage()
draw(49,60,'目录',24,'bold')
draw(545,58,'CONTENTS',11,'bold',blue,True)
for index,page in enumerate(pages):
    col=index//18
    x=49+col*255
    top=107+37*(index%18)
    heading=page.splitlines()[0].split('　',1)[1]
    size=min(11.6,193/pdfmetrics.stringWidth(heading,'bold',1))
    draw(x,top,heading,size,'bold',ink)
    draw(x+226,top,str(index+3).zfill(2),10,'bold',blue,True)
    line(x,top+12,x+226,top+12,'#D9E6E5',.5)
    doc.linkAbsolute(heading,'s'+str(index+1),(x,height-top-8,x+225,height-top+14),thickness=0)
footer(2)
doc.showPage()

def wrap(content,size,face,maximum):
    result=[]
    current=''
    for part in re.findall(r'[a-zA-Z0-9_./-]+|.',content):
        if pdfmetrics.stringWidth(current+part,face,size)>maximum and current:
            if part in '，。；、）》」！？：%':
                current+=part
                part=''
            result.append(current)
            current=''
        current+=part
    if current:
        result.append(current)
    return result

def typeset(blocks,size,paint):
    top=113
    for block in blocks:
        if block.startswith('### '):
            if paint:
                draw(49,top+17,block[4:],size+2,'bold',blue)
            top+=size*2.6
        elif block.startswith('|'):
            rows=[row.strip('|').split('|') for row in block.splitlines()]
            rows.pop(1)
            weights=[max(pdfmetrics.stringWidth(s,'bold',1) for s in col)+2.4 for col in zip(*rows)]
            cellsize=min(10.4,area/sum(weights))
            for index,row in enumerate(rows):
                x=49
                if paint:
                    box(x,top,area,size*1.92,ink if index==0 else ('#F1F6F8' if index%2 else '#E6F1F0'))
                    for cell,weight in zip(row,weights):
                        draw(x+6,top+size*1.28,cell,cellsize,'body' if index else 'bold',ink if index else white)
                        x+=weight*area/sum(weights)
                top+=size*1.92
            top+=10
        else:
            quote=block.startswith('> ')
            caption=bool(re.match(r'表 \d+',block))
            font='body'
            grade=size*(.91 if quote else .84 if caption else 1)
            leading=grade*1.66
            lines=[part for item in block.splitlines() for part in wrap(item.removeprefix('> ').strip(),grade,font,area-(34 if quote else 6))]
            if quote:
                if paint:
                    box(49,top,area,leading*len(lines)+14,pale)
                    box(49,top,3,leading*len(lines)+14,blue)
                top+=7
            for phrase in lines:
                if paint:
                    draw(63 if quote else 49,top+grade,phrase,grade,font,blue if quote else muted if caption else ink)
                top+=leading
            top+=size*.89+(7 if quote else 0)
    return top

for num,page in enumerate(pages,1):
    title,content=page.strip().split('\n',1)
    title=title.split('　',1)[1]
    doc.bookmarkPage('s'+str(num))
    doc.addOutlineEntry(title,'s'+str(num))
    draw(49,42,f'{num:02d}    /    '+group(num),10,'bold',blue)
    draw(width-49,42,'TRAINABLE HARNESS     •     TECHNICAL REPORT',8,'bold',muted,True)
    draw(49,85,title,min(22,area/pdfmetrics.stringWidth(title,'bold',1)),'bold')
    blocks=content.strip().split('\n\n')
    size=13.0
    while typeset(blocks,size,False)>785:
        size-=.1
    bottom=typeset(blocks,size,True)
    assert size>=9.6,(num,size)
    charts={
        16:('图 2   共享预算下的交付数，横轴从零开始', [('原始目标',2245),('成本目标',2402),('强规则',2409)]),
        20:('图 3   主试验模型请求数，14 个现场', [('普通循环',40),('学习控制',15),('固定规则',15)]),
        23:('图 4   留出任务族后的动作一致数，共 37 次', [('B15',24),('B16',34),('强化规则',37)]),
        26:('图 5   新题试验模型请求数，10 个现场', [('普通循环',31),('学习控制',21),('强化规则',21)])}
    if num in charts:
        heading, values=charts[num]
        top=max(bottom+4,646)
        assert top+104<787, (num,top)
        draw(49,top+10,heading,10,'bold',blue)
        for index,(label,value) in enumerate(values):
            rowtop=top+23+index*25
            draw(49,rowtop+11,label,10)
            box(118,rowtop,374,13,pale)
            box(118,rowtop,374*value/max(amount for _,amount in values),13,[muted,blue,'#3F799D'][index])
            draw(539,rowtop+11,str(value),10,'bold',ink,True)
    footer(num+2)
    doc.showPage()
doc.save()
print(len(body),'characters',len(pages)+2,'pages')
