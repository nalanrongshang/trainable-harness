import random
from control import Task, Tool

CASES = ('normal','loss','cost','shift')
FILES = ([(1,2),(1,4),(1,2),(1,4),(6,8),(6,8),(8,16),(6,16)],16)


def graph(rng,large):
    size = 7 if large else rng.randint(4,5)
    layout = []
    for target in range(1,size+1):
        if target<=2:
            needs = 1
        elif target==size:
            needs = (1<<(target-1)) | (1<<(target-2))
        else:
            needs = 1<<rng.randrange(1,target)
            if rng.random()<.55:
                needs |= 1<<rng.randrange(1,target)
        layout.append((needs,1<<target))
    for _ in range(4 if large else 3):
        target = rng.randint(1,size)
        needs = 1<<rng.randrange(target)
        if target==size:
            needs |= 1<<rng.randrange(1,target)
        layout.append((needs,1<<target))
    rng.shuffle(layout)
    return layout,1<<size


def problem(seed,case,group):
    rng = random.Random(seed)
    layout,goal = FILES if group=='disk' else graph(rng,group=='large')
    tools,hidden = [],[]
    for needs,output in layout:
        cost,check = rng.randint(1,3),rng.randint(1,2)
        prior = rng.uniform(.45,.98)
        loss = rng.uniform(.05,.40)
        if case=='loss':
            loss += .40
        if case=='cost':
            check += 2
        tools.append(Tool(needs,output,cost,check,prior,loss))
        chance = 1.43-prior if case=='shift' else prior
        hidden.append((rng.random()<chance,rng.random()<loss))
    budget = rng.randint(9,14) if group=='large' else rng.randint(7,12)
    return Task(tools,goal,budget),hidden


def receipt(hidden,index,checking):
    success,lost = hidden[index]
    return success if checking or not lost else None
