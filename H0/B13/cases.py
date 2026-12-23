"""Paired task generation. Only the environment receives the hidden tuple."""
import random
from harness import Job,Tool,Need

CONDITIONS = ('normal','under','public')


def scenario(seed,condition='normal',large=False):
    rng = random.Random(seed)
    size = 7 if large else 4
    links = []
    for target in range(1,size+1):
        needs = 1 if target<=2 else 1<<rng.randrange(1,target)
        if target==size:
            needs |= 1<<rng.randrange(1,target)
        links.append((needs,1<<target))
    for _ in range(4 if large else 2):
        target = rng.randint(2,size)
        links.append((1<<rng.randrange(target),1<<target))
    rng.shuffle(links)
    tools,hidden = [],[]
    for index,(needs,output) in enumerate(links):
        options = [1<<number for number in range(1,output.bit_length()-1) if not needs>>number & 1]
        risk = rng.uniform(.1,.9) if options and rng.random()<.72 else 0.
        missing = rng.choice(options) if rng.random()<risk else 0
        chance = rng.uniform(.50,.99)
        cost = rng.randint(2,5)
        probe = rng.randint(1,2)
        success = rng.random()<chance
        if condition=='public':
            needs |= missing
            missing = 0
            risk = 0.
        elif condition=='under':
            risk *= .33
        tools.append(Tool(str(index),needs,output,cost,chance,risk,probe))
        hidden.append((missing,success))
    budget = rng.randint(13,22) if large else rng.randint(8,16)
    return Job(tools,1<<size,budget),hidden


def environment(hidden):
    def invoke(index,query,ready):
        missing,success = hidden[index]
        if query or missing & ~ready:
            return Need(missing & ~ready)
        return success
    return invoke
