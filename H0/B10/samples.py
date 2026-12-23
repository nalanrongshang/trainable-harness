import random

import numpy as np
import torch

from policy import WINDOW, encode
from world import Job, Edge, topology


def generate(seed, count, diverse=False, returns=False):
    rng = random.Random(seed)
    pad = 10 if diverse else 8
    samples = []
    while len(samples) < count:
        layout, goal = topology(rng, width=rng.choice((4,5,6)) if diverse else None)
        rates = [rng.uniform(.38,.97) for _ in layout]
        group = rng.choice(layout)[1]
        regime = rng.choice(['clean','clean','mixed','global','local','local','reversed'])
        flipped = rng.sample(range(len(layout)), len(layout)//2)
        length = rng.randint(0, WINDOW)
        change = rng.randint(0, length)
        history, truth = [], []
        for index, ((_, target), rate) in enumerate(zip(layout, rates)):
            after = rate
            if regime == 'global' or (regime == 'mixed' and index in flipped) or regime == 'reversed':
                after = 1.35-rate
            if regime == 'local' and target == group:
                after = rng.uniform(.02, .20)
            onset = 0 if regime in ('mixed', 'reversed') else change
            truth.append(after)
            probability = rng.uniform(.12, .80)
            observations = [0.]*(WINDOW-length)
            for step in range(length):
                chance = rate if step < onset else after
                observations.append(0. if rng.random() > probability else (1. if rng.random() < chance else -1.))
            history.append(observations)
        edges = [Edge(source, output, rng.randint(1,3), prior)
                 for (source, output), prior in zip(layout, rates)]
        job = Job(edges, goal, rng.randint(6, 11))
        oracle = job.planner(truth)
        state = job.initial
        while allowed := job.actions(state):
            if len(allowed) > 1:
                values = np.zeros(pad, np.float32)
                mask = np.zeros(pad, np.float32)
                for index, score in oracle(state)[1]:
                    values[index] = float(rng.random() < score) if returns else score
                    mask[index] = 1.
                if max(values) > 0 or returns:
                    samples.append((*encode(job, state, history, pad), values, mask))
            chosen = rng.choice(allowed)
            if rng.random() < .5:
                chosen = max(oracle(state)[1], key=lambda item: item[1])[0]
            state = job.advance(state, chosen, rng.random() < truth[chosen])
        oracle.cache_clear()
    return tuple(torch.from_numpy(np.stack(column)) for column in zip(*samples[:count]))
