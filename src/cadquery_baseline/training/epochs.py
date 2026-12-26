"""Whole-program equivalent of PCAD's record shuffle, with epoch-local tails."""

import random


class ProgramEpochs:
    def __init__(self, rows, seed, batch, epochs):
        if not rows or not epochs or batch < 1:
            raise ValueError("record_shuffle_v1 needs records, epochs and a batch size")
        self.base = sorted(range(len(rows)), key=lambda i: tuple(rows[i]["identity"]))
        self.seed = seed
        self.batch = batch
        self.steps = (len(rows) + batch - 1) // batch
        self.updates = self.steps * epochs
        self.epoch = None

    def draws(self, completed):
        if not 0 <= completed <= self.updates:
            raise ValueError("invalid checkpoint cursor")
        epoch, offset = divmod(completed, self.steps)
        return epoch * len(self.base) + offset * self.batch

    def block(self, step):
        if not 0 <= step < self.updates:
            raise ValueError("invalid update cursor")
        epoch, offset = divmod(step, self.steps)
        if self.epoch != epoch:
            self.order = self.base.copy()
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        start = offset * self.batch
        return self.order[start : start + self.batch]
