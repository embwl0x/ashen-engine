"""Who has which item of a loop, and what came of it. All that whoever asks and the foreman of the crew know in common stands
here, and nothing about items stands anywhere else."""
import threading

SLICE = .5                                   # seconds of work somebody takes at once
DONE, FAILED = "done", "failed"


class Table:
    """Every item is nobody's (None), somebody's, done or failed. The first answer to one counts and stays. No item at or after
    the first failure is given out, so no later failure can come before it."""

    def __init__(self, count):
        self.who, self.answers = [None]*count, {}
        self.at = self.low = 0               # the item wanted now, and before which none is nobody's
        self.free = self.stop = self.window = count      # how many are nobody's, the first failure, how far ahead of the one wanted
        self.came, self.workers = 0, 1
        self.news = threading.Condition()

    def claim(self, worker, pace, after=0):
        """Items in a row for a worker that needs so many seconds for one, from the first that is nobody's, or from the first
        of those that are wanted only `after` so many others."""
        with self.news:
            end = min(self.stop, self.at+self.window)
            while self.low < end and self.who[self.low] is not None: self.low += 1
            first = next((k for k in range(max(self.low, self.at+after), end) if self.who[k] is None), self.low)
            last = first
            most = max(1, min(self.free//(4*self.workers), int(SLICE/max(pace, 1e-9))))
            while last < min(end, first+most) and self.who[last] is None:
                self.who[last] = worker
                last += 1
            self.free -= last-first
            return range(first, last)

    def settle(self, k, state, answer):
        with self.news:
            if self.who[k] in (DONE, FAILED): return
            self.free -= self.who[k] is None
            self.who[k], self.answers[k] = state, answer
            if state is FAILED: self.stop = min(self.stop, k)
            else: self.came += 1
            self.news.notify_all()

    def give_back(self, worker):
        with self.news:
            for k in range(self.at, len(self.who)):
                if self.who[k] is worker:
                    self.who[k], self.low = None, min(self.low, k)
                    self.free += 1
            self.news.notify_all()

    def take(self, k, wait=False):
        """How item k ended and what it gave, or None as long as nobody knows."""
        with self.news:
            self.at = k
            if wait and k not in self.answers: self.news.wait(.1)
            if k in self.answers: return self.who[k], self.answers.pop(k)

    def mend(self, k):
        """What failed elsewhere was done after all."""
        with self.news:
            self.who[k] = DONE
            self.stop = next((j for j in range(k, len(self.who)) if self.who[j] == FAILED), len(self.who))
