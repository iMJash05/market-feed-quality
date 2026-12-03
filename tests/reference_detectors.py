"""The original pure-Python detectors, kept unchanged as the oracle: the fast detectors in
feedstudy.faults must raise exactly the same alarms, in the same order."""
import math
from collections import defaultdict, deque

import numpy as np


# ---------------------------------------------------------------- detectors
class StallDetector:
    name = "stall"

    def __init__(self, threshold_s=3.0):
        self.threshold_s = threshold_s

    def run(self, t, token, price, broker_ms):
        """Vectorised: alarm at each gap longer than the threshold. -> list of (time, token)."""
        gaps = np.diff(t)
        idx = np.where(gaps > self.threshold_s)[0]
        return [(t[i] + self.threshold_s, -1) for i in idx]


class StaleDetector:
    name = "stale"

    def __init__(self, k=20.0, floor_s=30.0, history=50):
        self.k, self.floor_s, self.history = k, floor_s, history

    def run(self, t, token, price, broker_ms):
        """For each instrument, alarm when the next tick is later than
        max(floor, k x median of its last `history` gaps)."""
        alarms = []
        last = {}
        gaps = defaultdict(lambda: deque(maxlen=self.history))
        for ti, tok in zip(t, token):
            if tok in last:
                gap = ti - last[tok]
                hist = gaps[tok]
                if len(hist) >= 10:
                    limit = max(self.floor_s, self.k * float(np.median(hist)))
                    if gap > limit:
                        alarms.append((last[tok] + limit, int(tok)))
                hist.append(gap)
            last[tok] = ti
        return alarms


class JumpDetector:
    name = "jump"

    def __init__(self, j=25.0, min_move=0.02, history=100):
        self.j, self.min_move, self.history = j, min_move, history

    def run(self, t, token, price, broker_ms):
        alarms = []
        last = {}
        moves = defaultdict(lambda: deque(maxlen=self.history))
        for ti, tok, p in zip(t, token, price):
            if p <= 0:
                alarms.append((ti, int(tok)))
                continue
            if tok in last:
                r = abs(math.log(p / last[tok]))
                hist = moves[tok]
                nonzero = [m for m in hist if m > 0]
                if len(nonzero) >= 10:
                    if r > self.min_move and r > self.j * float(np.median(nonzero)):
                        alarms.append((ti, int(tok)))
                        continue           # do not learn from, or anchor on, a flagged price
                hist.append(r)
            last[tok] = p
        return alarms


class RegressDetector:
    name = "regress"

    def run(self, t, token, price, broker_ms):
        alarms = []
        newest = {}
        for ti, tok, b in zip(t, token, broker_ms):
            if b != b:                      # NaN: no broker timestamp
                continue
            if tok in newest and b < newest[tok]:
                alarms.append((ti, int(tok)))
            else:
                newest[tok] = b
        return alarms
