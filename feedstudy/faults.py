"""Fault injection on real recordings, and the detectors being evaluated.

Real feeds fail rarely and unpredictably, so waiting for failures gives too few examples to
compare detectors. Instead, known faults are injected into real recorded days, and each
detector is scored on (a) how many injected faults it catches (recall), (b) how quickly,
and (c) how many alarms it raises on the untouched recording (false alarms).

Faults (each one modelled on a failure seen or plausible in a retail feed):
  freeze  one instrument stops updating for D seconds while the market moves
  spike   one bad price, off by a factor, then normal again
  stall   the whole feed goes silent for D seconds
  replay  an old price (and its old broker timestamp) arrives again, late

Detectors (all online: each sees only ticks that have already arrived):
  StaleDetector    instrument silent for > k x its own recent median gap (min floor)
  StallDetector    no tick at all for > T seconds
  JumpDetector     |log return| > j x the instrument's rolling median absolute log return,
                   and > a minimum move
  RegressDetector  broker timestamp older than the previous tick of the same instrument
"""
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd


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


DETECTORS = (StallDetector, StaleDetector, JumpDetector, RegressDetector)


# ---------------------------------------------------------------- injection
def _frame(df):
    """Recorded ticks -> the columns the detectors need, time in seconds."""
    return pd.DataFrame({"t": df["arr_ns"].to_numpy() / 1e9, "token": df["token"].to_numpy(),
                         "price": df["ltp"].to_numpy(), "broker_ms": df["broker_ms"].to_numpy()})


def inject(df, kind, rng, duration_s=120.0, factor=1.15):
    """-> (faulty frame, fault dict with the time it starts and the instrument)."""
    f = _frame(df)
    t0, t1 = f["t"].min(), f["t"].max()
    if kind == "stall":
        start = rng.uniform(t0 + 60, t1 - duration_s - 60)
        keep = ~((f["t"] >= start) & (f["t"] < start + duration_s))
        return f[keep].reset_index(drop=True), {"kind": kind, "start": start, "token": -1}
    counts = f["token"].value_counts()
    busy = counts[counts >= 200].index.to_numpy()
    tok = int(rng.choice(busy))
    rows = f.index[f["token"] == tok].to_numpy()
    if kind == "freeze":
        mid = rows[len(rows) // 4: 3 * len(rows) // 4]
        start = f.loc[int(rng.choice(mid)), "t"]
        drop = (f["token"] == tok) & (f["t"] > start) & (f["t"] < start + duration_s)
        return f[~drop].reset_index(drop=True), {"kind": kind, "start": start, "token": tok}
    if kind == "spike":
        i = int(rng.choice(rows[len(rows) // 4:]))
        g = f.copy()
        g.loc[i, "price"] = g.loc[i, "price"] * (factor if rng.random() < 0.5 else 1 / factor)
        return g, {"kind": kind, "start": g.loc[i, "t"], "token": tok}
    if kind == "replay":
        i, j = sorted(int(x) for x in rng.choice(rows[len(rows) // 4:], 2, replace=False))
        g = f.copy()
        late = g.loc[[i]].copy()
        late["t"] = g.loc[j, "t"] + 1e-6
        g = pd.concat([g, late]).sort_values("t", kind="stable").reset_index(drop=True)
        return g, {"kind": kind, "start": late["t"].iloc[0], "token": tok}
    raise ValueError(kind)


def caught(alarms, fault, window_s):
    """First alarm that matches the fault (same instrument, or any for a stall) inside
    [start, start + window). -> delay in seconds, or None."""
    for at, tok in alarms:
        if fault["start"] - 1e-9 <= at < fault["start"] + window_s and \
                (fault["token"] == -1 or tok in (fault["token"], -1)):
            return at - fault["start"]
    return None


def evaluate(df, trials=50, seed=7, duration_s=120.0, detectors=None):
    """-> DataFrame: per detector and fault kind, recall, median delay, false alarms/hour."""
    detectors = detectors or [d() for d in DETECTORS]
    rng = np.random.default_rng(seed)
    clean = _frame(df)
    hours = (clean["t"].max() - clean["t"].min()) / 3600
    base = {d.name: len(d.run(*(clean[c].to_numpy() for c in ("t", "token", "price", "broker_ms"))))
            for d in detectors}
    rows = []
    for kind in ("freeze", "spike", "stall", "replay"):
        hits = defaultdict(list)
        for _ in range(trials):
            g, fault = inject(df, kind, rng, duration_s=duration_s)
            cols = [g[c].to_numpy() for c in ("t", "token", "price", "broker_ms")]
            for d in detectors:
                hits[d.name].append(caught(d.run(*cols), fault, duration_s))
        for d in detectors:
            delays = [x for x in hits[d.name] if x is not None]
            rows.append({"fault": kind, "detector": d.name, "recall": len(delays) / trials,
                         "median_delay_s": float(np.median(delays)) if delays else None,
                         "false_alarms_per_hour": base[d.name] / hours if hours else None})
    return pd.DataFrame(rows)
