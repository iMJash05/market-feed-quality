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
# Each detector is causal: its decision at a tick uses only ticks that arrived before it. The
# per-instrument ones are written with arrays (one pass over a day of ~25 million ticks takes
# seconds, not hours) and give exactly the alarms of the plain loops kept in
# tests/reference_detectors.py, in the same order: the tests check this.

def _token_order(token):
    """Stable order that groups rows by instrument, keeping arrival order inside each."""
    return np.lexsort((np.arange(len(token)), token))


def _prev_rolling_median(values, tok_sorted, window, min_periods):
    """For rows already grouped by instrument: median of the previous `window` values of the
    same instrument (NaN values are skipped, as are rows of other instruments), or NaN if
    fewer than `min_periods` of them are numbers. Done in one rolling pass by putting
    `window` NaNs between instruments, so no window can reach into the previous one."""
    n = len(values)
    if n == 0:
        return np.empty(0)
    starts = np.flatnonzero(np.r_[True, tok_sorted[1:] != tok_sorted[:-1]])
    padded = np.insert(values.astype("float64"), np.repeat(starts, window), np.nan)
    real = np.ones(len(padded), dtype=bool)
    real[starts[:, None] + np.arange(window) + window * np.arange(len(starts))[:, None]] = False
    med = pd.Series(padded).rolling(window, min_periods=min_periods).median().shift(1).to_numpy()
    return med[real]


class StallDetector:
    name = "stall"

    def __init__(self, threshold_s=3.0):
        self.threshold_s = threshold_s

    def run(self, t, token, price, broker_ms):
        """Alarm at each gap in the whole feed longer than the threshold. -> list of (time, token)."""
        gaps = np.diff(t)
        idx = np.where(gaps > self.threshold_s)[0]
        return [(t[i] + self.threshold_s, -1) for i in idx]


class StaleDetector:
    name = "stale"

    def __init__(self, k=20.0, floor_s=30.0, history=50):
        self.k, self.floor_s, self.history = k, floor_s, history

    def run(self, t, token, price, broker_ms):
        """For each instrument, alarm when the next tick is later than
        max(floor, k x median of its last `history` gaps), once it has 10 gaps of history."""
        t = np.asarray(t, dtype="float64")
        order = _token_order(token)
        tk, tt = np.asarray(token)[order], t[order]
        same = np.r_[False, tk[1:] == tk[:-1]]
        gap = np.where(same, tt - np.r_[np.nan, tt[:-1]], np.nan)
        med = _prev_rolling_median(gap, tk, self.history, 10)
        limit = np.maximum(self.floor_s, self.k * med)
        hit = np.flatnonzero(same & ~np.isnan(med) & (gap > limit))
        rows = sorted(zip(order[hit], tt[hit - 1] + limit[hit], tk[hit]))
        return [(float(a), int(b)) for _, a, b in rows]


class JumpDetector:
    name = "jump"

    def __init__(self, j=25.0, min_move=0.02, history=100):
        self.j, self.min_move, self.history = j, min_move, history

    def _run_loop(self, t, token, price):
        """The plain sequential rule: needed only for instruments that raise an alarm, because
        a flagged price is neither learnt from nor used as the next reference price."""
        alarms, last = [], {}
        moves = defaultdict(lambda: deque(maxlen=self.history))
        for ti, tok, p in zip(t, token, price):
            if p <= 0:
                alarms.append((float(ti), int(tok)))
                continue
            if tok in last:
                r = abs(math.log(p / last[tok]))
                hist = moves[tok]
                nonzero = [m for m in hist if m > 0]
                if len(nonzero) >= 10:
                    if r > self.min_move and r > self.j * float(np.median(nonzero)):
                        alarms.append((float(ti), int(tok)))
                        continue
                hist.append(r)
            last[tok] = p
        return alarms

    def run(self, t, token, price, broker_ms):
        """|log return| > j x median of the instrument's recent non-zero moves, and > min_move.
        Until an instrument's first alarm the rule is a plain rolling statistic, so it is
        computed for all instruments at once; the few instruments with an alarm are then
        re-run with the exact sequential rule."""
        t = np.asarray(t, dtype="float64")
        token = np.asarray(token)
        price = np.asarray(price, dtype="float64")
        order = _token_order(token)
        ok = order[price[order] > 0]
        tk, pp = token[ok], price[ok]
        same = np.r_[False, tk[1:] == tk[:-1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(same, np.abs(np.log(pp / np.r_[np.nan, pp[:-1]])), np.nan)
        med = _prev_rolling_median(np.where(r > 0, r, np.nan), tk, self.history, 10)
        flagged = same & ~np.isnan(med) & (r > self.min_move) & (r > self.j * med)
        suspects = set(np.unique(tk[flagged]).tolist()) | set(np.unique(token[price <= 0]).tolist())
        if not suspects:
            return []
        rows = np.flatnonzero(np.isin(token, list(suspects)))
        return self._run_loop(t[rows], token[rows], price[rows])


class RegressDetector:
    name = "regress"

    def run(self, t, token, price, broker_ms):
        """Alarm when a tick's broker timestamp is older than the newest one already seen for
        that instrument (ticks without a broker timestamp are ignored)."""
        t = np.asarray(t, dtype="float64")
        order = _token_order(token)
        tk = np.asarray(token)[order]
        b = pd.Series(np.asarray(broker_ms, dtype="float64")[order])
        newest = b.groupby(tk).cummax().groupby(tk).ffill().groupby(tk).shift(1).to_numpy()
        hit = np.flatnonzero(b.notna().to_numpy() & ~np.isnan(newest) & (b.to_numpy() < newest))
        rows = np.sort(order[hit])
        return [(float(t[i]), int(np.asarray(token)[i])) for i in rows]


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
        late = f.loc[i].copy()
        late["t"] = f.loc[j, "t"] + 1e-6
        at = int(np.searchsorted(f["t"].to_numpy(), late["t"], side="right"))
        g = pd.DataFrame({c: np.insert(f[c].to_numpy(), at, late[c]) for c in f.columns})
        return g, {"kind": kind, "start": float(late["t"]), "token": tok}
    raise ValueError(kind)


def caught(alarms, fault, window_s):
    """First alarm that matches the fault (same instrument, or any for a stall) inside
    [start, start + window). -> delay in seconds, or None."""
    for at, tok in alarms:
        if fault["start"] - 1e-9 <= at < fault["start"] + window_s and \
                (fault["token"] == -1 or tok in (fault["token"], -1)):
            return at - fault["start"]
    return None


COLS = ("t", "token", "price", "broker_ms")
WARMUP_S = 3600.0


def _cols(f):
    return [f[c].to_numpy() for c in COLS]


def evaluate(df, trials=50, seed=7, duration_s=120.0, detectors=None):
    """-> DataFrame: per detector and fault kind, recall, median delay, false alarms/hour.

    Only alarms on the faulty instrument (or feed-wide ones) can count as catching a fault,
    so after injecting into one instrument only that instrument is re-run; the instruments
    are independent. A feed-wide stall touches every instrument, so for those the detectors
    run on the stretch from WARMUP_S before the stall to the end of the scoring window."""
    detectors = detectors or [d() for d in DETECTORS]
    rng = np.random.default_rng(seed)
    clean = _frame(df)
    hours = (clean["t"].max() - clean["t"].min()) / 3600
    base = {d.name: len(d.run(*_cols(clean))) for d in detectors}
    rows = []
    for kind in ("freeze", "spike", "stall", "replay"):
        hits = defaultdict(list)
        for _ in range(trials):
            g, fault = inject(df, kind, rng, duration_s=duration_s)
            if fault["token"] == -1:
                tt = g["t"].to_numpy()
                lo, hi = np.searchsorted(tt, [fault["start"] - WARMUP_S, fault["start"] + 2 * duration_s])
                part = _cols(g.iloc[lo:hi])
            else:
                part = _cols(g[g["token"] == fault["token"]])
            whole_t = g["t"].to_numpy()
            for d in detectors:
                if isinstance(d, StallDetector):
                    alarms = d.run(whole_t, None, None, None)
                else:
                    alarms = d.run(*part)
                hits[d.name].append(caught(alarms, fault, duration_s))
        for d in detectors:
            delays = [x for x in hits[d.name] if x is not None]
            rows.append({"fault": kind, "detector": d.name, "recall": len(delays) / trials,
                         "median_delay_s": float(np.median(delays)) if delays else None,
                         "false_alarms_per_hour": base[d.name] / hours if hours else None})
    return pd.DataFrame(rows)
