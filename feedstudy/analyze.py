"""Measurements over one or more recorded days.

    python -m feedstudy.analyze D:\\feed-study-data\\2026-11-13 [...more days] --out results

All times in the output are IST. "Market hours" means the NSE continuous session,
09:15:00-15:30:00. Latency is (arrival on this PC, corrected by the NTP clock offset
measured nearest in time) minus (the broker's own timestamp on the tick).
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

IST_NS = (5 * 3600 + 30 * 60) * 1_000_000_000
OPEN_S = 9 * 3600 + 15 * 60
CLOSE_S = 15 * 3600 + 30 * 60
BURST_S = 10.0           # seconds after a (re)connect treated as the subscribe burst


def load_ticks(day_dir):
    parts = []
    for path in sorted(Path(day_dir).glob("ticks-*.csv.gz")):
        try:
            parts.append(pd.read_csv(path, usecols=["arr_ns", "mono_ns", "seq", "token", "ltp", "broker_ms"],
                                     dtype={"arr_ns": "int64", "mono_ns": "int64", "seq": "int64",
                                            "token": "int32", "ltp": "float64", "broker_ms": "float64"}))
        except (EOFError, gzip.BadGzipFile):
            # A recorder killed mid-write leaves a truncated tail: keep what is readable.
            with gzip.open(path, "rt") as fh:
                lines = []
                try:
                    for line in fh:
                        lines.append(line)
                except EOFError:
                    pass
            from io import StringIO
            parts.append(pd.read_csv(StringIO("".join(lines[:-1]))))
    if not parts:
        return pd.DataFrame(columns=["arr_ns", "mono_ns", "seq", "token", "ltp", "broker_ms"])
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["arr_ns"], kind="stable").reset_index(drop=True)


def load_events(day_dir):
    path = Path(day_dir) / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def ist_seconds(ns):
    """Epoch ns -> seconds since IST midnight."""
    return ((np.asarray(ns, dtype="int64") + IST_NS) % (86400 * 1_000_000_000)) / 1e9


def clock_offsets(events):
    """-> (t_ns array, offset_s array) of the NTP samples (true = local + offset)."""
    rows = [(e["t_ns"], e["offset_s"]) for e in events if e["event"] == "clock" and "offset_s" in e]
    if not rows:
        return np.array([0], dtype="int64"), np.array([0.0])
    t, o = zip(*rows)
    return np.array(t, dtype="int64"), np.array(o)


def corrected_arrival_ms(arr_ns, events):
    t, o = clock_offsets(events)
    off = np.interp(arr_ns.astype("float64"), t.astype("float64"), o)
    return arr_ns / 1e6 + off * 1000.0


MINUTE_GAP_S = 150        # once-a-minute log entries further apart than this: recorder not running


def _minute_marks(events):
    return [e["t_ns"] for e in events if e["event"] in ("recorder-start", "minute", "recorder-stop")]


def alive_seconds(events):
    """IST seconds of the day during which the recorder was demonstrably running."""
    marks = _minute_marks(events)
    if len(marks) < 2:
        return None
    sec = ist_seconds(marks)
    parts = [np.arange(int(a), int(b) + 1) for a, b in zip(sec, sec[1:]) if 0 <= b - a <= MINUTE_GAP_S]
    return np.unique(np.concatenate(parts)) if parts else None


def recorder_gaps(events):
    """Stretches with no recorder log (PC asleep or off), as IST HH:MM pairs."""
    marks = _minute_marks(events)
    sec = ist_seconds(marks)
    fmt = lambda s: f"{int(s) // 3600:02d}:{int(s) % 3600 // 60:02d}"
    return [[fmt(a), fmt(b)] for a, b in zip(sec, sec[1:]) if b - a > MINUTE_GAP_S]


def connect_times(events):
    return [e["t_ns"] for e in events if e["event"] == "connected"]


def pct(a, qs=(50, 90, 99, 99.9)):
    a = np.asarray(a, dtype="float64")
    if a.size == 0:
        return {f"p{q:g}": None for q in qs}
    return {f"p{q:g}": float(np.percentile(a, q)) for q in qs} | {"max": float(a.max()), "n": int(a.size)}


def day_report(day_dir):
    df = load_ticks(day_dir)
    events = load_events(day_dir)
    rep = {"day": Path(day_dir).name, "ticks": int(len(df))}
    if df.empty:
        return rep, df
    sec = ist_seconds(df["arr_ns"].to_numpy())
    market = (sec >= OPEN_S) & (sec < CLOSE_S)
    rep["ticks_market_hours"] = int(market.sum())
    rep["instruments_seen"] = int(df["token"].nunique())
    start = next((e for e in events if e["event"] == "recorder-start"), None)
    if start:
        rep["instruments_subscribed"] = start.get("instruments")

    # --- subscribe bursts -------------------------------------------------------
    in_burst = np.zeros(len(df), dtype=bool)
    bursts = []
    arr = df["arr_ns"].to_numpy()
    for c in connect_times(events):
        lo, hi = np.searchsorted(arr, [c, c + int(BURST_S * 1e9)])
        in_burst[lo:hi] = True
        bursts.append({"at_ist_s": float(ist_seconds([c])[0]), "ticks_first_10s": int(hi - lo)})
    rep["bursts"] = bursts

    # --- latency ----------------------------------------------------------------
    has_ts = df["broker_ms"].notna().to_numpy()
    rep["ticks_without_broker_timestamp"] = int((~has_ts).sum())
    lag = corrected_arrival_ms(arr, events) - df["broker_ms"].to_numpy()
    steady = has_ts & market & ~in_burst
    rep["latency_ms_steady"] = pct(lag[steady])
    rep["latency_ms_burst"] = pct(lag[has_ts & in_burst])
    rep["negative_latency_ticks"] = int((lag[steady] < 0).sum())
    half_hour = (sec // 1800).astype(int)
    rep["latency_ms_by_half_hour"] = {
        f"{h // 2:02d}:{(h % 2) * 30:02d}": float(np.median(lag[steady & (half_hour == h)]))
        for h in np.unique(half_hour[steady])}
    offs = [e["offset_s"] for e in events if e["event"] == "clock" and "offset_s" in e]
    rep["clock_offset_ms"] = pct(np.array(offs) * 1000) if offs else None

    # --- per-instrument ordering, duplicates and gaps -----------------------------
    g = df[market].sort_values(["token", "arr_ns"], kind="stable")
    tok = g["token"].to_numpy()
    same = np.r_[False, tok[1:] == tok[:-1]]
    bms = g["broker_ms"].to_numpy()
    ltp = g["ltp"].to_numpy()
    back = same & (np.r_[np.nan, bms[:-1]] > bms)
    rep["timestamp_regressions"] = int(back.sum())
    rep["timestamp_regression_instruments"] = int(pd.unique(tok[back]).size)
    dup = same & (np.r_[np.nan, bms[:-1]] == bms) & (np.r_[np.nan, ltp[:-1]] == ltp)
    rep["exact_duplicate_ticks"] = int(dup.sum())
    unchanged = same & (np.r_[np.nan, ltp[:-1]] == ltp)
    rep["ticks_with_unchanged_price"] = int(unchanged.sum())

    gsec = ist_seconds(g["arr_ns"].to_numpy())
    gap = np.where(same, np.diff(gsec, prepend=np.nan), np.nan)
    per_tok = pd.DataFrame({"token": tok, "gap": gap}).groupby("token")["gap"]
    max_gap = per_tok.max().fillna(np.inf)
    counts = g.groupby("token").size()
    liquid = counts[counts >= 1000].index            # >= ~1 tick per 22 s on average
    rep["instruments_market_hours"] = int(counts.size)
    rep["liquid_instruments"] = int(liquid.size)
    rep["liquid_with_gap_over_60s"] = int((max_gap.loc[liquid] > 60).sum())
    rep["liquid_with_gap_over_300s"] = int((max_gap.loc[liquid] > 300).sum())
    rep["ticks_per_instrument"] = pct(counts.to_numpy(), qs=(10, 50, 90, 99))

    # --- feed-wide silences: whole seconds in market hours with no tick at all -----
    # Only seconds when the recorder itself was alive count: a gap in its once-a-minute log
    # means this PC was asleep or off, which says nothing about the feed.
    alive = alive_seconds(events)
    rep["recorder_gaps"] = recorder_gaps(events)
    secs = np.unique(np.floor(sec[market]).astype(int))
    if secs.size:
        span = np.arange(max(OPEN_S, secs.min()), min(CLOSE_S, secs.max() + 1))
        if alive is not None:
            span = np.intersect1d(span, alive)
        silent = np.setdiff1d(span, secs)
        runs = np.split(silent, np.where(np.diff(silent) != 1)[0] + 1) if silent.size else []
        rep["silent_seconds"] = int(silent.size)
        rep["longest_silence_s"] = int(max((len(r) for r in runs), default=0))
        rep["recorded_market_seconds"] = int(span.size)

    # --- arrival rate ----------------------------------------------------------------
    per_s = np.bincount(np.floor(sec[market] - OPEN_S).astype(int)) if market.any() else np.array([0])
    rep["ticks_per_second"] = pct(per_s[per_s > 0], qs=(50, 90, 99))

    # --- connection and frame health --------------------------------------------------
    rep["disconnects"] = [{k: e.get(k) for k in ("t_ns", "error", "retry_in_s")}
                          for e in events if e["event"] == "disconnected"]
    rep["stalls"] = [{k: e.get(k) for k in ("t_ns", "silent_s")} for e in events if e["event"] == "stall"]
    rep["auth_refusals"] = sum(e["event"] == "auth-refused" for e in events)
    minutes = [e for e in events if e["event"] == "minute"]
    if minutes:
        rep["frame_kinds"] = minutes[-1].get("kinds")
        rep["queue_max"] = max(m.get("queue", 0) for m in minutes)
        rep["dropped"] = minutes[-1].get("dropped", 0)
    return rep, df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for day in args.days:
        rep, _ = day_report(day)
        reports.append(rep)
        (out / f"{rep['day']}.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
    return reports


if __name__ == "__main__":
    main()
