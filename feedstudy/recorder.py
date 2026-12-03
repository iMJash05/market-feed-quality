"""Records a live market-data WebSocket feed, exactly as it arrives, for later analysis.

Design rules, each learnt the hard way on the live feed:
  * The socket thread does nothing but stamp and enqueue. A slow reader gets dropped by
    the broker (seen live), so parsing and disk writes happen on a separate writer thread.
  * Every frame is stamped twice on arrival: wall clock (comparable with the broker's
    timestamp) and a monotonic clock (immune to clock adjustments, for intervals).
  * Nothing is thrown away silently. Frames that are not price ticks are counted by kind
    and the first few each day are kept verbatim; queue overflows are counted.
  * The recorder is read-only towards the broker: it subscribes, listens, and never sends
    anything else. It makes no REST calls, so it costs nothing from the daily quote quota.

Output, one folder per trading day (IST):
  ticks-<HHMMSS>.csv.gz   arr_ns,mono_ns,conn,seq,token,ltp,broker_ms   (one row per tick)
  events.jsonl            connects, drops, subscribe bursts, clock offsets, minute stats
  odd-frames.jsonl        the first ODD_KEEP frames of each kind that were not plain ticks
"""
import gzip
import json
import shutil
import threading
import time
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import clock, frames

IST = timezone(timedelta(hours=5, minutes=30))
PER_CONNECTION = 3000
SUBSCRIBE_BATCH = 200
SUBSCRIBE_GAP_S = 0.05
BACKOFF = (1, 2, 4, 8, 15, 30)
OPEN = (8, 55)                 # connect from here (IST) ...
CLOSE = (15, 40)               # ... until here, Monday to Friday
QUEUE_MAX = 3_000_000          # frames waiting for the writer before counting drops
ODD_KEEP = 50
FLUSH_S = 5.0
STATS_S = 60.0
CLOCK_S = 15 * 60.0
MIN_FREE_BYTES = 5 * 1024 ** 3
STALL_S = 60.0                 # no frame for this long while the market is trading -> reconnect
LIVE = ((9, 15), (15, 30))     # continuous trading (IST): the feed is never quiet for a minute here


def in_session(now=None):
    now = now or datetime.now(IST)
    if now.weekday() >= 5:
        return False
    t = (now.hour, now.minute)
    return OPEN <= t < CLOSE


def in_live_market(now=None):
    now = now or datetime.now(IST)
    if now.weekday() >= 5:
        return False
    t = (now.hour, now.minute)
    return LIVE[0] <= t < LIVE[1]


class FeedStalled(Exception):
    """The socket is open but nothing has arrived for STALL_S during trading hours.
    Seen live on 2026-11-19 after the PC slept: the connection went silent with no close
    frame and no error, and the recorder waited 80 minutes for data that never came."""


class _DayFiles:
    """The open output files for one trading day."""

    def __init__(self, root, day):
        self.dir = Path(root) / day
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(IST).strftime("%H%M%S")
        self.ticks = gzip.open(self.dir / f"ticks-{stamp}.csv.gz", "at", encoding="ascii",
                               compresslevel=6, newline="")
        self.ticks.write("arr_ns,mono_ns,conn,seq,token,ltp,broker_ms\n")
        self.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.odd = open(self.dir / "odd-frames.jsonl", "a", encoding="utf-8")
        self.odd_kept = Counter()

    def flush(self):
        for fh in (self.ticks, self.events, self.odd):
            fh.flush()

    def close(self):
        for fh in (self.ticks, self.events, self.odd):
            try:
                fh.close()
            except OSError:
                pass


class Recorder:
    def __init__(self, out_root, url, get_token, tokens, *, session=in_session,
                 sample_clock=clock.best_offset, connect=None, live=in_live_market,
                 stall_s=STALL_S):
        self.out_root = Path(out_root)
        self.url = url
        self.get_token = get_token            # () -> token or None, re-read on every connect
        self.tokens = list(dict.fromkeys(str(t) for t in tokens))
        self.session = session
        self.live = live                      # () -> True while silence means a dead socket
        self.stall_s = stall_s
        self.sample_clock = sample_clock
        self._connect = connect               # injectable for tests
        self.queue = deque()
        self.dropped = 0
        self.halt = threading.Event()
        self._files = None
        self._day = None
        self._ev_lock = threading.Lock()
        self.frames_in = 0
        self.ticks_out = 0
        self.kinds = Counter()
        self.threads = []

    # ---------- events ----------
    def event(self, kind, **fields):
        row = {"t_ns": time.time_ns(), "mono_ns": time.monotonic_ns(), "event": kind, **fields}
        with self._ev_lock:
            files = self._ensure_day()
            files.events.write(json.dumps(row) + "\n")
            files.events.flush()

    def _ensure_day(self):
        day = datetime.now(IST).strftime("%Y-%m-%d")
        if self._files is None or day != self._day:
            if self._files is not None:
                self._files.close()
            self._files = _DayFiles(self.out_root, day)
            self._day = day
        return self._files

    # ---------- the socket side: stamp and enqueue, nothing else ----------
    def _open(self, token):
        if self._connect is not None:
            return self._connect(self.url, token)
        from websockets.sync.client import connect
        return connect(self.url, additional_headers={"Authorization": token}, open_timeout=10,
                       close_timeout=2, ping_interval=None, max_queue=4096,
                       max_size=4 * 1024 * 1024)

    def _feed(self, conn_no, group):
        instruments = [f"NSE:{t}" for t in group]
        messages = [{"action": "subscribe", "mode": "ltp",
                     "instruments": instruments[i:i + SUBSCRIBE_BATCH]}
                    for i in range(0, len(instruments), SUBSCRIBE_BATCH)]
        attempt = 0
        seq = 0
        while not self.halt.is_set():
            if not self.session():
                self.halt.wait(20)
                continue
            token = self.get_token()
            if not token:
                self.event("no-token", conn=conn_no)
                self.halt.wait(60)
                continue
            error = None
            try:
                with self._open(token) as ws:
                    for i, message in enumerate(messages):
                        if i:
                            time.sleep(SUBSCRIBE_GAP_S)
                        ws.send(json.dumps(message))
                    self.event("connected", conn=conn_no, instruments=len(instruments),
                               messages=len(messages))
                    attempt = 0
                    q = self.queue
                    last_rx = time.monotonic()
                    while not self.halt.is_set() and self.session():
                        try:
                            raw = ws.recv(timeout=1.0)
                        except TimeoutError:
                            silent = time.monotonic() - last_rx
                            if silent >= self.stall_s and self.live():
                                self.event("stall", conn=conn_no, silent_s=round(silent, 1))
                                raise FeedStalled(f"no frames for {silent:.0f} s")
                            continue
                        last_rx = time.monotonic()
                        seq += 1
                        if len(q) < QUEUE_MAX:
                            q.append((time.time_ns(), time.monotonic_ns(), conn_no, seq, raw))
                        else:
                            self.dropped += 1
            except Exception as exc:                   # noqa: BLE001 -- any failure: record, retry
                error = f"{type(exc).__name__}: {exc}"[:300]
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403):
                    self.event("auth-refused", conn=conn_no, status=status)
                    self.halt.wait(300)
                    continue
            if self.halt.is_set():
                break
            if not self.session():
                self.event("session-end", conn=conn_no)
                continue
            delay = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            attempt += 1
            self.event("disconnected", conn=conn_no, error=error, retry_in_s=delay)
            self.halt.wait(delay)

    # ---------- the writer side ----------
    def _write_batch(self):
        q = self.queue
        if not q:
            return 0
        files = self._ensure_day()
        out = []
        n = 0
        while q:
            arr_ns, mono_ns, conn, seq, raw = q.popleft()
            n += 1
            msgs, kind = frames.decode(raw)
            self.kinds[kind] += 1
            got = 0
            for msg in msgs:
                tick = frames.tick_of(msg)
                if tick is None:
                    self._odd(files, "non-tick", raw, arr_ns)
                    continue
                got += 1
                out.append(f"{arr_ns},{mono_ns},{conn},{seq},{tick.token},{tick.ltp:g},"
                           f"{'' if tick.broker_ms is None else tick.broker_ms}\n")
            if not msgs:
                self._odd(files, kind, raw, arr_ns)
            self.ticks_out += got
        if out:
            files.ticks.write("".join(out))
        self.frames_in += n
        return n

    def _odd(self, files, kind, raw, arr_ns):
        if files.odd_kept[kind] >= ODD_KEEP:
            return
        files.odd_kept[kind] += 1
        text = raw if isinstance(raw, str) else repr(raw)
        files.odd.write(json.dumps({"arr_ns": arr_ns, "kind": kind, "raw": text[:2000]}) + "\n")

    def _writer(self):
        last_flush = last_stats = time.monotonic()
        last_frames = last_ticks = 0
        while not self.halt.is_set() or self.queue:
            wrote = self._write_batch()
            now = time.monotonic()
            if now - last_flush >= FLUSH_S and self._files is not None:
                self._files.flush()
                last_flush = now
            if now - last_stats >= STATS_S:
                self.event("minute", frames=self.frames_in - last_frames,
                           ticks=self.ticks_out - last_ticks, queue=len(self.queue),
                           dropped=self.dropped, kinds=dict(self.kinds))
                last_frames, last_ticks = self.frames_in, self.ticks_out
                last_stats = now
                self._check_disk()
            if not wrote:
                self.halt.wait(0.2)
        if self._files is not None:
            self._files.flush()

    def _check_disk(self):
        free = shutil.disk_usage(self.out_root).free
        if free < MIN_FREE_BYTES:
            self.event("disk-low-stopping", free_bytes=free)
            self.halt.set()

    def _clock(self):
        while not self.halt.is_set():
            if self.session():
                sample = self.sample_clock()
                self.event("clock", **(sample or {"error": "no NTP server answered"}))
            self.halt.wait(CLOCK_S)

    # ---------- lifecycle ----------
    def start(self):
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.event("recorder-start", instruments=len(self.tokens))
        groups = [self.tokens[i:i + PER_CONNECTION]
                  for i in range(0, len(self.tokens), PER_CONNECTION)]
        if len(groups) > 1:
            # Only one connection is ours to use: the trading app holds two of the three.
            self.event("instruments-truncated", kept=PER_CONNECTION, total=len(self.tokens))
        self.threads = [threading.Thread(target=self._feed, args=(1, groups[0] if groups else []),
                                         name="feed-1", daemon=True),
                        threading.Thread(target=self._writer, name="writer", daemon=True),
                        threading.Thread(target=self._clock, name="clock", daemon=True)]
        for t in self.threads:
            t.start()

    def stop(self, timeout=10):
        self.halt.set()
        for t in self.threads:
            t.join(timeout)
        self.event("recorder-stop", frames=self.frames_in, ticks=self.ticks_out,
                   dropped=self.dropped)
        if self._files is not None:
            self._files.close()
            self._files = None
