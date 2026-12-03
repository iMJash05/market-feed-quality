"""The recorder against a scripted fake socket: every frame lands on disk, odd frames are
kept, and nothing is written outside the temporary folder."""
import gzip
import json
import tempfile
import time
from pathlib import Path

from feedstudy import frames
from feedstudy.recorder import Recorder


class FakeWS:
    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send(self, text):
        self.sent.append(json.loads(text))

    def recv(self, timeout=None):
        if self.script:
            return self.script.pop(0)
        time.sleep(0.05)
        raise TimeoutError


def double(obj):
    return json.dumps(json.dumps(obj)) + "\n"


def test_decode_kinds():
    msgs, kind = frames.decode(double({"instrument": "1", "data": {"ltp": 5}}))
    assert kind == "double" and frames.tick_of(msgs[0]).ltp == 5.0
    assert frames.decode("hello")[1] == "not-json"
    assert frames.decode(b"\xff\xfe")[1] == "bytes-bad"
    assert frames.tick_of({"instrument": "1", "data": {"ltp": True}}) is None


def test_records_ticks_and_odd_frames():
    script = [double({"mode": "ltp", "instrument": "2885", "timestamp": 1_700_000_000_000,
                      "data": {"ltp": 1426.5}}),
              json.dumps({"instrument": "11536", "data": {"ltp": 3901}}),   # single-encoded, no stamp
              "heartbeat",
              double({"mode": "ltp", "instrument": "99", "data": {}})]
    ws = FakeWS(script)
    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(tmp, "wss://fake", lambda: "tok", ["2885", "11536", "99"],
                       session=lambda: True, sample_clock=lambda: {"offset_s": 0.0},
                       connect=lambda url, token: ws)
        rec.start()
        deadline = time.time() + 5
        while rec.ticks_out < 2 and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        rec.stop()
        day = next(Path(tmp).iterdir())
        with gzip.open(next(day.glob("ticks-*.csv.gz")), "rt") as fh:
            rows = fh.read().splitlines()
        assert rows[0].startswith("arr_ns,")
        assert [r.split(",")[4:] for r in rows[1:]] == [["2885", "1426.5", "1700000000000"],
                                                        ["11536", "3901", ""]]
        odd = [json.loads(line)["kind"] for line in open(day / "odd-frames.jsonl")]
        assert odd == ["not-json", "non-tick"]
        events = [json.loads(line)["event"] for line in open(day / "events.jsonl")]
        assert "connected" in events and "clock" in events and events[-1] == "recorder-stop"
        assert ws.sent[0]["instruments"] == ["NSE:2885", "NSE:11536", "NSE:99"]


def test_silent_socket_is_reconnected():
    """A socket that goes quiet during trading hours (no close frame, no error) must be
    abandoned and reopened, not waited on forever."""
    sockets = []

    def connect(url, token):
        ws = FakeWS([double({"instrument": "1", "data": {"ltp": 10}})])
        sockets.append(ws)
        return ws

    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(tmp, "wss://fake", lambda: "tok", ["1"], session=lambda: True,
                       sample_clock=lambda: {"offset_s": 0.0}, connect=connect,
                       live=lambda: True, stall_s=0.3)
        rec.start()
        deadline = time.time() + 8
        while len(sockets) < 2 and time.time() < deadline:
            time.sleep(0.05)
        rec.stop()
        assert len(sockets) >= 2
        day = next(Path(tmp).iterdir())
        events = [json.loads(line) for line in open(day / "events.jsonl")]
        kinds = [e["event"] for e in events]
        assert "stall" in kinds
        assert any(e["event"] == "disconnected" and "FeedStalled" in e["error"] for e in events)


def test_quiet_outside_trading_hours_is_not_a_stall():
    sockets = []

    def connect(url, token):
        ws = FakeWS([])
        sockets.append(ws)
        return ws

    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(tmp, "wss://fake", lambda: "tok", ["1"], session=lambda: True,
                       sample_clock=lambda: {"offset_s": 0.0}, connect=connect,
                       live=lambda: False, stall_s=0.2)
        rec.start()
        time.sleep(1.0)
        rec.stop()
        assert len(sockets) == 1
