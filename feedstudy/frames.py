"""Turning raw WebSocket frames into price ticks.

The broker documents a price frame as
    {"mode": "ltp", "instrument": "2885", "timestamp": <epoch ms>, "data": {"ltp": 1426}}
but live frames arrive as a JSON *string* of that JSON (double-encoded), sometimes with a
trailing newline. Anything that is not a well-formed price tick is reported, not dropped
silently: how often the feed sends something unexpected is one of the things measured.
"""
import json
from typing import NamedTuple, Optional


class Tick(NamedTuple):
    token: str              # bare instrument token, e.g. "2885"
    ltp: float
    broker_ms: Optional[int]  # the broker's own timestamp, epoch ms, or None if absent


def decode(raw):
    """-> (list of message dicts, kind). kind is "ok", "double" (JSON inside a JSON
    string), "bytes-bad" or "not-json"."""
    kind = "ok"
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return [], "bytes-bad"
    value = raw
    layers = 0
    for _ in range(3):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return [], "not-json"
        layers += 1
    if layers > 1:
        kind = "double"
    if isinstance(value, dict):
        return [value], kind
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)], kind
    return [], "not-json"


def tick_of(msg):
    """-> Tick or None if the message is not a usable price tick."""
    inst = msg.get("instrument") or msg.get("token")
    data = msg.get("data")
    if inst is None or not isinstance(data, dict):
        return None
    ltp = None
    for key in ("ltp", "live_price", "last_price"):
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            ltp = float(value)
            break
    if ltp is None:
        return None
    stamp = msg.get("timestamp")
    broker_ms = int(stamp) if isinstance(stamp, (int, float)) and stamp > 0 else None
    token = str(inst).split(":")[-1]
    return Tick(token, ltp, broker_ms)
