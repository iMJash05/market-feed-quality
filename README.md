# How much can you trust a live market-data feed?

A measurement study of a retail stockbroker's real-time price feed for Indian equities
(NSE), and an evaluation of the checks a trading system can use to catch bad data.

**Status:** recording live since 13 November 2026, one full trading day at a time
(about 2,960 NSE stocks, about 25 million price updates a day). Report: December 2026.

## Why

I build [EON](https://jash.live), a desktop trading terminal that streams live prices from a
broker's WebSocket feed and places real orders. One morning a truncated response from the
broker replaced the list of 2,900 stocks with a single wrong entry, and nothing in the
program noticed. That raised the question this project tries to answer with data instead of
anecdotes: **how often does a real feed deliver data that is late, missing, stale or wrong,
and which online checks catch those faults without raising false alarms?**

## What is measured

For every recorded trading day:

| Property | How |
|---|---|
| Latency | arrival on the recording PC minus the broker's own timestamp, corrected for the PC's clock error measured over NTP every 15 minutes |
| Subscribe burst | how many updates arrive in the first 10 s after connecting, and how stale they are |
| Gaps and silences | per-stock longest gap; whole seconds in market hours with no update at all |
| Ordering | ticks whose broker timestamp is older than the previous tick of the same stock |
| Duplicates | identical (price, timestamp) pairs delivered twice |
| Connection health | disconnects, reconnect time, refused logins |
| Malformed frames | anything that is not a well-formed price tick, kept verbatim |

## Fault injection

Real failures are too rare to compare detectors fairly, so known faults are injected into
the real recordings and each detector is scored on recall, detection delay and false
alarms per hour on the untouched data:

| Fault | Modelled on | Detector |
|---|---|---|
| freeze: one stock stops updating | a dropped subscription | per-stock staleness, adaptive to the stock's own tick rate |
| spike: one wrong price | a corrupted message | jump test against the stock's rolling median move |
| stall: the whole feed goes silent | a dead connection that looks open | feed-wide silence timer |
| replay: an old price arrives late | a retransmission after reconnect | timestamp-regression check |

## How the data is collected

`feedstudy.record` opens **one** WebSocket connection (the broker allows three per user;
the trading app uses two) and only listens. It makes no REST calls, so it does not touch
the account's daily request quota, and it never logs in by itself: it reuses the token the
trading app already holds. The socket thread only timestamps and queues frames; parsing and
compressed writing happen on a separate thread, because a slow reader is disconnected by
the broker.

```
python -m feedstudy.record --app-dir <EON source> --client-id <id> --out <data folder>
python -m feedstudy.analyze <data folder>/<day> --out results
```

## Data policy

Raw exchange price data is not redistributed here. The repository holds the code, the
method and aggregate results only.

## Layout

```
feedstudy/recorder.py   live recorder (socket thread + writer thread + NTP clock sampling)
feedstudy/frames.py     frame decoding; every non-tick frame is classified, not dropped
feedstudy/clock.py      SNTP clock-offset measurement (RFC 4330)
feedstudy/analyze.py    per-day measurements
feedstudy/faults.py     fault injection and detectors
tests/                  unit tests (synthetic data only)
```

Author: Jash Patel, Jain (Deemed-to-be University), Bengaluru. MIT licence.
