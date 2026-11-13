"""Detectors and injection on a synthetic, well-behaved feed: each detector must catch the
fault it was built for, and raise no alarms on the clean feed."""
import numpy as np
import pandas as pd

from feedstudy import faults


def synthetic(n_tokens=20, seconds=1800, rate=2.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = 1_794_545_000.0
    for tok in range(1, n_tokens + 1):
        n = rng.poisson(rate * seconds)
        t = np.sort(rng.uniform(t0, t0 + seconds, n))
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.0003, n)))
        price = np.round(price / 0.05) * 0.05
        rows.append(pd.DataFrame({"arr_ns": (t * 1e9).astype("int64"), "token": tok,
                                  "ltp": price, "broker_ms": np.floor(t * 1000) - 20}))
    return pd.concat(rows).sort_values("arr_ns").reset_index(drop=True)


def test_clean_feed_has_no_alarms():
    df = synthetic()
    f = faults._frame(df)
    cols = [f[c].to_numpy() for c in ("t", "token", "price", "broker_ms")]
    for det in (faults.StallDetector(), faults.StaleDetector(), faults.RegressDetector()):
        assert det.run(*cols) == [], det.name


def test_each_detector_catches_its_fault():
    df = synthetic()
    table = faults.evaluate(df, trials=10, duration_s=120.0)
    recall = {(r.fault, r.detector): r.recall for r in table.itertuples()}
    assert recall[("stall", "stall")] == 1.0
    assert recall[("freeze", "stale")] == 1.0
    assert recall[("spike", "jump")] == 1.0
    assert recall[("replay", "regress")] >= 0.9     # a replay of the same ms can tie
