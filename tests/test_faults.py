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


def _messy(seed=4):
    """A synthetic feed with everything the detectors react to: bursts, silences, spikes,
    zero and negative prices, missing and out-of-order broker timestamps."""
    rng = np.random.default_rng(seed)
    df = synthetic(n_tokens=12, seconds=1200, rate=1.5, seed=seed)
    n = len(df)
    i = rng.choice(n, 40, replace=False)
    df.loc[i[:15], "ltp"] *= rng.choice([1.3, 0.7], 15)
    df.loc[i[15:18], "ltp"] = 0.0
    df.loc[i[18:20], "ltp"] = -1.0
    df.loc[i[20:30], "broker_ms"] = np.nan
    df.loc[i[30:], "broker_ms"] -= 5000
    quiet = (df["token"] == 3) & (df["arr_ns"] > df["arr_ns"].iloc[n // 2])
    df = df[~(quiet & (df["arr_ns"] < df["arr_ns"].iloc[n // 2] + 200e9))]
    return df.reset_index(drop=True)


def test_fast_detectors_match_the_reference_loops():
    from tests import reference_detectors as ref
    for name, df in (("clean", synthetic()), ("messy4", _messy(4)), ("messy9", _messy(9))):
        cols = [faults._frame(df)[c].to_numpy() for c in ("t", "token", "price", "broker_ms")]
        for fast, slow in ((faults.StaleDetector(), ref.StaleDetector()),
                           (faults.JumpDetector(), ref.JumpDetector()),
                           (faults.RegressDetector(), ref.RegressDetector())):
            got, want = fast.run(*cols), slow.run(*cols)
            assert len(got) == len(want), fast.name
            assert all(a[1] == b[1] and abs(a[0] - b[0]) < 1e-6 for a, b in zip(got, want)), fast.name
        if name != "clean":                     # the messy feeds must actually exercise the alarms
            assert faults.JumpDetector().run(*cols) and faults.RegressDetector().run(*cols)
