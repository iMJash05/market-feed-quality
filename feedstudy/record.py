"""Command line: record the live feed until stopped.

    python -m feedstudy.record --app-dir D:\\WC --client-id <id> --out D:\\feed-study-data

Runs indefinitely; it connects only during NSE hours (Mon-Fri 08:55-15:40 IST) and idles
otherwise, so it can be left running for weeks. Stop with Ctrl+C or by creating a file
named STOP in the output folder.
"""
import argparse
import signal
import time
from pathlib import Path

from . import eon_source
from .recorder import Recorder

PRICE_URL = "wss://ws-prices.indstocks.com/api/v1/ws/prices"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--app-dir", required=True, help="folder of the EON source (for its keyring helper)")
    ap.add_argument("--client-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    db = eon_source.account_db(args.client_id)
    tokens = [tok for tok, _ in eon_source.instruments(db)]
    rec = Recorder(out, PRICE_URL, lambda: eon_source.token(args.app_dir, args.client_id)[0], tokens)
    stop_file = out / "STOP"
    stop_file.unlink(missing_ok=True)
    signal.signal(signal.SIGINT, lambda *_: rec.halt.set())
    rec.start()
    try:
        while not rec.halt.is_set():
            if stop_file.exists():
                rec.halt.set()
                break
            time.sleep(2)
    finally:
        rec.stop()


if __name__ == "__main__":
    main()
