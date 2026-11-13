"""Credentials and the instrument list, borrowed read-only from a local EON install.

The recorder never logs in by itself (a login can invalidate the running app's session and
the broker caps how often one may be made). It reuses the access token the trading app
already holds in Windows Credential Manager, and reads the instrument list from the app's
database through a read-only SQLite connection. Nothing here writes anywhere.
"""
import os
import sqlite3
import sys
from pathlib import Path


def _wc(app_dir):
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from wc import config          # noqa: E402 -- the app's own keyring helper
    return config


def token(app_dir, client_id):
    """-> (token, expiry) or (None, None). Only config.set_active (in memory) is used:
    accounts.activate() would write to the app's state file."""
    config = _wc(app_dir)
    config.set_active(client_id)
    tok, expiry = config.load_token()
    if not tok or not config.token_is_valid(expiry):
        return None, expiry
    return tok, expiry


def account_db(client_id):
    base = Path(os.environ.get("APPDATA") or Path.home()) / "ASTERION"
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in client_id) or "_"
    return base / "accounts" / safe / "asterion.db"


def instruments(db_path, series=("EQ", "BE")):
    """-> list of (token, trading_symbol) for NSE scripts of the given series."""
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        marks = ",".join("?" * len(series))
        rows = con.execute(
            f"SELECT security_id, trading_symbol FROM instruments "
            f"WHERE exch = 'NSE' AND series IN ({marks}) ORDER BY trading_symbol", series).fetchall()
    finally:
        con.close()
    return [(str(sid), sym) for sid, sym in rows if sid]
