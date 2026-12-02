"""SQLite persistence (stdlib sqlite3; swap for Postgres by changing connect())."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pandas as pd

from config import DB_PATH
from data_gen import build_dataset


def connect() -> sqlite3.Connection:
    return sqlite3.connect(str(DB_PATH), check_same_thread=False)


SMALL_DATASET = dict(n_attendees=1500, n_events=6, n_speakers=30)  # used by the test suite


def seed_database(force: bool = False, small: bool = False) -> bool:
    """Create and populate tables once. Returns True if data was written.

    small=True builds the reduced dataset used by tests; the default is the full brief-scale set.
    """
    with closing(connect()) as conn:
        has_events = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='events'"
        ).fetchone()[0]
        if has_events and not force:
            return False
        for name, df in build_dataset(**(SMALL_DATASET if small else {})).items():
            df.to_sql(name, conn, if_exists="replace", index=False)
        conn.commit()
    return True


def table(name: str) -> pd.DataFrame:
    with closing(connect()) as conn:
        return pd.read_sql(f"SELECT * FROM {name}", conn)


def execute(sql: str, params: tuple = ()) -> None:
    with closing(connect()) as conn:
        conn.execute(sql, params)
        conn.commit()


def insert_row(name: str, row: dict) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    execute(f"INSERT INTO {name} ({cols}) VALUES ({marks})", tuple(row.values()))


def next_id(name: str, col: str) -> int:
    with closing(connect()) as conn:
        return conn.execute(f"SELECT COALESCE(MAX({col}), 0) + 1 FROM {name}").fetchone()[0]
