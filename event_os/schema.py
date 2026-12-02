"""Tables and columns added on top of the generated datasets, plus demo users and discount codes.

Idempotent: safe to call on every start-up.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing

from storage import connect

DDL = [
    """CREATE TABLE IF NOT EXISTS session_bookings (
        reg_id INTEGER NOT NULL, session_id TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, PRIMARY KEY (reg_id, session_id))""",
    """CREATE TABLE IF NOT EXISTS discount_codes (
        code TEXT PRIMARY KEY, percent_off REAL NOT NULL, valid_until TEXT)""",
    """CREATE TABLE IF NOT EXISTS payments (
        payment_id TEXT PRIMARY KEY, event_id TEXT, reg_id INTEGER, amount REAL,
        kind TEXT, status TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS registration_details (
        reg_id INTEGER PRIMARY KEY, email TEXT, phone TEXT, dietary TEXT, organization TEXT)""",
    """CREATE TABLE IF NOT EXISTS feedback_comments (
        reg_id INTEGER, session_id TEXT, comment TEXT, PRIMARY KEY (reg_id, session_id))""",
    """CREATE TABLE IF NOT EXISTS networking_connections (
        event_id TEXT, attendee_id TEXT, other_id TEXT, status TEXT, source TEXT,
        PRIMARY KEY (event_id, attendee_id, other_id))""",
    """CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY, name TEXT, role TEXT, attendee_id TEXT,
        speaker_id TEXT, sponsor_id TEXT, event_id TEXT)""",
]

DISCOUNTS = [("EARLY10", 0.10, "2027-06-30"), ("STUDENT20", 0.20, None)]

# Demo logins. Demo authentication only: no passwords, not production-grade security.
DEMO_USER_TEMPLATES = [
    ("u_attendee", "Demo Attendee", "Attendee", "A00000", None, None, None),
    ("u_speaker", "Demo Speaker", "Speaker", None, "{speaker}", None, None),
    ("u_organizer", "Demo Organizer", "Organizer", None, None, None, "E05"),
    ("u_director", "Demo Event Director", "Event Director", None, None, None, None),
    ("u_sponsor", "Demo Sponsor", "Sponsor", None, None, "E05-P0", "E05"),
    ("u_admin", "Demo Admin", "Admin", None, None, None, None),
]


EXTRA_TABLES = ["session_bookings", "discount_codes", "payments", "registration_details",
                "feedback_comments", "networking_connections", "users"]


def reset_extra_tables() -> None:
    """Drop tables created by this module. Use together with seed_database(force=True)."""
    with closing(connect()) as c:
        for t in EXTRA_TABLES:
            c.execute(f"DROP TABLE IF EXISTS {t}")
        c.commit()


def ensure_tables() -> None:
    with closing(connect()) as c:
        for stmt in DDL:
            c.execute(stmt)
        # Event columns the generated data does not have yet.
        for col in ("end_date", "description"):
            try:
                c.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists
        c.execute("UPDATE events SET end_date = start_date WHERE end_date IS NULL")
        c.executemany("INSERT OR IGNORE INTO discount_codes VALUES (?,?,?)", DISCOUNTS)
        speaker = c.execute("SELECT speaker_id FROM sessions LIMIT 1").fetchone()[0]
        users = [tuple(speaker if v == "{speaker}" else v for v in row)
                 for row in DEMO_USER_TEMPLATES]
        c.executemany("INSERT OR IGNORE INTO users VALUES (?,?,?,?,?,?,?)", users)
        c.commit()
