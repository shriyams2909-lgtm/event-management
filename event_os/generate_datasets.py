"""Regenerate the synthetic dataset, the SQLite database, and the CSV + ZIP exports.

    python generate_datasets.py

Default scale: 100 events, 1,000 sessions, 300 speakers, 10,000 attendees, ~25k registrations.
Sizes are set by N_EVENTS, N_ATTENDEES, N_SPEAKERS and SESSIONS_PER_EVENT in data_gen.py.
E01-E06 are fixed (the demo logins and tests use E05 and E06 as upcoming events).
"""
from __future__ import annotations

import zipfile

import pandas as pd

import schema
from config import DB_PATH, RANDOM_SEED, ROOT, TICKET_TYPES
from storage import seed_database, table

DATA = ROOT / "data"
ZIP_PATH = DATA / "event_management_datasets.zip"
CSV_FILES = ["events.csv", "sessions.csv", "speakers.csv", "attendees.csv", "registrations.csv",
             "tickets.csv", "checkins.csv", "feedback.csv", "networking_matches.csv",
             "sponsors.csv", "venues.csv"]


def export_csvs() -> list[str]:
    DATA.mkdir(exist_ok=True)
    events = table("events")
    regs = table("registrations")
    pays = table("payments")
    fb = table("session_feedback")
    cm = table("feedback_comments")
    nm = table("networking_connections")

    venues = (events.groupby("city").agg(capacity=("capacity", "max"), events_hosted=("event_id", "count"))
              .reset_index())
    venues.insert(0, "venue_id", [f"V{i + 1:02d}" for i in range(len(venues))])
    venues["venue_name"] = venues.city.map(lambda c: f"{c} Convention Centre (synthetic)")

    price_of = dict(zip(events.event_id, events.price))
    paid_ids = set(pays.reg_id.dropna().astype(int))
    tickets = regs[["reg_id", "event_id", "attendee_id", "tier", "status"]].copy()
    tickets.insert(0, "ticket_id", [f"T{r:06d}" for r in tickets.reg_id])
    tickets["amount"] = [
        0.0 if r.tier not in TICKET_TYPES or int(price_of[r.event_id]) == 0 else
        float(price_of[r.event_id]) * TICKET_TYPES[r.tier]
        for r in tickets.itertuples()]
    tickets["source"] = ["live" if int(r) in paid_ids else "generated" for r in tickets.reg_id]

    checkins = regs[regs.checked_in == 1][["reg_id", "event_id", "attendee_id", "tier"]].copy()
    checkins.insert(0, "checkin_id", [f"C{r:06d}" for r in checkins.reg_id])

    feedback = fb.merge(cm, on=["reg_id", "session_id"], how="left")
    feedback.insert(0, "feedback_id", [f"F{i + 1:06d}" for i in range(len(feedback))])
    feedback["comment"] = feedback["comment"].fillna("")

    exports = {
        "events.csv": events,
        "sessions.csv": table("sessions"),
        "speakers.csv": table("speakers"),
        "attendees.csv": table("attendees"),
        "registrations.csv": regs,
        "tickets.csv": tickets,
        "checkins.csv": checkins,
        "feedback.csv": feedback,
        "networking_matches.csv": nm,
        "sponsors.csv": table("sponsors"),
        "venues.csv": venues,
    }
    for name, df in exports.items():
        df.to_csv(DATA / name, index=False)
    return CSV_FILES


def build_zip() -> str:
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in CSV_FILES:
            z.write(DATA / name, arcname=name)
    return str(ZIP_PATH.relative_to(ROOT))


def main() -> None:
    seed_database(force=True)
    schema.reset_extra_tables()
    schema.ensure_tables()
    export_csvs()
    print(f"Database: {DB_PATH} (seed {RANDOM_SEED})")
    print(f"CSV files written to {DATA}")
    print(f"ZIP: {build_zip()}")


if __name__ == "__main__":
    main()
