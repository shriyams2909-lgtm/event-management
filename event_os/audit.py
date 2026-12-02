"""Append-only CSV audit and GenAI logs in logs/.

Logs ids, actions and status only. Passwords, API keys and contact details are never written.
"""
from __future__ import annotations

import csv
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import ROOT

LOG_DIR = Path(os.environ.get("EVENT_OS_LOG_DIR", ROOT / "logs"))
AUDIT_FIELDS = ["log_id", "timestamp", "user_id", "event_id", "action", "record_id", "status"]
GENAI_FIELDS = ["log_id", "timestamp", "user_id", "event_id", "model", "prompt_category",
                "input_metadata", "generated_output", "status"]


def _append(filename: str, fields: list[str], row: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / filename
    new_file = not path.exists()
    full = {"log_id": uuid.uuid4().hex,
            "timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow({k: "" if full.get(k) is None else full.get(k) for k in fields})


def log_audit(user_id, event_id, action, record_id, status) -> None:
    _append("audit_log.csv", AUDIT_FIELDS, {
        "user_id": user_id, "event_id": event_id or "", "action": action,
        "record_id": record_id if record_id is not None else "", "status": status})


def log_genai(user_id, event_id, model, prompt_category, input_metadata, output, status) -> None:
    _append("genai_log.csv", GENAI_FIELDS, {
        "user_id": user_id, "event_id": event_id or "", "model": model,
        "prompt_category": prompt_category, "input_metadata": input_metadata,
        "generated_output": output, "status": status})


def read_log(name: str) -> pd.DataFrame:
    path = LOG_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
