"""Central settings. Environment variables override the defaults."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
try:  # optional: read a local .env file (see .env.example)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DB_PATH = Path(os.environ.get("EVENT_OS_DB", ROOT / "event_os.db"))
TODAY = (date.fromisoformat(os.environ["EVENT_OS_TODAY"])
         if os.environ.get("EVENT_OS_TODAY") else date.today())
RANDOM_SEED = 42
CURRENCY = "INR"
NOSHOW_TARGET_REDUCTION = 0.30
TICKET_TYPES = {"Early Bird": 0.8, "Standard": 1.0, "VIP": 1.5,
                "Student": 0.5, "Speaker": 0.0, "Sponsor": 0.0}  # multiplier on event base price
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
