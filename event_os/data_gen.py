"""Seeded synthetic event data: structurally realistic, for demos and model training.

Latent attendance depends on lead time, price, past behaviour, locality and topic overlap,
so the no-show model has real signal to learn. Replace with your ticketing/CRM export in production.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TODAY

TOPICS = ["AI & ML", "Data Engineering", "Cloud & DevOps", "Security",
          "Product Management", "Leadership & Culture", "Sales & Marketing", "Design & UX"]
ROLE_WEIGHTS = {"Engineer": 0.30, "Data Scientist": 0.12, "Product Manager": 0.15,
                "Executive": 0.10, "Marketer": 0.13, "Designer": 0.10, "Sales": 0.10}
ROLE_TOPICS = {
    "Engineer": ["Cloud & DevOps", "Security", "Data Engineering", "AI & ML"],
    "Data Scientist": ["AI & ML", "Data Engineering"],
    "Product Manager": ["Product Management", "Design & UX"],
    "Executive": ["Leadership & Culture", "AI & ML", "Product Management"],
    "Marketer": ["Sales & Marketing", "Product Management"],
    "Designer": ["Design & UX", "Product Management"],
    "Sales": ["Sales & Marketing", "Leadership & Culture"],
}
INDUSTRIES = ["Fintech", "Healthcare", "Retail", "SaaS", "Manufacturing", "Media", "Public Sector"]
CITIES = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi NCR"]
CITY_P = [0.35, 0.25, 0.12, 0.10, 0.08, 0.10]
EVENT_KINDS = ["conference", "workshop", "webinar", "corporate"]
ROLE_CODE = {r: i for i, r in enumerate(ROLE_WEIGHTS)}
SESSION_TEMPLATES = ["Keynote: where the field goes next", "Deep dive: building at scale",
                     "Panel: lessons from production", "Hands-on lab",
                     "Fireside chat: scaling teams", "Case study: pilot to platform"]
EVENT_SPECS = [
    ("AI Summit 2026 - Spring", "conference", date(2026, 3, 14), "Bengaluru", 500, 4999,
     ["AI & ML", "Data Engineering", "Leadership & Culture", "Product Management"]),
    ("Cloud & Security Workshop", "workshop", date(2026, 5, 9), "Chennai", 80, 2499,
     ["Cloud & DevOps", "Security", "Data Engineering"]),
    ("Product Leaders Webinar Series", "webinar", date(2026, 7, 22), "Chennai", 1200, 0,
     ["Product Management", "Design & UX"]),
    ("Sales Leadership Offsite", "corporate", date(2026, 9, 18), "Mumbai", 150, 0,
     ["Sales & Marketing", "Leadership & Culture"]),
    ("Data & AI Engineering Conference", "conference", date(2026, 12, 15), "Chennai", 400, 3999,
     ["AI & ML", "Data Engineering", "Cloud & DevOps", "Security"]),
    ("Design Systems Workshop", "workshop", date(2027, 2, 10), "Hyderabad", 60, 2999,
     ["Design & UX", "Product Management"]),
]
SPONSOR_POOL = [("Nimbus Cloud", "Cloud & DevOps"), ("Apex Analytics", "Data Engineering"),
                ("Veda Security", "Security"), ("Lumen Learning", "Leadership & Culture"),
                ("Orbit HR", "Leadership & Culture"), ("Kite Payments", "Sales & Marketing"),
                ("Canvas Labs", "Design & UX")]
SPONSOR_TIERS = [("Platinum", 300000), ("Gold", 150000), ("Silver", 60000)]

# Brief-scale volumes. EVENT_SPECS fixes E01-E06 (the demo logins and tests rely on E05/E06 being upcoming).
N_EVENTS = 100
N_ATTENDEES = 10000
N_SPEAKERS = 300
SESSIONS_PER_EVENT = 10
EVENT_CAPACITIES = [100, 150, 200, 300, 400, 500]
EVENT_PRICES = {"conference": [2999, 3999, 4999], "workshop": [1999, 2499, 2999],
                "webinar": [0], "corporate": [0]}


def _events(rng, n_events: int = len(EVENT_SPECS)) -> pd.DataFrame:
    rows = []
    for i in range(1, n_events + 1):
        if i <= len(EVENT_SPECS):
            title, kind, start, city, cap, price, topics = EVENT_SPECS[i - 1]
        else:
            kind = str(rng.choice(EVENT_KINDS))
            start = date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 900)))
            city = str(rng.choice(CITIES, p=CITY_P))
            cap = int(rng.choice(EVENT_CAPACITIES))
            price = int(rng.choice(EVENT_PRICES[kind]))
            topics = [str(t) for t in rng.choice(TOPICS, size=int(rng.integers(2, 5)), replace=False)]
            title = f"{kind.title()} {i:03d}: {topics[0]} in practice"
        rows.append({"event_id": f"E{i:02d}", "title": title, "kind": kind,
                     "start_date": start.isoformat(), "city": city, "capacity": int(cap),
                     "price": int(price), "topics": "|".join(topics)})
    return pd.DataFrame(rows)


def _attendees(rng, n: int) -> pd.DataFrame:
    roles = rng.choice(list(ROLE_WEIGHTS), size=n, p=list(ROLE_WEIGHTS.values()))
    rows = []
    for i, role in enumerate(roles):
        role = str(role)
        primary = str(rng.choice(ROLE_TOPICS[role]))
        secondary = str(rng.choice([t for t in TOPICS if t != primary]))
        rows.append({
            "attendee_id": f"A{i:05d}", "name": f"Attendee {i:05d}", "role": role,
            "seniority": 3 if role == "Executive" else int(rng.integers(1, 3)),
            "industry": str(rng.choice(INDUSTRIES)),
            "company": f"Company {int(rng.integers(1, 250)):03d}",
            "home_city": str(rng.choice(CITIES, p=CITY_P)),
            "years_exp": int(rng.integers(1, 25)),
            "interests": f"{primary}|{secondary}",  # primary first: it carries more weight
        })
    return pd.DataFrame(rows)


def _speakers(rng, n: int = 30) -> pd.DataFrame:
    titles = ["Principal Engineer", "Head of Product", "VP Data", "Director of Design", "CISO", "Founder"]
    rows = []
    for i in range(n):
        exp = TOPICS[i % len(TOPICS)]
        facts = [f"{int(rng.integers(5, 20))} years in {exp.lower()}",
                 f"led {int(rng.integers(3, 15))} {exp.lower()} programmes at scale",
                 f"has spoken at {int(rng.integers(5, 60))} industry events"]
        rows.append({"speaker_id": f"S{i:02d}", "name": f"Speaker {i:02d}",
                     "title": titles[i % len(titles)],
                     "company": f"Company {int(rng.integers(1, 250)):03d}",
                     "expertise": exp, "bio_facts": "|".join(facts)})
    return pd.DataFrame(rows)


def _sessions(rng, events: pd.DataFrame, speakers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev in events.itertuples(index=False):
        topics = ev.topics.split("|")
        for j in range(SESSIONS_PER_EVENT):
            topic = topics[j % len(topics)]
            pool = speakers.loc[speakers.expertise == topic, "speaker_id"].to_numpy()
            rows.append({"session_id": f"{ev.event_id}-S{j}", "event_id": ev.event_id,
                         "title": f"{topic}: {SESSION_TEMPLATES[j % len(SESSION_TEMPLATES)]}", "topic": topic,
                         "speaker_id": str(rng.choice(pool)), "start_time": f"{9 + j:02d}:00",
                         "end_time": f"{10 + j:02d}:00", "room": f"Hall {'ABC'[j % 3]}",
                         "room_capacity": max(20, int(ev.capacity) // 2)})
    return pd.DataFrame(rows)


def _sponsors(rng, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev in events.itertuples(index=False):
        picks = rng.choice(len(SPONSOR_POOL), size=3, replace=False)
        for k, p in enumerate(picks):
            name, topic = SPONSOR_POOL[p]
            tier, amount = SPONSOR_TIERS[k]
            rows.append({"sponsor_id": f"{ev.event_id}-P{k}", "event_id": ev.event_id,
                         "name": name, "topic": topic, "tier": tier, "amount": amount})
    return pd.DataFrame(rows)


def build_dataset(seed: int = RANDOM_SEED, n_attendees: int = N_ATTENDEES,
                  n_events: int = N_EVENTS, n_speakers: int = N_SPEAKERS) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    events = _events(rng, n_events)
    attendees = _attendees(rng, n_attendees)
    speakers = _speakers(rng, n_speakers)
    sessions = _sessions(rng, events, speakers)
    sponsors = _sponsors(rng, events)

    interests = [set(s.split("|")) for s in attendees.interests]
    prior_regs = np.zeros(n_attendees)
    prior_att = np.zeros(n_attendees)
    regs, att_rows, fb_rows, lead_rows = [], [], [], []
    reg_id = 1

    for ev in events.sort_values("start_date").itertuples(index=False):
        start = date.fromisoformat(ev.start_date)
        past = start < TODAY
        ev_topics = set(ev.topics.split("|"))
        overlap = np.array([len(i & ev_topics) for i in interests])
        w = (0.5 + 1.5 * overlap).astype(float)
        w /= w.sum()
        n_sample = min(n_attendees, int(ev.capacity * rng.uniform(0.75, 1.2)))
        order = rng.choice(n_attendees, size=n_sample, replace=False, p=w)

        ev_sessions = sessions[sessions.event_id == ev.event_id]
        topic_of = dict(zip(ev_sessions.session_id, ev_sessions.topic))
        ev_sponsors = sponsors[sponsors.event_id == ev.event_id]

        for rank, j in enumerate(order):
            a = attendees.iloc[j]
            status = "registered" if rank < ev.capacity else "waitlisted"
            lead = int(np.clip(rng.exponential(28) + 1, 1, 150))
            paid = ev.price > 0
            tier = "Free" if not paid else ("VIP" if rng.random() < 0.15 else "Standard")
            is_local = a.home_city == ev.city
            prate = (prior_att[j] + 1) / (prior_regs[j] + 2)

            attended = None
            if past and status == "registered":
                logit = (1.3 + 0.7 * paid - 0.03 * lead + 1.2 * (prate - 0.5)
                         + 0.4 * is_local + 0.35 * overlap[j]
                         - 0.6 * (ev.kind == "webinar") + 0.3 * (tier == "VIP")
                         + rng.normal(0, 0.6))
                attended = int(rng.random() < 1 / (1 + np.exp(-logit)))

            regs.append({
                "reg_id": reg_id, "event_id": ev.event_id, "attendee_id": a.attendee_id,
                "status": status, "tier": tier, "price_paid": int(paid), "lead_days": lead,
                "is_local": int(is_local), "prior_attend_rate": round(float(prate), 4),
                "overlap": int(overlap[j]), "reminders_sent": int(rng.integers(0, 3)),
                "registered_on": (start - timedelta(days=lead)).isoformat(),
                "attended": attended, "checked_in": 1 if attended == 1 else 0,
                "noshow": None if attended is None else 1 - attended,
            })

            if past and status == "registered":
                prior_regs[j] += 1
                prior_att[j] += attended

            if attended == 1:
                match = np.array([1.0 if topic_of[s] in interests[j] else 0.0
                                  for s in ev_sessions.session_id])
                wts = 0.3 + 2 * match
                wts /= wts.sum()
                k = min(int(rng.integers(1, 5)), len(ev_sessions))
                picked = rng.choice(ev_sessions.session_id.to_numpy(), size=k, replace=False, p=wts)
                for sid in picked:
                    att_rows.append({"reg_id": reg_id, "attendee_id": a.attendee_id,
                                     "event_id": ev.event_id, "session_id": str(sid)})
                    if rng.random() < 0.6:
                        topic = topic_of[sid]
                        rating = int(np.clip(round(3.6 + 0.4 * overlap[j]
                                                   + 0.5 * (topic in interests[j])
                                                   + rng.normal(0, 0.9)), 1, 5))
                        fb_rows.append({"reg_id": reg_id, "event_id": ev.event_id,
                                        "session_id": str(sid), "rating": rating})
                for sp in ev_sponsors.itertuples(index=False):
                    p_scan = 0.03 + 0.06 * (sp.topic in interests[j])
                    if rng.random() < p_scan:
                        lead_rows.append({"event_id": ev.event_id, "sponsor_id": sp.sponsor_id,
                                          "attendee_id": a.attendee_id,
                                          "scanned_at": start.isoformat()})
            reg_id += 1

    return {
        "attendees": attendees, "speakers": speakers, "events": events, "sessions": sessions,
        "sponsors": sponsors, "registrations": pd.DataFrame(regs),
        "session_attendance": pd.DataFrame(att_rows),
        "session_feedback": pd.DataFrame(fb_rows),
        "sponsor_leads": pd.DataFrame(lead_rows),
    }
