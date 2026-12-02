"""KPIs, sponsor ROI, networking simulation and the What-If estimator.

Labelling: anything derived from simulation is marked SIMULATED in the UI.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from config import TICKET_TYPES
from services import get_event
from storage import execute, insert_row, table


def event_analytics(event_id: str, costs: float = 0.0) -> dict:
    ev = get_event(event_id)
    regs = table("registrations")
    r = regs[regs.event_id == event_id]
    conf = r[r.status == "registered"]
    pays = table("payments")
    pe = pays[pays.event_id == event_id]

    # Generated history has no payment rows; estimate its ticket revenue from price x tier.
    paid_regs = set(pe.reg_id.dropna().astype(int))
    gen = conf[(conf.price_paid == 1) & (~conf.reg_id.isin(paid_regs))]
    gen_rev = float(sum(float(ev.price) * TICKET_TYPES.get(t, 1.0) for t in gen.tier))
    ticket_rev = gen_rev + float(pe.amount.sum()) if len(pe) else gen_rev

    measured = conf.attended.dropna()
    checked = int((conf.checked_in == 1).sum())
    sp = table("sponsors")
    sponsor_rev = float(sp.loc[sp.event_id == event_id, "amount"].sum())
    leads = table("sponsor_leads")
    n_leads = int((leads.event_id == event_id).sum())
    fb = table("session_feedback")
    fb = fb[fb.event_id == event_id]
    att = table("session_attendance")
    att = att[att.event_id == event_id]
    revenue = ticket_rev + sponsor_rev
    return {
        "registrations": int(len(r)),
        "confirmed": int(len(conf)),
        "waitlisted": int((r.status == "waitlisted").sum()),
        "cancelled": int((r.status == "cancelled").sum()),
        "checked_in": checked,
        "no_show_rate": float(1 - measured.mean()) if len(measured) else None,
        "avg_session_rating": float(fb.rating.mean()) if len(fb) else None,
        "sessions_per_attendee": float(len(att) / checked) if checked else None,
        "ticket_revenue": ticket_rev,
        "sponsor_revenue": sponsor_rev,
        "revenue": revenue,
        "costs": float(costs),
        "roi": (revenue - costs) / costs if costs > 0 else None,
        "cost_per_checkin": costs / checked if checked and costs > 0 else None,
        "sponsor_leads": n_leads,
        "cost_per_lead": costs / n_leads if n_leads and costs > 0 else None,
    }


def sponsor_roi(sponsor_id: str, value_per_lead: float) -> dict:
    sp = table("sponsors")
    s = sp.loc[sp.sponsor_id == sponsor_id].iloc[0]
    leads = table("sponsor_leads")
    L = leads[leads.sponsor_id == sponsor_id]
    att = table("attendees")
    interests = dict(zip(att.attendee_id, att.interests))
    match = float(np.mean([s.topic in interests.get(a, "") for a in L.attendee_id])) if len(L) else 0.0
    qualified = int(round(len(L) * match))
    pipeline = qualified * value_per_lead
    return {"leads": int(len(L)), "qualified_leads": qualified, "topic_match_rate": match,
            "pipeline_value": pipeline, "sponsorship": float(s.amount),
            "roi": (pipeline - float(s.amount)) / float(s.amount) if s.amount else None}


def whatif(base: dict, p: dict) -> dict:
    """Documented estimator. Coefficients are assumptions, not fitted from data.

    demand      = base_regs * price_factor * budget_factor * session_factor, capped at capacity
    price_factor   = (base_eff_price / eff_price) ** 1.2       (assumed price elasticity 1.2)
    eff_price      = price * (1 - discount)
    budget_factor  = 1 + 0.15 * ln(1 + budget / base_budget)   (assumed diminishing returns)
    session_factor = 1 + 0.03 * (sessions - base_sessions)     (assumed programme-breadth effect)
    attendance  = demand * (1 - base_noshow_rate)
    ticket_rev  = demand * eff_price (0 for free events)
    marketing_roi = (ticket_rev - base_ticket_rev) / budget  (incremental return per unit budget)
    """
    def scenario(price, disc, budget, sessions, capacity):
        eff = price * (1 - disc)
        base_eff = base["price"]
        price_f = (base_eff / eff) ** 1.2 if eff > 0 and base_eff > 0 else 1.0
        budget_f = 1 + 0.15 * math.log(1 + budget / max(base["budget"], 1.0))
        session_f = 1 + 0.03 * (sessions - base["sessions"])
        demand = min(capacity, base["registrations"] * price_f * budget_f * session_f)
        ticket = demand * eff
        return {"registrations": demand, "attendance": demand * (1 - base["noshow_rate"]),
                "ticket_revenue": ticket, "capacity_utilisation": demand / capacity if capacity else 0.0,
                "attendance_utilisation": demand * (1 - base["noshow_rate"]) / capacity if capacity else 0.0}

    b = scenario(base["price"], 0.0, base["budget"], base["sessions"], base["capacity"])
    s = scenario(p["price"], p["discount"], p["budget"], p["sessions"], p["capacity"])
    s["marketing_roi"] = (s["ticket_revenue"] - b["ticket_revenue"]) / p["budget"] if p["budget"] > 0 else None
    return {"baseline": b, "scenario": s, "label": "SIMULATED estimate - not an observed result"}


def simulate_networking(event_id: str, rec, regs: pd.DataFrame, sample: int = 100,
                        seed: int = 42) -> dict:
    """SIMULATED acceptance. P(accept) = sigmoid(6 * match_score - 4), an assumed response model.

    Written to networking_connections with source='simulated'; the measured rate is whatever the
    assumption produces. It is not evidence of real attendee behaviour.
    """
    rng = np.random.default_rng(seed)
    execute("DELETE FROM networking_connections WHERE event_id=? AND source='simulated'", (event_id,))
    people = sorted(regs.loc[(regs.event_id == event_id) & (regs.status == "registered"), "attendee_id"].unique())[:sample]
    accepted = proposed = 0
    for a in people:
        m = rec.match_attendees(a, event_id, regs, k=5)
        for row in m.itertuples():
            p = 1 / (1 + math.exp(-(6 * row.match_score - 4)))
            ok = bool(rng.random() < p)
            proposed += 1
            accepted += ok
            insert_row("networking_connections", {"event_id": event_id, "attendee_id": a,
                                                  "other_id": row.attendee_id,
                                                  "status": "accepted" if ok else "rejected",
                                                  "source": "simulated"})
    return {"proposed": proposed, "accepted": accepted,
            "acceptance_rate": accepted / proposed if proposed else None,
            "label": "SIMULATED acceptance", "target": 0.60}
