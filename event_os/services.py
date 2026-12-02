"""Event lifecycle services: ticketing, registration, waitlists, check-in, session booking,
feedback, sponsor leads and role-based access control.

Every public function takes `actor` (a row from the users table, as a dict). authorize() runs
first and raises PermissionError. Writes are audit-logged. Errors are ValueError or
PermissionError with messages written for end users.
"""
from __future__ import annotations

import uuid
from datetime import date, timedelta

import audit
import qr_manager as qr
from config import TICKET_TYPES, TODAY
from storage import execute, insert_row, next_id, table

PERMS = {
    "Attendee": {"register", "cancel", "transfer", "checkin", "feedback", "book_session", "network"},
    "Speaker": {"speaker_view", "generate_bio"},
    "Organizer": {"manage_event", "manage_sessions", "register", "cancel", "transfer", "checkin",
                  "walk_in", "analytics", "nudge", "report", "whatif", "generate", "book_session"},
    "Sponsor": {"sponsor_view", "scan_leads"},
    "Admin": {"manage_users", "settings", "audit_view"},
}
PERMS["Event Director"] = PERMS["Organizer"] | {"all_events", "create_event"}


def get_user(user_id: str) -> dict:
    users = table("users")
    row = users.loc[users.user_id == user_id]
    if row.empty:
        raise ValueError("Unknown user.")
    return {k: (None if v is None or (isinstance(v, float) and v != v) else v)
            for k, v in row.iloc[0].to_dict().items()}


def authorize(actor: dict, perm: str, event_id: str | None = None, attendee_id: str | None = None) -> None:
    role = (actor or {}).get("role")
    if role not in PERMS:
        raise PermissionError("Your account does not have a valid role.")
    if perm not in PERMS[role]:
        raise PermissionError(f"Your role ({role}) is not allowed to {perm.replace('_', ' ')}.")
    if role == "Attendee" and attendee_id is not None and actor.get("attendee_id") != attendee_id:
        raise PermissionError("You can only act on your own registration.")
    if role in ("Organizer", "Sponsor") and event_id is not None and actor.get("event_id") != event_id:
        raise PermissionError("You can only access your assigned event.")


# ---------- readers -------------------------------------------------------------------------
def get_event(event_id: str):
    ev = table("events")
    row = ev.loc[ev.event_id == event_id]
    if row.empty:
        raise ValueError("Event not found.")
    return row.iloc[0]


def _reg(reg_id) -> object:
    regs = table("registrations")
    row = regs.loc[regs.reg_id == int(reg_id)]
    if row.empty:
        raise ValueError("Registration not found. Check the ID or QR code.")
    return row.iloc[0]


def _attendee(attendee_id: str):
    att = table("attendees")
    row = att.loc[att.attendee_id == attendee_id]
    if row.empty:
        raise ValueError("Attendee profile not found.")
    return row.iloc[0]


def confirmed_count(event_id: str) -> int:
    regs = table("registrations")
    return int(((regs.event_id == event_id) & (regs.status == "registered")).sum())


def prior_attend_rate(attendee_id: str) -> float:
    regs, events = table("registrations"), table("events")
    past = set(events.loc[events.start_date.map(date.fromisoformat) < TODAY, "event_id"])
    h = regs[(regs.attendee_id == attendee_id) & regs.event_id.isin(past) & (regs.status == "registered")]
    attended = float(h.attended.fillna(0).sum())
    return round((attended + 1) / (len(h) + 2), 4)


def _valid_email(email: str) -> bool:
    return "@" in email and "." in email.split("@")[-1] and not email.startswith("@")


# ---------- events & sessions ---------------------------------------------------------------
def create_event(actor, title, kind, start, end, city, capacity, price, topics, description="") -> str:
    authorize(actor, "create_event")
    if not title.strip():
        raise ValueError("Event title is required.")
    if end < start:
        raise ValueError("End date cannot be before the start date.")
    if start < TODAY:
        raise ValueError("Event start date must be today or later.")
    if int(capacity) <= 0:
        raise ValueError("Capacity must be at least 1.")
    if not topics:
        raise ValueError("Choose at least one topic.")
    eid = f"E{table('events').shape[0] + 1:02d}"
    insert_row("events", {"event_id": eid, "title": title.strip(), "kind": kind,
                          "start_date": start.isoformat(), "end_date": end.isoformat(),
                          "city": city, "capacity": int(capacity), "price": int(price),
                          "topics": "|".join(topics), "description": description})
    audit.log_audit(actor["user_id"], eid, "event_create", eid, "ok")
    return eid


def create_session(actor, event_id, title, topic, speaker_id, start_time, end_time, room, room_capacity):
    authorize(actor, "manage_sessions", event_id)
    if not (start_time < end_time):
        raise ValueError("Session end time must be after its start time.")
    if not ("08:00" <= start_time and end_time <= "21:00"):
        raise ValueError("Sessions must run between 08:00 and 21:00.")
    ev = get_event(event_id)
    if int(room_capacity) <= 0 or int(room_capacity) > int(ev.capacity):
        raise ValueError("Room capacity must be between 1 and the event capacity.")
    spk = table("speakers")
    if speaker_id not in set(spk.speaker_id):
        raise ValueError("Speaker not found.")
    sess = table("sessions")
    same_room = sess[(sess.event_id == event_id) & (sess.room == room)]
    for s in same_room.itertuples():
        if start_time < s.end_time and end_time > s.start_time:
            raise ValueError(f"Room conflict: '{room}' is already booked for '{s.title}' at {s.start_time}.")
    sid = f"{event_id}-S{len(sess[sess.event_id == event_id]) + 1}"
    insert_row("sessions", {"session_id": sid, "event_id": event_id, "title": title.strip(),
                            "topic": topic, "speaker_id": speaker_id, "start_time": start_time,
                            "end_time": end_time, "room": room, "room_capacity": int(room_capacity)})
    audit.log_audit(actor["user_id"], event_id, "session_create", sid, "ok")
    return sid


# ---------- ticketing -----------------------------------------------------------------------
def ticket_price(event_id: str, ticket_type: str, discount_code: str | None = None, today=None):
    today = today or TODAY
    ev = get_event(event_id)
    if ticket_type not in TICKET_TYPES:
        raise ValueError(f"Unknown ticket type '{ticket_type}'.")
    if ticket_type == "Early Bird" and today > date.fromisoformat(ev.start_date) - timedelta(days=30):
        raise ValueError("Early Bird pricing has ended for this event.")
    base = float(ev.price) * TICKET_TYPES[ticket_type]
    disc = 0.0
    if discount_code and discount_code.strip():
        dc = table("discount_codes")
        row = dc.loc[dc.code == discount_code.strip().upper()]
        if row.empty:
            raise ValueError("Discount code not recognised.")
        vu = row.valid_until.iat[0]
        if isinstance(vu, str) and today > date.fromisoformat(vu):
            raise ValueError("This discount code has expired.")
        disc = float(row.percent_off.iat[0])
    return round(base * (1 - disc), 2), disc


def simulate_payment(amount: float, fail: bool = False) -> dict:
    """Simulated processor. No real payment is taken."""
    pid = "PAY-" + uuid.uuid4().hex[:10].upper()
    if fail:
        return {"payment_id": pid, "status": "failed"}
    return {"payment_id": pid, "status": "succeeded", "amount": amount}


def _insert_payment(event_id, reg_id, amount, kind, status, pid=None):
    insert_row("payments", {"payment_id": pid or "PAY-" + uuid.uuid4().hex[:10].upper(),
                            "event_id": event_id, "reg_id": int(reg_id), "amount": amount,
                            "kind": kind, "status": status, "created_at": TODAY.isoformat()})


# ---------- registration --------------------------------------------------------------------
def register(actor, event_id, attendee_id, ticket_type="Standard", discount_code=None,
             email="", phone="", dietary="None", organization="", simulate_fail=False) -> dict:
    authorize(actor, "register", event_id, attendee_id)
    ev = get_event(event_id)
    if date.fromisoformat(ev.start_date) < TODAY:
        raise ValueError("This event has already taken place.")
    if email and not _valid_email(email):
        raise ValueError("Please enter a valid email address.")
    _attendee(attendee_id)
    regs = table("registrations")
    dup = regs[(regs.event_id == event_id) & (regs.attendee_id == attendee_id) & (regs.status != "cancelled")]
    if len(dup):
        raise ValueError("This attendee is already registered for this event.")

    price, disc = ticket_price(event_id, ticket_type, discount_code)
    status = "registered" if confirmed_count(event_id) < int(ev.capacity) else "waitlisted"
    payment = None
    if status == "registered" and price > 0:
        payment = simulate_payment(price, fail=simulate_fail)
        if payment["status"] != "succeeded":
            audit.log_audit(actor["user_id"], event_id, "payment", None, "failed")
            raise ValueError("Payment was declined (simulated). No seat was reserved; please try another method.")

    a = _attendee(attendee_id)
    overlap = len(set(a.interests.split("|")) & set(ev.topics.split("|")))
    lead = max((date.fromisoformat(ev.start_date) - TODAY).days, 0)
    reg_id = next_id("registrations", "reg_id")
    insert_row("registrations", {
        "reg_id": reg_id, "event_id": event_id, "attendee_id": attendee_id, "status": status,
        "tier": ticket_type, "price_paid": int(price > 0), "lead_days": int(lead),
        "is_local": int(a.home_city == ev.city), "prior_attend_rate": prior_attend_rate(attendee_id),
        "overlap": int(overlap), "reminders_sent": 0, "registered_on": TODAY.isoformat(),
        "checked_in": 0})
    insert_row("registration_details", {"reg_id": reg_id, "email": email, "phone": phone,
                                        "dietary": dietary, "organization": organization})
    if payment:
        _insert_payment(event_id, reg_id, price, "sale", "succeeded", payment["payment_id"])
        audit.log_audit(actor["user_id"], event_id, "ticket_purchase", reg_id, "succeeded")
    audit.log_audit(actor["user_id"], event_id, "registration", reg_id, status)
    return {"reg_id": reg_id, "status": status, "price": price, "discount": disc,
            "payment_id": payment["payment_id"] if payment else None,
            "qr_token": qr.make_token(reg_id, event_id) if status == "registered" else None}


def register_group(actor, event_id, attendee_ids: list[str], ticket_type="Standard", discount_code=None):
    """All-or-nothing group booking: checks seats and duplicates before booking anyone."""
    ev = get_event(event_id)
    seats = int(ev.capacity) - confirmed_count(event_id)
    if len(attendee_ids) > seats:
        raise ValueError(f"Only {max(seats, 0)} seats remain but the group has {len(attendee_ids)}. Nothing was booked.")
    regs = table("registrations")
    for aid in attendee_ids:
        if len(regs[(regs.event_id == event_id) & (regs.attendee_id == aid) & (regs.status != "cancelled")]):
            raise ValueError(f"{aid} is already registered. Nothing was booked.")
    return [register(actor, event_id, aid, ticket_type, discount_code) for aid in attendee_ids]


def promote_waitlist(event_id: str):
    regs = table("registrations")
    ev = get_event(event_id)
    ev_regs = regs[regs.event_id == event_id]
    if (ev_regs.status == "registered").sum() >= int(ev.capacity):
        return None
    wait = ev_regs[ev_regs.status == "waitlisted"].sort_values("registered_on")
    if wait.empty:
        return None
    rid = int(wait.reg_id.iat[0])
    execute("UPDATE registrations SET status='registered' WHERE reg_id=?", (rid,))
    audit.log_audit("system", event_id, "waitlist_promote", rid, "ok")
    return rid


def cancel_registration(actor, reg_id) -> dict:
    r = _reg(reg_id)
    authorize(actor, "cancel", r.event_id, r.attendee_id)
    if r.status == "cancelled":
        raise ValueError("This registration is already cancelled.")
    if r.checked_in == 1:
        raise ValueError("Checked-in attendees cannot cancel. Please contact the organiser.")
    ev = get_event(r.event_id)
    days = (date.fromisoformat(ev.start_date) - TODAY).days
    pays = table("payments")
    paid = float(pays[(pays.reg_id == int(reg_id)) & (pays.kind == "sale") & (pays.status == "succeeded")].amount.sum())
    refund = 0.0
    if paid > 0:
        refund = round(paid * (1.0 if days >= 7 else 0.5), 2)  # 100% at 7+ days, else 50%
        _insert_payment(r.event_id, reg_id, -refund, "refund", "succeeded")
    execute("UPDATE registrations SET status='cancelled' WHERE reg_id=?", (int(reg_id),))
    execute("UPDATE session_bookings SET status='cancelled' WHERE reg_id=?", (int(reg_id),))
    promoted = promote_waitlist(r.event_id)
    audit.log_audit(actor["user_id"], r.event_id, "refund" if refund else "cancel", reg_id, "ok")
    return {"refund": refund, "promoted_reg_id": promoted}


def transfer_ticket(actor, reg_id, new_attendee_id: str) -> None:
    r = _reg(reg_id)
    authorize(actor, "transfer", r.event_id, r.attendee_id)
    if r.status != "registered":
        raise ValueError("Only confirmed tickets can be transferred.")
    if r.checked_in == 1:
        raise ValueError("This ticket has already been used for check-in.")
    _attendee(new_attendee_id)
    regs = table("registrations")
    if len(regs[(regs.event_id == r.event_id) & (regs.attendee_id == new_attendee_id) & (regs.status != "cancelled")]):
        raise ValueError("The new attendee already has a ticket for this event.")
    execute("UPDATE registrations SET attendee_id=? WHERE reg_id=?", (new_attendee_id, int(reg_id)))
    audit.log_audit(actor["user_id"], r.event_id, "ticket_transfer", reg_id, "ok")


# ---------- check-in ------------------------------------------------------------------------
def check_in(actor, reg_id, event_id: str | None = None) -> dict:
    r = _reg(reg_id)
    if event_id and r.event_id != event_id:
        raise ValueError("This ticket belongs to a different event.")
    authorize(actor, "checkin", r.event_id, r.attendee_id)
    if r.status == "cancelled":
        raise ValueError("This ticket was cancelled and cannot be checked in.")
    if r.status == "waitlisted":
        raise ValueError("This registration is on the waitlist and has not been admitted.")
    if r.checked_in == 1:
        audit.log_audit(actor["user_id"], r.event_id, "check_in", reg_id, "duplicate")
        raise ValueError("Already checked in - this ticket has been used.")
    execute("UPDATE registrations SET attended=1, checked_in=1, noshow=0 WHERE reg_id=?", (int(reg_id),))
    a = _attendee(r.attendee_id)
    audit.log_audit(actor["user_id"], r.event_id, "check_in", reg_id, "ok")
    return {"reg_id": int(reg_id), "event_id": r.event_id, "name": a["name"],
            "company": a["company"], "role": a["role"], "ticket": r.tier}


def check_in_by_token(actor, token: str, event_id: str) -> dict:
    try:
        reg_id, ev_id = qr.verify_token(token)
    except ValueError as e:
        audit.log_audit(actor["user_id"], event_id, "check_in", None, "invalid_qr")
        raise e
    if ev_id != event_id:
        audit.log_audit(actor["user_id"], event_id, "check_in", reg_id, "wrong_event")
        raise ValueError("This QR code is for a different event.")
    return check_in(actor, reg_id, event_id)


def walk_in(actor, event_id: str, name: str, company: str, role: str, ticket_type="Standard") -> dict:
    authorize(actor, "walk_in", event_id)
    if not name.strip():
        raise ValueError("Name is required for a walk-in.")
    ev = get_event(event_id)
    topics = ev.topics.split("|")
    aid = "W" + uuid.uuid4().hex[:6].upper()
    insert_row("attendees", {"attendee_id": aid, "name": name.strip(), "role": role,
                             "seniority": 1, "industry": "Other", "company": company or "Walk-in",
                             "home_city": ev.city, "years_exp": 0,
                             "interests": f"{topics[0]}|{topics[-1]}"})
    res = register(actor, event_id, aid, ticket_type)
    if res["status"] != "registered":
        raise ValueError("The event is full, so the walk-in has been placed on the waitlist.")
    check_in(actor, res["reg_id"], event_id)
    audit.log_audit(actor["user_id"], event_id, "walk_in", res["reg_id"], "ok")
    return res


# ---------- session booking & capacity -------------------------------------------------------
def agenda_state(reg_id) -> tuple[set, set]:
    """(sessions this registration has booked, sessions in this event that are full)."""
    r = _reg(reg_id)
    sb = table("session_bookings")
    mine = set(sb.loc[(sb.reg_id == int(reg_id)) & (sb.status == "booked"), "session_id"])
    return mine, full_sessions(r.event_id)


def full_sessions(event_id: str) -> set:
    cap = session_capacity(event_id)
    return set(cap.loc[cap.booked >= cap.room_capacity, "session_id"])


def book_session(actor, reg_id, session_id: str) -> str:
    r = _reg(reg_id)
    authorize(actor, "book_session", r.event_id, r.attendee_id)
    if r.status != "registered":
        raise ValueError("Only confirmed registrations can book sessions.")
    sess = table("sessions")
    s = sess.loc[sess.session_id == session_id]
    if s.empty or s.event_id.iat[0] != r.event_id:
        raise ValueError("That session is not part of this event.")
    s = s.iloc[0]
    sb = table("session_bookings")
    if len(sb[(sb.reg_id == int(reg_id)) & (sb.session_id == session_id) & (sb.status != "cancelled")]):
        raise ValueError("You have already booked this session or joined its waitlist.")
    mine = sb[(sb.reg_id == int(reg_id)) & (sb.status == "booked")].merge(
        sess[["session_id", "title", "start_time", "end_time"]], on="session_id")
    for m in mine.itertuples():
        if s.start_time < m.end_time and s.end_time > m.start_time:
            raise ValueError(f"Clashes with '{m.title}' ({m.start_time}-{m.end_time}) in your agenda.")
    booked_now = int(((sb.session_id == session_id) & (sb.status == "booked")).sum())
    status = "booked" if booked_now < int(s.room_capacity) else "waitlisted"
    insert_row("session_bookings", {"reg_id": int(reg_id), "session_id": session_id,
                                    "status": status, "created_at": TODAY.isoformat()})
    audit.log_audit(actor["user_id"], r.event_id, "session_booking", f"{reg_id}:{session_id}", status)
    return status


def cancel_session_booking(actor, reg_id, session_id: str) -> int | None:
    r = _reg(reg_id)
    authorize(actor, "book_session", r.event_id, r.attendee_id)
    execute("UPDATE session_bookings SET status='cancelled' WHERE reg_id=? AND session_id=?",
            (int(reg_id), session_id))
    promoted = _promote_session(session_id)
    audit.log_audit(actor["user_id"], r.event_id, "session_cancel", f"{reg_id}:{session_id}", "ok")
    return promoted


def _promote_session(session_id: str):
    sess = table("sessions")
    s = sess.loc[sess.session_id == session_id].iloc[0]
    sb = table("session_bookings")
    if int(((sb.session_id == session_id) & (sb.status == "booked")).sum()) >= int(s.room_capacity):
        return None
    w = sb[(sb.session_id == session_id) & (sb.status == "waitlisted")].sort_values("created_at")
    if w.empty:
        return None
    rid = int(w.reg_id.iat[0])
    execute("UPDATE session_bookings SET status='booked' WHERE reg_id=? AND session_id=?", (rid, session_id))
    return rid


def session_capacity(event_id: str):
    sess = table("sessions")
    s = sess[sess.event_id == event_id].copy()
    sb = table("session_bookings")
    booked = sb[sb.status == "booked"].groupby("session_id").size()
    wait = sb[sb.status == "waitlisted"].groupby("session_id").size()
    s["booked"] = s.session_id.map(booked).fillna(0).astype(int)
    s["waitlist"] = s.session_id.map(wait).fillna(0).astype(int)
    s["available"] = (s.room_capacity - s.booked).clip(lower=0)
    s["utilisation"] = (s.booked / s.room_capacity).round(3)
    return s[["session_id", "title", "topic", "start_time", "end_time", "room", "room_capacity",
              "booked", "available", "waitlist", "utilisation"]].reset_index(drop=True)


# ---------- feedback & sponsors -------------------------------------------------------------
def submit_feedback(actor, reg_id, session_id: str, rating: int, comment: str = "") -> None:
    r = _reg(reg_id)
    authorize(actor, "feedback", r.event_id, r.attendee_id)
    if r.checked_in != 1:
        raise ValueError("Feedback opens after check-in.")
    if int(rating) not in range(1, 6):
        raise ValueError("Rating must be between 1 and 5.")
    sess = table("sessions")
    s = sess.loc[sess.session_id == session_id]
    if s.empty or s.event_id.iat[0] != r.event_id:
        raise ValueError("That session is not part of this event.")
    execute("DELETE FROM session_feedback WHERE reg_id=? AND session_id=?", (int(reg_id), session_id))
    insert_row("session_feedback", {"reg_id": int(reg_id), "event_id": r.event_id,
                                    "session_id": session_id, "rating": int(rating)})
    execute("DELETE FROM feedback_comments WHERE reg_id=? AND session_id=?", (int(reg_id), session_id))
    if comment.strip():
        insert_row("feedback_comments", {"reg_id": int(reg_id), "session_id": session_id,
                                         "comment": comment.strip()[:500]})
    audit.log_audit(actor["user_id"], r.event_id, "feedback", reg_id, "ok")


def scan_lead(actor, sponsor_id: str, reg_id) -> None:
    sp = table("sponsors")
    s = sp.loc[sp.sponsor_id == sponsor_id]
    if s.empty:
        raise ValueError("Sponsor not found.")
    s = s.iloc[0]
    if actor.get("role") == "Sponsor" and actor.get("sponsor_id") != sponsor_id:
        raise PermissionError("You can only scan leads for your own sponsor booth.")
    authorize(actor, "scan_leads", s.event_id)
    r = _reg(reg_id)
    if r.event_id != s.event_id:
        raise ValueError("This attendee is not registered for this event.")
    if r.checked_in != 1:
        raise ValueError("Only checked-in attendees can be scanned at the booth.")
    leads = table("sponsor_leads")
    if len(leads[(leads.sponsor_id == sponsor_id) & (leads.attendee_id == r.attendee_id)]):
        raise ValueError("This lead has already been captured.")
    insert_row("sponsor_leads", {"event_id": s.event_id, "sponsor_id": sponsor_id,
                                 "attendee_id": r.attendee_id, "scanned_at": TODAY.isoformat()})
    audit.log_audit(actor["user_id"], s.event_id, "lead_scan", reg_id, "ok")


def send_nudge(actor, reg_id) -> None:
    """Logs a reminder nudge against a registration. Delivery needs an email/SMS provider, which is not connected."""
    r = _reg(reg_id)
    authorize(actor, "nudge", r.event_id)
    if r.status != "registered":
        raise ValueError("Nudges go only to confirmed registrations.")
    execute("UPDATE registrations SET reminders_sent = reminders_sent + 1 WHERE reg_id=?", (int(reg_id),))
    audit.log_audit(actor["user_id"], r.event_id, "nudge", reg_id, "ok")


def respond_connection(actor, event_id: str, attendee_id: str, other_id: str, status: str) -> None:
    """Accept or reject a networking match. Stored with source='user' (real user action)."""
    authorize(actor, "network", event_id, attendee_id)
    if status not in ("accepted", "rejected"):
        raise ValueError("Status must be accepted or rejected.")
    if attendee_id == other_id:
        raise ValueError("You cannot connect with yourself.")
    execute("DELETE FROM networking_connections WHERE event_id=? AND attendee_id=? AND other_id=?",
            (event_id, attendee_id, other_id))
    insert_row("networking_connections", {"event_id": event_id, "attendee_id": attendee_id,
                                          "other_id": other_id, "status": status, "source": "user"})
    audit.log_audit(actor["user_id"], event_id, "networking_" + status, f"{attendee_id}:{other_id}", "ok")
