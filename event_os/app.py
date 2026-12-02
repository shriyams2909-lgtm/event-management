"""Event OS - role-based Streamlit workspace.

    streamlit run app.py

Sign in with a demo user in the sidebar. Demo login only: there are no passwords, and this is not
production security. Every write goes through services.py, which enforces RBAC and writes audit logs.
"""
from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd
import streamlit as st

import analytics
import audit
import genai
import ml_noshow
import qr_manager as qr
import recommender
import schema
import services as S
from config import CURRENCY, NOSHOW_TARGET_REDUCTION, ROOT, TICKET_TYPES, TODAY
from data_gen import CITIES, EVENT_KINDS, TOPICS
from storage import execute, seed_database, table

st.set_page_config(page_title="Event OS", layout="wide")


@st.cache_resource(show_spinner="Preparing database...")
def bootstrap() -> bool:
    seed_database()
    schema.ensure_tables()
    return True


bootstrap()

PAGES = {
    "Attendee": ["My registration", "Agenda & recommendations", "Networking", "Feedback"],
    "Speaker": ["My sessions"],
    "Organizer": ["Overview", "Sessions & schedule", "Registrations & check-in", "Risk & nudges",
                  "Analytics & What-If", "Model", "Reports & GenAI"],
    "Event Director": ["All events", "Create event", "Overview", "Sessions & schedule",
                       "Registrations & check-in", "Risk & nudges", "Analytics & What-If", "Model",
                       "Reports & GenAI"],
    "Sponsor": ["Booth & leads", "Sponsor ROI"],
    "Admin": ["Users & audit logs"],
}


# ---------- helpers -------------------------------------------------------------------------
def act(success, fn, *args, **kwargs):
    """Run a service call. Show friendly errors; on success show a message and rerun."""
    try:
        result = fn(*args, **kwargs)
    except (ValueError, PermissionError) as e:
        st.error(str(e))
        return None
    except Exception:
        st.error("Something went wrong while saving. Please try again.")
        return None
    st.session_state["flash"] = success(result) if callable(success) else success
    st.rerun()


def show_flash():
    msg = st.session_state.pop("flash", None)
    if msg:
        st.success(msg)


def kpi(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def pct(x):
    return "not measured" if x is None else f"{x:.1%}"


def name_map(attendees: pd.DataFrame) -> dict:
    return dict(zip(attendees.attendee_id, attendees.name))


# ---------- sign-in -------------------------------------------------------------------------
users = table("users")
with st.sidebar:
    st.title("Event OS")
    st.caption("Demo sign-in only - not production authentication.")
    user_id = st.selectbox(
        "Sign in as", users.user_id.tolist(),
        format_func=lambda u: f"{users.set_index('user_id').loc[u, 'name']} ({users.set_index('user_id').loc[u, 'role']})")
actor = S.get_user(user_id)
role = actor["role"]

events = table("events")
if role in ("Organizer", "Sponsor"):
    visible = events[events.event_id == actor["event_id"]]
else:
    visible = events
with st.sidebar:
    labels = {f"{e.title} ({e.start_date})": e.event_id for e in visible.itertuples()}
    event_label = st.selectbox("Event", list(labels))
    event_id = labels[event_label]
    ev = events.loc[events.event_id == event_id].iloc[0]
    is_upcoming = pd.Timestamp(ev.start_date).date() >= TODAY
    st.caption(f"Today: {TODAY:%d %b %Y} · Currency {CURRENCY}")
    st.caption("GenAI: " + (f"OpenAI ({genai.OPENAI_MODEL})" if genai.available()
                            else "template mode (no OpenAI key or SDK)"))
    page = st.radio("Go to", PAGES.get(role, []))

attendees = table("attendees")
names = name_map(attendees)
show_flash()
st.title(ev.title if role != "Admin" else "Administration")
st.caption(f"Signed in as {actor['name']} · {role} · {ev.city} · {ev.start_date}"
           if role != "Admin" else f"Signed in as {actor['name']}")


# ---------- Attendee ------------------------------------------------------------------------
def page_my_registration():
    aid = actor.get("attendee_id")
    if not aid:
        st.info("This demo account is not an attendee.")
        return
    regs = table("registrations")
    mine = regs[(regs.event_id == event_id) & (regs.attendee_id == aid) & (regs.status != "cancelled")]
    if mine.empty:
        st.subheader("Register for this event")
        c1, c2 = st.columns(2)
        with c1:
            tier = st.selectbox("Ticket type", [t for t in TICKET_TYPES if t not in ("Speaker", "Sponsor")])
            code = st.text_input("Discount code (optional)")
            email = st.text_input("Email")
            phone = st.text_input("Phone")
        with c2:
            org = st.text_input("Organisation")
            dietary = st.selectbox("Dietary preference", ["None", "Vegetarian", "Vegan", "Halal", "Gluten-free"])
        try:
            price, disc = S.ticket_price(event_id, tier, code or None)
            st.write(f"Price: **{CURRENCY} {price:,.0f}**" + (f" ({disc:.0%} discount applied)" if disc else ""))
        except ValueError as e:
            st.warning(str(e))
        if st.button("Pay and register (simulated payment)", type="primary"):
            act(lambda r: f"Registered - status: {r['status']}. "
                          + ("Your QR code is below." if r["qr_token"] else "You are on the waitlist; no payment taken."),
                S.register, actor, event_id, aid, tier, code or None, email, phone, dietary, org)
        return

    r = mine.iloc[0]
    st.info(f"Status: **{r.status}** · ticket: {r.tier} · registration #{int(r.reg_id)}")
    if r.status == "registered":
        token = qr.make_token(int(r.reg_id), event_id)
        st.subheader("Your QR code")
        png = qr.render_qr_png(token)
        if png:
            st.image(png, width=220)
            st.download_button("Download QR code (PNG)", png, file_name=f"qr_{int(r.reg_id)}.png", mime="image/png")
        else:
            st.caption("QR image library not installed here: show this code at check-in.")
        st.code(token)
        st.download_button("Download badge (PDF)", qr.badge_pdf({
            "event_title": ev.title, "name": names.get(aid, ""), "role": actor.get("role", ""),
            "company": "", "ticket": r.tier, "token": token}), file_name=f"badge_{int(r.reg_id)}.pdf",
            mime="application/pdf")
        if r.checked_in != 1 and is_upcoming:
            if st.button("Check in at the venue (demo)"):
                act("Checked in. Welcome!", S.check_in, actor, int(r.reg_id), event_id)
        if r.checked_in == 1:
            st.success("You are checked in.")
        if r.checked_in != 1 and st.button("Cancel registration"):
            act(lambda res: f"Cancelled. Refund: {CURRENCY} {res['refund']:,.0f}."
                + (f" A waitlisted attendee (#{res['promoted_reg_id']}) was promoted." if res['promoted_reg_id'] else ""),
                S.cancel_registration, actor, int(r.reg_id))


def page_agenda():
    aid = actor.get("attendee_id")
    regs = table("registrations")
    mine = regs[(regs.event_id == event_id) & (regs.attendee_id == aid) & (regs.status == "registered")]
    if mine.empty:
        st.info("Register for this event to see your agenda.")
        return
    reg_id = int(mine.reg_id.iat[0])
    booked, full = S.agenda_state(reg_id)
    rec = recommender.Recommender(attendees, table("sessions"), table("session_attendance"))
    st.subheader("Recommended sessions")
    top = rec.recommend_sessions(aid, event_id, k=8, booked=booked, full=full)
    if top.empty:
        st.info("No eligible sessions left (all booked, full or clashing).")
    else:
        st.dataframe(top[["title", "topic", "start_time", "end_time", "room", "score", "reason"]],
                     hide_index=True)
        c1, c2 = st.columns([3, 1])
        with c1:
            pick = st.selectbox("Book a session", top.session_id.tolist(),
                                format_func=lambda s: top.set_index("session_id").loc[s, "title"])
        with c2:
            st.write("")
            if st.button("Book"):
                act(lambda s: f"Booked ({s})." if s == "booked" else "Session is full - you are on its waitlist.",
                    S.book_session, actor, reg_id, pick)
    st.subheader("Your booked agenda")
    sess = table("sessions")
    sb = table("session_bookings")
    my_b = sb[(sb.reg_id == reg_id) & (sb.status.isin(["booked", "waitlisted"]))].merge(
        sess[["session_id", "title", "start_time", "end_time", "room"]], on="session_id")
    if my_b.empty:
        st.caption("Nothing booked yet.")
    else:
        st.dataframe(my_b[["title", "start_time", "end_time", "room", "status"]].sort_values("start_time"),
                     hide_index=True)
    if st.button("Write my personalised agenda (AI or template)"):
        conns = table("networking_connections")
        conn_names = conns[(conns.attendee_id == aid) & (conns.status == "accepted")].other_id.map(names).tolist()
        res = genai.personal_agenda(
            {"name": names.get(aid, ""), "role": actor.get("role"), "interests": attendees.set_index("attendee_id").loc[aid, "interests"]},
            ev.to_dict(),
            top.head(8).to_dict("records") if not top.empty else [],
            [{"name": n, "company": ""} for n in conn_names[:5]],
            ev.city, user_id=user_id)
        st.markdown(res["text"])
        if res["note"]:
            st.caption(res["note"])


def page_networking():
    aid = actor.get("attendee_id")
    regs = table("registrations")
    if regs[(regs.event_id == event_id) & (regs.attendee_id == aid) & (regs.status == "registered")].empty:
        st.info("Networking is open to registered attendees.")
        return
    rec = recommender.Recommender(attendees, table("sessions"), table("session_attendance"))
    m = rec.match_attendees(aid, event_id, regs, k=5)
    st.subheader("People to meet")
    st.caption("Match score = profile similarity (topics, industry, seniority). Same-company pairs are excluded.")
    if m.empty:
        st.info("No matches yet in this event.")
        return
    st.dataframe(m[["name", "role", "company", "match_score", "shared_interests", "why"]], hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        target = st.selectbox("Connect with", m.attendee_id.tolist(), format_func=lambda a: names.get(a, a))
    with c2:
        st.write("")
        if st.button("Accept"):
            act("Connection accepted.", S.respond_connection, actor, event_id, aid, target, "accepted")
        if st.button("Reject"):
            act("Match rejected.", S.respond_connection, actor, event_id, aid, target, "rejected")
    conns = table("networking_connections")
    acc = conns[(conns.attendee_id == aid) & (conns.event_id == event_id) & (conns.status == "accepted")]
    st.subheader("Accepted connections")
    if acc.empty:
        st.caption("None yet.")
    else:
        st.dataframe(pd.DataFrame({"name": acc.other_id.map(names), "source": acc.source}), hide_index=True)


def page_feedback():
    aid = actor.get("attendee_id")
    regs = table("registrations")
    mine = regs[(regs.event_id == event_id) & (regs.attendee_id == aid) & (regs.status == "registered")]
    if mine.empty:
        st.info("Feedback opens for attendees of this event.")
        return
    r = mine.iloc[0]
    if r.checked_in != 1:
        st.info("Feedback opens after you check in.")
        return
    sess = table("sessions")
    sess = sess[sess.event_id == event_id]
    pick = st.selectbox("Session", sess.session_id.tolist(),
                        format_func=lambda s: sess.set_index("session_id").loc[s, "title"])
    rating = st.slider("Rating", 1, 5, 4)
    comment = st.text_area("Comment (optional, max 500 characters)", max_chars=500)
    if st.button("Submit feedback"):
        act("Thank you - feedback recorded.", S.submit_feedback, actor, int(r.reg_id), pick, rating, comment)


# ---------- Speaker -------------------------------------------------------------------------
def page_speaker():
    sid = actor.get("speaker_id")
    speakers = table("speakers").set_index("speaker_id")
    sess = table("sessions")
    mine = sess[sess.speaker_id == sid]
    if mine.empty:
        st.info("No sessions assigned to this speaker.")
        return
    sp = speakers.loc[sid]
    st.subheader(f"{sp['name']} · {sp['title']}, {sp['company']}")
    fb = table("session_feedback")
    att = table("session_attendance")
    cap = S.session_capacity(event_id)
    rows = []
    for s in mine[mine.event_id == event_id].itertuples():
        f = fb[fb.session_id == s.session_id]
        c = att[att.session_id == s.session_id]
        cap_row = cap[cap.session_id == s.session_id]
        rows.append({"session": s.title, "time": f"{s.start_time}-{s.end_time}", "room": s.room,
                     "attendees (actual)": len(c),
                     "booked (live)": int(cap_row.booked.iat[0]) if len(cap_row) else 0,
                     "avg rating": round(f.rating.mean(), 2) if len(f) else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Speakers see only their own sessions and aggregate attendance; no attendee details are shown.")
    if st.button("Draft speaker bio (AI or template)"):
        bio = genai.speaker_bio({**sp.to_dict(), "speaker_id": sid}, ev.to_dict(), user_id=user_id)
        st.markdown(bio["text"])
        if bio["note"]:
            st.caption(bio["note"])


# ---------- Sponsor -------------------------------------------------------------------------
def page_sponsor_leads():
    sp = table("sponsors")
    mine = sp[sp.sponsor_id == actor.get("sponsor_id")]
    if mine.empty:
        st.info("No sponsor profile linked to this account.")
        return
    s = mine.iloc[0]
    st.subheader(f"{s['name']} · {s['tier']} · topic: {s['topic']}")
    regs = table("registrations")
    checked = regs[(regs.event_id == event_id) & (regs.checked_in == 1)]
    checked_ids = [int(r) for r in checked.reg_id]
    st.write(f"Checked-in attendees: **{len(checked)}**")
    if checked_ids:
        pick = st.selectbox("Scan badge (checked-in attendee)", checked_ids,
                            format_func=lambda r: f"#{r} {names.get(checked.set_index('reg_id').loc[r, 'attendee_id'], '')}")
        if st.button("Capture lead"):
            act("Lead captured.", S.scan_lead, actor, s.sponsor_id, pick)
    leads = table("sponsor_leads")
    mine_leads = leads[leads.sponsor_id == s.sponsor_id].copy()
    mine_leads["name"] = mine_leads.attendee_id.map(names)
    st.subheader("Captured leads")
    st.dataframe(mine_leads[["name", "scanned_at"]], hide_index=True)


def page_sponsor_roi():
    sp = table("sponsors")
    mine = sp[sp.sponsor_id == actor.get("sponsor_id")]
    if mine.empty:
        st.info("No sponsor profile linked to this account.")
        return
    value = st.number_input(f"Estimated pipeline value per qualified lead ({CURRENCY})", 0, 10**7, 15000, step=1000)
    roi = analytics.sponsor_roi(mine.sponsor_id.iat[0], value)
    c = st.columns(4)
    kpi("Leads", roi["leads"])
    kpi("Qualified (topic match)", roi["qualified_leads"], f"{roi['topic_match_rate']:.0%} of leads match your topic")
    kpi("Estimated pipeline", f"{CURRENCY} {roi['pipeline_value']:,.0f}")
    kpi("ROI", "n/a" if roi["roi"] is None else f"{roi['roi']:.2f}x", "(pipeline - sponsorship) / sponsorship")
    st.caption("Pipeline value is an assumption you enter; it is not a measured revenue outcome.")


# ---------- Organizer / Director ------------------------------------------------------------
def page_overview():
    an = analytics.event_analytics(event_id)
    c = st.columns(4)
    kpi("Confirmed", an["confirmed"], f"{an['waitlisted']} waitlisted")
    kpi("Checked in", an["checked_in"])
    kpi("No-show rate", pct(an["no_show_rate"]), "measured on past events only")
    kpi("Avg session rating", "–" if an["avg_session_rating"] is None else f"{an['avg_session_rating']:.2f} / 5")
    c = st.columns(4)
    kpi("Ticket revenue", f"{CURRENCY} {an['ticket_revenue']:,.0f}")
    kpi("Sponsor revenue", f"{CURRENCY} {an['sponsor_revenue']:,.0f}")
    kpi("Sponsor leads", an["sponsor_leads"])
    kpi("Capacity used", f"{an['confirmed'] / int(ev.capacity):.0%}")

    st.subheader("Event description (GenAI)")
    if st.button("Draft event description"):
        sess = table("sessions")
        res = genai.event_description(ev.to_dict(), sess[sess.event_id == event_id].to_dict("records"), user_id=user_id)
        st.session_state["draft_desc"] = res
    res = st.session_state.get("draft_desc")
    if res:
        st.write(res["text"])
        if res["note"]:
            st.caption(res["note"])
        if st.button("Save description to event"):
            act("Description saved.", execute_description, actor, event_id, res["text"])


def execute_description(actor, event_id, text):
    S.authorize(actor, "manage_event", event_id)
    execute("UPDATE events SET description=? WHERE event_id=?", (text, event_id))
    audit.log_audit(actor["user_id"], event_id, "event_update", event_id, "ok")


def page_all_events():
    rows = []
    for e in events.itertuples():
        a = analytics.event_analytics(e.event_id)
        rows.append({"event": e.title, "city": e.city, "date": e.start_date, "capacity": e.capacity,
                     "confirmed": a["confirmed"], "waitlisted": a["waitlisted"],
                     "checked in": a["checked_in"], "no-show": pct(a["no_show_rate"]),
                     "revenue": round(a["revenue"]), "sponsor leads": a["sponsor_leads"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def page_create_event():
    if "all_events" not in S.PERMS[role]:
        st.info("Only Event Directors can create events.")
        return
    with st.form("new_event"):
        title = st.text_input("Title")
        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Type", EVENT_KINDS)
        city = c2.selectbox("City", CITIES)
        cap = c3.number_input("Capacity", 1, 5000, 200)
        d1, d2 = st.columns(2)
        start = d1.date_input("Start date", TODAY + timedelta(days=60))
        end = d2.date_input("End date", TODAY + timedelta(days=61))
        price = st.number_input(f"Base price ({CURRENCY}; 0 = free)", 0, 500000, 0, step=500)
        topics = st.multiselect("Topics", TOPICS, default=["AI & ML"])
        ok = st.form_submit_button("Create event")
    if ok:
        act(lambda eid: f"Event {eid} created.", S.create_event, actor, title, kind, start, end, city,
            cap, price, topics)


def page_sessions():
    cap = S.session_capacity(event_id)
    st.subheader("Schedule")
    sess = table("sessions")
    s = sess[sess.event_id == event_id]
    if not s.empty:
        grid = s.pivot_table(index="start_time", columns="room", values="title", aggfunc="first").fillna("")
        st.dataframe(grid)
    st.subheader("Room capacity (live)")
    st.dataframe(cap, hide_index=True)
    with st.expander("Add a session (checked for room and time clashes)"):
        spk = table("speakers")
        with st.form("new_session"):
            title = st.text_input("Title")
            topic = st.selectbox("Topic", TOPICS)
            speaker = st.selectbox("Speaker", spk.speaker_id.tolist(),
                                   format_func=lambda x: spk.set_index("speaker_id").loc[x, "name"])
            c1, c2, c3, c4 = st.columns(4)
            st_time = c1.text_input("Start (HH:MM)", "15:00")
            en_time = c2.text_input("End (HH:MM)", "16:00")
            room = c3.text_input("Room", "Hall D")
            rcap = c4.number_input("Room capacity", 1, 5000, 50)
            ok = st.form_submit_button("Add session")
        if ok:
            act(lambda sid: f"Session {sid} added.", S.create_session, actor, event_id, title, topic, speaker,
                st_time, en_time, room, rcap)


def page_registrations():
    regs = table("registrations")
    r = regs[regs.event_id == event_id]
    st.subheader("Registrations")
    c = st.columns(4)
    kpi("Confirmed", int((r.status == "registered").sum()))
    kpi("Waitlisted", int((r.status == "waitlisted").sum()))
    kpi("Cancelled", int((r.status == "cancelled").sum()))
    kpi("Checked in", int((r.checked_in == 1).sum()))
    q = st.text_input("Search by attendee name")
    view = r.assign(name=r.attendee_id.map(names))
    if q:
        view = view[view.name.str.contains(q, case=False, na=False)]
    st.dataframe(view[["reg_id", "name", "status", "tier", "lead_days", "checked_in"]].head(300), hide_index=True)

    st.subheader("Register an attendee")
    if actor["role"] in S.PERMS and "register" in S.PERMS[role]:
        with st.form("org_register"):
            aid = st.selectbox("Attendee", attendees.attendee_id.tolist(), format_func=lambda a: f"{names[a]} ({a})")
            tier = st.selectbox("Ticket", [t for t in TICKET_TYPES])
            ok = st.form_submit_button("Register")
        if ok:
            act(lambda res: f"Registered: {res['status']}", S.register, actor, event_id, aid, tier)

    st.subheader("Check-in")
    token = st.text_input("Paste a QR token (image scanning needs a decoder library - not installed here)")
    if st.button("Check in by token") and token:
        act(lambda res: f"Checked in {res['name']} ({res['ticket']}).", S.check_in_by_token, actor, token, event_id)
    checkable = r[(r.status == "registered") & (r.checked_in != 1)]
    if not checkable.empty:
        pick = st.selectbox("Manual lookup", checkable.reg_id.astype(int).tolist(),
                            format_func=lambda x: f"#{x} {names.get(checkable.set_index('reg_id').loc[x, 'attendee_id'], '')}")
        if st.button("Check in selected"):
            act(lambda res: f"Checked in {res['name']}.", S.check_in, actor, pick, event_id)
    with st.expander("Walk-in registration"):
        with st.form("walkin"):
            wn = st.text_input("Name")
            wc = st.text_input("Company")
            wr = st.text_input("Role", "Engineer")
            ok = st.form_submit_button("Register and check in")
        if ok:
            act(lambda res: f"Walk-in checked in (reg #{res['reg_id']}).", S.walk_in, actor, event_id, wn, wc, wr)


def page_risk():
    bundle = st.session_state.get("bundle") or ml_noshow.train(table("registrations"), attendees, table("events"))
    st.session_state["bundle"] = bundle
    scored = ml_noshow.score(bundle, table("registrations"), attendees, table("events"))
    scored = scored[scored.event_id == event_id]
    if scored.empty:
        st.info("No open registrations to score for this event.")
        return
    c = st.columns(3)
    kpi("High risk", int((scored.risk_band == "High").sum()))
    kpi("Medium risk", int((scored.risk_band == "Medium").sum()))
    kpi("Low risk", int((scored.risk_band == "Low").sum()))
    st.subheader("Reminder plan")
    st.caption("Recommended action: High = personal nudge plus reminder; Medium = standard reminder; Low = none.")
    budget = st.slider("Share of registrants contacted (highest risk first)", 0.05, 0.5, 0.2, 0.05)
    conv = st.slider("Share of targeted no-shows a nudge converts (assumption - measure in an A/B test)", 0.05, 0.9, 0.35, 0.05)
    plan = ml_noshow.intervention_plan(scored, budget, conv, NOSHOW_TARGET_REDUCTION)
    c = st.columns(3)
    kpi("Expected no-show rate (no action)", pct(plan["expected_noshow_rate"]))
    kpi("Projected reduction at this conversion", pct(plan["reduction"]),
        "Planning calculator - not a measured effect")
    kpi("Conversion needed for 30% reduction",
        "n/a" if plan["conversion_needed_for_target"] is None else pct(plan["conversion_needed_for_target"]))
    top = scored.merge(attendees[["attendee_id", "name", "company"]], on="attendee_id").sort_values("p_noshow", ascending=False)
    st.dataframe(top[["reg_id", "name", "company", "p_noshow", "risk_band", "lead_days", "reminders_sent"]].head(60),
                 hide_index=True)
    nudge_ids = top.reg_id.astype(int).head(60).tolist()
    picks = st.multiselect("Send nudge (logged; delivery needs an email/SMS provider)", nudge_ids,
                           format_func=lambda x: f"#{x} {names.get(top.set_index('reg_id').loc[x, 'attendee_id'], '')}")
    if st.button("Log nudges") and picks:
        try:
            for rid in picks:
                S.send_nudge(actor, rid)
            st.session_state["flash"] = f"Logged {len(picks)} nudge(s)."
            st.rerun()
        except (ValueError, PermissionError) as e:
            st.error(str(e))


def page_analytics():
    costs = st.number_input(f"Total event cost ({CURRENCY})", 0, 10**9, 500000, step=10000)
    an = analytics.event_analytics(event_id, costs)
    c = st.columns(4)
    kpi("Revenue", f"{CURRENCY} {an['revenue']:,.0f}")
    kpi("ROI", "n/a" if an["roi"] is None else f"{an['roi']:.2f}x")
    kpi("Cost per check-in", "n/a" if an["cost_per_checkin"] is None else f"{CURRENCY} {an['cost_per_checkin']:,.0f}")
    kpi("Cost per lead", "n/a" if an["cost_per_lead"] is None else f"{CURRENCY} {an['cost_per_lead']:,.0f}")

    regs = table("registrations")
    r = regs[(regs.event_id == event_id) & regs.attended.notna() & (regs.status == "registered")].copy()
    if not r.empty:
        r["noshow"] = 1 - r.attended
        r["lead band"] = pd.cut(r.lead_days, [0, 7, 30, 60, 500], labels=["0-7 days", "8-30", "31-60", "60+"]).astype(str)
        st.subheader("No-show rate by booking lead time (past event)")
        st.bar_chart(r.groupby("lead band").noshow.mean())
        st.subheader("No-show rate by reminders sent")
        st.bar_chart(r.groupby("reminders_sent").noshow.mean())
        st.caption("These are observed associations in this data, not causal effects of reminders.")
    fb = table("session_feedback")
    fb = fb[fb.event_id == event_id].merge(table("sessions")[["session_id", "topic"]], on="session_id")
    if not fb.empty:
        st.subheader("Average session rating by topic")
        st.bar_chart(fb.groupby("topic").rating.mean())

    st.subheader("What-If simulator")
    st.caption("SIMULATED estimates from documented assumptions (see analytics.whatif) - not observed results.")
    base = {"price": float(ev.price), "budget": 200000.0,
            "sessions": int((table("sessions").event_id == event_id).sum()),
            "capacity": int(ev.capacity), "registrations": max(an["confirmed"], 1),
            "noshow_rate": an["no_show_rate"] or 0.25}
    c1, c2, c3 = st.columns(3)
    price = c1.slider("Ticket price", 0.0, max(float(ev.price) * 2, 1.0), base["price"], step=100.0)
    budget = c2.slider("Marketing budget", 0.0, 1000000.0, base["budget"], step=10000.0)
    sessions = c3.slider("Number of sessions", 1, 20, base["sessions"])
    c4, c5 = st.columns(2)
    cap = c4.slider("Event capacity", 10, 5000, base["capacity"], step=10)
    disc = c5.slider("Discount", 0.0, 0.5, 0.0, 0.05)
    res = analytics.whatif(base, {"price": price, "discount": disc, "budget": budget,
                                  "sessions": sessions, "capacity": cap})
    rows = []
    for k in ["registrations", "attendance", "ticket_revenue", "capacity_utilisation"]:
        rows.append({"metric": k, "baseline": round(res["baseline"][k], 2), "scenario": round(res["scenario"][k], 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    mr = res["scenario"]["marketing_roi"]
    st.caption(f"Marketing ROI (scenario): {'n/a' if mr is None else f'{mr:.2f}'} · {res['label']}")


def page_model():
    path = ROOT / "reports" / "model_metrics.json"
    if not path.exists():
        st.info("No saved evaluation yet. Run `python train_models.py`.")
    else:
        m = json.loads(path.read_text(encoding="utf-8"))
        ns, rc = m["no_show_classifier"], m["session_recommender"]
        st.subheader("Model evaluation (synthetic data)")
        c = st.columns(4)
        kpi("Backend", ns["backend"].split(" ")[0])
        kpi("No-show ROC-AUC (holdout)", f"{ns['time_holdout']['roc_auc']:.3f}", "target >= 0.85")
        kpi("Recommender Precision@5", f"{rc['hybrid']:.3f}", "target >= 0.75")
        kpi("Max achievable Precision@5", f"{rc['max_achievable_precision']:.3f}",
            "bounded by sessions attended per attendee")
        st.write("Permutation importance (holdout ROC-AUC drop):")
        st.dataframe(pd.DataFrame(ns["permutation_importance"], columns=["feature", "importance"]), hide_index=True)
        st.caption("Target status: " + ("ROC-AUC target met." if ns["meets_target"] else
                                        "ROC-AUC target NOT met on this data; see README for improvement options."))
    if st.button("Re-evaluate the no-show model now"):
        b = ml_noshow.train(table("registrations"), attendees, table("events"))
        st.session_state["bundle"] = b
        st.json(b.metrics)


def page_reports():
    an = analytics.event_analytics(event_id, costs=0.0)
    if is_upcoming:
        st.info("Post-event narrative is available after the event date.")
    elif st.button("Generate post-event narrative"):
        res = genai.analytics_narrative(ev.to_dict(), an, user_id=user_id)
        st.markdown(res["text"])
        if res["note"]:
            st.caption(res["note"])
    st.subheader("Feedback summary")
    fb = table("session_feedback")
    fb = fb[fb.event_id == event_id]
    cm = table("feedback_comments")
    comments = cm.merge(fb[["reg_id", "session_id"]], on=["reg_id", "session_id"]).comment.tolist()
    if fb.empty:
        st.info("No feedback yet for this event.")
    elif st.button("Summarise feedback"):
        res = genai.feedback_summary(comments, fb.rating.tolist(), event_id, user_id=user_id)
        st.markdown(res["text"])
        st.json(res["stats"])
        if res["note"]:
            st.caption(res["note"])
    st.subheader("Export")
    st.write("Full datasets and CSV exports are produced by `python generate_datasets.py`.")
    st.download_button("Download this event's registrations (CSV)",
                       table("registrations").query("event_id == @event_id").to_csv(index=False),
                       file_name=f"{event_id}_registrations.csv", mime="text/csv")


def page_admin():
    st.subheader("Users (demo)")
    st.dataframe(table("users"), hide_index=True)
    st.subheader("Audit log (latest 200)")
    log = audit.read_log("audit_log.csv")
    st.dataframe(log.tail(200) if len(log) else pd.DataFrame({"info": ["No entries yet."]}), hide_index=True)
    st.subheader("GenAI log (latest 50)")
    gl = audit.read_log("genai_log.csv")
    st.dataframe(gl.tail(50)[["timestamp", "model", "prompt_category", "status"]] if len(gl)
                 else pd.DataFrame({"info": ["No entries yet."]}), hide_index=True)


# ---------- routing -------------------------------------------------------------------------
ROUTES = {
    "My registration": page_my_registration,
    "Agenda & recommendations": page_agenda,
    "Networking": page_networking,
    "Feedback": page_feedback,
    "My sessions": page_speaker,
    "Booth & leads": page_sponsor_leads,
    "Sponsor ROI": page_sponsor_roi,
    "All events": page_all_events,
    "Create event": page_create_event,
    "Overview": page_overview,
    "Sessions & schedule": page_sessions,
    "Registrations & check-in": page_registrations,
    "Risk & nudges": page_risk,
    "Analytics & What-If": page_analytics,
    "Model": page_model,
    "Reports & GenAI": page_reports,
    "Users & audit logs": page_admin,
}

if role == "Admin":
    page_admin()
elif page in ROUTES:
    try:
        ROUTES[page]()
    except PermissionError as e:
        st.error(str(e))
    except Exception:
        st.error("This page could not load. Please refresh; if it persists, contact the administrator.")
