"""Generative AI drafting.

Uses the OpenAI API when the `openai` package is installed and OPENAI_API_KEY is set.
Otherwise (and on any API error) it returns deterministic template text built from the
application data. The UI never crashes on a GenAI failure. Every output is logged.

LangChain is not used: the request is a single chat completion, so the SDK call is enough.
"""
from __future__ import annotations

import os

import audit
from config import OPENAI_MODEL

SYSTEM = ("You write concise, specific, professional event copy. Use only the facts supplied. "
          "Never invent dates, speakers, numbers or claims that are not in the input.")


def sdk_installed() -> bool:
    try:
        import openai  # noqa: F401
        return True
    except ImportError:
        return False


def available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY")) and sdk_installed()


def _llm(prompt: str, max_tokens: int = 700) -> tuple[str | None, str | None]:
    if not available():
        reason = "No OPENAI_API_KEY set" if not os.environ.get("OPENAI_API_KEY") else "openai package not installed"
        return None, f"{reason} - showing template text."
    try:
        from openai import OpenAI
        client = OpenAI()  # reads OPENAI_API_KEY from the environment
        resp = client.chat.completions.create(
            model=OPENAI_MODEL, max_tokens=max_tokens, temperature=0.4,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}])
        text = (resp.choices[0].message.content or "").strip()
        return (text or None), (None if text else "Empty response - showing template text.")
    except Exception:
        return None, "The AI service is unavailable right now - showing template text."


def _generate(kind: str, prompt: str, fallback: str, user_id="system", event_id=None,
              meta: str = "") -> dict:
    text, note = _llm(prompt)
    source = "openai" if text else "template"
    out = text or fallback
    audit.log_genai(user_id, event_id, OPENAI_MODEL if source == "openai" else "template",
                    kind, meta, out, "ok" if source == "openai" else "fallback")
    return {"text": out, "source": source, "note": note}


# --- A. Event description -------------------------------------------------------------------
def event_description(ev: dict, sessions: list[dict], user_id="system") -> dict:
    topics = ev["topics"].replace("|", ", ")
    titles = "; ".join(s["title"] for s in sessions[:6]) or "to be announced"
    prompt = (f"Write a 100-120 word event description.\nTitle: {ev['title']}\nType: {ev['kind']}\n"
              f"City: {ev['city']}\nDates: {ev['start_date']} to {ev.get('end_date', ev['start_date'])}\n"
              f"Topics: {topics}\nSession titles: {titles}\nCapacity: {ev['capacity']}")
    fallback = (f"{ev['title']} is a {ev['kind']} in {ev['city']} on {ev['start_date']}. "
                f"The programme covers {topics}. Sessions include: {titles}. "
                f"Places are limited to {ev['capacity']} attendees, so early registration is recommended.")
    return _generate("event_description", prompt, fallback, user_id, ev["event_id"], f"sessions={len(sessions)}")


# --- B/D. Personalised agenda ---------------------------------------------------------------
def personal_agenda(attendee: dict, ev: dict, recs: list[dict], connections: list[dict],
                    venue: str, user_id="system") -> dict:
    lines = [f"- {r['start_time']}-{r['end_time']} | {r['title']} | {r['room']} | {r['reason']}" for r in recs]
    conn = "; ".join(f"{c['name']} ({c['company']})" for c in connections) or "none yet"
    prompt = (f"Create a short personalised agenda for {attendee['name']}, {attendee['role']}, "
              f"interests {attendee['interests'].replace('|', ', ')}.\nEvent: {ev['title']} on {ev['start_date']}, "
              f"venue {venue}.\nRecommended sessions (use only these):\n" + "\n".join(lines) +
              f"\nSuggested networking: {conn}\nInclude timings, a lunch break and one logistics tip.")
    body = "\n".join(lines)
    fallback = (f"**Your agenda for {ev['title']}** ({ev['start_date']}, {venue})\n\n{body}\n\n"
                f"- 12:30-13:30 | Lunch break | Foyer\n\n**People to meet:** {conn}\n\n"
                f"*Logistics: arrive 20 minutes early for badge check-in.*")
    return _generate("personal_agenda", prompt, fallback, user_id, ev["event_id"], f"recs={len(recs)}")


# --- C. Speaker bio -------------------------------------------------------------------------
def speaker_bio(speaker: dict, ev: dict, user_id="system") -> dict:
    facts = speaker["bio_facts"].split("|")
    prompt = (f"Write a 70-word professional speaker bio.\nName: {speaker['name']}\nTitle: {speaker['title']}\n"
              f"Company: {speaker['company']}\nExpertise: {speaker['expertise']}\n"
              f"Facts: {'; '.join(facts)}\nEvent: {ev['title']}")
    fallback = (f"{speaker['name']} is {speaker['title']} at {speaker['company']}, focusing on "
                f"{speaker['expertise']}. They have {facts[0].replace('years in', 'years of experience in')} "
                f"and {facts[1]}. They will speak at {ev['title']}.")
    return _generate("speaker_bio", prompt, fallback, user_id, ev["event_id"], f"speaker={speaker['speaker_id']}")


# --- E. Thank-you email ---------------------------------------------------------------------
def thank_you_email(attendee: dict, ev: dict, attended: list[str], rating: float | None,
                    user_id="system") -> dict:
    prompt = (f"Write a short thank-you email to {attendee['name']} for attending {ev['title']}. "
              f"Sessions attended: {'; '.join(attended) or 'none recorded'}. "
              f"Their average session rating: {rating if rating is not None else 'not given'}.")
    sessions_txt = ", ".join(attended) if attended else "the event programme"
    fallback = (f"Subject: Thank you for joining {ev['title']}\n\nHi {attendee['name']},\n\n"
                f"Thank you for attending {ev['title']}. We hope the sessions on {sessions_txt} "
                f"were useful. {'Thank you for your feedback.' if rating else 'Your feedback helps us plan the next edition.'}\n\n"
                f"Best regards,\nThe {ev['title']} team")
    return _generate("thank_you_email", prompt, fallback, user_id, ev["event_id"], f"attended={len(attended)}")


# --- F. Feedback summary --------------------------------------------------------------------
POSITIVE_WORDS = ["great", "useful", "clear", "excellent", "helpful", "insightful", "well", "loved", "good"]
NEGATIVE_WORDS = ["slow", "crowded", "too long", "unclear", "boring", "small room", "late", "poor", "noisy"]


def feedback_summary(comments: list[str], ratings: list[int], ev_id: str, user_id="system") -> dict:
    n = len(ratings)
    dist = {s: sum(1 for r in ratings if r == s) for s in range(1, 6)}
    pos_hits, neg_hits = {}, {}
    for c in comments:
        low = c.lower()
        for w in POSITIVE_WORDS:
            if w in low:
                pos_hits[w] = pos_hits.get(w, 0) + 1
        for w in NEGATIVE_WORDS:
            if w in low:
                neg_hits[w] = neg_hits.get(w, 0) + 1
    avg = sum(ratings) / n if n else None
    sentiment = {"positive (4-5)": sum(dist[s] for s in (4, 5)),
                 "neutral (3)": dist[3],
                 "negative (1-2)": dist[1] + dist[2]}
    stats = {"responses": n, "avg_rating": round(avg, 2) if avg else None,
             "sentiment": sentiment, "positive_terms": pos_hits, "negative_terms": neg_hits}
    prompt = ("Summarise this event feedback into positive themes, negative themes and suggestions. "
              f"Average rating {stats['avg_rating']} from {n} responses. Comments:\n- " + "\n- ".join(comments[:60]))
    fallback = (f"Positive themes: {', '.join(pos_hits) or 'not enough comments to tell'}.\n"
                f"Negative themes: {', '.join(neg_hits) or 'none flagged by keyword matching'}.\n"
                f"Suggestions: review the lowest-rated sessions first. "
                f"Average rating {stats['avg_rating']} from {n} responses; "
                f"{sentiment['positive (4-5)']} positive, {sentiment['negative (1-2)']} negative.")
    out = _generate("feedback_summary", prompt, fallback, user_id, ev_id, f"responses={n}")
    out["stats"] = stats
    return out


# --- G. Post-event narrative ----------------------------------------------------------------
def analytics_narrative(ev: dict, m: dict, user_id="system") -> dict:
    def pct(x):
        return "not measured" if x is None else f"{x:.1%}"
    roi_txt = "n/a" if m["roi"] is None else f"{m['roi']:.2f}x"
    facts = (f"Registrations {m['confirmed']} confirmed, {m['waitlisted']} waitlisted; "
             f"checked in {m['checked_in']}; no-show rate {pct(m['no_show_rate'])}; "
             f"sessions per attendee {m['sessions_per_attendee'] or 'n/a'}; "
             f"average session rating {m['avg_session_rating'] or 'n/a'}; "
             f"ticket revenue INR {m['ticket_revenue']:,.0f}; sponsor revenue INR {m['sponsor_revenue']:,.0f}; "
             f"sponsor leads {m['sponsor_leads']}; ROI {roi_txt}.")
    prompt = (f"Write a professional post-event analytics narrative for {ev['title']} covering registrations, "
              f"attendance, no-show rate, engagement, satisfaction, ticket revenue, sponsor performance and ROI. "
              f"Use only these facts: {facts}")
    fallback = (f"**{ev['title']} - post-event summary**\n\n"
                f"Registrations: {m['confirmed']} confirmed and {m['waitlisted']} on the waitlist. "
                f"{m['checked_in']} attendees checked in, a no-show rate of {pct(m['no_show_rate'])}.\n\n"
                f"Engagement: {m['sessions_per_attendee'] or 'n/a'} sessions per checked-in attendee. "
                f"Average session rating: {m['avg_session_rating'] or 'n/a'} out of 5.\n\n"
                f"Commercials: ticket revenue INR {m['ticket_revenue']:,.0f}, sponsor revenue "
                f"INR {m['sponsor_revenue']:,.0f}, {m['sponsor_leads']} booth leads captured. "
                f"Recorded costs INR {m['costs']:,.0f}.")
    return _generate("analytics_narrative", prompt, fallback, user_id, ev["event_id"], "post-event")
