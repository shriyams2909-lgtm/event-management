# Event OS - AI-Powered Event Management & Registration

Manages the event lifecycle for conferences, workshops, webinars and corporate events: events and
sessions, tickets, registration, waitlists, QR check-in, session recommendations, networking,
feedback, sponsor leads, analytics and What-If planning. ML: a no-show model, a hybrid session
recommender and a networking matcher. GenAI: event copy, agendas, speaker bios, feedback summaries
and post-event narratives, with a template fallback.

> **Status, plainly:** the core services, ML and tests run and pass (26/26). The Streamlit UI is
> written and compiles but was **not launched** in the build environment. Model targets were **not met**
> on the synthetic data. See [Limitations](#limitations).

## Quick start (Windows)

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
py generate_datasets.py
py train_models.py
py -m unittest discover -s tests -v
streamlit run app.py
```

Main command: `streamlit run app.py`. Works without an OpenAI key (template GenAI text).

## Features

| Area | Implemented |
|---|---|
| Events & sessions | Multi-event; sessions with time and room; room-clash and time-order validation |
| Ticketing | Early Bird, Standard, VIP, Student, Speaker, Sponsor; discount codes; group booking (all-or-nothing); refunds; transfers |
| Registration | Validation, duplicate detection, capacity, waitlist, simulated payment, signed QR token, confirmation |
| Check-in | Token verification (tamper-proof), duplicate and wrong-event rejection, walk-in, badge PDF |
| Session booking | Clash checks, room-capacity waitlist, promotion on cancellation |
| Recommendations | Hybrid: interests (content), similar-attendee topic usage (collaborative), popularity; excludes clashes and full sessions |
| Networking | Profile-based matching, same-company exclusion, accept/reject, acceptance tracking (simulated rate labelled) |
| No-show model | Gradient boosting (XGBoost if installed), time-based holdout, risk bands, reminder planner |
| Feedback | Session ratings, comments, summary (AI or keyword/rating fallback) |
| Sponsors | Booth lead capture, topic-match ROI |
| Analytics | Event KPIs, revenue, ROI, cost per check-in and per lead; What-If simulator (documented assumptions) |
| GenAI | Event description, personal agenda, speaker bio, thank-you email, feedback summary, post-event narrative |
| Governance | RBAC enforced in services; CSV audit log and GenAI log (no passwords or keys) |

## Demo sign-in

The sidebar selects a user. **Demo only: no passwords, not production security.**

| User | Role | Scope |
|---|---|---|
| Demo Attendee | Attendee | Own registrations, agenda, networking, feedback |
| Demo Speaker | Speaker | Own sessions |
| Demo Organizer | Organizer | Event E05 only |
| Demo Event Director | Event Director | All events; creates events |
| Demo Sponsor | Sponsor | Booth E05-P0 in E05 |
| Demo Admin | Admin | Users and audit logs |

## Project structure

```
app.py                  Streamlit workspace (role views)
config.py               Settings (reads .env if python-dotenv is installed)
data_gen.py             Seeded synthetic data generator
generate_datasets.py    Builds DB, CSV exports and data/event_management_datasets.zip
storage.py              SQLite access
schema.py               Extra tables, demo users, discount codes
services.py             Lifecycle services and RBAC (authorize)
analytics.py            KPIs, sponsor ROI, What-If, networking simulation
ml_noshow.py            No-show model (XGBoost or sklearn fallback), risk bands, planner
recommender.py          Hybrid session recommender, attendee matcher, Precision@k evaluation
genai.py                OpenAI drafting with template fallback; logged
qr_manager.py           Signed tokens, QR images (optional library), badge PDFs
audit.py                CSV audit and GenAI logs (logs/)
train_models.py         Trains, evaluates, saves models/ and reports/model_metrics.json
build_report.py         Builds reports/final_project_report.pdf from real results
tests/test_suite.py     Automated tests
data/                   Generated CSVs and ZIP
models/                 Saved model (joblib)
reports/                Metrics JSON and final PDF report
logs/                   audit_log.csv, genai_log.csv (created at runtime)
```

## Commands

| Step | Command |
|---|---|
| Generate data, DB, CSVs, ZIP | `py generate_datasets.py` |
| Train and evaluate models | `py train_models.py` |
| Run tests | `py -m unittest discover -s tests -v` |
| Build the PDF report | `py build_report.py` |
| Run the app | `streamlit run app.py` |

Run `generate_datasets.py` before `train_models.py`. `train_models.py` also refreshes `networking_matches.csv`.

## Configuration

`.env` (copy from `.env.example`):

- `OPENAI_API_KEY` - optional. Without it, GenAI uses templates. Never commit this file.
- `OPENAI_MODEL` - default `gpt-4o-mini`.
- `EVENT_OS_SECRET` - HMAC secret for QR tokens. Set a long random value outside demos.
- `EVENT_OS_TODAY` - optional fixed "today" (used by tests and demos).

## Ticket rules

- Base price comes from the event; ticket types multiply it: Early Bird 0.8 (only until 30 days before start), Standard 1.0, VIP 1.5, Student 0.5, Speaker 0 and Sponsor 0 (complimentary).
- Discount codes: `EARLY10` (10%), `STUDENT20` (20%).
- Refunds on cancellation: 100% at 7+ days before the event, 50% otherwise. Checked-in tickets cannot be cancelled.
- Capacity is first-come. Registrations over capacity go to the waitlist and are promoted when a seat frees up. No payment is taken for waitlisted registrations.
- Group bookings succeed only if all seats are available.

## Session taxonomy

Topics: AI & ML, Data Engineering, Cloud & DevOps, Security, Product Management, Leadership & Culture, Sales & Marketing, Design & UX. Session templates: keynote, deep dive, panel, hands-on lab, fireside chat, case study.

## RBAC matrix (summary)

| Action | Attendee | Speaker | Organizer | Event Director | Sponsor | Admin |
|---|---|---|---|---|---|---|
| Register / cancel / transfer own ticket | ✔ | | ✔ (assigned event) | ✔ | | |
| Check in / walk-in | self | | ✔ (assigned) | ✔ | | |
| Book sessions, feedback, networking | ✔ | | | | | |
| Manage sessions and nudges | | | ✔ (assigned) | ✔ | | |
| Create events | | | | ✔ | | |
| Analytics and reports | | | ✔ (assigned) | ✔ | | |
| Speaker view and bio | | ✔ (own) | | | | |
| Scan leads, sponsor ROI | | | | | ✔ (own booth) | |
| Users and audit logs | | | | | | ✔ |

## Dataset schema

| File | Contents |
|---|---|
| events.csv | event_id, title, kind, start_date, end_date, city, capacity, price, topics, description |
| sessions.csv | session_id, event_id, title, topic, speaker_id, start_time, end_time, room, room_capacity |
| speakers.csv | speaker_id, name, title, company, expertise, bio_facts |
| attendees.csv | attendee_id, name, role, seniority, industry, company, home_city, years_exp, interests |
| registrations.csv | reg_id, event_id, attendee_id, status, tier, price_paid, lead_days, is_local, prior_attend_rate, overlap, reminders_sent, attended, checked_in |
| tickets.csv | ticket per registration with amount and source (generated or live) |
| checkins.csv | checked-in registrations |
| feedback.csv | session ratings with comments |
| networking_matches.csv | accept/reject records; `source` = simulated or user |
| sponsors.csv | sponsor_id, event_id, name, topic, tier, amount |
| venues.csv | one venue per city (synthetic names) |

Foreign keys are logical (IDs), not enforced by SQLite constraints in this build.

## GenAI configuration

- With `openai` installed and `OPENAI_API_KEY` set, calls go to `OPENAI_MODEL` using one chat completion. LangChain is not used.
- On any error, or without a key, the app shows a short notice and uses template text built from the application data. It does not crash.
- Each output is logged to `logs/genai_log.csv` (model, prompt category, input metadata, output, status).

## Models and evaluation

`python train_models.py` writes `reports/model_metrics.json` (labelled as model evaluation or simulation) and `models/no_show_model.joblib`.

- No-show: time-based holdout plus stratified 80/20, ROC-AUC, Brier score, confusion matrix, classification report, permutation importance. Reminder counts are not training features.
- Recommender: Precision@5 on the latest past event, fitted on earlier events; random and content-only baselines.
- Networking: acceptance is **simulated** from an assumed response model. It is not evidence of real behaviour.

## Troubleshooting

- **`ModuleNotFoundError: streamlit`** - run `pip install -r requirements.txt` inside the activated venv.
- **Stale data after edits** - the app reads SQLite on each run; re-run `py generate_datasets.py` to reset everything.
- **"QR code failed verification"** - the token was altered, or `EVENT_OS_SECRET` changed since the ticket was issued.
- **No QR image** - install `qrcode[pil]`. Without it the token text is shown and works for check-in.
- **GenAI shows template text** - expected without `OPENAI_API_KEY`, or install `openai`.
- **Model metrics show "xgboost not installed"** - expected without xgboost; install it and re-run `train_models.py`.

## Limitations

- **Scale:** 100 events, 1,000 sessions, 300 speakers, 10,000 attendees, 25,269 registrations, 22,000 feedback rows. Still short of the brief: 6 venues (brief: 30), 300 sponsors (brief: 100), 25k registrations (brief: 30k).
- **Targets not met on this data:** no-show ROC-AUC 0.70 on the time holdout (target 0.85). Session Precision@5 0.37 (target 0.75); the ceiling on this holdout is 0.50 because attendees attend only a few sessions each. Recall@5 0.73 and hit rate 0.89 are reported alongside. The holdout is one event with 158 evaluated attendees, so these estimates are noisy. The metric was not changed to meet the target.
- **Not measured:** the 30% no-show reduction, 25% engagement lift, sponsor satisfaction and ROI are goals. The intervention calculator shows what a given conversion would mean; it is not an effect estimate.
- **Not built:** session-popularity regression (XGBoost); live demo page; thank-you email in the UI (the function exists in `genai.py`); QR image upload and webcam scanning; rubric-scored GenAI evaluation; SHAP.
- **Substitutions:** sklearn fallback for XGBoost; permutation importance for SHAP; sqlite3 for SQLAlchemy; the OpenAI SDK directly for LangChain; Streamlit native charts for Plotly.
- **Not verified:** the Streamlit UI was not launched or tested in a browser. Run it and check each page before relying on it.
- **Security:** demo sign-in has no passwords. Payments are simulated. Attendee data is synthetic; a real deployment needs consent, retention and access controls.
- **Screenshots:** none are included, because the app could not be run here.

## Tests

`tests/test_suite.py` (26 tests) covers registration and duplicates, ticket rules and discounts, payment failure, waitlists and promotion, group booking, refunds, QR tokens and tampering, check-in (including duplicates), walk-ins, session clashes and capacity waitlists, feedback rules, sponsor scans, RBAC, model training, recommender exclusions, GenAI fallback, analytics, What-If and the networking simulation. Tests use a temporary database and log folder, so they do not touch your data.
