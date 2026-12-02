"""Build reports/final_project_report.pdf with ReportLab.

Every number in the report is read from the database, the saved metrics file, or a fresh test run.
Screenshots are NOT included: the Streamlit app could not be launched in the build environment,
and the report does not pretend otherwise. Run after train_models.py and generate_datasets.py.

    python build_report.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from config import ROOT, TODAY
from storage import table

OUT = ROOT / "reports" / "final_project_report.pdf"
DATASET_ZIP = "data/event_management_datasets.zip"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], spaceBefore=8, spaceAfter=6)
BODY = ParagraphStyle("B", parent=ss["BodyText"], leading=14, spaceAfter=6)
SMALL = ParagraphStyle("S", parent=ss["BodyText"], fontSize=8.5, leading=11, textColor=colors.grey)


def P(text: str, style=BODY):
    return Paragraph(text, style)


def table_block(rows: list[list], widths=None):
    # Cells are Paragraph markup: write &gt; / &amp; yourself; values from data are escaped by callers.
    t = Table([[Paragraph(str(c), SMALL) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FA")]),
    ]))
    return t


def run_tests() -> dict:
    """Runs the suite in a subprocess so it uses its own temporary database."""
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                          cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = re.search(r"Ran (\d+) tests?", out)
    total = int(m.group(1)) if m else 0
    failed = re.search(r"FAILED \((.*?)\)", out)
    failures = 0
    if failed:
        nums = dict(re.findall(r"(\w+)=(\d+)", failed.group(1)))
        failures = int(nums.get("failures", 0)) + int(nums.get("errors", 0))
    return {"total": total, "passed": total - failures, "failed": failures, "ok": proc.returncode == 0}


def main() -> None:
    metrics_path = ROOT / "reports" / "model_metrics.json"
    if not metrics_path.exists():
        raise SystemExit("Run train_models.py first (reports/model_metrics.json missing).")
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    ns, rc, net = m["no_show_classifier"], m["session_recommender"], m["networking_recommender_SIMULATED"]
    th = ns["time_holdout"]
    tests = run_tests()

    counts = {t: len(table(t)) for t in ["events", "sessions", "speakers", "attendees", "registrations",
                                         "session_attendance", "session_feedback", "sponsors", "sponsor_leads"]}
    zip_ok = (ROOT / DATASET_ZIP).exists()

    story = []
    story += [Spacer(1, 4 * cm), P("AI-Powered Event Management &amp; Registration System", H1),
              P("Project report - synthetic-data prototype", BODY),
              P(f"Generated {TODAY:%d %B %Y} by build_report.py", SMALL), PageBreak()]

    story += [P("Abstract", H2), P(
        "This report describes a prototype event management system covering events, sessions, ticketing, "
        "registration with simulated payments, waitlists, QR-based check-in, session booking, feedback, "
        "sponsor lead capture and analytics. A no-show propensity model, a hybrid session recommender and "
        "a networking matcher were trained and evaluated on seeded synthetic data. GenAI drafting runs with "
        "a template fallback. The business targets (30% fewer no-shows, 25% higher engagement) are goals; "
        "this build does not measure them, and the synthetic results below do not support them.")]

    story += [P("1. Objective and scope", H2), P(
        "The brief asked for an end-to-end system with XGBoost no-show prediction, recommenders, GenAI, a "
        "Streamlit workspace with role views, and tests. Targets: ROC-AUC &gt;= 0.85, Precision@5 &gt;= 0.75, "
        "networking acceptance &gt;= 0.60, session-popularity MAE &lt; 15%. Section 8 reports which were met.")]

    story += [P("2. Architecture", H2), table_block([
        ["Layer", "Files", "Role"],
        ["Data", "data_gen.py, generate_datasets.py", "Seeded synthetic generator; CSV and ZIP export"],
        ["Persistence", "storage.py, schema.py", "SQLite; extra tables for payments, bookings, feedback, users"],
        ["Services", "services.py, analytics.py", "Lifecycle rules, RBAC (authorize), audit"],
        ["ML", "ml_noshow.py, recommender.py, train_models.py", "No-show model, hybrid recommender, evaluation"],
        ["GenAI", "genai.py", "OpenAI when configured; template fallback; logged"],
        ["Tickets", "qr_manager.py", "HMAC-signed QR tokens; PDF badges"],
        ["UI", "app.py", "Streamlit role views (not launched in this build)"],
    ], [3 * cm, 6 * cm, 7.5 * cm])]

    story += [P("3. Technology stack - planned vs. used", H2), table_block([
        ["Planned", "Used in this build", "Reason"],
        ["XGBoost", "sklearn HistGradientBoosting (fallback)", "xgboost not installable here; code uses XGBoost if present"],
        ["SHAP", "Permutation importance", "shap not installed"],
        ["OpenAI + LangChain", "OpenAI SDK (optional); templates otherwise", "openai not installed; LangChain unnecessary for one call"],
        ["Streamlit + Plotly", "Streamlit (not launched); native Streamlit charts", "streamlit and plotly not installed"],
        ["SQLAlchemy", "sqlite3 (stdlib)", "sqlalchemy not installed"],
        ["ReportLab, Pillow, joblib", "Used", "Installed"],
        ["qrcode", "Optional; token text otherwise", "qrcode not installed"],
    ], [4 * cm, 6 * cm, 6.5 * cm])]

    story += [P("4. Dataset", H2), table_block([
        ["Table", "Records built", "Brief asked for"],
        ["events", counts["events"], "100"],
        ["sessions", counts["sessions"], "1,000"],
        ["speakers", counts["speakers"], "300"],
        ["attendees", counts["attendees"], "10,000"],
        ["registrations", counts["registrations"], "30,000"],
        ["session attendance rows", counts["session_attendance"], "-"],
        ["session feedback rows", counts["session_feedback"], "25,000 feedback"],
        ["sponsors", counts["sponsors"], "100"],
    ], [6 * cm, 4 * cm, 6 * cm]),
        P("<b>Remaining deviations:</b> venues are six cities (brief: 30); sponsors are three per event, "
          "300 in total (brief: 100); registrations and feedback are close to but below the brief's counts. "
          "Session attendance rows are derived from the simulation. All results below use this generated set.", SMALL)]

    story += [P("5. Modules and status", H2), table_block([
        ["Feature", "Status"],
        ["Event hierarchy (events, sessions, rooms)", "Implemented; room and time clash checks; no event-day or track table"],
        ["Ticket types, discounts, group booking, refunds, transfers", "Implemented (simulated payment; no real processor)"],
        ["Registration: validation, duplicates, capacity, waitlist", "Implemented"],
        ["QR check-in: token verify, duplicate and wrong-event checks, walk-in", "Implemented; image upload and webcam scanning NOT implemented"],
        ["Badge PDF", "Implemented (reportlab)"],
        ["Session booking with clash checks and room-capacity waitlist", "Implemented"],
        ["Session popularity regression (XGBoost)", "NOT implemented"],
        ["Feedback with comments; summarisation", "Implemented (keyword and rating-based fallback)"],
        ["Networking accept / reject; acceptance tracking", "Implemented; acceptance rates here are simulated"],
        ["What-If simulator", "Implemented as a documented, assumption-based estimator"],
        ["Live demo page; thank-you email UI", "NOT implemented in the UI (thank-you email is in genai.py only)"],
        ["Screenshots embedded in report", "NOT included (see section 10)"],
    ], [8 * cm, 8.5 * cm])]

    story += [P("6. No-show classifier", H2), P(
        f"Backend: <b>{escape(ns['backend'])}</b>. Features: lead time, price paid, prior attendance rate "
        "(Laplace-smoothed), locality, topic overlap, seniority, role, webinar, VIP, weekday. Reminder counts are "
        "excluded from training features to avoid learning the intervention itself. Evaluation uses a time-based "
        f"holdout (latest past event, {th['holdout_rows']} rows) so the model is scored on an event it never saw.")]
    story += [table_block([
        ["Metric", "Time holdout", "Stratified 80/20"],
        ["ROC-AUC", f"{th['roc_auc']:.3f}", f"{ns['stratified_random_split']['roc_auc']:.3f}"],
        ["Brier score", f"{th['brier']:.3f}", "-"],
        ["Holdout no-show rate", f"{th['holdout_noshow_rate']:.1%}", "-"],
        ["Target ROC-AUC &gt;= 0.85", "NOT MET" if not ns["meets_target"] else "met", "-"],
    ], [6 * cm, 5 * cm, 5 * cm])]
    cm_ = th["confusion_matrix_at_0.5"]
    story += [P("Confusion matrix at threshold 0.5 (rows = actual attended / no-show):", SMALL),
              table_block([["", "Pred attended", "Pred no-show"],
                           ["Attended", cm_[0][0], cm_[0][1]], ["No-show", cm_[1][0], cm_[1][1]]],
                          [5 * cm, 4 * cm, 4 * cm])]
    top_feats = ", ".join(f"{f} ({v:+.3f})" for f, v in ns["permutation_importance"][:4])
    story += [P(f"Top features by permutation importance (drop in holdout ROC-AUC): {escape(top_feats)}. "
                "This explains the model, not causation.", BODY)]
    story += [P(
        "Why the target was not reached: the synthetic generator's signal is modest, the holdout is small "
        f"({th['holdout_rows']} rows), and the feature set lacks richer behaviour (for example, prior no-show counts "
        "per attendee over longer histories or reminder responsiveness). Improvements: more history, "
        "larger data, and calibrated thresholds. The model should not be trusted on real data without "
        "validation on real outcomes.")]

    story += [P("7. Recommenders", H2), table_block([
        ["Measure (holdout event " + escape(rc["holdout_event"]) + ")", "Value"],
        ["Precision@5 - hybrid", f"{rc['hybrid']:.3f}"],
        ["Precision@5 - content only", f"{rc['content_only']:.3f}"],
        ["Precision@5 - random baseline", f"{rc['random_baseline']:.3f}"],
        ["Recall@5 - hybrid", f"{rc['recall_at_k_hybrid']:.3f}"],
        ["Hit rate@5 (at least one relevant session) - hybrid", f"{rc['hit_rate_at_k_hybrid']:.3f}"],
        ["Maximum achievable Precision@5 (limited by sessions attended per attendee)", f"{rc['max_achievable_precision']:.3f}"],
        ["Attendees evaluated", rc["attendees_evaluated"]],
        ["Target Precision@5 &gt;= 0.75", "NOT MET"],
    ], [11 * cm, 5.5 * cm])]
    story += [P(
        f"Precision@5 is capped by how many sessions each attendee actually attended in the holdout event. "
        f"The maximum achievable here is {rc['max_achievable_precision']:.3f}. Recall@5 "
        f"({rc['recall_at_k_hybrid']:.3f}) and hit rate ({rc['hit_rate_at_k_hybrid']:.3f}) are the more "
        "informative measures for this data. Precision@5 &gt;= 0.75 would need about four or more attended "
        "sessions per attendee in the holdout event, which this data does not provide. The metric was not "
        "changed to meet the target. The holdout is one event with "
        f"{rc['attendees_evaluated']} evaluated attendees, so these estimates are noisy.")]
    story += [P("Networking acceptance (SIMULATED)", H2), P(
        f"Proposed {net['proposed']} pairs; {net['accepted']} accepted under an assumed response model "
        f"(P = sigmoid(6 x match score - 4)). The rate, <b>{(net['acceptance_rate'] or 0):.1%}</b>, reflects that "
        "assumption, not attendee behaviour, and says nothing about the 60% target. Real acceptance requires "
        "live use.")]

    story += [P("8. Targets - status", H2), table_block([
        ["Target", "Result in this build", "Status"],
        ["No-show ROC-AUC &gt;= 0.85", f"{th['roc_auc']:.3f} (holdout)", "Not met"],
        ["Session Precision@5 &gt;= 0.75", f"{rc['hybrid']:.3f} (ceiling {rc['max_achievable_precision']:.3f})", "Not met; structurally limited"],
        ["Networking acceptance &gt;= 0.60", "Simulated only", "Not evaluated"],
        ["Session popularity MAE &lt; 15%", "Not built", "Not evaluated"],
        ["No-show reduction 30%", "Not measured (planning calculator only)", "Not evaluated"],
        ["Engagement +25%, sponsor satisfaction", "Not measured", "Not evaluated"],
        ["GenAI rubric &gt;= 4/5", "Not scored with a rubric run", "Not evaluated"],
    ], [5.5 * cm, 6.5 * cm, 4.5 * cm])]

    story += [P("9. Testing", H2), P(
        f"Automated suite (tests/test_suite.py): <b>{tests['passed']} of {tests['total']} passed</b>, "
        f"{tests['failed']} failed. Coverage: registration and duplicates, validation, early-bird rules, discounts, "
        "payment failure, waitlist and promotion, group booking, refunds, token generation and tampering, "
        "check-in, duplicate and wrong-event check-in, cancelled tickets, walk-in, session clashes and capacity "
        "waitlists, feedback rules, sponsor lead scans, RBAC, model training, recommender exclusions, GenAI "
        "template fallback, analytics and What-If. Two failures found during development were fixed: stale "
        "extra tables across re-seeds, and a feedback test that used the wrong actor.")]

    story += [P("10. Screenshots", H2), P(
        "No screenshots are included. The Streamlit application was written and compiled, and its "
        "non-UI services were exercised by the test suite, but the app itself could not be launched here "
        "(Streamlit is not installed). Capturing real screenshots requires running "
        "<font face='Courier'>streamlit run app.py</font> and saving the pages. The brief asks for them to be "
        "embedded; that step is still outstanding.")]

    story += [P("11. Role-based access control", H2), table_block([
        ["Role", "Key permissions (enforced in services.authorize)"],
        ["Attendee", "Register and cancel own ticket; transfer; check in self; book sessions; feedback; networking"],
        ["Speaker", "Speaker view and bio generation (own sessions only in the UI)"],
        ["Organizer", "Assigned event only: manage sessions, register, check in, walk-ins, nudges, analytics, reports"],
        ["Event Director", "All events, create events, plus organiser permissions"],
        ["Sponsor", "Scan leads for own sponsor booth in own event only"],
        ["Admin", "Users, audit logs (settings are a placeholder)"],
    ], [3.5 * cm, 13 * cm])]
    story += [P("Demo users are seeded for each role. Demo sign-in has no passwords and is not production security.", SMALL)]

    story += [P("12. What-If simulator", H2), P(
        "Estimates registrations from ticket price (assumed elasticity 1.2), marketing budget (assumed "
        "diminishing returns: 1 + 0.15 ln(1 + budget / base)), session count (assumed +3% per extra session) and "
        "discount, capped at capacity. These coefficients are assumptions, not fitted values, and the output is "
        "labelled SIMULATED throughout.")]

    story += [P("13. Business impact", H2), P(
        "The sandbox contains no real event data, so no business impact is claimed. The intervention "
        "calculator (Risk &amp; nudges page) shows what a given conversion rate would mean for expected no-shows, "
        "and the conversion needed to reach the 30% goal. That conversion must be measured in an A/B test "
        "before any reduction can be claimed.")]

    story += [P("14. Limitations", H2)]
    for item in [
        "Synthetic data only; results may not transfer to real attendees.",
        "XGBoost, SHAP, OpenAI/LangChain, Streamlit, Plotly, SQLAlchemy and qrcode were not installed in the "
        "build environment; the code uses fallbacks and documents the swap.",
        "The Streamlit UI was not launched or tested in a browser; screenshots are missing.",
        "Payments are simulated; there is no real processor, PCI scope, or tax handling.",
        "Demo authentication has no passwords; production needs real identity and sessions.",
        "QR image upload and webcam scanning are not implemented; tokens are entered as text.",
        "Session popularity regression, live demo page, and rubric-scored GenAI evaluation are not built.",
        "Attendee personal data is synthetic; a real deployment needs consent, retention and access controls.",
    ]:
        story += [P("&bull; " + escape(item), BODY)]

    story += [P("15. Future enhancements", H2), P(
        "Larger catalogues for recommender evaluation; XGBoost and SHAP once installed; a live A/B test of "
        "reminders against a holdout group; QR image decoding; real payment and identity providers; a "
        "properly scored GenAI rubric; screenshots captured from a running app.")]

    story += [P("16. Conclusion", H2), P(
        "The core lifecycle is implemented and tested: registration, payment simulation, waitlists, check-in "
        "with tamper detection, session booking, feedback and RBAC. The machine-learning results are below the "
        "brief's targets on this synthetic data, and the report says so. The business goals remain untested.")]

    story += [PageBreak(), P("Dataset Download", H2), P(
        f"Synthetic datasets (11 CSV files) are packaged as a local project download. Relative path: "
        f"<font face='Courier'>{DATASET_ZIP}</font> "
        + ("(present)." if zip_ok else "(not yet built - run generate_datasets.py).")),
        P(f'<link href="{DATASET_ZIP}" color="blue"><u>Download event_management_datasets.zip (local project path)</u></link>')]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title="Event Management System - Project Report")
    doc.build(story)
    print(f"Report written to {OUT}")
    print(f"Tests: {tests['passed']}/{tests['total']} passed")


if __name__ == "__main__":
    main()
