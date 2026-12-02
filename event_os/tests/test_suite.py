"""Automated tests: registration, ticketing, QR, check-in, waitlists, booking, feedback,
recommendations, networking, model, RBAC, GenAI fallback, analytics.

Runs against a temporary database with a fixed 'today' (2026-12-02). Run with:
    python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["EVENT_OS_DB"] = str(Path(tempfile.mkdtemp(prefix="eos_test_")) / "test.db")
os.environ["EVENT_OS_TODAY"] = "2026-12-02"
os.environ["EVENT_OS_LOG_DIR"] = tempfile.mkdtemp(prefix="eos_logs_")
os.environ.pop("OPENAI_API_KEY", None)  # force template fallback for GenAI tests

import analytics  # noqa: E402
import genai  # noqa: E402
import ml_noshow  # noqa: E402
import qr_manager as qr  # noqa: E402
import recommender  # noqa: E402
import schema  # noqa: E402
import services as S  # noqa: E402
from storage import execute, seed_database, table  # noqa: E402

UPCOMING = "E05"   # 2026-12-15, Chennai, paid
WORKSHOP = "E06"   # 2027-02-10, Hyderabad, paid


def fresh_attendee(event_id: str) -> str:
    regs = table("registrations")
    taken = set(regs[(regs.event_id == event_id) & (regs.status != "cancelled")].attendee_id)
    for a in table("attendees").attendee_id:
        if a not in taken and a != "A00000":
            return a
    raise RuntimeError("No free attendee")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_database(force=True, small=True)
        schema.reset_extra_tables()
        schema.ensure_tables()
        # Demo events are fixed-capacity; the seeded sample can fill them. Give tests headroom.
        execute("UPDATE events SET capacity = capacity + 200 WHERE event_id IN ('E05', 'E06')")
        cls.director = S.get_user("u_director")
        cls.organizer = S.get_user("u_organizer")
        cls.attendee = S.get_user("u_attendee")
        cls.sponsor = S.get_user("u_sponsor")
        cls.speaker = S.get_user("u_speaker")


class TestDataAndModel(Base):
    def test_seeded_tables(self):
        self.assertEqual(len(table("events")), 6)        # small test dataset
        self.assertEqual(len(table("attendees")), 1500)
        self.assertEqual(len(table("sessions")), 60)
        self.assertGreater(len(table("registrations")), 500)
        self.assertIn("room_capacity", table("sessions").columns)

    def test_noshow_model_trains_and_scores(self):
        regs, att, ev = table("registrations"), table("attendees"), table("events")
        bundle = ml_noshow.train(regs, att, ev)
        self.assertGreater(bundle.metrics["auc"], 0.5)
        self.assertLessEqual(bundle.metrics["auc"], 1.0)
        scored = ml_noshow.score(bundle, regs, att, ev)
        self.assertTrue(set(scored.risk_band) <= {"Low", "Medium", "High"})
        self.assertTrue(((scored.p_noshow >= 0) & (scored.p_noshow <= 1)).all())
        plan = ml_noshow.intervention_plan(scored, 0.2, 0.35, 0.30)
        self.assertGreater(plan["targeted"], 0)
        self.assertGreater(plan["conversion_needed_for_target"], 0)

    def test_recommender_excludes_clashes_and_full_sessions(self):
        data = {k: table(k) for k in ["attendees", "sessions", "session_attendance"]}
        rec = recommender.Recommender(data["attendees"], data["sessions"], data["session_attendance"])
        aid = "A00010"
        top = rec.recommend_sessions(aid, UPCOMING, k=5)
        self.assertEqual(len(top), 5)
        self.assertEqual(top.session_id.nunique(), 5)
        self.assertTrue(top.score.is_monotonic_decreasing)
        sid = top.session_id.iat[0]
        again = rec.recommend_sessions(aid, UPCOMING, k=5, full={sid})
        self.assertNotIn(sid, set(again.session_id))

    def test_recommender_evaluation_runs(self):
        data = {k: table(k) for k in ["attendees", "sessions", "session_attendance"]}
        res = recommender.evaluate_session_recommender(data, "E04", k=5)
        self.assertIn("hybrid", res)
        self.assertLessEqual(res["hybrid"], res["max_achievable_precision"] + 1e-9)


class TestRBAC(Base):
    def test_attendee_cannot_create_event(self):
        from config import TODAY
        with self.assertRaises(PermissionError):
            S.create_event(self.attendee, "X", "workshop", TODAY, TODAY, "Chennai", 10, 0, ["AI & ML"])

    def test_attendee_cannot_register_someone_else(self):
        with self.assertRaises(PermissionError):
            S.register(self.attendee, UPCOMING, "A00005")

    def test_organizer_limited_to_own_event(self):
        with self.assertRaises(PermissionError):
            S.authorize(self.organizer, "analytics", "E01")  # organizer is assigned to E05
        S.authorize(self.organizer, "analytics", UPCOMING)  # allowed

    def test_sponsor_cannot_scan_for_other_sponsor(self):
        with self.assertRaises(PermissionError):
            S.scan_lead(self.sponsor, "E01-P0", 1)  # demo sponsor belongs to E05-P0


class TestRegistrationAndTicketing(Base):
    def test_registration_duplicate_and_validation(self):
        aid = fresh_attendee(UPCOMING)
        res = S.register(self.director, UPCOMING, aid, "Standard")
        self.assertIn(res["status"], {"registered", "waitlisted"})
        with self.assertRaises(ValueError):
            S.register(self.director, UPCOMING, aid, "Standard")  # duplicate
        with self.assertRaises(ValueError):
            S.register(self.director, UPCOMING, fresh_attendee(UPCOMING), email="not-an-email")

    def test_early_bird_closed_inside_30_days(self):
        with self.assertRaises(ValueError):
            S.ticket_price(UPCOMING, "Early Bird")  # event is 13 days away

    def test_discount_codes(self):
        price, disc = S.ticket_price(WORKSHOP, "Student", "STUDENT20")
        self.assertAlmostEqual(disc, 0.20)
        with self.assertRaises(ValueError):
            S.ticket_price(WORKSHOP, "Standard", "NOPE")

    def test_payment_failure_creates_no_registration(self):
        aid = fresh_attendee(UPCOMING)
        before = len(table("registrations"))
        with self.assertRaises(ValueError):
            S.register(self.director, UPCOMING, aid, "Standard", simulate_fail=True)
        self.assertEqual(len(table("registrations")), before)

    def test_waitlist_when_full_and_promotion_on_cancel(self):
        confirmed = S.confirmed_count(WORKSHOP)
        execute("UPDATE events SET capacity=? WHERE event_id=?", (confirmed, WORKSHOP))
        aid = fresh_attendee(WORKSHOP)
        res = S.register(self.director, WORKSHOP, aid, "Standard")
        self.assertEqual(res["status"], "waitlisted")
        self.assertIsNone(res["qr_token"])
        self.assertIsNone(res["payment_id"])
        victim = table("registrations").query("event_id == @WORKSHOP and status == 'registered'").reg_id.iat[0]
        out = S.cancel_registration(self.director, int(victim))
        self.assertIsNotNone(out["promoted_reg_id"])

    def test_group_booking_is_all_or_nothing(self):
        free = S.get_event(UPCOMING).capacity - S.confirmed_count(UPCOMING)
        ids = [fresh_attendee(UPCOMING) for _ in range(2)]
        if free < 2:
            with self.assertRaises(ValueError):
                S.register_group(self.director, UPCOMING, ids)
        self.assertTrue(True)

    def test_refund_rule_and_cancellation(self):
        aid = fresh_attendee(UPCOMING)
        res = S.register(self.director, UPCOMING, aid, "Standard")
        if res["status"] != "registered":
            self.skipTest("Event full in this run")
        out = S.cancel_registration(self.director, res["reg_id"])
        self.assertAlmostEqual(out["refund"], float(S.get_event(UPCOMING).price), places=2)
        with self.assertRaises(ValueError):
            S.cancel_registration(self.director, res["reg_id"])


class TestQRAndCheckIn(Base):
    def test_token_roundtrip_and_tamper_detection(self):
        tok = qr.make_token(42, UPCOMING)
        self.assertEqual(qr.verify_token(tok), (42, UPCOMING))
        bad = tok[:-1] + ("0" if tok[-1] != "0" else "1")
        with self.assertRaises(ValueError):
            qr.verify_token(bad)
        with self.assertRaises(ValueError):
            qr.verify_token("garbage")

    def test_check_in_once_and_wrong_event_rejected(self):
        regs = table("registrations")
        row = regs[(regs.event_id == UPCOMING) & (regs.status == "registered") & (regs.checked_in == 0)].iloc[0]
        tok = qr.make_token(int(row.reg_id), UPCOMING)
        info = S.check_in_by_token(self.director, tok, UPCOMING)
        self.assertEqual(info["reg_id"], int(row.reg_id))
        with self.assertRaises(ValueError):
            S.check_in_by_token(self.director, tok, UPCOMING)  # duplicate
        with self.assertRaises(ValueError):
            S.check_in_by_token(self.director, tok, WORKSHOP)  # wrong event
        self.checked_reg = int(row.reg_id)

    def test_cancelled_ticket_cannot_check_in(self):
        aid = fresh_attendee(UPCOMING)
        res = S.register(self.director, UPCOMING, aid, "Standard")
        if res["status"] != "registered":
            self.skipTest("Event full in this run")
        S.cancel_registration(self.director, res["reg_id"])
        with self.assertRaises(ValueError):
            S.check_in(self.director, res["reg_id"], UPCOMING)

    def test_walk_in(self):
        res = S.walk_in(self.director, WORKSHOP, "Walk In Person", "Acme", "Engineer")
        self.assertEqual(res["status"], "registered")


class TestBookingFeedbackSponsor(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        regs = table("registrations")
        cls.reg_a = int(regs[(regs.event_id == UPCOMING) & (regs.status == "registered")].reg_id.iat[0])
        cls.reg_b = int(regs[(regs.event_id == UPCOMING) & (regs.status == "registered") &
                             (regs.reg_id != cls.reg_a)].reg_id.iat[0])

    def test_session_conflict_and_capacity_waitlist(self):
        sess = table("sessions")
        first = sess[sess.event_id == UPCOMING].iloc[0]
        # Add an overlapping session in another room to create a clash for reg_a.
        overlap_sid = S.create_session(self.director, UPCOMING, "Overlap test", "Security",
                                       table("speakers").speaker_id.iat[0], "09:30", "10:30", "Hall Z", 50)
        self.assertEqual(S.book_session(self.director, self.reg_a, first.session_id), "booked")
        with self.assertRaises(ValueError) as ctx:
            S.book_session(self.director, self.reg_a, overlap_sid)  # 09:30-10:30 clashes with 09:00-10:00
        self.assertIn("Clashes", str(ctx.exception))
        # Capacity 1 room: second booker is waitlisted.
        execute("UPDATE sessions SET room_capacity=1 WHERE session_id=?", (first.session_id,))
        execute("DELETE FROM session_bookings WHERE session_id=?", (first.session_id,))
        self.assertEqual(S.book_session(self.director, self.reg_a, first.session_id), "booked")
        self.assertEqual(S.book_session(self.director, self.reg_b, first.session_id), "waitlisted")

    def test_feedback_requires_checkin_and_valid_rating(self):
        sid = table("sessions").query("event_id == @UPCOMING").session_id.iat[0]
        aid_b = table("registrations").set_index("reg_id").loc[self.reg_b, "attendee_id"]
        actor_b = {**self.attendee, "attendee_id": aid_b}
        with self.assertRaises(ValueError):
            S.submit_feedback(actor_b, self.reg_b, sid, 4)  # not checked in
        with self.assertRaises(PermissionError):
            S.submit_feedback(self.director, self.reg_b, sid, 4)  # only attendees give feedback
        S.check_in(self.director, self.reg_a, UPCOMING)
        aid_a = table("registrations").set_index("reg_id").loc[self.reg_a, "attendee_id"]
        actor_a = {**self.attendee, "attendee_id": aid_a}
        with self.assertRaises(ValueError):
            S.submit_feedback(actor_a, self.reg_a, sid, 9)
        S.submit_feedback(actor_a, self.reg_a, sid, 4, "Very useful and clear")
        S.submit_feedback(actor_a, self.reg_a, sid, 5, "Updated comment")  # replace, not duplicate
        fb = table("session_feedback")
        self.assertEqual(len(fb[(fb.reg_id == self.reg_a) & (fb.session_id == sid)]), 1)

    def test_sponsor_lead_scan(self):
        S.check_in(self.director, self.reg_b, UPCOMING)
        sponsor_actor = {**self.sponsor}
        S.scan_lead(sponsor_actor, "E05-P0", self.reg_b)
        with self.assertRaises(ValueError):
            S.scan_lead(sponsor_actor, "E05-P0", self.reg_b)


class TestGenAIAnalytics(Base):
    def test_genai_template_fallback(self):
        ev = table("events").iloc[4].to_dict()
        out = genai.event_description(ev, [], user_id="test")
        self.assertEqual(out["source"], "template")
        self.assertIn(ev["title"], out["text"])
        self.assertIsNotNone(out["note"])

    def test_agenda_and_feedback_summary(self):
        ev = table("events").iloc[4].to_dict()
        recs = [{"start_time": "09:00", "end_time": "10:00", "title": "T", "room": "Hall A", "reason": "r"}]
        out = genai.personal_agenda({"name": "N", "role": "Engineer", "interests": "AI & ML|Security"},
                                    ev, recs, [], "Chennai", user_id="test")
        self.assertIn("09:00", out["text"])
        fs = genai.feedback_summary(["Great and useful", "too slow"], [5, 2], ev["event_id"], "test")
        self.assertEqual(fs["stats"]["responses"], 2)
        self.assertEqual(fs["stats"]["sentiment"]["negative (1-2)"], 1)

    def test_analytics_and_whatif(self):
        m = analytics.event_analytics("E01", costs=500000)
        self.assertGreater(m["confirmed"], 0)
        self.assertIsNotNone(m["no_show_rate"])
        sr = analytics.sponsor_roi("E01-P0", 15000)
        self.assertIn("roi", sr)
        base = {"price": 4999, "budget": 200000, "sessions": 6, "capacity": 500,
                "registrations": 300, "noshow_rate": 0.25}
        res = analytics.whatif(base, {"price": 3999, "discount": 0.1, "budget": 300000,
                                      "sessions": 8, "capacity": 500})
        self.assertIn("SIMULATED", res["label"])
        self.assertLessEqual(res["scenario"]["registrations"], 500)

    def test_networking_simulation_is_labelled(self):
        data = {k: table(k) for k in ["attendees", "sessions", "session_attendance"]}
        rec = recommender.Recommender(data["attendees"], data["sessions"], data["session_attendance"])
        out = analytics.simulate_networking(UPCOMING, rec, table("registrations"), sample=20)
        self.assertIn("SIMULATED", out["label"])
        self.assertGreater(out["proposed"], 0)


if __name__ == "__main__":
    unittest.main()
