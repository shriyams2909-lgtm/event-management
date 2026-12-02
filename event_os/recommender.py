"""Hybrid session recommender and attendee matcher.

Session score = w_content * content + w_collab * collaborative + w_popularity * popularity,
each term scaled to [0, 1] over the candidate sessions:
  content       attendee interest weights (primary 1.0, secondary 0.6) x session topic
  collaborative topic usage of the 30 most similar attendees (profile cosine similarity).
                Works for brand-new sessions because it is keyed on topic, not session id.
  popularity    historical attendance per session (0 for sessions with no history yet)

Candidates are removed if they are already booked, full, or time-clash with the agenda.
Attendee matching uses profile similarity (topics, industry, seniority); same-company pairs are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_gen import INDUSTRIES, TOPICS

T_IDX = {t: i for i, t in enumerate(TOPICS)}
WEIGHTS = {"content": 0.5, "collab": 0.35, "popularity": 0.15}
CONTENT_ONLY = {"content": 1.0, "collab": 0.0, "popularity": 0.0}
COLUMNS = ["session_id", "title", "topic", "speaker_id", "start_time", "end_time", "room",
           "score", "reason"]


def _interest_matrix(att: pd.DataFrame) -> np.ndarray:
    W = np.zeros((len(att), len(TOPICS)))
    for r, s in enumerate(att.interests):
        pri, sec = s.split("|")
        W[r, T_IDX[pri]] = 1.0
        W[r, T_IDX[sec]] = 0.6
    return W


def _profiles(att: pd.DataFrame) -> np.ndarray:
    W = _interest_matrix(att)
    ind = np.stack([(att.industry == x).to_numpy(float) for x in INDUSTRIES], axis=1)
    sen = att.seniority.to_numpy(float)[:, None] / 3.0
    P = np.hstack([W, 0.5 * ind, 0.3 * sen])
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


def _scale(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = v[mask].max() if mask.any() else 0.0
    return v / m if m > 0 else np.zeros_like(v, dtype=float)


class Recommender:
    def __init__(self, attendees: pd.DataFrame, sessions: pd.DataFrame,
                 attendance: pd.DataFrame, neighbours: int = 30):
        self.att = attendees.reset_index(drop=True)
        self.sess = sessions.reset_index(drop=True)
        self.idx = {a: i for i, a in enumerate(self.att.attendee_id)}
        self.info = self.att.set_index("attendee_id")
        self.W = _interest_matrix(self.att)
        self.P = _profiles(self.att)
        self.k_nb = min(neighbours, len(self.att) - 1)

        self.topic_idx = np.array([T_IDX[t] for t in self.sess.topic])
        self.T = np.zeros((len(self.sess), len(TOPICS)))
        self.T[np.arange(len(self.sess)), self.topic_idx] = 1.0

        topic_of = dict(zip(self.sess.session_id, self.sess.topic))
        U = np.zeros((len(self.att), len(TOPICS)))
        pop: dict[str, int] = {}
        for a, s in zip(attendance.attendee_id, attendance.session_id):
            if a in self.idx and s in topic_of:
                U[self.idx[a], T_IDX[topic_of[s]]] += 1
                pop[s] = pop.get(s, 0) + 1
        row = U.sum(axis=1, keepdims=True)
        self.U = np.divide(U, row, out=np.zeros_like(U), where=row > 0)
        self.pop = np.array([pop.get(s, 0) for s in self.sess.session_id], dtype=float)

    def _collab_topic(self, i: int) -> np.ndarray:
        sims = self.P @ self.P[i]
        sims[i] = -np.inf
        nb = np.argpartition(-sims, self.k_nb)[: self.k_nb]
        w = np.clip(sims[nb], 0, None)
        if w.sum() == 0:
            return np.zeros(len(TOPICS))
        return (w[:, None] * self.U[nb]).sum(axis=0) / w.sum()

    def recommend_sessions(self, attendee_id: str, event_id: str, k: int = 5,
                           booked=(), full=(), weights: dict = WEIGHTS) -> pd.DataFrame:
        i = self.idx[attendee_id]
        in_event = (self.sess.event_id == event_id).to_numpy()
        content = _scale(self.T @ self.W[i], in_event)
        collab = _scale(self._collab_topic(i)[self.topic_idx], in_event)
        pop = _scale(self.pop, in_event)
        score = weights["content"] * content + weights["collab"] * collab + weights["popularity"] * pop

        booked, full = set(booked), set(full)
        conflict = np.zeros(len(self.sess), dtype=bool)
        for b in self.sess[self.sess.session_id.isin(booked)].itertuples():
            conflict |= ((self.sess.start_time < b.end_time) & (self.sess.end_time > b.start_time)).to_numpy()
        blocked = self.sess.session_id.isin(booked | full).to_numpy()
        eligible = np.flatnonzero(in_event & ~conflict & ~blocked)
        if eligible.size == 0:
            return pd.DataFrame(columns=COLUMNS)

        order = eligible[np.argsort(-score[eligible])][:k]
        out = self.sess.iloc[order][["session_id", "title", "topic", "speaker_id",
                                     "start_time", "end_time", "room"]].copy()
        out["score"] = score[order].round(3)
        out["reason"] = [self._reason(content[j], collab[j], pop[j], self.sess.topic.iat[j])
                         for j in order]
        return out.reset_index(drop=True)

    @staticmethod
    def _reason(content_n, collab_n, pop_n, topic) -> str:
        if content_n >= 0.99:
            return f"Matches your focus on {topic}"
        if collab_n >= 0.3:
            return "Popular with attendees who have similar profiles"
        if pop_n >= 0.5:
            return "Among the most attended sessions"
        return "Adjacent to your interests"

    def match_attendees(self, attendee_id: str, event_id: str, regs: pd.DataFrame,
                        k: int = 5) -> pd.DataFrame:
        cols = ["attendee_id", "name", "role", "company", "match_score", "shared_interests", "why"]
        pool = regs.loc[(regs.event_id == event_id) & (regs.status == "registered"),
                        "attendee_id"].unique()
        me = self.info.loc[attendee_id]
        rows = []
        for other in pool:
            if other == attendee_id or other not in self.info.index:
                continue
            o = self.info.loc[other]
            if o.company == me.company:
                continue
            sim = float(self.P[self.idx[attendee_id]] @ self.P[self.idx[other]])
            shared = sorted(set(me.interests.split("|")) & set(o.interests.split("|")))
            why = []
            if shared:
                why.append(f"shared interest in {', '.join(shared)}")
            if o.industry == me.industry:
                why.append(f"same industry ({o.industry})")
            if o.role == me.role:
                why.append(f"same role ({o.role})")
            rows.append({"attendee_id": other, "name": o.name, "role": o.role,
                         "company": o.company, "match_score": round(sim, 3),
                         "shared_interests": ", ".join(shared) or "adjacent interests",
                         "why": "; ".join(why) or "complementary profile"})
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows).nlargest(k, "match_score").reset_index(drop=True)


def evaluate_session_recommender(data: dict, holdout_event: str, k: int = 5) -> dict:
    """Precision@k on a held-out event.

    Models are fit on attendance from all other events; ground truth is what each attendee
    actually attended in the holdout event. A random baseline is reported for context.
    """
    att, sess = data["session_attendance"], data["sessions"]
    train_att = att[att.event_id != holdout_event]
    event_sessions = sess[sess.event_id == holdout_event]
    rec = Recommender(data["attendees"], sess, train_att)
    truth = att[att.event_id == holdout_event].groupby("attendee_id")["session_id"].apply(set).to_dict()

    res = {}
    for name, w in {"hybrid": WEIGHTS, "content_only": CONTENT_ONLY}.items():
        prec, recall, hit = [], [], []
        for aid, relevant in truth.items():
            top = rec.recommend_sessions(aid, holdout_event, k=k, weights=w)
            got = len(set(top.session_id) & relevant)
            prec.append(got / k)
            recall.append(got / len(relevant))
            hit.append(1.0 if got else 0.0)
        res[name] = float(np.mean(prec)) if prec else 0.0
        if name == "hybrid":
            res["recall_at_k_hybrid"] = float(np.mean(recall)) if recall else 0.0
            res["hit_rate_at_k_hybrid"] = float(np.mean(hit)) if hit else 0.0
    res["random_baseline"] = float(np.mean([len(r) / len(event_sessions) for r in truth.values()])) if truth else 0.0
    res.update({"k": k, "holdout_event": holdout_event, "attendees_evaluated": len(truth),
                "sessions_in_event": int(len(event_sessions)),
                "max_achievable_precision": float(np.mean([min(len(r), k) / k for r in truth.values()])) if truth else 0.0,
                "precision_target": 0.75, "meets_target": bool(res["hybrid"] >= 0.75)})
    return res
