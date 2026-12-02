"""Train and evaluate every model, save artefacts, write reports/model_metrics.json.

    python train_models.py

Evaluation protocol
  * No-show classifier: time-based holdout (the latest past event). Also a stratified random
    80/20 split, for comparison. Metrics come from the model fitted on training rows only; the
    production model is refit on all past outcomes afterwards and saved to models/.
  * Session recommender: Precision@5 on the latest past event, fitted on earlier events only.
  * Networking: SIMULATED acceptance (an assumed response model). Labelled as such.
  * Feature importance: permutation importance on the holdout (SHAP is not installed here).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (brier_score_loss, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

import analytics
import generate_datasets
import ml_noshow
import recommender
from config import RANDOM_SEED, ROOT, TODAY
from storage import table

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
UPCOMING_EVENT = "E05"


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


def train_noshow_model() -> dict:
    regs, att, ev = table("registrations"), table("attendees"), table("events")
    past = regs[(regs.status == "registered") & regs.attended.notna()]
    X, df = ml_noshow.build_features(past, att, ev)
    y = 1 - df["attended"].astype(int).to_numpy()
    start = pd.to_datetime(df["start_date"]).to_numpy()
    holdout = start == start.max()

    # 1) Time-based holdout: the model the report describes.
    model, backend = ml_noshow.make_model()
    model.fit(X[~holdout], y[~holdout])
    p = model.predict_proba(X[holdout])[:, 1]
    yt = y[holdout]
    pred = (p >= 0.5).astype(int)
    fpr, tpr, thr = roc_curve(yt, p)
    perm = permutation_importance(model, X[holdout], yt, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_SEED)
    importance = sorted(zip(ml_noshow.FEATURES, perm.importances_mean.round(4).tolist()),
                        key=lambda t: -t[1])
    time_split = {
        "holdout_event_start": str(pd.Timestamp(start.max()).date()),
        "train_rows": int((~holdout).sum()), "holdout_rows": int(holdout.sum()),
        "holdout_noshow_rate": float(yt.mean()),
        "roc_auc": float(roc_auc_score(yt, p)), "brier": float(brier_score_loss(yt, p)),
        "confusion_matrix_at_0.5": confusion_matrix(yt, pred).tolist(),
        "classification_report": classification_report(yt, pred, output_dict=True, zero_division=0),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": [float(t) for t in thr]},
    }

    # 2) Stratified random 80/20 split, for comparison only.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    m2, _ = ml_noshow.make_model()
    m2.fit(Xtr, ytr)
    stratified = {"roc_auc": float(roc_auc_score(yte, m2.predict_proba(Xte)[:, 1])),
                  "test_rows": int(len(yte))}

    # 3) Refit on everything and persist the production model.
    model.fit(X, y)
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": ml_noshow.FEATURES, "backend": backend,
                 "trained_rows": int(len(X))}, MODELS / "no_show_model.joblib")

    return {"backend": backend, "target_roc_auc": 0.85,
            "meets_target": bool(time_split["roc_auc"] >= 0.85),
            "time_holdout": time_split, "stratified_random_split": stratified,
            "permutation_importance": importance,
            "label": "MODEL EVALUATION (synthetic data)"}


def latest_past_event() -> str:
    ev = table("events")
    past = ev[pd.to_datetime(ev.start_date) < pd.Timestamp(TODAY)]
    return past.sort_values("start_date").event_id.iat[-1]


def evaluate_recommender() -> dict:
    data = {k: table(k) for k in ["attendees", "sessions", "session_attendance"]}
    res = recommender.evaluate_session_recommender(data, holdout_event=latest_past_event(), k=5)
    res["label"] = "MODEL EVALUATION (synthetic data)"
    return res


def simulate_networking() -> dict:
    data = {k: table(k) for k in ["attendees", "sessions", "session_attendance"]}
    rec = recommender.Recommender(data["attendees"], data["sessions"], data["session_attendance"])
    out = analytics.simulate_networking(UPCOMING_EVENT, rec, table("registrations"), sample=200)
    out["note"] = "Assumed response model; not observed attendee behaviour."
    return out


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    noshow = train_noshow_model()
    reco = evaluate_recommender()
    net = simulate_networking()
    generate_datasets.export_csvs()  # refresh networking_matches.csv with the simulation

    metrics = {
        "generated_on": TODAY.isoformat(),
        "project_objectives_NOT_measured": {
            "no_show_reduction_target": 0.30, "engagement_increase_target": 0.25,
            "note": "Targets are goals. They are not evidence of achievement."},
        "no_show_classifier": noshow,
        "session_recommender": reco,
        "networking_recommender_SIMULATED": net,
    }
    path = REPORTS / "model_metrics.json"
    path.write_text(json.dumps(metrics, indent=2, default=_jsonable), encoding="utf-8")

    th = noshow["time_holdout"]
    print(f"Backend: {noshow['backend']}")
    print(f"No-show ROC-AUC (time holdout, {th['holdout_rows']} rows): {th['roc_auc']:.3f} "
          f"(target 0.85, met={noshow['meets_target']})")
    print(f"No-show ROC-AUC (stratified 80/20): {noshow['stratified_random_split']['roc_auc']:.3f}")
    print(f"Session Precision@5 hybrid: {reco['hybrid']:.3f} | max achievable {reco['max_achievable_precision']:.3f} "
          f"| target 0.75 met={reco['meets_target']}")
    print(f"Networking acceptance (SIMULATED): {net['acceptance_rate']:.3f}" if net["acceptance_rate"] is not None else "No networking pairs")
    print(f"Metrics written to {path}")


if __name__ == "__main__":
    main()
