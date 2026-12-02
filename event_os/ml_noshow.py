"""No-show propensity model.

Uses XGBoost when it is installed; otherwise falls back to sklearn's HistGradientBoosting
(same feature set, same evaluation). Training uses a time-based holdout: the most recent
past event is held out, so metrics reflect predicting an event that was not seen in training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from data_gen import ROLE_CODE

FEATURES = ["lead_days", "price_paid", "prior_attend_rate", "is_local", "overlap",
            "seniority", "role_code", "is_webinar", "is_vip", "weekday"]


@dataclass
class ModelBundle:
    model: object
    backend: str
    metrics: dict
    features: list[str]


def build_features(regs: pd.DataFrame, attendees: pd.DataFrame, events: pd.DataFrame):
    df = (regs.merge(attendees[["attendee_id", "role", "seniority"]], on="attendee_id", how="left")
              .merge(events[["event_id", "kind", "start_date"]], on="event_id", how="left")
              .reset_index(drop=True))
    X = pd.DataFrame({
        "lead_days": df["lead_days"].astype(float),
        "price_paid": df["price_paid"].astype(float),
        "prior_attend_rate": df["prior_attend_rate"].astype(float),
        "is_local": df["is_local"].astype(float),
        "overlap": df["overlap"].astype(float),
        "seniority": df["seniority"].astype(float),
        "role_code": df["role"].map(ROLE_CODE).fillna(-1).astype(float),
        "is_webinar": (df["kind"] == "webinar").astype(float),
        "is_vip": (df["tier"] == "VIP").astype(float),
        "weekday": pd.to_datetime(df["start_date"]).dt.weekday.astype(float),
    })[FEATURES]
    return X, df


def make_model():
    try:
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              eval_metric="logloss", random_state=42)
        return model, "xgboost"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_depth=4,
                                               min_samples_leaf=20, random_state=42)
        return model, "sklearn-hist-gbm (xgboost not installed)"


def train(regs: pd.DataFrame, attendees: pd.DataFrame, events: pd.DataFrame) -> ModelBundle:
    past = regs[(regs.status == "registered") & regs.attended.notna()]
    X, df = build_features(past, attendees, events)
    y = 1 - df["attended"].astype(int).to_numpy()  # 1 = no-show

    start = pd.to_datetime(df["start_date"]).to_numpy()
    holdout_event = start.max()
    train_m = start < holdout_event
    test_m = ~train_m

    model, backend = make_model()
    model.fit(X[train_m], y[train_m])
    p = model.predict_proba(X[test_m])[:, 1]
    yt = y[test_m]
    top = p >= np.quantile(p, 0.8)
    base = float(yt.mean())
    metrics = {
        "backend": backend,
        "train_rows": int(train_m.sum()),
        "holdout_rows": int(test_m.sum()),
        "auc": float(roc_auc_score(yt, p)),
        "brier": float(brier_score_loss(yt, p)),
        "base_noshow_rate": base,
        "top20_noshow_rate": float(yt[top].mean()),
        "top20_lift": float(yt[top].mean() / base) if base > 0 else None,
    }
    # Refit on all past outcomes for production scoring.
    model.fit(X, y)
    return ModelBundle(model, backend, metrics, FEATURES)


def score(bundle: ModelBundle, regs: pd.DataFrame, attendees: pd.DataFrame,
          events: pd.DataFrame) -> pd.DataFrame:
    """Score open registrations (not yet attended or missed)."""
    open_regs = regs[(regs.status == "registered") & regs.attended.isna()]
    cols = ["reg_id", "event_id", "attendee_id", "lead_days", "tier", "reminders_sent", "p_noshow", "risk_band"]
    if open_regs.empty:
        return pd.DataFrame(columns=cols)
    X, df = build_features(open_regs, attendees, events)
    p = bundle.model.predict_proba(X)[:, 1]
    out = df[["reg_id", "event_id", "attendee_id", "lead_days", "tier", "reminders_sent"]].copy()
    out["p_noshow"] = p
    hi, mid = np.quantile(p, 0.8), np.quantile(p, 0.5)
    out["risk_band"] = np.where(p >= hi, "High", np.where(p >= mid, "Medium", "Low"))
    return out


def intervention_plan(scored: pd.DataFrame, budget_share: float = 0.2,
                      conversion: float = 0.35, target: float = 0.30) -> dict:
    """Planning calculator, not a causal estimate.

    Targets the highest-risk registrants. `conversion` is the share of targeted expected
    no-shows that a nudge converts into attendance; it must come from a live A/B test.
    `conversion_needed_for_target` is what the nudge would have to convert to hit the target.
    """
    n = len(scored)
    if n == 0:
        return {}
    expected = float(scored.p_noshow.sum())
    k = max(1, int(round(n * budget_share)))
    targeted = scored.nlargest(k, "p_noshow")
    targeted_mass = float(targeted.p_noshow.sum())
    averted = conversion * targeted_mass
    return {
        "registrants": n,
        "expected_noshows": expected,
        "expected_noshow_rate": expected / n,
        "targeted": k,
        "targeted_expected_noshows": targeted_mass,
        "averted": averted,
        "reduction": averted / expected if expected else 0.0,
        "conversion_needed_for_target": min(1.0, target * expected / targeted_mass) if targeted_mass else None,
    }
