#!/usr/bin/env python3
"""
Strict tool-level evaluation protocol implementing ali_sil_v0_en_AM.pdf
(Sections 3, 4, 5 & Figure 1).

Zero-leakage guarantees:
- All normalization, thresholds (V1, V2), and meta-models (V3) are fit strictly
  on development/validation tools of each outer fold and applied ONCE to the
  untouched outer test tools.
- Reports both All-Primary (105 tools) and Geometry-Matched (96 tools:
  endmill, drill, taper) metrics, plus separate supplementary analysis for
  worn (6) and deposit (4) tools.
- Pure numpy + scipy implementation so local CPU and Colab GPU produce bit-identical
  evaluation metrics with zero sklearn version drift.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Metric primitives (tool-level)
# ---------------------------------------------------------------------------

def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    c = confusion_counts(y_true, y_pred)
    tp, fn, tn, fp = c["tp"], c["fn"], c["tn"], c["fp"]
    recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (recall_pos + spec_neg)

    prec_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_pos = (2 * prec_pos * recall_pos / (prec_pos + recall_pos)) if (prec_pos + recall_pos) > 0 else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1_neg = (2 * prec_neg * spec_neg / (prec_neg + spec_neg)) if (prec_neg + spec_neg) > 0 else 0.0

    macro_f1 = 0.5 * (f1_pos + f1_neg)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "recall": float(recall_pos),
        "fpr": float(fpr),
        "specificity": float(spec_neg),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "f1_fractured": float(f1_pos),
        "f1_normal": float(f1_neg),
        "accuracy": float(acc),
        **c,
        "n_pos": int(tp + fn),
        "n_neg": int(tn + fp),
    }


def roc_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U with exact tie handling (0.5)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def pr_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average Precision (step-wise area under precision-recall curve)."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    # Group tied scores
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, len(y_sorted) - 1]
    tp = tp[threshold_idxs]
    fp = fp[threshold_idxs]
    precision = tp / np.maximum(1, tp + fp)
    recall = tp / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["balanced_accuracy", "macro_f1", "recall", "fpr"]
    if scores is not None:
        keys += ["roc_auc", "pr_auc"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_pred[idx]
        m = classification_metrics(yt, yp)
        for k in ["balanced_accuracy", "macro_f1", "recall", "fpr"]:
            vals[k].append(m[k])
        if scores is not None:
            sc = scores[idx]
            vals["roc_auc"].append(roc_auc_score_np(yt, sc))
            vals["pr_auc"].append(pr_auc_score_np(yt, sc))
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"), float("nan"))
        for k, v in vals.items()
    }


# ---------------------------------------------------------------------------
# Frame-level to tool-level aggregation (Section 3)
# ---------------------------------------------------------------------------

def aggregate_frame_scores(frame_scores: np.ndarray) -> Dict[str, float]:
    e = np.asarray(frame_scores, dtype=float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "std": 0.0, "top5_mean": 0.0}
    k_top = max(1, int(np.ceil(0.05 * len(e))))
    top5 = np.sort(e)[-k_top:]
    return {
        "mean": float(np.mean(e)),
        "p95": float(np.percentile(e, 95)),
        "p99": float(np.percentile(e, 99)),
        "max": float(np.max(e)),
        "std": float(np.std(e)),
        "top5_mean": float(np.mean(top5)),
    }


# ---------------------------------------------------------------------------
# Decision Strategies V1, V2, V3 (Section 4)
# ---------------------------------------------------------------------------

def fit_v1_threshold(val_normal_scores: np.ndarray, quantile: float = 0.95) -> float:
    return float(np.quantile(np.asarray(val_normal_scores, dtype=float), quantile))


def fit_v2_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    objective: str = "macro_f1",
) -> float:
    """Select single threshold maximizing macro_f1 (or balanced_accuracy) on labeled val set."""
    s = np.asarray(val_scores, dtype=float)
    y = np.asarray(val_labels, dtype=int)
    uniq = np.unique(s)
    if len(uniq) == 1:
        return float(uniq[0])
    # Midpoints between sorted unique scores
    cands = 0.5 * (uniq[:-1] + uniq[1:])
    best_obj = -1.0
    best_tie = -1.0
    best_cands = []
    for tau in cands:
        pred = (s > tau).astype(int)
        m = classification_metrics(y, pred)
        primary_val = m[objective]
        secondary_val = m["balanced_accuracy"] if objective != "balanced_accuracy" else m["macro_f1"]
        if primary_val > best_obj + 1e-12 or (
            abs(primary_val - best_obj) <= 1e-12 and secondary_val > best_tie + 1e-12
        ):
            best_obj = primary_val
            best_tie = secondary_val
            best_cands = [tau]
        elif abs(primary_val - best_obj) <= 1e-12 and abs(secondary_val - best_tie) <= 1e-12:
            best_cands.append(tau)
    return float(np.median(best_cands))


class BalancedL2LogReg:
    """Deterministic L2-regularized logistic regression with balanced class weights."""

    def __init__(self, C: float = 1.0):
        self.C = float(C)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if fit:
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            self.std_[self.std_ < 1e-8] = 1.0
        return (X - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedL2LogReg":
        Xs = self._standardize(X, fit=True)
        y = np.asarray(y, dtype=float)
        n, d = Xs.shape
        n_pos = max(1.0, float(np.sum(y == 1)))
        n_neg = max(1.0, float(np.sum(y == 0)))
        sample_w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
        lam = 1.0 / max(1e-8, self.C)

        def loss_and_grad(params):
            w = params[:d]
            b = params[d]
            z = Xs @ w + b
            # Numerically stable log-loss
            log_loss = np.logaddexp(0.0, z) - y * z
            loss = np.mean(sample_w * log_loss) + 0.5 * (lam / n) * np.sum(w * w)
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
            diff = sample_w * (p - y) / n
            gw = Xs.T @ diff + (lam / n) * w
            gb = float(np.sum(diff))
            return float(loss), np.r_[gw, gb]

        res = minimize(
            loss_and_grad,
            x0=np.zeros(d + 1, dtype=float),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500},
        )
        self.w_ = res.x[:d]
        self.b_ = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self._standardize(X, fit=False)
        z = Xs @ self.w_ + self.b_
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_v3_meta_model(
    X_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
    n_inner_folds: int = 4,
    objective: str = "macro_f1",
    seed: int = 42,
) -> Tuple[BalancedL2LogReg, float, float]:
    """
    Tune regularization C and probability threshold via inner stratified CV
    on the labeled validation tools, then refit on all validation tools.
    """
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val, dtype=int)
    rng = np.random.default_rng(seed)

    pos_idx = np.where(y_val == 1)[0]
    neg_idx = np.where(y_val == 0)[0]
    k = min(n_inner_folds, len(neg_idx), len(pos_idx))
    k = max(2, k)

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    fold_ids = np.zeros(len(y_val), dtype=int)
    for i, idx in enumerate(pos_idx):
        fold_ids[idx] = i % k
    for i, idx in enumerate(neg_idx):
        fold_ids[idx] = i % k

    best_score = -1.0
    best_C = 1.0
    best_tau = 0.5

    for C in C_grid:
        oof_p = np.zeros(len(y_val), dtype=float)
        for f in range(k):
            tr = fold_ids != f
            va = fold_ids == f
            clf = BalancedL2LogReg(C=C).fit(X_val[tr], y_val[tr])
            oof_p[va] = clf.predict_proba(X_val[va])
        tau = fit_v2_threshold(oof_p, y_val, objective=objective)
        m = classification_metrics(y_val, (oof_p > tau).astype(int))
        # Combine objective + ROC-AUC tie-breaker for stability on small val sets
        score = m[objective] + 0.05 * roc_auc_score_np(y_val, oof_p)
        if score > best_score:
            best_score = score
            best_C = C
            best_tau = tau

    final_clf = BalancedL2LogReg(C=best_C).fit(X_val, y_val)
    return final_clf, float(best_tau), float(best_C)


# ---------------------------------------------------------------------------
# Full 5-fold outer CV evaluator
# ---------------------------------------------------------------------------

def evaluate_outer_5fold(
    splits_path: str,
    meta_csv: str,
    fold_tool_scores: List[Dict[str, float]],
    fold_tool_features: Optional[List[Dict[str, np.ndarray]]] = None,
    v2_objective: str = "balanced_accuracy",
    v3_objective: str = "balanced_accuracy",
) -> Dict:
    """
    Evaluate V1 (p95 & p99), V2 (val-optimized threshold), and optionally V3
    (meta-model) strictly on the locked 5-fold outer CV splits.

    Args:
        splits_path: path to splits/outer_5fold_v1.json
        meta_csv: path to tool_condition_summary.csv
        fold_tool_scores: list of 5 dicts mapping tool_id -> scalar anomaly score s_i
        fold_tool_features: optional list of 5 dicts mapping tool_id -> 1D feature vector v_i
    """
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    meta = pd.read_csv(meta_csv).set_index("tool_id")
    matched_types = set(splits["geometry_matched_types"])
    supp_groups = {k: list(v) for k, v in splits["supplementary"].items()}
    all_supp_ids = []
    for tids in supp_groups.values():
        all_supp_ids.extend(tids)

    variants = ["V1_p95", "V1_p99", "V2"]
    if fold_tool_features is not None:
        variants.append("V3")

    oof_records = {v: [] for v in variants}
    supp_votes = {v: {tid: [] for tid in all_supp_ids} for v in variants}
    supp_scores = {v: {tid: [] for tid in all_supp_ids} for v in variants}
    fold_details = []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        s_map = fold_tool_scores[fidx]

        val_n = fold_obj["val_normal"]
        val_f = fold_obj["val_fractured"]
        val_all = val_n + val_f
        y_val = np.array([0] * len(val_n) + [1] * len(val_f), dtype=int)
        s_val = np.array([s_map[t] for t in val_all], dtype=float)
        s_val_n = np.array([s_map[t] for t in val_n], dtype=float)

        test_all = fold_obj["test_all"]
        y_test = np.array([1 if meta.loc[t, "condition"] == "fractured" else 0 for t in test_all], dtype=int)
        s_test = np.array([s_map[t] for t in test_all], dtype=float)

        tau_v1_95 = fit_v1_threshold(s_val_n, 0.95)
        tau_v1_99 = fit_v1_threshold(s_val_n, 0.99)
        tau_v2 = fit_v2_threshold(s_val, y_val, objective=v2_objective)

        preds = {
            "V1_p95": ((s_test > tau_v1_95).astype(int), s_test),
            "V1_p99": ((s_test > tau_v1_99).astype(int), s_test),
            "V2": ((s_test > tau_v2).astype(int), s_test),
        }
        taus = {"V1_p95": tau_v1_95, "V1_p99": tau_v1_99, "V2": tau_v2}

        if fold_tool_features is not None:
            f_map = fold_tool_features[fidx]
            X_val = np.vstack([f_map[t] for t in val_all])
            X_test = np.vstack([f_map[t] for t in test_all])
            clf, tau_v3, best_C = fit_v3_meta_model(
                X_val, y_val, objective=v3_objective, seed=42 + fidx
            )
            p_test = clf.predict_proba(X_test)
            preds["V3"] = ((p_test > tau_v3).astype(int), p_test)
            taus["V3"] = tau_v3
            taus["V3_C"] = best_C
        else:
            clf, tau_v3 = None, None

        fold_row = {"fold": fidx, "thresholds": taus, "metrics": {}}
        for v in variants:
            yp, sc = preds[v]
            m = classification_metrics(y_test, yp)
            m["roc_auc"] = roc_auc_score_np(y_test, sc)
            m["pr_auc"] = pr_auc_score_np(y_test, sc)
            fold_row["metrics"][v] = m

            for t, yt_i, yp_i, sc_i in zip(test_all, y_test, yp, sc):
                oof_records[v].append({
                    "fold": fidx,
                    "tool_id": t,
                    "type": str(meta.loc[t, "type"]),
                    "condition": str(meta.loc[t, "condition"]),
                    "symmetrical": str(meta.loc[t, "symmetrical"]),
                    "diameter_mm": float(meta.loc[t, "diameter_mm"]),
                    "flute_number": int(meta.loc[t, "flute_number"]),
                    "geometry_matched": str(meta.loc[t, "type"]) in matched_types,
                    "y_true": int(yt_i),
                    "y_pred": int(yp_i),
                    "score": float(sc_i),
                })

            # Supplementary groups (worn, deposit, excluded artifacts, excluded tapers)
            for tid in all_supp_ids:
                if tid not in s_map:
                    continue
                if v == "V3":
                    sc_sup = float(clf.predict_proba(f_map[tid][None, :])[0])
                    vote = int(sc_sup > tau_v3)
                else:
                    sc_sup = float(s_map[tid])
                    vote = int(sc_sup > taus[v])
                supp_votes[v][tid].append(vote)
                supp_scores[v][tid].append(sc_sup)

        fold_details.append(fold_row)

    # Aggregate OOF metrics across all primary tools and geometry-matched tools
    summary = {}
    for v in variants:
        odf = pd.DataFrame(oof_records[v])
        subsets = {
            "all_primary": odf,
            "geometry_matched": odf[odf["geometry_matched"]],
        }
        summary[v] = {}
        for sname, sub in subsets.items():
            yt = sub["y_true"].values
            yp = sub["y_pred"].values
            sc = sub["score"].values
            m = classification_metrics(yt, yp)
            m["roc_auc"] = roc_auc_score_np(yt, sc)
            m["pr_auc"] = pr_auc_score_np(yt, sc)
            m["bootstrap_95ci"] = bootstrap_ci(yt, yp, sc, n_boot=2000, seed=42)
            f_bal = [fd["metrics"][v]["balanced_accuracy"] for fd in fold_details]
            f_mf1 = [fd["metrics"][v]["macro_f1"] for fd in fold_details]
            if sname == "all_primary":
                m["fold_bal_acc_mean"] = float(np.mean(f_bal))
                m["fold_bal_acc_std"] = float(np.std(f_bal))
                m["fold_macro_f1_mean"] = float(np.mean(f_mf1))
                m["fold_macro_f1_std"] = float(np.std(f_mf1))
            summary[v][sname] = m

        # Supplementary summary for every excluded/supplementary cohort
        supp_summary = {}
        for grp_name, tids in supp_groups.items():
            per_tool = {}
            flagged_rates = []
            for tid in tids:
                votes = supp_votes[v][tid]
                if not votes:
                    continue
                rate = float(np.mean(votes))
                flagged_rates.append(rate)
                per_tool[tid] = {
                    "type": str(meta.loc[tid, "type"]),
                    "condition": str(meta.loc[tid, "condition"]),
                    "flagged_folds": int(np.sum(votes)),
                    "total_folds": len(votes),
                    "mean_score": float(np.mean(supp_scores[v][tid])),
                }
            supp_summary[grp_name] = {
                "n_tools": len(per_tool),
                "mean_flagged_rate": float(np.mean(flagged_rates)) if flagged_rates else 0.0,
                "per_tool": per_tool,
            }
        summary[v]["supplementary"] = supp_summary

    return {
        "summary": summary,
        "folds": fold_details,
        "oof_predictions": oof_records,
    }
