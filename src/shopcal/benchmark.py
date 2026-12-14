"""Pure-NumPy seasonal calibration benchmark, proxy-dominance detector, and peak adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IRLSModel:
    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])
        return 1.0 / (1.0 + np.exp(-np.clip(xs @ self.weights, -30.0, 30.0)))


def make_features(df: pd.DataFrame, include_page_values: bool) -> np.ndarray:
    """Build 19 full-session features (with PageValues) or 17 early-session features (without PageValues)."""
    prod_pages = np.log1p(df["ProductRelated"].to_numpy(float))
    prod_dur = np.log1p(df["ProductRelated_Duration"].to_numpy(float))
    bounce = df["BounceRates"].to_numpy(float)
    exit_r = df["ExitRates"].to_numpy(float)

    cols = [
        np.log1p(df["Administrative"].to_numpy(float)),
        np.log1p(df["Administrative_Duration"].to_numpy(float)),
        np.log1p(df["Informational"].to_numpy(float)),
        np.log1p(df["Informational_Duration"].to_numpy(float)),
        prod_pages,
        prod_dur,
        bounce,
        exit_r,
        exit_r - bounce,
        df["SpecialDay"].to_numpy(float),
        df["Weekend"].astype(float).to_numpy(),
        (df["VisitorType"] == "New_Visitor").astype(float).to_numpy(),
        (df["VisitorType"] == "Returning_Visitor").astype(float).to_numpy(),
        (df["TrafficType"] == 2).astype(float).to_numpy(),
        (df["TrafficType"] == 1).astype(float).to_numpy(),
        (df["TrafficType"] == 3).astype(float).to_numpy(),
        prod_dur / (prod_pages + 0.5),
    ]
    if include_page_values:
        pv = df["PageValues"].to_numpy(float)
        cols.extend([np.log1p(pv), (pv > 0).astype(float)])
    return np.column_stack(cols)


def fit_irls_logreg(x: np.ndarray, y: np.ndarray, l2: float = 5.0, max_iter: int = 30) -> IRLSModel:
    mu = x.mean(axis=0)
    sd = np.where(x.std(axis=0) > 1e-8, x.std(axis=0), 1.0)
    xs = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    w = np.zeros(xs.shape[1], dtype=float)
    reg = np.eye(xs.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(xs @ w, -30.0, 30.0)))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = xs.T @ (p - y) + reg @ w
        hess = (xs.T * wt) @ xs + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return IRLSModel(weights=w, mean=mu, std=sd)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ys = y_true[order]
    n1 = int(ys.sum())
    n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = np.arange(1, len(ys) + 1, dtype=float)
    _, idx, counts = np.unique(y_score[order], return_index=True, return_counts=True)
    for st, cnt in zip(idx, counts):
        if cnt > 1:
            ranks[st : st + cnt] = ranks[st : st + cnt].mean()
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    ys = y_true[order]
    n1 = int(ys.sum())
    if n1 == 0:
        return 0.0
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1, dtype=float)
    return float((prec * ys).sum() / n1)


def brier_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def ece_np(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_prob[mask]) - np.mean(y_true[mask])))
    return float(ece)


def fit_intercept_shift(p_cal: np.ndarray, y_cal: np.ndarray, max_iter: int = 25) -> float:
    """1-parameter log-odds prior-shift intercept adjustment."""
    p_c = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_c / (1.0 - p_c))
    b = 0.0
    for _ in range(max_iter):
        q = 1.0 / (1.0 + np.exp(-np.clip(logits + b, -30.0, 30.0)))
        denom = max(float(np.sum(q * (1.0 - q))), 1e-6)
        step = float(np.sum(q - y_cal)) / denom
        b -= step
        if abs(step) < 1e-6:
            break
    return float(b)


def apply_intercept_shift(p: np.ndarray, b: float) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_c / (1.0 - p_c))
    return 1.0 / (1.0 + np.exp(-np.clip(logits + b, -30.0, 30.0)))


def fit_platt_scaling(p_cal: np.ndarray, y_cal: np.ndarray, max_iter: int = 30) -> tuple[float, float]:
    """2-parameter Platt recalibration (intercept, slope) on log-odds."""
    p_c = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_c / (1.0 - p_c))
    x = np.column_stack([np.ones(len(logits)), logits])
    w = np.array([0.0, 1.0], dtype=float)
    reg = np.diag([0.0, 1e-3])
    for _ in range(max_iter):
        q = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30.0, 30.0)))
        wt = np.maximum(q * (1.0 - q), 1e-6)
        grad = x.T @ (q - y_cal) + reg @ w
        hess = (x.T * wt) @ x + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return float(w[0]), float(w[1])


def apply_platt_scaling(p: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_c / (1.0 - p_c))
    return 1.0 / (1.0 + np.exp(-np.clip(intercept + slope * logits, -30.0, 30.0)))


def assist_value_per_row(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    buyer_value_eur: float = 25.0,
    assist_cost_eur: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Per-session net value under live checkout assistance (p* = assist_cost / buyer_value)."""
    p_star = assist_cost_eur / buyer_value_eur
    acted = y_prob >= p_star
    per_row = np.where(acted, np.where(y_true == 1, buyer_value_eur - assist_cost_eur, -assist_cost_eur), 0.0)
    return per_row, p_star


def _paired_bootstrap_delta(
    val_a: np.ndarray,
    val_b: np.ndarray,
    brier_a: np.ndarray,
    brier_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dv = val_a - val_b
    db = brier_a - brier_b
    n = len(dv)
    boot_v = np.empty(n_resamples, dtype=float)
    boot_b = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_v[i] = float(dv[idx].sum())
        boot_b[i] = float(db[idx].mean())
    return {
        "net_value_delta_eur": round(float(dv.sum()), 2),
        "net_value_ci95_eur": [round(float(np.quantile(boot_v, 0.025)), 2), round(float(np.quantile(boot_v, 0.975)), 2)],
        "p_value_a_beats_b_value": round(float(np.mean(boot_v <= 0.0)), 4),
        "brier_delta": round(float(db.mean()), 5),
        "brier_ci95": [round(float(np.quantile(boot_b, 0.025)), 5), round(float(np.quantile(boot_b, 0.975)), 5)],
        "n_resamples": n_resamples,
    }


def _evaluate_predictions(
    method_id: str,
    label: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    visitor_types: np.ndarray,
) -> dict[str, Any]:
    row_val, p_star = assist_value_per_row(y_true, y_prob)
    acted = y_prob >= p_star
    hits = int(np.sum(acted & (y_true == 1)))
    n_acts = int(np.sum(acted))

    subgroups: dict[str, dict[str, Any]] = {}
    for vt in ("New_Visitor", "Returning_Visitor"):
        mask = visitor_types == vt
        if np.any(mask):
            yt = y_true[mask]
            pt = y_prob[mask]
            subgroups[vt] = {
                "n": int(np.sum(mask)),
                "actual_rate": round(float(yt.mean()), 4),
                "mean_pred": round(float(pt.mean()), 4),
                "calibration_gap": round(float(pt.mean() - yt.mean()), 4),
                "ece": round(ece_np(yt, pt), 4),
            }

    return {
        "id": method_id,
        "label": label,
        "roc_auc": round(roc_auc_np(y_true, y_prob), 4),
        "pr_auc": round(pr_auc_np(y_true, y_prob), 4),
        "brier": round(brier_np(y_true, y_prob), 4),
        "ece": round(ece_np(y_true, y_prob), 4),
        "mean_pred_prob": round(float(y_prob.mean()), 4),
        "actual_conv_rate": round(float(y_true.mean()), 4),
        "assists_triggered": n_acts,
        "assist_precision": round(hits / n_acts, 4) if n_acts > 0 else 0.0,
        "net_value_eur": round(float(row_val.sum()), 2),
        "subgroups": subgroups,
    }


def audit_session_csv(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    target_col: str = "target",
    pred_col: str | None = None,
) -> dict[str, Any]:
    """Audit single-feature proxy dominance, cross-variable VisitorType shift, and calibration ECE."""
    if target_col not in ref_df.columns and "Revenue" in ref_df.columns:
        ref_df = ref_df.copy()
        ref_df[target_col] = ref_df["Revenue"].astype(int)
    if target_col not in cur_df.columns and "Revenue" in cur_df.columns:
        cur_df = cur_df.copy()
        cur_df[target_col] = cur_df["Revenue"].astype(int)

    y_ref = ref_df[target_col].to_numpy(int)
    y_cur = cur_df[target_col].to_numpy(int)

    dominant_proxies: list[dict[str, Any]] = []
    for col in ref_df.columns:
        if col in (target_col, pred_col, "Revenue") or not pd.api.types.is_numeric_dtype(ref_df[col]):
            continue
        vals = pd.to_numeric(ref_df[col], errors="coerce").fillna(0.0).to_numpy(float)
        auc = roc_auc_np(y_ref, vals)
        auc_sym = max(auc, 1.0 - auc)
        pos_mask = vals > 0
        ratio = None
        if pos_mask.any() and (~pos_mask).any():
            r_pos = float(y_ref[pos_mask].mean())
            r_zero = float(y_ref[~pos_mask].mean())
            if r_zero > 0:
                ratio = round(r_pos / r_zero, 2)
        if auc_sym >= 0.80 or (ratio is not None and ratio >= 10.0):
            dominant_proxies.append({
                "feature": col,
                "single_feature_roc_auc": round(auc_sym, 4),
                "positive_vs_zero_rate_ratio": ratio,
            })

    visitor_shift: dict[str, dict[str, Any]] = {}
    if "VisitorType" in ref_df.columns and "VisitorType" in cur_df.columns:
        cats = sorted(set(ref_df["VisitorType"].astype(str).unique()) | set(cur_df["VisitorType"].astype(str).unique()))
        for vt in cats:
            rm = ref_df["VisitorType"].astype(str).to_numpy() == vt
            cm = cur_df["VisitorType"].astype(str).to_numpy() == vt
            r_rate = round(float(y_ref[rm].mean()), 4) if rm.any() else None
            c_rate = round(float(y_cur[cm].mean()), 4) if cm.any() else None
            visitor_shift[vt] = {
                "ref_count": int(rm.sum()),
                "cur_count": int(cm.sum()),
                "ref_conv_rate": r_rate,
                "cur_conv_rate": c_rate,
                "rate_delta": round(c_rate - r_rate, 4) if (r_rate is not None and c_rate is not None) else None,
            }

    cal_summary: dict[str, Any] = {
        "ref_positive_rate": round(float(y_ref.mean()), 4),
        "cur_positive_rate": round(float(y_cur.mean()), 4),
        "prior_shift_pp": round(float((y_cur.mean() - y_ref.mean()) * 100.0), 2),
    }
    if pred_col and pred_col in cur_df.columns:
        p_cur = pd.to_numeric(cur_df[pred_col], errors="coerce").to_numpy(float)
        cal_summary["cur_mean_pred"] = round(float(p_cur.mean()), 4)
        cal_summary["cur_calibration_gap"] = round(float(p_cur.mean() - y_cur.mean()), 4)
        cal_summary["cur_ece"] = round(ece_np(y_cur, p_cur), 4)
        cal_summary["cur_brier"] = round(brier_np(y_cur, p_cur), 4)

    flags: list[str] = []
    if dominant_proxies:
        flags.append("dominant_proxy_feature")
    if abs(cal_summary["prior_shift_pp"]) >= 3.0:
        flags.append("seasonal_prior_shift")
    if cal_summary.get("cur_ece", 0.0) >= 0.04:
        flags.append("miscalibrated_probabilities")

    return {
        "rows": {"reference": int(len(ref_df)), "current": int(len(cur_df))},
        "verdict": "AUDIT_ALERT" if flags else "OK",
        "flags": flags,
        "dominant_proxies": dominant_proxies,
        "visitor_type_cross_shift": visitor_shift,
        "calibration": cal_summary,
    }


def run_full_benchmark(df: pd.DataFrame) -> dict[str, Any]:
    """Run all 3 experiments (PageValues dominance, VisitorType x Month shift, and 500-row peak recalibration)."""
    y_all = df["target"].to_numpy(int)

    # Experiment A setup: Random 7,600 / 4,730 split vs Seasonal Pre-peak (Feb-Oct) -> Peak (Nov-Dec)
    perm_rand = np.random.default_rng(0).permutation(len(df))
    r_tr = df.iloc[perm_rand[:7600]].reset_index(drop=True)
    r_te = df.iloc[perm_rand[7600:]].reset_index(drop=True)

    pre = df[~df["Month"].isin(["Nov", "Dec"])].reset_index(drop=True)
    peak = df[df["Month"].isin(["Nov", "Dec"])].reset_index(drop=True)

    pv_pos_mask = df["PageValues"].to_numpy(float) > 0
    pv_dominance = {
        "pv_gt_0_count": int(pv_pos_mask.sum()),
        "pv_gt_0_conv_rate": round(float(y_all[pv_pos_mask].mean()), 4),
        "pv_eq_0_count": int((~pv_pos_mask).sum()),
        "pv_eq_0_conv_rate": round(float(y_all[~pv_pos_mask].mean()), 4),
        "conversion_multiplier": round(float(y_all[pv_pos_mask].mean() / y_all[~pv_pos_mask].mean()), 2),
        "single_feature_roc_auc": round(roc_auc_np(y_all, df["PageValues"].to_numpy(float)), 4),
    }

    # Experiment B: VisitorType x Season cross-variable subgroup shift
    visitor_cross_shift = {}
    for vt in ("New_Visitor", "Returning_Visitor", "Other"):
        pm = pre["VisitorType"].to_numpy() == vt
        km = peak["VisitorType"].to_numpy() == vt
        pre_rate = round(float(pre.loc[pm, "target"].mean()), 4) if pm.any() else 0.0
        peak_rate = round(float(peak.loc[km, "target"].mean()), 4) if km.any() else 0.0
        visitor_cross_shift[vt] = {
            "pre_peak_count": int(pm.sum()),
            "pre_peak_conv_rate": pre_rate,
            "peak_count": int(km.sum()),
            "peak_conv_rate": peak_rate,
            "abs_rate_change_pp": round((peak_rate - pre_rate) * 100.0, 2),
        }

    # Experiment C: Peak adaptation on 4,225 eval sessions after 500 early peak calibration sessions (seed 7)
    peak_perm = np.random.default_rng(7).permutation(len(peak))
    cal_df = peak.iloc[peak_perm[:500]].reset_index(drop=True)
    eval_df = peak.iloc[peak_perm[500:]].reset_index(drop=True)
    y_cal = cal_df["target"].to_numpy(int)
    y_eval = eval_df["target"].to_numpy(int)
    vt_eval = eval_df["VisitorType"].to_numpy()

    random_vs_seasonal: dict[str, Any] = {}
    peak_adaptation: dict[str, Any] = {}
    paired_bootstrap: dict[str, Any] = {}
    threshold_sensitivity: dict[str, Any] = {}

    for inc_pv, view_key in ((True, "with_page_values"), (False, "early_session_no_page_values")):
        # Random split baseline
        mr = fit_irls_logreg(make_features(r_tr, inc_pv), r_tr["target"].to_numpy(int), l2=5.0)
        pr_te = mr.predict_proba(make_features(r_te, inc_pv))
        yr_te = r_te["target"].to_numpy(int)

        # Seasonal pre-peak -> full peak
        ms = fit_irls_logreg(make_features(pre, inc_pv), pre["target"].to_numpy(int), l2=5.0)
        ps_full = ms.predict_proba(make_features(peak, inc_pv))
        ys_full = peak["target"].to_numpy(int)

        random_vs_seasonal[view_key] = {
            "random_split_test": {
                "n": int(len(yr_te)),
                "roc_auc": round(roc_auc_np(yr_te, pr_te), 4),
                "pr_auc": round(pr_auc_np(yr_te, pr_te), 4),
                "brier": round(brier_np(yr_te, pr_te), 4),
                "ece": round(ece_np(yr_te, pr_te), 4),
            },
            "seasonal_peak_all": {
                "n": int(len(ys_full)),
                "roc_auc": round(roc_auc_np(ys_full, ps_full), 4),
                "pr_auc": round(pr_auc_np(ys_full, ps_full), 4),
                "brier": round(brier_np(ys_full, ps_full), 4),
                "ece": round(ece_np(ys_full, ps_full), 4),
                "mean_pred_prob": round(float(ps_full.mean()), 4),
                "actual_conv_rate": round(float(ys_full.mean()), 4),
            },
        }

        # Peak adaptation on 4,225 eval sessions
        p_cal_500 = ms.predict_proba(make_features(cal_df, inc_pv))
        p_frozen = ms.predict_proba(make_features(eval_df, inc_pv))

        b_shift = fit_intercept_shift(p_cal_500, y_cal)
        p_intercept = apply_intercept_shift(p_frozen, b_shift)

        platt_a, platt_b = fit_platt_scaling(p_cal_500, y_cal)
        p_platt = apply_platt_scaling(p_frozen, platt_a, platt_b)

        m_500 = fit_irls_logreg(make_features(cal_df, inc_pv), y_cal, l2=5.0)
        p_retrain = m_500.predict_proba(make_features(eval_df, inc_pv))

        methods = [
            ("frozen_pre_peak", "Frozen pre-peak (uncalibrated)", p_frozen),
            ("intercept_recal_500", f"1-param intercept shift (b={b_shift:+.3f})", p_intercept),
            ("platt_recal_500", f"2-param Platt recalibration (500 rows)", p_platt),
            ("full_retrain_500", "Full retrain on 500 peak rows", p_retrain),
        ]
        peak_adaptation[view_key] = {
            "intercept_shift_b": round(b_shift, 4),
            "platt_params": {"intercept": round(platt_a, 4), "slope": round(platt_b, 4)},
            "methods": [_evaluate_predictions(mid, lbl, y_eval, pp, vt_eval) for mid, lbl, pp in methods],
        }

        val_f, _ = assist_value_per_row(y_eval, p_frozen)
        val_p, _ = assist_value_per_row(y_eval, p_platt)
        val_r, _ = assist_value_per_row(y_eval, p_retrain)
        paired_bootstrap[view_key] = {
            "platt_vs_frozen": _paired_bootstrap_delta(
                val_p, val_f, (p_platt - y_eval) ** 2, (p_frozen - y_eval) ** 2, seed=0
            ),
            "retrain_500_vs_platt": _paired_bootstrap_delta(
                val_r, val_p, (p_retrain - y_eval) ** 2, (p_platt - y_eval) ** 2, seed=1
            ),
        }

        sens_rows = []
        for cost_eur, lbl in ((3.75, "p_star_015"), (5.0, "p_star_020"), (6.25, "p_star_025")):
            row_s: dict[str, Any] = {"threshold_label": lbl, "assist_cost_eur": cost_eur, "p_star": round(cost_eur / 25.0, 2)}
            for mid, _, pp in methods:
                rv, _ = assist_value_per_row(y_eval, pp, buyer_value_eur=25.0, assist_cost_eur=cost_eur)
                row_s[mid] = round(float(rv.sum()), 2)
            sens_rows.append(row_s)
        threshold_sensitivity[view_key] = sens_rows

    return {
        "dataset": {
            "name": "UCI Online Shoppers Purchasing Intention",
            "doi": "10.24432/C5F88Q",
            "licence": "CC BY 4.0",
            "provenance": "100% real e-commerce user sessions (zero synthetic rows)",
            "total_rows": int(len(df)),
            "overall_conv_rate": round(float(y_all.mean()), 4),
            "pre_peak_rows": int(len(pre)),
            "pre_peak_conv_rate": round(float(pre["target"].mean()), 4),
            "peak_rows": int(len(peak)),
            "peak_conv_rate": round(float(peak["target"].mean()), 4),
            "peak_cal_rows": int(len(cal_df)),
            "peak_eval_rows": int(len(eval_df)),
            "unit_economics": {"buyer_value_eur": 25.0, "assist_cost_eur": 5.0, "p_star": 0.20},
        },
        "page_values_dominance": pv_dominance,
        "visitor_type_cross_shift": visitor_cross_shift,
        "random_vs_seasonal": random_vs_seasonal,
        "peak_adaptation": peak_adaptation,
        "paired_bootstrap": paired_bootstrap,
        "threshold_sensitivity": threshold_sensitivity,
    }
