"""Unit, proxy-dominance audit, CLI, and exact reproducibility tests for shopcal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shopcal.benchmark import (
    apply_intercept_shift,
    apply_platt_scaling,
    audit_session_csv,
    ece_np,
    fit_intercept_shift,
    fit_platt_scaling,
    run_full_benchmark,
)
from shopcal.cli import main as cli_main
from shopcal.data import csv_path_in, load_shoppers

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "metrics.json"


def _dataset_present() -> bool:
    p = csv_path_in(REPO_ROOT / "data")
    alt = REPO_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
    return p.exists() or alt.exists()


def test_recalibration_cuts_ece_under_prior_shift() -> None:
    rng = np.random.default_rng(10)
    n = 1500
    # Suppose pre-peak model predicts calibrated probs centered ~0.10, while peak true odds are shifted +1.2 logits
    logits = rng.normal(-2.2, 1.0, size=n)
    p_uncal = 1.0 / (1.0 + np.exp(-logits))
    p_true = 1.0 / (1.0 + np.exp(-(logits + 1.2)))
    y = (rng.random(n) < p_true).astype(int)

    p_cal, y_cal = p_uncal[:400], y[:400]
    p_ev, y_ev = p_uncal[400:], y[400:]

    ece_before = ece_np(y_ev, p_ev)
    b = fit_intercept_shift(p_cal, y_cal)
    p_int = apply_intercept_shift(p_ev, b)
    a, sl = fit_platt_scaling(p_cal, y_cal)
    p_plt = apply_platt_scaling(p_ev, a, sl)

    assert ece_before > 0.10
    assert ece_np(y_ev, p_int) < ece_before * 0.4
    assert ece_np(y_ev, p_plt) < ece_before * 0.4


def test_audit_session_csv_flags_proxy_dominance_and_prior_shift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(2)
    n = 600
    y_ref = (rng.random(n) < 0.12).astype(int)
    pv_ref = np.where(y_ref == 1, rng.uniform(5.0, 50.0, size=n), 0.0)
    ref = pd.DataFrame({
        "PageValues": pv_ref,
        "VisitorType": np.where(rng.random(n) < 0.2, "New_Visitor", "Returning_Visitor"),
        "target": y_ref,
        "p_hat": np.full(n, 0.12),
    })

    y_cur = (rng.random(n) < 0.25).astype(int)
    pv_cur = np.where(y_cur == 1, rng.uniform(5.0, 50.0, size=n), 0.0)
    cur = pd.DataFrame({
        "PageValues": pv_cur,
        "VisitorType": np.where(rng.random(n) < 0.2, "New_Visitor", "Returning_Visitor"),
        "target": y_cur,
        "p_hat": np.full(n, 0.12),
    })

    rep = audit_session_csv(ref, cur, target_col="target", pred_col="p_hat")
    assert rep["verdict"] == "AUDIT_ALERT"
    assert "dominant_proxy_feature" in rep["flags"]
    assert "seasonal_prior_shift" in rep["flags"]
    assert "miscalibrated_probabilities" in rep["flags"]

    p_ref = tmp_path / "ref.csv"
    p_cur = tmp_path / "cur.csv"
    ref.to_csv(p_ref, index=False)
    cur.to_csv(p_cur, index=False)
    assert cli_main(["check", str(p_ref), str(p_cur), "--pred-col", "p_hat", "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["dominant_proxies"][0]["feature"] == "PageValues"


@pytest.mark.skipif(not _dataset_present(), reason="UCI Online Shoppers dataset not downloaded")
def test_exact_reproducibility_against_committed_metrics() -> None:
    assert RESULTS_JSON.exists(), "results/metrics.json must be committed"
    committed = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    df = load_shoppers(csv_path_in(REPO_ROOT / "data"))
    assert len(df) == 12_330

    recomputed = run_full_benchmark(df)
    assert recomputed["page_values_dominance"] == committed["page_values_dominance"]
    assert recomputed["visitor_type_cross_shift"] == committed["visitor_type_cross_shift"]
    assert recomputed["random_vs_seasonal"] == committed["random_vs_seasonal"]
    assert recomputed["peak_adaptation"] == committed["peak_adaptation"]

    # Verify recalibration cuts ECE and increases net value on both views
    for view in ("with_page_values", "early_session_no_page_values"):
        ms = {x["id"]: x for x in recomputed["peak_adaptation"][view]["methods"]}
        assert ms["platt_recal_500"]["ece"] < ms["frozen_pre_peak"]["ece"]
        assert ms["platt_recal_500"]["net_value_eur"] > ms["frozen_pre_peak"]["net_value_eur"]
