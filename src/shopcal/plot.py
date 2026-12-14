"""Generate crisp 2-panel e-commerce calibration & seasonal-shift chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_overview_plot(metrics_path: Path, output_path: Path) -> Path:
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    early_m = {x["id"]: x for x in m["peak_adaptation"]["early_session_no_page_values"]["methods"]}
    full_m = {x["id"]: x for x in m["peak_adaptation"]["with_page_values"]["methods"]}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.7), gridspec_kw={"width_ratios": [1.08, 1.02]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Peak net value (€) & ECE across the 4 adaptation methods ----
    order = [
        ("frozen_pre_peak", "Frozen pre-peak\n(Feb–Oct model)"),
        ("intercept_recal_500", "1-param intercept\nshift (500 Nov rows)"),
        ("platt_recal_500", "2-param Platt\nrecal (500 Nov rows)"),
        ("full_retrain_500", "Full retrain\n(500 Nov rows)"),
    ]
    y = np.arange(len(order))
    h = 0.35

    v_early = [early_m[k]["net_value_eur"] / 1000.0 for k, _ in order]
    v_full = [full_m[k]["net_value_eur"] / 1000.0 for k, _ in order]

    b1 = ax1.barh(y - h / 2, v_full, height=h, color="#0F766E", label="With PageValues (checkout proxy)", zorder=3)
    b2 = ax1.barh(y + h / 2, v_early, height=h, color="#2563EB", label="Early-session (no PageValues)", zorder=3)

    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(v_full) * 1.44)
    ax1.set_xlabel("Peak-season net value on 4,225 sessions (k EUR: €25 buyer, €5 assist)", fontsize=9.2)
    ax1.set_title("A. Peak-season net value & calibration error (ECE)", fontsize=10.9, fontweight="bold", pad=30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.11),
        ncol=2,
        fontsize=8.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )

    for bar, (k, _) in zip(b1, order):
        rec = full_m[k]
        ax1.text(
            bar.get_width() + 0.18,
            bar.get_y() + bar.get_height() / 2,
            f"€{rec['net_value_eur']:,.0f} (ECE {rec['ece']:.3f})",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold",
            color="#0F766E",
        )
    for bar, (k, _) in zip(b2, order):
        rec = early_m[k]
        ax1.text(
            bar.get_width() + 0.18,
            bar.get_y() + bar.get_height() / 2,
            f"€{rec['net_value_eur']:,.0f} (ECE {rec['ece']:.3f})",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold",
            color="#1D4ED8",
        )

    # ---- Panel B: PageValues illusion & Seasonal ROC-AUC / ECE shift ----
    rvs_pv = m["random_vs_seasonal"]["with_page_values"]
    rvs_no = m["random_vs_seasonal"]["early_session_no_page_values"]

    cats = [
        "Random split\n(With PageValues)",
        "Seasonal peak\n(With PageValues)",
        "Random split\n(Early-session)",
        "Seasonal peak\n(Early-session)",
    ]
    rocs = [
        rvs_pv["random_split_test"]["roc_auc"] * 100.0,
        rvs_pv["seasonal_peak_all"]["roc_auc"] * 100.0,
        rvs_no["random_split_test"]["roc_auc"] * 100.0,
        rvs_no["seasonal_peak_all"]["roc_auc"] * 100.0,
    ]
    eces = [
        rvs_pv["random_split_test"]["ece"] * 100.0,
        rvs_pv["seasonal_peak_all"]["ece"] * 100.0,
        rvs_no["random_split_test"]["ece"] * 100.0,
        rvs_no["seasonal_peak_all"]["ece"] * 100.0,
    ]

    x = np.arange(len(cats))
    w = 0.34
    r_bars = ax2.bar(x - w / 2, rocs, width=w, color="#0F766E", label="ROC-AUC (%)", zorder=3)
    e_bars = ax2.bar(x + w / 2, eces, width=w, color="#DC2626", label="Calibration ECE (×100 pp)", zorder=3)

    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Percentage / percentage points", fontsize=9.4)
    ax2.set_title("B. PageValues illusion vs real seasonal calibration gap", fontsize=10.9, fontweight="bold", pad=30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        fontsize=8.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )

    for bar in r_bars:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0F766E")
    for bar in e_bars:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}pp", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#991B1B")

    pv = m["page_values_dominance"]
    vt = m["visitor_type_cross_shift"]
    rv = vt["Returning_Visitor"]
    fig.suptitle(
        "E-commerce conversion calibration under seasonal shift (UCI Online Shoppers, 12,330 real sessions)",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    footer = (
        f"100% real sessions (CC BY 4.0, 0 synthetic rows) · PageValues>0 converts {pv['pv_gt_0_conv_rate']*100:.1f}% vs {pv['pv_eq_0_conv_rate']*100:.2f}% at 0 ({pv['conversion_multiplier']}×)\n"
        f"Cross-variable VisitorType × Season: Returning_Visitor jumped {rv['pre_peak_conv_rate']*100:.1f}% → {rv['peak_conv_rate']*100:.1f}% in Nov–Dec (Pre 12.3% → Peak 20.7%) · Alejandro Montejo de Luna"
    )
    fig.text(
        0.5, 0.014, footer, ha="center", va="bottom", fontsize=8.2, linespacing=1.4,
        color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.088, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path
