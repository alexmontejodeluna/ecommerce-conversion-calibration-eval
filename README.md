# Can a pre-peak e-commerce conversion model survive peak season?

[![tests](https://github.com/alexmontejodeluna/ecommerce-conversion-calibration-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/ecommerce-conversion-calibration-eval/actions/workflows/tests.yml)

E-commerce conversion models often look deceptively strong in offline cross-validation (`0.894` ROC-AUC) and silently misprice promotions or live checkout assistance as soon as November–December peak traffic arrives (`12.3% → 20.7%` conversion rate).

This repository measures **why** on **12,330 real e-commerce user sessions** (UCI Online Shoppers Purchasing Intention, Sakar et al. 2019, CC BY 4.0, **zero synthetic rows**), running 100% locally on CPU in pure NumPy. It isolates two production failure modes—**post-cart proxy dominance (`PageValues`)** and **seasonal prior shift**—and benchmarks four ways to adapt using only **500 early peak-season sessions**: keeping the Feb–Oct model frozen, **1-parameter intercept shift**, **2-parameter Platt recalibration**, and **full feature retraining**.

- **Two feature views:** compares full-session models (19 features including `PageValues`, a checkout-page revenue proxy only populated late in the funnel) against **early-session models** (17 features without `PageValues`, reflecting live mid-session targeting).
- **Cross-variable subgroup audit (`VisitorType × Season`):** tracks calibration error (`ECE`) and subgroup bias (`mean_pred − actual_rate`) separately on `New_Visitor` and `Returning_Visitor` rather than only overall averages.
- **Unit economics & sensitivity:** live checkout-assistance decision (`€25` value on an assisted buyer, `€5` assist cost → break-even threshold `p* = 0.20`), plus sensitivity across `p* ∈ {0.15, 0.20, 0.25}` and paired bootstrap CIs (1,000 resamples).

![Seasonal e-commerce conversion calibration, PageValues proxy dominance, and 500-row adaptation](assets/ecommerce_calibration_overview.png)

## Results

Every number below comes from [`results/metrics.json`](results/metrics.json) (exact reproducibility verified by `pytest`).

### 1. Random split vs Seasonal Peak (`Feb–Oct: 12.3%` → `Nov–Dec: 20.7%`) & `PageValues` proxy dominance

| Evaluation regime | ROC-AUC | PR-AUC | Brier | ECE | Mean pred vs actual |
| --- | ---: | ---: | ---: | ---: | --- |
| Random split (`n=4,730`) · **With `PageValues`** | 0.894 | 0.682 | 0.0774 | 0.0144 | calibrated |
| Seasonal peak (`n=4,725`) · **With `PageValues`** | **0.801** | 0.647 | 0.1170 | **0.0791** | `13.2%` vs `20.7%` |
| Random split (`n=4,730`) · **Early-session (no `PageValues`)** | 0.737 | 0.306 | 0.1192 | 0.0035 | calibrated |
| Seasonal peak (`n=4,725`) · **Early-session (no `PageValues`)** | **0.708** | 0.350 | 0.1542 | **0.0583** | `14.9%` vs `20.7%` |

Across all 12,330 sessions, `PageValues` alone yields `0.863` ROC-AUC: sessions with `PageValues > 0` (`n=2,730`) convert at **`56.3%`**, versus **`3.85%`** when `PageValues = 0` (`n=9,600`, a **`14.6×`** jump).

### 2. Adapting to peak season with 500 early peak sessions (`4,225` peak eval sessions, `20.9%` conversion)

| View & adaptation method | ROC-AUC | Brier | Overall ECE | `New_Visitor` cal gap | `Returning_Visitor` cal gap | Assists (`p* = 0.20`) | Net value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Early-session (no `PageValues`):** | | | | | | | |
| Frozen pre-peak (Feb–Oct) | 0.707 | 0.1559 | 0.0602 | −5.36 pp | −6.05 pp | 1,226 | €4,870 |
| 1-param intercept shift (`500` rows) | 0.707 | 0.1517 | **0.0162** | **+0.58 pp** | −1.96 pp | 2,113 | €5,935 |
| **2-param Platt recal (`500` rows)** | 0.707 | 0.1517 | **0.0162** | **+0.55 pp** | −1.95 pp | 2,113 | **€5,935** |
| Full retrain (`500` rows) | 0.724 | 0.1493 | 0.0240 | **−8.90 pp** | −0.87 pp | 1,821 | €6,020 |
| **With `PageValues` (late funnel):** | | | | | | | |
| Frozen pre-peak (Feb–Oct) | 0.801 | 0.1185 | 0.0811 | −8.23 pp | −7.55 pp | 876 | €9,420 |
| 1-param intercept shift (`500` rows) | 0.801 | 0.1168 | 0.0693 | −1.72 pp | −1.08 pp | 1,009 | €10,480 |
| **2-param Platt recal (`500` rows)** | 0.801 | 0.1118 | **0.0455** | **−1.18 pp** | −1.59 pp | 1,029 | **€10,505** |
| Full retrain (`500` rows) | 0.838 | 0.1106 | 0.0222 | **−10.91 pp** | +0.24 pp | 1,006 | €10,595 |

Paired bootstrap over the 4,225 eval sessions (1,000 resamples):
- **2-param Platt recalibration beats the frozen model** by **+€1,065** in early-session (`95% CI: [+€460, +€1,705]`, `p < 0.001`) and **+€1,085** with `PageValues` (`95% CI: [+€750, +€1,435]`, `p < 0.001`).
- **Full 500-row retraining does NOT significantly beat 2-param Platt** (`+€85`, `p = 0.405` early-session; `+€90`, `p = 0.172` with `PageValues`)—while breaking calibration on `New_Visitor`.

## What I found

**`PageValues` created a false sense of accuracy in random validation.** Because Google Analytics `PageValues` reflects whether a user already visited high-value checkout pages, including it lifted random-split ROC-AUC from `0.737` to `0.894`, yet seasonal peak ROC-AUC still dropped to `0.801` and ECE worsened `5.5×` (`0.0144 → 0.0791`). An early-session pipeline cannot assume `PageValues` is populated at landing time.

**Cross-variable `VisitorType × Season` shift drove the calibration collapse.** In Feb–Oct (`7,605` sessions), `Returning_Visitor` converted at `10.7%` vs `23.3%` for `New_Visitor`. In Nov–Dec (`4,725` sessions), `Returning_Visitor` nearly doubled to **`19.5%`** (`+8.78 pp`) while `New_Visitor` shifted to `26.9%` (`+3.62 pp`), and `Other` visitor sessions jumped from `1` to `84` (`19.0%`). Leaving the Feb–Oct model frozen systematically under-predicted peak buyers by `6–8 pp`, withholding assistance on hundreds of profitable sessions.

**2-parameter Platt recalibration beat full retraining on 500 early peak sessions once subgroups were checked.** Recalibrating just two parameters (`intercept` and `slope`) cut early-session ECE by **73.1%** (`0.0602 → 0.0162`) and captured `+€1,065` net value without losing subgroup calibration (`New_Visitor` gap `+0.55 pp`, `Returning_Visitor` `−1.95 pp`). By contrast, refitting all 17–19 weights on only 500 peak rows (of which only ~80 are `New_Visitor`) silently under-predicted `New_Visitor` conversion by **`−8.90 pp`** (early-session) and **`−10.91 pp`** (with `PageValues`).

## Sensitivity across decision thresholds (`p* ∈ {0.15, 0.20, 0.25}`)

| Threshold (`4,225` peak eval sessions) | Frozen (early) | Platt 500 (early) | Full retrain (early) | Frozen (`PageValues`) | Platt 500 (`PageValues`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `p* = 0.15` (`€3.75` assist) | €8,570 | **€9,148** | €9,168 | €11,040 | **€11,661** |
| `p* = 0.20` (`€5.00` assist) | €4,870 | **€5,935** | €6,020 | €9,420 | **€10,505** |
| `p* = 0.25` (`€6.25` assist) | €1,944 | **€3,388** | €3,913 | €7,844 | **€9,075** |

## Audit your own session CSVs

```bash
pip install -e .
python -m shopcal.cli check pre_peak_sessions.csv peak_sessions.csv --target-col target --pred-col p_hat
```

Exits `0` (`OK`) or `2` (`AUDIT_ALERT`) when it detects a single-feature proxy dominating the label (`ROC-AUC ≥ 0.80` or `≥ 10×` positive-rate ratio), seasonal prior shift (`≥ 3 pp`), or miscalibrated predictions (`ECE ≥ 0.04`), while reporting `VisitorType × target` shifts.

## Reproduce

```bash
pip install -e ".[dev]"
python -m shopcal.cli download   # downloads UCI Online Shoppers (12,330 sessions) and verifies SHA-256
python -m shopcal.cli run        # writes results/metrics.json (<1 second on CPU)
python -m shopcal.cli report
python -m shopcal.cli plot
python -m pytest -q
```

## Limitations

- **Aggregated session records, not clickstream timestamps:** UCI Online Shoppers summarizes each session into one row without exact day-of-month timestamps inside November/December, so the `500`-row peak calibration split is drawn uniformly across `Nov–Dec` (`seed = 7`) rather than strictly from the first 48 hours of Black Friday week.
- **No `Month` one-hot feature:** `Month` is used exclusively to define the `Feb–Oct` vs `Nov–Dec` seasonal split so the model cannot memorize unseen month identifiers during pre-peak training.
- **Illustrative checkout-assist economics:** `€25` buyer value and `€5` assist cost are transparent modelling assumptions; the sensitivity table confirms recalibration improves net value across `p* ∈ {0.15, 0.20, 0.25}`.

## References

- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks*. Neural Computing and Applications, 31, 6893–6908. Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C5F88Q (CC BY 4.0).
- Platt, J. (1999). *Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods*.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure*. Neural Computation.

## Licence

Code: MIT. Real dataset: UCI Online Shoppers Purchasing Intention, CC BY 4.0; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
