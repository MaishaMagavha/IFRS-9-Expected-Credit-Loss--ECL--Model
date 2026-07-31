# Model Validation Report

**Generated:** 2026-07-31 16:27:28

---

## 1. Executive Summary

Pipeline executed successfully on dataset 'lending_club'. Total ECL across 1,360 scored accounts is 1,239,756.64.

---

## 2. Model Overview & Methodology

The ECL model follows the IFRS 9 three-stage impairment approach:

- **Stage 1:** 12-month expected credit losses for performing accounts
- **Stage 2:** Lifetime expected credit losses for accounts with significant increase in credit risk (SICR)
- **Stage 3:** Lifetime expected credit losses for defaulted accounts

PD estimation uses logistic regression and XGBoost with probability calibration.
LGD is modelled using beta regression and XGBoost. EAD uses Credit Conversion Factors (CCF)
estimated from historical draw-down behaviour.

A macroeconomic overlay adjusts PD projections under Baseline, Optimistic, and Downturn scenarios
using logit-link regressions on GDP growth, unemployment rate, and interest rate.

---

## 3. Data and Feature Engineering

Model development uses consumer loan performance data with origination vintages.
Features are transformed using Weight of Evidence (WoE) binning, ratio features, and one-hot encoding.
The dataset is split by vintage into training, test, and out-of-time samples; the WoE bins,
ratio caps, and one-hot vocabulary are fitted on the training split alone.

---

## 4. PD Model Performance

- **ROC AUC:** 0.6538
- **Gini Coefficient:** 0.3076
- **KS Statistic:** 0.2479
- **Brier Score:** 0.105777
- **Precision:** 0.0000
- **Recall:** 0.0000
- **F1 Score:** 0.0000

### Confusion Matrix

| | Predicted Non-Default | Predicted Default |
|---|---|---|
| **Actual Non-Default** | 1190 | 0 |
| **Actual Default** | 170 | 0 |


---

## 5. LGD Model Performance

- **Mean Absolute Error (MAE):** 0.1806
- **R²:** 0.0214

![LGD Distribution](figures/lgd_distribution.png)


---

## 6. EAD Model Performance

- **Mean CCF:** 0.0000


---

## 7. ECL Results and Staging

- **Total ECL:** 1,239,756.64
- **Stage 1 (12-month) ECL:** 983,341.34
- **Stage 2 (Lifetime) ECL:** 8,453.11
- **Stage 3 (Default) ECL:** 247,962.18

### Staging Summary

| stage | total_ecl | count | mean_pd | mean_lgd | mean_ead |
|---|---|---|---|---|---|
| 1 | 983,341.3413 | 1185 | 0.1090 | 0.5139 | 15,034.8817 |
| 2 | 8,453.1144 | 5 | 0.1367 | 0.4809 | 11,241.6680 |
| 3 | 247,962.1847 | 170 | 0.1461 | 0.5127 | 9,213.5398 |


---

## 8. Macroeconomic Overlay

### Scenario PD Multipliers

| Segment | Scenario | Multiplier |
|---|---|---|
| default | baseline | 1.0000 |
|  | optimistic | 0.9217 |
|  | downturn | 1.5927 |

### Scenario Weights

- **baseline:** 60%
- **optimistic:** 20%
- **downturn:** 20%


---

## 9. Stability Assessment

### OOT Stability Flags

- ⚠ OOT flag: roc_auc changed from 0.6538 (test) to 0.7069 (OOT), delta=0.0530 > 0.05
- ⚠ OOT flag: ks changed from 0.2479 (test) to 0.3438 (OOT), delta=0.0960 > 0.05
- ⚠ OOT flag: gini changed from 0.3076 (test) to 0.4137 (OOT), delta=0.1061 > 0.05


---

## 10. Assumptions and Limitations

1. **Stationarity Assumption**: The PD model assumes that the relationship
   between risk factors and default remains stable over time. Structural
   breaks in the economy or lending practices may reduce predictive accuracy.

2. **Macro Projection Uncertainty**: Scenario projections rely on
   expert judgment and historical patterns. Actual macroeconomic outcomes
   may diverge significantly from projected paths.

3. **Data Limitations**: Historical data may not capture tail-risk events
   or unprecedented economic conditions (e.g., black-swan events).
   Model performance during crises may differ from backtested results.

4. **Concentration Risk**: Portfolio-level ECL aggregates may mask
   concentration risk in specific segments or geographies.

5. **LGD Model Constraints**: LGD estimates are based on historical
   recovery rates which may not reflect future recovery environments,
   particularly during systemic downturns.

6. **EAD Model Uncertainty**: CCF estimates assume stable draw-down
   behaviour; facility-level limits and utilisation may change rapidly
   under stress.

7. **Staging Judgement**: SICR criteria and PD-multiplier thresholds
   involve management judgement and may require recalibration over time.

8. **Model Risk**: All quantitative models carry inherent model risk.
   Regular monitoring, benchmarking, and independent validation are
   required to ensure ongoing appropriateness.

### Limitations Raised by This Run

9. Days-past-due is unavailable in this dataset, so Stage 3 is assigned from the realised default flag and the 30/90-DPD staging triggers are not exercised.

10. **Stage 2 is structurally sparse.** Every feature here is observed at origination, so the model's current PD is by construction close to its origination-date PD and there is no behavioural deterioration to detect. SICR is tested against each account's grade-average PD, which captures relative-to-peer risk only. A production portfolio would supply post-origination behavioural data (delinquency buckets, utilisation trend, refreshed bureau scores) and Stage 2 would be materially larger.


---

## 11. Model Sign-off Checklist

| # | Check Item | Status | Comment |
|---|---|---|---|
| 1 | Model documentation complete and version-controlled | ☐ | |
| 2 | Data quality checks passed | ☐ | |
| 3 | Feature engineering (WoE, ratios) validated | ☐ | |
| 4 | PD model discrimination meets threshold (AUC ≥ 0.70) | ☐ | |
| 5 | PD model calibration acceptable | ☐ | |
| 6 | LGD model performance meets threshold (MAE ≤ 0.15) | ☐ | |
| 7 | EAD model performance meets threshold | ☐ | |
| 8 | Macro scenario projections reviewed and approved | ☐ | |
| 9 | Staging rules align with IFRS 9 requirements | ☐ | |
| 10 | ECL calculations verified end-to-end | ☐ | |
| 11 | OOT stability assessment completed | ☐ | |
| 12 | Limitations documented | ☐ | |

**Model Owner:** ____________________

**Date:** 2026-07-31

**Approver:** ____________________


---
