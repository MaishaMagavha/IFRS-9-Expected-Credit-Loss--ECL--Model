# Methodology Notes — IFRS 9 Expected Credit Loss Model

## 1. Default Definition and Rationale

### Lending Club

The binary default flag is derived from the `loan_status` column. Loans with status `"Charged Off"` or `"Default"` are mapped to 1 (default); loans with status `"Fully Paid"` are mapped to 0 (non-default). All other statuses (`"Current"`, `"In Grace Period"`, `"Late (16-30 days)"`, `"Late (31-120 days)"`) are set to `NaN` and excluded from supervised training. This exclusion is deliberate: accounts that are current or only mildly delinquent have not yet resolved into a known default/non-default outcome, and including them would introduce label noise.

This mapping aligns with the industry-standard approach of using a 90+ days-past-due or charge-off event as the default definition, consistent with the Basel II foundation IRB definition and IFRS 9's rebuttable presumption that default occurs no later than when an exposure is 90 days past due.

### Home Credit

The Home Credit dataset includes a prebuilt `TARGET` column where 1 indicates that the client experienced payment difficulties (default) and 0 indicates no default. This column is used directly as the default flag. The `TARGET` variable was constructed by Home Credit based on their own internal default definition, which is not fully documented externally. The pipeline treats it as given, with the caveat that the exact definition should be validated against the lender's operational default criteria before the model is used in production.

### Rationale for the chosen definition

A conservative default definition (capturing Charge Off rather than waiting for legal default) ensures that the PD model recognises losses early enough to comply with IFRS 9's requirement that credit losses be recognised before a loan becomes severely impaired. Using too narrow a definition (e.g. only legal bankruptcy) would produce a lower PD but a higher LGD (since only the worst cases are modelled as defaults), and the overall ECL could be biased either way. The chosen definition follows common industry practice and is documented explicitly so that the model's scope and limitation are clear.

---

## 2. WOE Binning Methodology and IV Interpretation

### Weight of Evidence (WOE)

For a continuous variable `X` that is split into `k` bins, the Weight of Evidence for bin `i` is:

```
WOE_i = ln( (% Good_i) / (% Bad_i) )
```

where `% Good_i` is the proportion of non-default observations falling in bin i, and `% Bad_i` is the proportion of default observations falling in bin i. By construction, a positive WOE indicates that the bin contains a higher concentration of non-defaults relative to defaults (lower risk), and a negative WOE indicates higher risk.

### Binning algorithm

The binning algorithm used in this project is:

1. Start with fine-grained quantile bins (up to `max_bins`, default 10).
2. Merge any bin holding less than `min_bin_size` of the population (default 5%) into its neighbour.
3. Infer the feature's WOE trend direction by majority vote over adjacent bins, then merge adjacent pairs that violate it, repeating until the sequence is monotonic.
4. Bin counts are bounded by `min_bins` / `max_bins`, configurable via `config.yaml`.

**On direction.** Monotonicity is enforced in whichever direction the feature actually runs, not in a fixed one. Risk rises with utilisation, DTI and delinquency count, and falls with income and credit age. Assuming a single direction collapses every feature running the other way into one bin, driving its Information Value to zero and silently dropping a genuine predictor from the model. Enforcing the *inferred* direction keeps the regulatory expectation (interpretable, monotonic scorecard bins) without discarding half the feature set.

**Fitting scope.** Bin edges are learned from the training split alone and then applied unchanged to test and out-of-time rows (`build_and_split` in `src/features/build_features.py`). Fitting on the full frame first would fold holdout labels into the bin boundaries and inflate every downstream metric.

### Information Value (IV)

The Information Value for a variable is:

```
IV = sum_i ( (% Good_i - % Bad_i) * WOE_i )
```

IV is interpreted as a measure of a variable's predictive power:

| IV Range | Predictive Power |
|----------|-----------------|
| < 0.02   | Not useful for discrimination |
| 0.02 - 0.10 | Weak |
| 0.10 - 0.30 | Medium |
| 0.30 - 0.50 | Strong |
| > 0.50    | Suspiciously strong — investigate for leakage |

The pipeline flags any variable with IV > 0.5 for manual review, since such variables often indicate label leakage (e.g. a variable that captures whether the loan is already in default) rather than genuine predictive power.

### Why WOE for logistic regression

When WOE-transformed variables are used as inputs to a logistic regression, the model becomes:

```
logit(p) = beta_0 + sum_j (beta_j * WOE_{j,i(j)})
```

The coefficient `beta_j` represents the log-odds contribution of variable `j` when it falls in bin `i(j)`. Because WOE is already a log-odds ratio, the coefficient on a well-calibrated WOE variable should be close to 1.0 if the variable's relationship with default is linear in the log-odds. Deviations from 1.0 indicate that the binning did not fully linearise the relationship.

---

## 3. PD Model Methodology

### Logistic Regression (Baseline)

#### Specification

The baseline PD model is a standard logistic regression:

```
P(default = 1 | X) = 1 / (1 + exp(-(beta_0 + X * beta)))
```

where `X` is the vector of WOE-transformed features. The model is fit using L2-regularised maximum likelihood estimation (scikit-learn's `LogisticRegression` with `penalty="l2"`, `C=0.1`, `solver="lbfgs"`).

#### Regularisation

L2 regularisation is used to shrink coefficients toward zero, reducing variance at the cost of a small increase in bias. The regularisation strength (`C=0.1`) was chosen as a conservative default that prevents any single coefficient from dominating the score. In a production setting, this hyperparameter would be tuned via cross-validation on the training set.

#### Class weights

The `class_weight="balanced"` option is used to automatically adjust the loss function so that errors on the minority class (default) are penalised more heavily, proportional to the inverse of class frequencies. This is preferred over manually adjusting the decision threshold, which would change the model's probability estimates and break the calibration needed for ECL computation.

### XGBoost (Challenger)

#### Specification

The challenger PD model is an XGBoost classifier with the following default hyperparameters:

- `n_estimators`: 200
- `max_depth`: 5
- `learning_rate`: 0.05
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- `reg_alpha` (L1 regularisation): 0.1
- `reg_lambda` (L2 regularisation): 1.0
- `scale_pos_weight`: 1.0 (adjusted based on class imbalance)
- `eval_metric`: AUC
- `early_stopping_rounds`: 20

The model uses early stopping on the test split to prevent overfitting.

#### Hyperparameter tuning with Optuna

When `use_optuna: true` in the configuration, the pipeline performs a Bayesian hyperparameter search over 30 trials (configurable) within the training set only, using 3-fold stratified cross-validation. The search space covers:

- `max_depth`: 3–8
- `learning_rate`: 0.01–0.3 (log-uniform)
- `subsample`: 0.6–1.0
- `colsample_bytree`: 0.6–1.0
- `reg_alpha`: 1e-8–10.0 (log-uniform)
- `reg_lambda`: 1e-8–10.0 (log-uniform)
- `min_child_weight`: 1–10

The OOT holdout is never used during tuning.

### Calibration

Both PD models are post-calibrated using Platt scaling (logistic regression on the raw scores) for the logistic model and isotonic regression for the XGBoost model. Calibration is fit on a held-out calibration set (a subset of the training or test set) and then applied to all predictions.

The calibration step is critical for IFRS 9 compliance because the absolute level of PD (not just its rank order) directly determines the ECL amount. A model with excellent AUC but poor calibration will produce a biased ECL figure.

---

## 4. LGD Model Methodology

### Beta Regression (Baseline)

#### Specification

LGD is a proportion bounded between 0 and 1. The baseline model uses Beta regression (via `statsmodels`), which explicitly models the response as following a Beta distribution:

```
LGD_i ~ Beta(mu_i, phi)
g(mu_i) = X_i * beta
```

where `g()` is the logit link function, `mu_i` is the expected LGD for observation `i`, and `phi` is a precision parameter controlling the variance. The Beta distribution naturally handles heteroscedasticity: the variance is highest near 0.5 and lowest near the boundaries, which matches the empirical pattern in LGD data.

#### Handling boundary values

Pure 0 or 1 values are problematic for Beta regression because the log-likelihood involves `log(y)` and `log(1-y)`. Observations with LGD exactly at 0 or 1 are transformed using:

```
y' = (y * (n - 1) + 0.5) / n
```

where `n` is the sample size (Smithson & Verkuilen, 2006). This shrinks boundary values slightly toward 0.5 while preserving the overall distribution.

### XGBoost (Challenger)

The XGBoost regressor for LGD uses the same hyperparameter structure as the PD model but with `eval_metric="mae"` (mean absolute error) instead of AUC. Predictions from the XGBoost model are clipped to [0, 1] as a post-processing step, since the raw model output is not naturally bounded.

### Evaluation

LGD model performance is assessed using:
- Mean Absolute Error (MAE) — the average absolute difference between predicted and actual LGD.
- Root Mean Squared Error (RMSE) — penalises large errors more heavily.
- R-squared — the proportion of variance explained relative to a constant-mean baseline.

A visual comparison of predicted vs. actual LGD distributions is also produced, since the mean-based metrics do not capture whether the model reproduces the bimodal shape of the empirical LGD distribution.

---

## 5. EAD Methodology

### Term Loans

For amortising term loans (including Lending Club's standard 36- and 60-month instalment loans), the Exposure at Default is modelled as the current outstanding balance:

```
EAD_term = current_outstanding_balance
```

This is the simplest and most defensible assumption for a term product where the borrower cannot draw additional funds: the exposure at a future default date is bounded above by the current outstanding balance (minus any scheduled payments that would have been made before the default date, which the ECL engine handles through discounting).

### Revolving Products

For revolving products (credit cards, lines of credit), the exposure at default includes both the currently drawn balance and any additional drawdown the borrower could make before defaulting. This is modelled using a Credit Conversion Factor (CCF):

```
EAD_revolving = drawn_balance + CCF * (limit - drawn_balance)
```

#### CCF Estimation

The CCF is estimated from historical data as the median or mean of the actual additional drawdown observed at the time of default:

```
CCF = median_i ( (default_drawn_i - initial_drawn_i) / (limit_i - initial_drawn_i) )
```

across all defaulted revolving accounts in the training set, where:
- `default_drawn_i` is the drawn balance at the time of default for account `i`.
- `initial_drawn_i` is the drawn balance at the assessment date.
- `limit_i` is the credit limit.

The CCF is bounded to [0, 1]:

- A CCF of 0 means no additional drawdown (the borrower does not use any remaining capacity before default).
- A CCF of 1 means the borrower draws the full remaining limit before default.

The lookback period for CCF calculation is configurable (default: 12 months).

#### Product type branching

The pipeline distinguishes between term and revolving products based on the `product_type` column, using the configurable lists `revolving_product_types` and `term_product_types` in `config.yaml`. Unknown product types default to the term-loan assumption as the more conservative choice (EAD cannot exceed the current balance for a term product, whereas a revolving product could increase exposure).

---

## 6. Macroeconomic Overlay Methodology

### Rationale

IFRS 9 requires an unbiased, probability-weighted estimate of expected credit losses that incorporates forward-looking information about future economic conditions. A PD model trained purely on historical data implicitly assumes the future will resemble the historical average. The macro overlay adjusts the PD to reflect the expected economic environment over the forecast horizon.

### Logit Regression Framework

For each portfolio segment (by loan grade or risk band), a logistic regression is fit to the historical time series of segment-level default rates:

```
logit(DR_{t,s}) = alpha_s + beta_1 * GDP_growth_t + beta_2 * Unemployment_t + beta_3 * InterestRate_t
```

where:
- `DR_{t,s}` is the observed default rate in period `t` for segment `s`.
- The macro variables are observed (or lagged) values aligned to period `t`.

This regression is estimated using data from a minimum of 12-16 quarters to ensure stable coefficient estimates.

### Scenario Construction

Three macroeconomic scenarios are defined in `config.yaml`:

| Variable | Baseline | Optimistic | Downturn |
|----------|----------|------------|----------|
| GDP Growth | ~2.0% | ~3.0% | -1.0% to -2.0% |
| Unemployment | ~3.9% | ~3.4% | ~5.5% to 7.0% |
| Interest Rate | ~4.4% | ~3.8% | ~5.5% to 6.0% |

Each scenario provides a quarterly path over the forecast horizon (typically 4 quarters for the 12-month ECL, extended to the remaining life for lifetime ECL).

### Scenario Multipliers

For each segment `s`, the scenario-specific PD is:

```
PD_{scenario,s} = inv_logit( logit(PD_base) + (logit(DR_{scenario,s}) - logit(DR_{base,s})) )

where:
DR_{scenario,s} = fitted default rate from the macro regression using scenario projections
DR_{base,s} = fitted default rate from the macro regression using baseline projections
PD_base = the account-level PD from the PD model (Stage 4)
```

This formulation applies the macro effect as an additive shift in the logit space, which preserves the rank ordering of the base PD model while adjusting the absolute level.

### Probability Weighting

The final forward-looking PD is:

```
PD_final = w_baseline * PD_baseline + w_optimistic * PD_optimistic + w_downturn * PD_downturn
```

where the weights (default: 60% baseline, 20% optimistic, 20% downturn) are configurable and must sum to 1.0.

---

## 7. IFRS 9 Staging Methodology

### Stage Assignment Rules

| Stage | Trigger | ECL Horizon |
|-------|---------|-------------|
| 1 | No significant increase in credit risk (SICR) since origination | 12-month ECL |
| 2 | Significant increase in credit risk (SICR), but not credit-impaired | Lifetime ECL |
| 3 | Credit-impaired (objective evidence of default) | Lifetime ECL |

### SICR Detection

SICR is defined as either:
1. **Relative PD deterioration**: Current 12-month PD > origination PD * `sicr_pd_multiplier` (default: 2.0x). This captures accounts where the risk profile has materially worsened, even if still performing.
2. **Days-past-due backstop**: Days past due >= `sicr_dpd_threshold` (default: 30 days). IFRS 9 includes a rebuttable presumption that SICR has occurred when payments are more than 30 days past due.

The first trigger to fire determines the stage assignment. Both thresholds are configurable in `config.yaml`.

### Lifetime PD Extension

For Stage 2 and Stage 3 accounts, the 12-month PD is extended to a lifetime PD using a constant hazard rate assumption:

```
PD_lifetime = 1 - (1 - PD_12m)^(remaining_term_years)
```

This treats the 12-month PD as a constant annual default probability and compounds it over the remaining contractual life. While this is a simplification (default rates typically vary with loan age and economic conditions), it is widely used as a practical approximation and is explicitly documented as a limitation.

### Discounting

Lifetime ECL is computed as the present value of expected cash shortfalls:

```
ECL_lifetime = sum_{t=1}^{T} (PD_t * LGD * EAD_t) / (1 + EIR)^t
```

where:
- `PD_t = (1 - PD_12m)^{t-1} * PD_12m` (marginal default probability in period `t`).
- `EAD_t` is the projected exposure at time `t`, reduced by scheduled amortisation.
- `EIR` is the original effective interest rate of the loan.

For Stage 1 accounts, the 12-month ECL is simply `PD_12m * LGD * EAD` with no discounting (since the period is one year or less).

---

## 8. Assumptions and Limitations

### Model Scope

1. **Proxy portfolio**: The models are built on Lending Club or Home Credit data, which are not equivalent to a regulated bank's loan portfolio. Lending Club is unsecured consumer instalment credit only. Home Credit is point-of-sale and consumer lending in emerging markets. Neither includes mortgages, SME lending, or corporate credit.

2. **LGD proxy**: The LGD model is estimated using available charge-off and recovery information from the public datasets, which is a simplification of a true workout LGD that would include discounted recovery cash flows, collection costs, and collateral realisation expenses.

3. **EAD simplification for term loans**: For term loans, EAD is assumed equal to the current outstanding balance. This ignores the possibility that a borrower may miss payments before default, which would increase the outstanding principal through capitalised interest and fees.

### Modelling Assumptions

4. **Independence of PD, LGD, and EAD**: The ECL formula multiplies independently-estimated components. In reality, PD, LGD, and EAD are positively correlated during economic downturns (more defaults coincide with lower recovery rates and higher drawdowns). This "wrong-way risk" is partially addressed for PD via the macro overlay but is not explicitly modelled for LGD or EAD.

5. **Constant hazard rate for lifetime PD**: The lifetime PD extension assumes a constant annual default probability. Empirical hazard rates for consumer loans typically follow a bathtub shape (higher in early years, lower in middle years, rising again near maturity), so this simplification will over- or under-state lifetime PD depending on the loan's seasoning.

6. **Static credit ratings**: The staging assessment is based on a single point-in-time snapshot. In practice, staging would be reassessed each reporting period, and accounts could move between stages. This project computes ECL for one period; a production system would implement an ongoing monthly or quarterly staging review.

### Data Limitations

7. **Temporal coverage**: The Lending Club dataset covers 2007-2018, which includes the 2008 financial crisis but not the COVID-19 recession. The models' performance under severe stress scenarios not represented in the training data is unknown.

8. **Survivorship bias**: Publicly available credit datasets may undersample loans that were sold, transferred, or modified, which can introduce bias in both the PD and LGD estimates.

9. **Macro scenario specification**: The three macro scenarios are illustrative. In a production implementation, scenarios would be sourced from the bank's central economic forecast function (or an external provider) and would be calibrated to be consistent with the bank's own view of the economic outlook.

### Methodological Simplifications

10. **Three discrete scenarios**: IFRS 9 does not mandate exactly three scenarios. Some institutions use continuous Monte Carlo simulation over a distribution of macro outcomes. The three-scenario approach is a tractable simplification that is common in practice but is not the only compliant approach.

11. **No post-model adjustments**: Real-world ECL processes typically include a governance layer where model outputs can be manually adjusted for risks not captured by the model. This project does not implement such an overlay.

12. **Point estimate vs. distribution**: The ECL engine produces a single point estimate per account. For provisions under IFRS 9, this is sufficient. However, for risk management purposes (economic capital, stress testing), the full distribution of credit losses would be more informative.

---

## 9. Column Contract for `macro_series.csv`

The `data/external/macro_series.csv` file must contain the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | Observation date (quarterly frequency, e.g. "2007-03-31"). Used for merging with vintage-level default rates. |
| `gdp_growth` | float | Annualised real GDP growth rate (%), e.g. 2.1 for 2.1%. |
| `unemployment_rate` | float | Unemployment rate (%), e.g. 3.9 for 3.9%. |
| `interest_rate` | float | Policy or benchmark lending rate (%), e.g. 4.5 for 4.5%. |

Additional macro variables can be added as extra columns. Any column whose name matches a key in `config.yaml` under `macro_scenarios.variables` will be included in the macro regression automatically.

The CSV should have no header issues, no trailing spaces in column names, and no missing values in the period of interest. A minimum of 16 contiguous quarterly observations is recommended for stable regression estimates.

---

## 10. Dataset Schema Mappings

### Lending Club → Internal Schema

| Internal Field | Lending Club Column | Type | Notes |
|----------------|-------------------|------|-------|
| `account_id` | `id` or `loan_id` | int | Unique loan identifier |
| `loan_amount` | `loan_amnt` | float | Original principal |
| `term` | `term` | int | Months (36 or 60) |
| `interest_rate` | `int_rate` | float | Converted from percentage string |
| `grade` | `grade` | str | Risk grade A-G |
| `sub_grade` | `sub_grade` | str | Fine risk grade |
| `employment_length` | `emp_length` | str | Categorised |
| `home_ownership` | `home_ownership` | str | RENT, MORTGAGE, OWN, etc. |
| `annual_income` | `annual_inc` | float | Self-reported |
| `verification_status` | `verification_status` | str | Income verification |
| `issue_date` | `issue_d` | datetime | Origination date |
| `loan_status` | `loan_status` | str | Used for default label |
| `purpose` | `purpose` | str | Loan purpose |
| `dti` | `dti` | float | Debt-to-income ratio |
| `delinquency_2yr` | `delinq_2yrs` | int | Past due events in 2 years |
| `earliest_credit_line` | `earliest_cr_line` | datetime | Oldest credit line |
| `inquiries_last_6m` | `inq_last_6mths` | int | Recent inquiries |
| `open_accounts` | `open_acc` | int | Open credit lines |
| `public_records` | `pub_rec` | int | Public records |
| `revolving_balance` | `revol_bal` | float | Total revolving balance |
| `revolving_utilization` | `revol_util` | float | Revolving line utilization |
| `total_accounts` | `total_acc` | int | Total credit lines |
| `initial_list_status` | `initial_list_status` | str | F (fractional) or W (whole) |
| `outstanding_principal` | `out_prncp` | float | Outstanding principal |
| `total_payment` | `total_pymnt` | float | Total payments received |
| `total_principal_received` | `total_rec_prncp` | float | Principal received |
| `total_interest_received` | `total_rec_int` | float | Interest received |
| `last_payment_date` | `last_pymnt_d` | datetime | Last payment date |
| `collection_recovery_fee` | `collection_recovery_fee` | float | Collection costs |
| `mortgage_accounts` | `mort_acc` | float | Mortgage accounts |
| `public_record_bankruptcies` | `pub_rec_bankruptcies` | float | Bankruptcy filings |

### Home Credit → Internal Schema

| Internal Field | Home Credit Table | Column | Notes |
|----------------|-------------------|--------|-------|
| `account_id` | `application_train` | `SK_ID_CURR` | Unique client ID |
| `target` | `application_train` | `TARGET` | Default flag |
| `loan_amount` | `application_train` | `AMT_CREDIT` | Credit amount |
| `annuity` | `application_train` | `AMT_ANNUITY` | Annuity amount |
| `goods_price` | `application_train` | `AMT_GOODS_PRICE` | Goods price |
| `income_total` | `application_train` | `AMT_INCOME_TOTAL` | Total income |
| `education_type` | `application_train` | `NAME_EDUCATION_TYPE` | Education level |
| `family_status` | `application_train` | `NAME_FAMILY_STATUS` | Marital status |
| `housing_type` | `application_train` | `NAME_HOUSING_TYPE` | Housing status |
| `days_birth` | `application_train` | `DAYS_BIRTH` | Client age (negative) |
| `days_employed` | `application_train` | `DAYS_EMPLOYED` | Employment length (negative) |
| `occupation_type` | `application_train` | `OCCUPATION_TYPE` | Occupation |
| `credit_active` | `bureau` | `CREDIT_ACTIVE` | Credit status |
| `previous_loan_status` | `previous_application` | `NAME_CONTRACT_STATUS` | Status of previous loan |

The mapping for Home Credit is more complex than Lending Club because the dataset spans multiple tables that must be joined during feature engineering in `src/features/build_features.py`. The full set of engineered features (aggregations over bureau, previous applications, instalment history) is documented in the feature engineering module.

---

*Document version: 1.0. Last updated: July 2026.*
