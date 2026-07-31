# IFRS 9 Expected Credit Loss (ECL) Model

An end-to-end, production-style implementation of an IFRS 9 impairment framework. The project estimates Expected Credit Loss using the standard formulation:

```
ECL = PD x LGD x EAD
```

where PD is Probability of Default, LGD is Loss Given Default, and EAD is Exposure at Default. The repository covers the full lifecycle of a credit risk model: data ingestion, preprocessing, feature engineering, PD/LGD/EAD modelling, a forward-looking macroeconomic overlay, ECL computation across IFRS 9 stages, model evaluation, and a written validation report.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![Domain](https://img.shields.io/badge/domain-credit%20risk%20%2F%20IFRS%209-informational)

This README is written to be self-contained. It is intended for developers setting the project up for the first time, quantitative analysts reviewing the modelling approach, and reviewers or hiring managers assessing the engineering quality of the work.

---

## Table of Contents

1. [Overview](#overview)
2. [The Business Problem](#the-business-problem)
3. [Key Features](#key-features)
4. [System Architecture](#system-architecture)
5. [Repository Structure](#repository-structure)
6. [Installation Guide](#installation-guide)
7. [Getting the Data](#getting-the-data)
8. [Quick Start](#quick-start)
9. [Detailed Walkthrough](#detailed-walkthrough)
   - [Stage 1: Data Ingestion](#stage-1-data-ingestion)
   - [Stage 2: Data Cleaning and Preprocessing](#stage-2-data-cleaning-and-preprocessing)
   - [Stage 3: Feature Engineering](#stage-3-feature-engineering)
   - [Stage 4: PD Modelling](#stage-4-pd-modelling)
   - [Stage 5: LGD Modelling](#stage-5-lgd-modelling)
   - [Stage 6: EAD Modelling](#stage-6-ead-modelling)
   - [Stage 7: Macroeconomic Overlay](#stage-7-macroeconomic-overlay)
   - [Stage 8: ECL Calculation Engine](#stage-8-ecl-calculation-engine)
   - [Stage 9: Evaluation, Validation and Reporting](#stage-9-evaluation-validation-and-reporting)
10. [Python Package Reference](#python-package-reference)
11. [Modelling Methodology](#modelling-methodology)
12. [How PD, LGD and EAD Combine into ECL](#how-pd-lgd-and-ead-combine-into-ecl)
13. [The Macroeconomic Overlay in Depth](#the-macroeconomic-overlay-in-depth)
14. [Model Evaluation and Validation Metrics](#model-evaluation-and-validation-metrics)
15. [Assumptions and Limitations](#assumptions-and-limitations)
16. [Troubleshooting](#troubleshooting)
17. [Extending This Project](#extending-this-project)
18. [Coding Standards and Contribution Guidelines](#coding-standards-and-contribution-guidelines)
19. [Roadmap](#roadmap)
20. [References](#references)
21. [License](#license)

---

## Overview

### What is IFRS 9

IFRS 9 Financial Instruments is the international accounting standard that governs how banks and other lenders classify, measure, and provide for financial assets. It replaced the older incurred-loss standard, IAS 39, after the 2008 financial crisis exposed a critical weakness in that model: losses were only recognised once a default had already happened, which meant loan loss provisions were consistently "too little, too late."

IFRS 9 fixes this by requiring an Expected Credit Loss (ECL) approach. Instead of waiting for a default event, a lender must estimate, at every reporting date, how much credit loss it expects to incur over some future horizon, and hold a provision against that expected loss today. This is a forward-looking, probability-weighted estimate rather than a backward-looking record of losses that have already occurred.

### Why ECL Modelling Matters

For a bank, the ECL provision directly affects:

- **The income statement**, through the impairment charge booked each period.
- **The balance sheet**, through the loan loss allowance netted against gross carrying value.
- **Regulatory capital**, since provisioning levels interact with capital adequacy calculations under the Basel framework.
- **Dividend and capital planning**, since higher expected losses reduce distributable earnings.

Because the provision is driven by a model rather than an observed fact, the model itself becomes a first-class financial artefact. It must be built, documented, and validated to the same standard as any other input that flows into audited financial statements. This is why banks maintain dedicated model development, model validation, and model risk management functions purely for PD, LGD, and EAD models.

### What This Project Aims to Achieve

This repository builds a complete, reproducible IFRS 9 ECL pipeline on public credit data (the Lending Club and/or Home Credit Default Risk datasets), demonstrating the same modelling components a bank's model development team would build in practice:

- A **PD model** that estimates the likelihood a borrower defaults.
- An **LGD model** that estimates the proportion of exposure lost if default occurs.
- An **EAD model** that estimates the exposure amount at the point of default.
- A **macroeconomic overlay** that adjusts PD estimates for forward-looking economic scenarios, as IFRS 9 requires.
- An **ECL engine** that combines PD, LGD, and EAD into a staged, standard-compliant expected loss figure.
- A **validation layer** that evaluates discrimination, calibration, and stability, and documents the result in a written report.

The project is not a regulatory submission and does not claim Basel IRB compliance. It is a demonstration of the modelling mechanics, engineering discipline, and documentation standard expected of a credit risk / quantitative analytics engineer.

---

## The Business Problem

Before touching any code, it helps to understand why banks build these models and how the outputs get used.

### Why banks build ECL models

A bank holds thousands to millions of loans on its books at any point in time. Some fraction of those loans will eventually default. IFRS 9 requires the bank to recognise the expected cost of those future defaults now, as a provision, rather than only recognising losses when they materialise. To do that at scale, a bank cannot manually assess each loan. It builds statistical models that:

1. Score every account for its probability of default (PD).
2. Estimate how much would be lost if that default happens, net of recoveries and collateral (LGD).
3. Estimate how much exposure would be outstanding at the moment of default, particularly important for revolving products like credit cards where the drawn balance can increase before default (EAD).

### How the models are used

Once built, PD, LGD, and EAD models are not one-off analyses. They are embedded into a recurring, often monthly or quarterly, production process:

- Every account in the portfolio is scored.
- Accounts are allocated to an IFRS 9 stage (Stage 1, 2, or 3) based on whether their credit risk has increased significantly since origination.
- A 12-month or lifetime ECL is computed per account depending on stage.
- Account-level ECL figures are aggregated to the portfolio and reported to Finance, Risk, and external auditors.
- The models are periodically back-tested against realised defaults and losses, and recalibrated when performance drifts.

### Why forward-looking macroeconomic scenarios are required

A model trained purely on historical default rates implicitly assumes the future will look like the past. IFRS 9 explicitly rejects this assumption. Paragraph-level requirements in the standard call for an unbiased, probability-weighted estimate that considers multiple future economic outcomes, not just the most likely one.

In practice, this means a bank cannot simply apply a single "through-the-cycle" PD. It must:

- Build or source macroeconomic scenarios (typically a Baseline, an Optimistic/Upside, and a Downturn/Adverse case).
- Translate each scenario into an adjustment on PD (and sometimes LGD), usually through a regression linking historical default rates to macro variables such as GDP growth, unemployment, and interest rates.
- Weight the scenario-conditional ECL estimates by the probability assigned to each scenario, and sum them into a single, probability-weighted ECL.

This project implements a simplified but methodologically faithful version of that overlay, described in detail in the [Macroeconomic Overlay](#the-macroeconomic-overlay-in-depth) section.

---

## Key Features

- **Full ECL pipeline**: ingestion, cleaning, feature engineering, PD/LGD/EAD modelling, macro overlay, ECL computation, evaluation, and reporting, all in one reproducible codebase.
- **Two candidate model families per component**: an interpretable baseline (Logistic Regression / statistical regression) and a gradient-boosted challenger (XGBoost), so the trade-off between interpretability and predictive power is visible and quantified.
- **IFRS 9 staging logic**: Stage 1 (12-month ECL), Stage 2 (lifetime ECL, significant increase in credit risk), and Stage 3 (lifetime ECL, credit-impaired), with configurable staging rules (days-past-due backstop, relative PD deterioration threshold).
- **Three-scenario macroeconomic overlay**: Baseline, Optimistic, and Downturn scenarios, each with its own PD adjustment, combined into a single probability-weighted ECL.
- **Model interpretability**: SHAP-based feature attribution and Weight-of-Evidence (WOE) / Information Value (IV) analysis for the interpretable baseline models.
- **Class-imbalance handling**: default events are rare, so the pipeline includes resampling (SMOTE) and class-weighting options, with a discussion of when each is appropriate.
- **Rigorous evaluation suite**: ROC AUC, KS statistic, Gini coefficient, Precision/Recall/F1, confusion matrices, calibration curves, Brier score, and Population Stability Index (PSI) for ongoing monitoring.
- **Config-driven pipeline**: dataset choice, model hyperparameters, staging thresholds, and macro scenario weights are all controlled from a single YAML config file, not hardcoded.
- **Written model validation report**: a structured markdown report summarising methodology, performance, limitations, and sign-off checklist, in the style a bank's independent model validation team would expect.
- **Test coverage**: unit tests for preprocessing, each model component, and the ECL engine, runnable with `pytest`.
- **Reproducibility**: fixed random seeds, pinned dependency versions, and a documented environment setup for Windows, macOS, and Linux.

---

## System Architecture

### End-to-End Workflow

```mermaid
flowchart TD
    A["Raw Data: Lending Club / Home Credit"] --> B["Data Ingestion"]
    B --> C["Data Cleaning and Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["PD Model Training"]
    D --> F["LGD Model Training"]
    D --> G["EAD Model Training"]
    E --> H["Macroeconomic Overlay"]
    H --> I["ECL Engine: PD x LGD x EAD"]
    F --> I
    G --> I
    I --> J["IFRS 9 Staging: Stage 1 / 2 / 3"]
    J --> K["Model Evaluation and Validation"]
    K --> L["Reporting and Visualization"]
    L --> M["Model Validation Report"]
```

### Data Flow

```mermaid
flowchart LR
    subgraph Sources["Data Sources"]
        S1["Lending Club CSV"]
        S2["Home Credit CSV"]
        S3["Macroeconomic Series"]
    end
    S1 --> RAW[("data/raw")]
    S2 --> RAW
    S3 --> RAW
    RAW --> CLEAN["Cleaning: nulls, dtypes, outliers"]
    CLEAN --> INTERIM[("data/interim")]
    INTERIM --> FEAT["Feature Engineering: WOE, ratios, dummies"]
    FEAT --> PROCESSED[("data/processed")]
    PROCESSED --> SPLIT["Time-based Train / Test / Out-of-Time Split"]
    SPLIT --> TRAIN[("Training Set")]
    SPLIT --> TEST[("Test Set")]
    SPLIT --> OOT[("Out-of-Time Set")]
```

### Model Architecture

```mermaid
flowchart TD
    subgraph PD_Module["PD Module"]
        PD1["Logistic Regression Baseline"]
        PD2["XGBoost Challenger"]
        PD3["Probability Calibration: Platt / Isotonic"]
        PD1 --> PD3
        PD2 --> PD3
    end
    subgraph LGD_Module["LGD Module"]
        LGD1["Beta Regression Baseline"]
        LGD2["XGBoost Regressor Challenger"]
    end
    subgraph EAD_Module["EAD Module"]
        EAD1["Credit Conversion Factor Model"]
    end
    PD3 --> MACRO["Macroeconomic Overlay: Baseline / Optimistic / Downturn"]
    MACRO --> ECL["ECL Engine"]
    LGD1 --> ECL
    LGD2 --> ECL
    EAD1 --> ECL
    ECL --> STAGE{"IFRS 9 Staging"}
    STAGE -->|"Stage 1: no SICR"| S1["12-Month ECL"]
    STAGE -->|"Stage 2: SICR"| S2["Lifetime ECL"]
    STAGE -->|"Stage 3: credit-impaired"| S3["Lifetime ECL, Credit-Impaired"]
```

### Repository Structure (Visual)

```mermaid
graph TD
    ROOT["ifrs9-ecl-model/"] --> DATA["data/"]
    ROOT --> NB["notebooks/"]
    ROOT --> SRC["src/"]
    ROOT --> MODELS["models/"]
    ROOT --> REPORTS["reports/"]
    ROOT --> TESTS["tests/"]
    ROOT --> CONFIG["config/"]
    ROOT --> DOCS["docs/"]
    ROOT --> SCRIPTS["scripts/"]
    DATA --> DATA_RAW["raw/"]
    DATA --> DATA_INT["interim/"]
    DATA --> DATA_PROC["processed/"]
    DATA --> DATA_EXT["external/"]
    SRC --> SRC_DATA["data/"]
    SRC --> SRC_FEAT["features/"]
    SRC --> SRC_MODELS["models/"]
    SRC --> SRC_MACRO["macro/"]
    SRC --> SRC_EVAL["evaluation/"]
    SRC --> SRC_VIZ["visualization/"]
    REPORTS --> REPORTS_FIG["figures/"]
```

---

## Repository Structure

```
ifrs9-ecl-model/
├── README.md                     # This file
├── LICENSE                       # MIT license
├── requirements.txt              # Pinned pip dependencies
├── environment.yml               # Conda environment definition (alternative to pip)
├── setup.py                      # Makes src/ importable as a package
├── pyproject.toml                # Tool config: black, ruff, pytest
├── .gitignore                    # Excludes data/, models/, .venv/, etc.
├── .env.example                  # Template for environment variables (e.g., Kaggle API keys)
├── .github/
│   └── workflows/
│       └── ci.yml                # Lint + test pipeline (see Roadmap for status)
├── config/
│   └── config.yaml               # Central configuration: paths, model params, macro weights
├── data/
│   ├── raw/                      # Untouched source files, exactly as downloaded
│   ├── interim/                  # Cleaned but not yet feature-engineered data
│   ├── processed/                # Model-ready feature tables
│   └── external/                 # Macroeconomic series and reference tables
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_pd_model.ipynb
│   ├── 04_lgd_model.ipynb
│   ├── 05_ead_model.ipynb
│   ├── 06_macro_overlay.ipynb
│   ├── 07_ecl_calculation.ipynb
│   └── 08_model_validation.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── ingest.py             # Loads raw files, basic schema checks
│   │   └── preprocess.py         # Cleaning, imputation, outlier handling
│   ├── features/
│   │   └── build_features.py     # WOE binning, ratios, one-hot encoding
│   ├── models/
│   │   ├── pd_model.py           # Logistic Regression + XGBoost PD models
│   │   ├── lgd_model.py          # Beta regression + XGBoost LGD models
│   │   ├── ead_model.py          # CCF-based EAD model
│   │   └── ecl_engine.py         # Combines PD, LGD, EAD, applies staging
│   ├── macro/
│   │   └── scenario_overlay.py   # Macro-to-PD regression and scenario weighting
│   ├── evaluation/
│   │   ├── metrics.py            # AUC, KS, Gini, PSI, calibration, Brier score
│   │   └── validation_report.py  # Assembles the model validation report
│   └── visualization/
│       └── plots.py              # ROC curves, calibration plots, PSI charts
├── models/                       # Serialized model artifacts (.pkl / .json), git-ignored
├── reports/
│   ├── figures/                  # Exported charts referenced by the validation report
│   └── model_validation_report.md
├── tests/
│   ├── test_preprocessing.py
│   ├── test_pd_model.py
│   ├── test_lgd_model.py
│   ├── test_ead_model.py
│   └── test_ecl_engine.py
├── docs/
│   └── methodology_notes.md      # Longer-form methodology notes referenced from this README
└── scripts/
    └── run_pipeline.py           # End-to-end CLI entry point
```

### Purpose of each top-level folder

| Path | Purpose |
|---|---|
| `config/` | Single source of truth for file paths, model hyperparameters, staging thresholds, and macro scenario weights. Nothing in `src/` should hardcode a path or threshold that belongs here. |
| `data/` | Never committed to version control except for small reference files. Structured into `raw`, `interim`, `processed`, and `external` so every script knows exactly which stage of data it is reading from and writing to. |
| `notebooks/` | Exploratory and explanatory work. Notebooks call functions from `src/`, they do not redefine logic. This keeps the modelling logic in one testable place. |
| `src/` | The installable Python package. All production logic lives here: ingestion, preprocessing, feature engineering, the three model modules, the macro overlay, the ECL engine, evaluation, and visualization. |
| `models/` | Serialized, trained model artifacts. Git-ignored by default since these are regenerable outputs, not source code. |
| `reports/` | Human-readable outputs: exported figures and the written model validation report. |
| `tests/` | Unit tests mirroring the structure of `src/`, run with `pytest`. |
| `docs/` | Longer-form methodology notes that would clutter this README if inlined in full. |
| `scripts/` | Command-line entry points, primarily `run_pipeline.py`, which runs the full workflow end to end. |

---

## Installation Guide

This guide assumes a completely clean machine. It covers Windows, macOS, and Linux.

### Prerequisites

| Requirement | Minimum Version | Notes |
|---|---|---|
| Python | 3.10 | 3.10 or 3.11 recommended. XGBoost and SHAP wheels are most reliably available for these versions. |
| pip | 23.0+ | Ships with modern Python installs. |
| Git | 2.30+ | For cloning the repository. |
| C++ build tools | N/A | Only needed on Windows if a prebuilt XGBoost wheel is unavailable for your Python version. See Troubleshooting. |
| Disk space | ~5 GB free | The Home Credit dataset alone is roughly 2.5 GB uncompressed. |
| RAM | 8 GB minimum, 16 GB recommended | The Home Credit auxiliary tables are large; feature engineering on the full set is memory-intensive. |

### Step 1: Install Python

**Windows**

1. Download the Python 3.11 installer from [python.org/downloads](https://www.python.org/downloads/).
2. Run the installer and check "Add python.exe to PATH" before clicking Install Now.
3. Verify the install:

```powershell
python --version
pip --version
```

**macOS**

Use Homebrew:

```bash
brew install python@3.11
python3.11 --version
```

**Linux (Debian/Ubuntu)**

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip -y
python3.11 --version
```

### Step 2: Clone the repository

```bash
git clone https://github.com/<your-username>/ifrs9-ecl-model.git
cd ifrs9-ecl-model
```

### Step 3: Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script with an execution policy error, run this once as Administrator, then retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` prefixed to your shell prompt once the environment is active.

### Step 4: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you prefer Conda instead of venv + pip:

```bash
conda env create -f environment.yml
conda activate ifrs9-ecl-model
```

### Step 5: Jupyter kernel (optional)

The notebooks declare the standard `python3` kernel, so launching Jupyter from inside the activated
virtualenv already gives them the project dependencies — nothing to register.

If you would rather have a distinctly named kernel (useful when several projects are open at once):

```bash
python -m ipykernel install --user --name ifrs9-ecl-model --display-name "Python (ifrs9-ecl-model)"
```

Then pick that kernel from the notebook's kernel menu.

### Step 6: Install the project package in editable mode (optional)

```bash
pip install -e .
```

Not required. Both `scripts/run_pipeline.py` and the notebooks locate the project root themselves
and put it on `sys.path`, so `import src...` resolves either way. Installing simply lets you import
the package from outside the project directory.

### Step 7: Verify the installation

Run the test suite. A clean install should pass all tests that do not depend on the raw datasets (data-dependent tests are skipped automatically if the data is not yet present):

```bash
pytest -v
```

Then verify the core libraries import correctly and report their versions:

```bash
python -c "import pandas, numpy, sklearn, statsmodels, xgboost, shap; print('pandas', pandas.__version__); print('numpy', numpy.__version__); print('scikit-learn', sklearn.__version__); print('statsmodels', statsmodels.__version__); print('xgboost', xgboost.__version__); print('shap', shap.__version__)"
```

If every import succeeds and prints a version number, the environment is ready.

---

## Getting the Data

This project is designed to run against either of two public datasets. You only need one to run the full pipeline, though the codebase supports both through the `dataset:` key in `config/config.yaml`.

### Option A: Lending Club Loan Data

- **Source**: [Lending Club Loan Data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **What it contains**: complete loan-level data for loans issued by LendingClub, including loan status (Fully Paid, Charged Off, Current, Late, etc.), interest rate, term, borrower financials (annual income, debt-to-income ratio, employment length), and credit bureau attributes (FICO range, revolving utilization, delinquency history).
- **Why it fits this project**: the `loan_status` field gives a natural binary default label (Charged Off / Default vs Fully Paid), the loan-level structure fits an amortizing-term-loan EAD assumption, and there is enough history across multiple vintages to build a meaningful macroeconomic overlay.
- **Where to place it**: download the accepted-loans file and place it, unmodified, at:

```
data/raw/lending_club/accepted_2007_to_2018Q4.csv.gz
```

- **Expected format**: a single (large, gzip-compressed) CSV with one row per loan and roughly 150 columns. Do not unzip it manually. `pandas.read_csv` reads `.csv.gz` directly.
- **Preprocessing required before running the pipeline**: none. `src/data/ingest.py` handles decompression, dtype inference, and an initial schema check on load.

### Option B: Home Credit Default Risk

- **Source**: [Home Credit Default Risk competition data on Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- **What it contains**: a main application table (`application_train.csv` / `application_test.csv`) plus six auxiliary tables covering bureau credit history, previous Home Credit applications, monthly credit card balances, POS/cash loan balances, and installment payment history.
- **Why it fits this project**: it is a richer, multi-table dataset that better represents how a real bank's data warehouse is structured, with a separate historical behavioral layer feeding into feature engineering.
- **Where to place it**: place every extracted CSV, unmodified, directly under:

```
data/raw/home_credit/
    application_train.csv
    application_test.csv
    bureau.csv
    bureau_balance.csv
    previous_application.csv
    POS_CASH_balance.csv
    installments_payments.csv
    credit_card_balance.csv
```

- **Expected format**: eight separate CSV files, joined on `SK_ID_CURR` (and `SK_ID_PREV` for the previous-application-linked tables). If you have the Kaggle CLI configured, you can fetch the whole set with:

```bash
kaggle competitions download -c home-credit-default-risk -p data/raw/home_credit
cd data/raw/home_credit && unzip home-credit-default-risk.zip && cd -
```

- **Preprocessing required before running the pipeline**: none for the raw files themselves, but expect `src/data/ingest.py` to take noticeably longer on this dataset because of the table joins performed during feature engineering.

### Macroeconomic Data

The macroeconomic overlay needs a small external time series of macro indicators (GDP growth, unemployment rate, and a policy or lending interest rate) at quarterly frequency, aligned to the vintages present in whichever credit dataset you choose. Place this file at:

```
data/external/macro_series.csv
```

with columns `date, gdp_growth, unemployment_rate, interest_rate`. A starter series (used to build the example scenarios shipped in `config/config.yaml`) can be sourced from public central bank or national statistics office releases. Because macro series are jurisdiction-specific and update continuously, this repository does not bundle one directly. `docs/methodology_notes.md` explains the exact column contract expected by `src/macro/scenario_overlay.py`.

### A Note on Kaggle Authentication

Both datasets are hosted on Kaggle. If you use the Kaggle CLI rather than the website to download them, you need an API token:

1. Log in to Kaggle, go to Account settings, and click "Create New API Token." This downloads `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` (Linux/macOS) or `C:\Users\<you>\.kaggle\kaggle.json` (Windows).
3. Restrict its permissions: `chmod 600 ~/.kaggle/kaggle.json` on Linux/macOS.

---

## Quick Start

The fastest path from a clean clone to a computed ECL figure, assuming you have already completed installation and placed one of the two datasets as described above:

```bash
# 1. Activate your environment
source .venv/bin/activate            # or .venv\Scripts\Activate.ps1 on Windows

# 2. Point the pipeline at your chosen dataset
#    Edit config/config.yaml and set:  dataset: "lending_club"   (or "home_credit")

# 3. Run the full pipeline end to end
python scripts/run_pipeline.py --config config/config.yaml

# 4. Inspect the output
cat reports/model_validation_report.md
```

`run_pipeline.py` executes, in order: ingestion, preprocessing, feature engineering, PD training, LGD training, EAD training, the macro overlay, the ECL calculation, evaluation, and report generation. On a typical laptop with 16 GB of RAM, a full run against Lending Club completes in under ten minutes; a full run against Home Credit (which involves joining six auxiliary tables) can take thirty minutes or more depending on hardware.

If you only want to explore the methodology interactively rather than run the CLI end to end, start the notebooks in numeric order from `notebooks/01_data_exploration.ipynb` instead. Each notebook imports its logic from `src/` rather than redefining it, so results are identical either way.

---

## Detailed Walkthrough

Each stage below follows the same structure: what the stage does, why it exists, which files implement it, what it expects as input, what it produces as output, mistakes people commonly make at this stage, and how to check the stage worked correctly before moving on.

### Stage 1: Data Ingestion

**What it does**
Loads the raw dataset (Lending Club or Home Credit) from `data/raw/`, performs a schema check against the expected column set, casts obvious dtypes (dates parsed as datetime, categorical text columns cast to `category`), and writes a lightly-typed copy to `data/interim/`.

**Why it exists**
Raw CSVs from external sources are inconsistent: dates arrive as strings, percentage fields arrive with a trailing `%` character, and categorical fields have inconsistent casing. Catching schema problems at ingestion, in one place, prevents the same problem from silently propagating through every later stage.

**Files involved**
`src/data/ingest.py`, `config/config.yaml` (for file paths and dataset selection).

**Expected inputs**
The raw file(s) placed exactly as described in [Getting the Data](#getting-the-data).

**Expected outputs**
`data/interim/<dataset>_ingested.parquet`. Parquet is used from this point forward rather than CSV, since it preserves dtypes and loads substantially faster on repeated pipeline runs.

**Common mistakes**
- Renaming the downloaded file, which breaks the path expected in `config.yaml`.
- Manually unzipping and re-saving a CSV in Excel, which silently corrupts leading zeros in ID fields and can shift date formats.
- Running ingestion before setting the `dataset` key in `config.yaml`, which defaults to Lending Club.

**Validation checks**
`src/data/ingest.py` asserts that the row count is within an expected range for the chosen dataset and that no required column is entirely null. It logs a warning, rather than failing, for columns with more than 50 percent missingness, since this is expected for some Home Credit auxiliary fields.

### Stage 2: Data Cleaning and Preprocessing

**What it does**
Handles missing values, removes or caps outliers, resolves duplicate records, standardizes categorical labels, and constructs the binary default label used for PD modelling.

**Why it exists**
Model quality is bounded by data quality. A logistic regression fit on unhandled outliers in `annual_income`, for example, will produce a distorted coefficient that dominates the score. This stage exists to make every downstream model comparison fair, since all models are trained on the same cleaned base table.

**Files involved**
`src/data/preprocess.py`.

**Expected inputs**
`data/interim/<dataset>_ingested.parquet` from Stage 1.

**Expected outputs**
`data/interim/<dataset>_clean.parquet`, plus a `label` column (`1` = default/charged-off, `0` = non-default) added to the table.

**Common mistakes**
- Imputing missing values using statistics computed on the full dataset rather than on the training split alone, which leaks test-set information into training (a subtle form of look-ahead bias).
- Dropping rows with any missing value rather than imputing, which can silently remove a large share of the higher-risk population if missingness correlates with risk (as it often does for self-reported income fields).
- Defining default too broadly or too narrowly. This project defines default consistently with a 90-days-past-due or charge-off event, matching common industry practice, and documents the exact rule in `docs/methodology_notes.md`.

**Validation checks**
After cleaning, the pipeline asserts the label column contains only `{0, 1}`, checks that the default rate falls within a plausible range for consumer credit (roughly 3 to 25 percent depending on dataset and vintage), and re-confirms no unexpected nulls remain in modelling features.

### Stage 3: Feature Engineering

**What it does**
Builds the feature set that feeds the PD, LGD, and EAD models: Weight-of-Evidence (WOE) transformed bins for the interpretable logistic regression, raw and lightly-engineered features for the XGBoost challengers, and derived ratios such as debt-to-income, credit utilization, and loan-to-income.

**Why it exists**
Raw fields rarely have a linear relationship with default risk. WOE binning captures non-linear, monotonic relationships between a continuous variable (like FICO score) and the log-odds of default, in a way that keeps the resulting logistic regression coefficients interpretable and audit-friendly, which matters a great deal in a regulated modelling context.

**Files involved**
`src/features/build_features.py`.

**Expected inputs**
`data/interim/<dataset>_clean.parquet` from Stage 2.

**Expected outputs**
`data/processed/<dataset>_features.parquet`, plus `data/processed/<dataset>_split.pkl` and `<dataset>_build_result.pkl`, which carry the fitted WOE binner, ratio caps, missing-flag columns and one-hot vocabulary so the exact same transformation can be replayed at scoring time.

**Ordering**
The split happens *before* the transformers are fitted (`build_and_split`). WOE bin edges, ratio percentile caps and the one-hot vocabulary are learned from the training vintages only, then applied to test and out-of-time; all three splits are reindexed to the training feature columns so they stay aligned.

**Common mistakes**
- Fitting WOE bins on the full dataset instead of the training split only, then applying them to test data, which again leaks information.
- Creating features with perfect or near-perfect separation from the label (for example, a "days past due at snapshot" field that is definitionally tied to the default flag), which produces unrealistically strong PD models that fail in production.
- Over-binning continuous variables into too many buckets, which increases the Information Value artificially and overfits noise rather than signal.

**Validation checks**
The pipeline computes Information Value (IV) per feature and flags any feature with IV above 0.5 for manual review, since very high IV is often a sign of label leakage rather than genuine predictive power. It also checks that WOE bins are monotonic in the log-odds of default, which is expected by convention.

### Stage 4: PD Modelling

**What it does**
Trains two candidate models to estimate Probability of Default: a Logistic Regression on WOE-transformed features (the interpretable baseline) and an XGBoost classifier on the raw engineered features (the challenger). Both are calibrated so their output probabilities match observed default rates, not just rank order.

**Why it exists**
PD is the anchor of the entire ECL calculation. A biased or poorly-calibrated PD model distorts every downstream figure. Building both an interpretable and a high-performance model lets the project demonstrate the trade-off a real credit risk team faces daily: Logistic Regression is easier to explain to auditors and regulators, XGBoost typically ranks risk better but requires additional tooling (SHAP) to explain.

**Files involved**
`src/models/pd_model.py`.

**Expected inputs**
`data/processed/<dataset>_features.parquet`, plus the WOE bin map from Stage 3 for the Logistic Regression path.

**Expected outputs**
Serialized model artifacts `models/pd_logistic.pkl` and `models/pd_xgboost.pkl`, plus a calibration mapping (`models/pd_calibration.pkl`) and a feature importance / coefficient table exported to `reports/figures/`.

**Common mistakes**
- Using a random train/test split on credit data instead of a time-based split. Because credit performance is highly cyclical, a random split lets the model implicitly "see the future," producing an over-optimistic backtest. This project uses an out-of-time (OOT) holdout by loan vintage instead.
- Reporting only ROC AUC and skipping calibration. A model can rank-order risk well (high AUC) while still producing PD estimates that are systematically too high or too low in absolute terms, which directly biases the ECL number.
- Not addressing class imbalance. Default events are typically 5 to 15 percent of the population; training without addressing this, or addressing it incorrectly (for example, applying SMOTE before the train/test split), distorts both the estimated model and the evaluation.

**Validation checks**
ROC AUC and KS statistic on the out-of-time holdout, a calibration curve (predicted PD decile vs observed default rate), and the Gini coefficient, benchmarked against the informal industry rule of thumb that a Gini below roughly 0.4 to 0.5 indicates weak discrimination for consumer credit.

### Stage 5: LGD Modelling

**What it does**
Estimates the proportion of exposure that is lost, given that a default has occurred, using historical charge-off and recovery information as a proxy for a full workout LGD.

**Why it exists**
PD alone tells a bank how many loans will default, not how expensive those defaults will be. Two portfolios with identical PD can have very different loss profiles if one is well-collateralized and the other is unsecured. LGD captures that difference.

**Files involved**
`src/models/lgd_model.py`.

**Expected inputs**
Defaulted training accounts, joined back to the cleaned frame for the recovery fields. The target is the observed loss rate

```
LGD = 1 - (total_rec_prncp + recoveries - collection_recovery_fee) / funded_amnt
```

clipped to [0, 1] (`compute_lgd_target` in `scripts/run_pipeline.py`). If those columns are absent the pipeline logs a prominent warning, falls back to a Beta(2, 5) placeholder, and records the substitution as a limitation in the validation report — the LGD figures are then explicitly not a model result.

**Expected outputs**
`models/lgd_beta.pkl` (a Beta regression baseline) and `models/lgd_xgb.pkl` (an XGBoost regression challenger), plus `reports/figures/lgd_distribution.png` comparing predicted and actual LGD.

**Common mistakes**
- Treating LGD as unbounded. LGD is a proportion between 0 and 1 (occasionally slightly above 1 when workout costs exceed recoveries), so an ordinary linear regression is the wrong tool. This project uses Beta regression as the interpretable baseline specifically because it respects the [0, 1] support.
- Ignoring the bimodal nature of LGD. Empirically, LGD outcomes cluster near 0 (near-full recovery) and near 1 (near-total loss), with comparatively few observations in between. A model that only reports the mean will misrepresent this distribution; this project reports the full predicted distribution, not just a point estimate, in validation.
- Applying a single average LGD to every segment. This project segments LGD by loan grade / risk band at minimum, since recovery experience differs meaningfully across risk tiers.

**Validation checks**
Mean Absolute Error and R-squared on the out-of-time defaulted-account holdout, plus a visual comparison of predicted vs actual LGD distributions to catch mean-reversion problems (a common failure mode where the model under-predicts high-LGD cases and over-predicts low-LGD cases).

### Stage 6: EAD Modelling

**What it does**
Estimates the exposure amount expected to be outstanding at the point of default. For term loans this is close to the outstanding balance; for revolving products it must account for further drawdown before default through a Credit Conversion Factor (CCF).

**Why it exists**
For an amortizing term loan, EAD is close to trivial: it is roughly the remaining balance. For a revolving facility such as a credit card, exposure can increase materially between the assessment date and the default date, because a borrower nearing distress will often draw down more of their available limit. IFRS 9 requires the model to anticipate this.

**Files involved**
`src/models/ead_model.py`.

**Expected inputs**
`data/processed/<dataset>_features.parquet`, specifically the outstanding balance and, where the product is revolving, the undrawn commitment amount.

**Expected outputs**
`models/ead_ccf.pkl`, an EAD formula module in `src/models/ead_model.py` that applies:

```
EAD = drawn_balance + CCF x undrawn_limit
```

for revolving exposures, and `EAD = outstanding_balance` for amortizing term loans.

**Common mistakes**
- Applying a CCF model to term loans, where it is not meaningful, instead of branching logic by product type.
- Estimating CCF using a linear regression without bounding it to a sensible range (roughly 0 to 1), producing negative or implausibly large EAD figures.
- Forgetting to reduce EAD for scheduled amortization between the assessment date and a future default date when computing lifetime (Stage 2/3) ECL, which overstates exposure for longer-dated forecasts.

**Validation checks**
Comparison of predicted EAD against actual observed balance at default for the historical defaulted-account sample, plus a sanity check that no predicted EAD exceeds the original loan/facility limit by more than a small tolerance.

### Stage 7: Macroeconomic Overlay

**What it does**
Adjusts the Stage 4 PD estimates for forward-looking macroeconomic conditions, producing a separate PD estimate under a Baseline, an Optimistic, and a Downturn scenario, then blends them using scenario probability weights into a single, forward-looking PD.

**Why it exists**
This is the mechanism through which the project satisfies IFRS 9's forward-looking, multiple-scenario requirement, described conceptually in [The Business Problem](#the-business-problem) and in detail in [The Macroeconomic Overlay in Depth](#the-macroeconomic-overlay-in-depth) below.

**Files involved**
`src/macro/scenario_overlay.py`, `data/external/macro_series.csv`, and the `macro_scenarios` block in `config/config.yaml`.

**Expected inputs**
A **vintage-level** time series of realised default rates (one observation per origination month, requiring at least 20 accounts per vintage and at least 12 vintages overall), joined with the macro series on date. Aggregating by grade instead would give roughly seven observations against three macro regressors and leave the regression unidentified.

**Expected outputs**
A scenario-conditional PD multiplier per scenario, stored at `models/macro_overlay.pkl`, and a `pd_blended` column that replaces the raw `pd_12m` before the ECL engine runs in Stage 8.

**When the macro series is missing**
Stage 7 does not silently pass. The pipeline logs a prominent warning, records "no forward-looking adjustment" as a limitation in the validation report, and computes ECL on through-the-cycle PD. In `--synthetic` mode a macro series with a plausible business cycle is generated so the whole chain stays exercised.

**Common mistakes**
- Applying the macro overlay directly to LGD without adjusting the model to remain within [0, 1] bounds.
- Using only a single "most likely" scenario instead of a genuinely probability-weighted blend, which understates ECL in a way that would not satisfy the standard's intent.
- Choosing scenario weights that do not sum to 1.0, which silently distorts the blended PD. The pipeline validates this at load time.

**Validation checks**
Confirms scenario weights sum to 1.0 (plus/minus a small floating point tolerance), confirms the Downturn scenario always produces a PD greater than or equal to the Baseline scenario for every segment, and back-tests the macro-adjusted PD against realised default rates during the worst historical period available in the dataset.

### Stage 8: ECL Calculation Engine

**What it does**
Combines the macro-adjusted PD, LGD, and EAD into a per-account Expected Credit Loss figure, applies IFRS 9 staging logic to decide between a 12-month and a lifetime horizon, and discounts lifetime cash flows at the effective interest rate.

**Why it exists**
This is the point where every other component of the project converges into the number that actually matters: the provision. Keeping this logic in one dedicated module (`ecl_engine.py`), rather than scattered across notebooks, means the calculation can be unit-tested in isolation from the model-training code.

**Files involved**
`src/models/ecl_engine.py`.

**Expected inputs**
Scored PD (macro-adjusted), LGD, and EAD for every account, plus staging inputs (days past due, relative PD deterioration since origination).

**Expected outputs**
`data/processed/ecl_results.parquet`, containing account-level ECL, assigned stage, and the 12-month vs lifetime horizon used, plus portfolio-level aggregates written to `reports/figures/ecl_summary.png`.

**Common mistakes**
- Applying a flat 12-month PD to Stage 2/3 accounts instead of building a lifetime PD term structure (typically via a marginal PD curve or a simple Markov transition matrix extension of the 12-month PD).
- Forgetting to discount lifetime expected cash shortfalls at the original effective interest rate, which overstates lifetime ECL for longer-dated exposures.
- Double-counting the macro overlay by applying it to both PD and LGD without a documented justification, which is a common critique in real-world model validation findings.

**Validation checks**
Reconciliation that total ECL never exceeds total EAD for any account (a hard mathematical ceiling, since a loss cannot exceed the exposure), and a portfolio-level bridge showing the ECL movement broken into new business, book runoff, PD/LGD/EAD parameter change, and macro scenario change, mirroring how banks present ECL movement to their audit committees.

### Stage 9: Evaluation, Validation and Reporting

**What it does**
Runs the full evaluation suite described in [Model Evaluation and Validation Metrics](#model-evaluation-and-validation-metrics) against every model component, and assembles the results, methodology summary, assumptions, and limitations into `reports/model_validation_report.md`.

**Why it exists**
A bank's independent model validation function exists specifically to challenge model developers before a model is approved for use. This stage mirrors that discipline: it is deliberately separated from the model-training code so that the same evaluation logic can later be pointed at a re-trained or replacement model without modification.

**Files involved**
`src/evaluation/metrics.py`, `src/evaluation/validation_report.py`, `src/visualization/plots.py`.

**Expected inputs**
All serialized model artifacts from Stages 4 to 6, the ECL results from Stage 8, and the out-of-time holdout set.

**Expected outputs**
`reports/model_validation_report.md`, all supporting figures in `reports/figures/`, and a machine-readable metrics summary at `reports/metrics_summary.json` for programmatic consumption (for example, by a future CI gate that fails a build if AUC drops below a threshold).

**Common mistakes**
- Evaluating on the same data used for calibration, which produces optimistic performance figures.
- Reporting a single point-in-time metric without a stability check (PSI), which misses the far more common real-world failure mode of a model that was fine at build time but has drifted.

**Validation checks**
Every metric in the report is computed twice, once on the test split and once on the out-of-time split, and the report explicitly flags any metric where the two disagree by more than a configurable tolerance, since that gap is itself a signal of instability.

---

## Python Package Reference

| Package | Role in this project |
|---|---|
| [pandas](https://pandas.pydata.org/docs/) | Core tabular data structure used throughout ingestion, cleaning, feature engineering, and reporting. |
| [numpy](https://numpy.org/doc/) | Vectorized numerical operations underpinning pandas and the modelling code, and used directly for the ECL discounting math. |
| [scikit-learn](https://scikit-learn.org/stable/) | Logistic Regression implementation, preprocessing pipelines (imputation, scaling, one-hot encoding), train/test splitting utilities, probability calibration (`CalibratedClassifierCV`), and the core classification/regression metrics. |
| [statsmodels](https://www.statsmodels.org/stable/index.html) | Statistical-inference view of the Logistic Regression (coefficient p-values, confidence intervals) and the Beta regression / GLM used for LGD, where statistical rigor matters more than raw predictive lift. |
| [xgboost](https://xgboost.readthedocs.io/) | Gradient-boosted tree challenger models for PD, LGD, and EAD, used to benchmark the interpretable baselines. |
| [imbalanced-learn](https://imbalanced-learn.org/stable/) | SMOTE oversampling and class-weighting utilities for handling the rare-event nature of default. |
| [shap](https://shap.readthedocs.io/) | Feature attribution for the XGBoost challenger models, since tree ensembles are not directly interpretable the way logistic regression coefficients are. |
| [optuna](https://optuna.readthedocs.io/) | Bayesian hyperparameter search for the XGBoost models, replacing an exhaustive grid search. |
| [matplotlib](https://matplotlib.org/stable/) | Base plotting library for ROC curves, calibration plots, and PSI charts. |
| [seaborn](https://seaborn.pydata.org/) | Statistical plotting layered on matplotlib, used for distribution plots (for example, predicted vs actual LGD). |
| [jupyter / jupyterlab](https://jupyter.org/) | Interactive notebook environment for the exploratory and explanatory notebooks in `notebooks/`. |
| [scipy](https://docs.scipy.org/doc/scipy/) | Statistical distributions (the Beta distribution for LGD) and the Kolmogorov-Smirnov test used in the KS statistic. |
| [joblib](https://joblib.readthedocs.io/) | Model serialization to `models/*.pkl` and parallel backend for scikit-learn where applicable. |
| [PyYAML](https://pyyaml.org/) | Parsing `config/config.yaml`. |
| [pytest](https://docs.pytest.org/) | Unit test runner for everything under `tests/`. |

Exact pinned versions are listed in `requirements.txt` and `environment.yml`.

---

## Modelling Methodology

### Why both Logistic Regression and XGBoost

Banks almost universally build an interpretable statistical model, typically a Logistic Regression on WOE-transformed variables, as the model actually used in production and submitted to regulators and auditors. The coefficients are directly explainable: a positive coefficient on a WOE bin means that bin is associated with higher default risk, in a way that can be described in a single sentence to a non-technical stakeholder.

XGBoost is included as a challenger model, following the common industry practice of building a "champion/challenger" pair. It typically improves rank-ordering performance (a higher Gini or KS statistic) by capturing non-linear interactions the logistic regression's WOE binning cannot. The trade-off is interpretability: a gradient-boosted ensemble of hundreds of trees cannot be summarized as a small set of coefficients. This project addresses that gap with SHAP values, which decompose each prediction into an additive contribution per feature, but SHAP explanations are still local, instance-level explanations rather than the single global equation a regulator can review in a logistic regression.

### Feature Engineering Approach

- **WOE / IV binning** for the Logistic Regression path: continuous variables (FICO score, debt-to-income, utilization) are binned, and each bin is replaced with its Weight of Evidence, `ln(% good in bin / % bad in bin)`. This linearizes the relationship with the log-odds of default and provides a natural, standardized feature importance measure (Information Value).
- **Ratio construction**: debt-to-income, loan-to-income, revolving utilization, and, for Home Credit, credit-to-annuity ratios, since ratios often carry more signal than either raw component alone.
- **Categorical encoding**: one-hot encoding for the XGBoost path (or native categorical support where the XGBoost version supports it), WOE encoding for the Logistic Regression path.
- **Missing-value indicators**: for features where missingness itself is informative (for example, no bureau record at all, which can indicate thin credit history rather than being missing at random), an explicit "missing" WOE bin is created rather than imputing over it.

### Train / Test / Out-of-Time Splitting

Credit risk data is time-ordered and cyclical, so a random split overstates performance. This project splits by loan origination vintage:

- **Training set**: earliest ~70 percent of vintages.
- **Test set**: next ~15 percent of vintages, used for model selection and calibration.
- **Out-of-time (OOT) holdout**: most recent ~15 percent of vintages, touched only once, at final evaluation, and used as the primary basis for the numbers reported in the validation report.

### Cross-Validation and Hyperparameter Tuning

Within the training set, the project uses stratified k-fold cross-validation (stratified on the default label, given class imbalance) for the Logistic Regression's regularization strength, and Optuna-driven Bayesian search, again within the training set only, for XGBoost's tree depth, learning rate, subsample ratio, and regularization terms. The OOT set is never used inside the tuning loop, to keep it a genuinely unseen final check.

### Calibration

Both PD models are calibrated after training, using Platt scaling (a logistic transform of the raw score) for the Logistic Regression and isotonic regression for the XGBoost challenger, since isotonic calibration handles the more complex, non-monotonic raw-score distributions that tree ensembles can produce. Calibration quality is checked visually with a reliability diagram (predicted probability decile vs observed default rate) and numerically with the Brier score.

### Model Interpretation

- Logistic Regression: reviewed via its coefficient table and the WOE/IV table per feature.
- XGBoost: reviewed via global SHAP summary plots (which features matter most, on average, across the population) and local SHAP waterfall plots (why a specific account received its specific PD).

---

## How PD, LGD and EAD Combine into ECL

At the account level, for a given horizon, the model computes:

```
ECL = PD x LGD x EAD
```

where PD is the (macro-adjusted) probability of default over the relevant horizon, LGD is the loss given that default occurs, and EAD is the exposure expected to be outstanding at the point of default.

### The horizon depends on IFRS 9 stage

IFRS 9 defines three stages based on how much credit risk has changed since origination:

| Stage | Trigger | ECL Horizon |
|---|---|---|
| Stage 1 | No significant increase in credit risk since origination | 12-month ECL |
| Stage 2 | Significant increase in credit risk (SICR) since origination, but not yet credit-impaired | Lifetime ECL |
| Stage 3 | Credit-impaired (objective evidence of default, typically 90+ days past due) | Lifetime ECL |

This project implements SICR as a configurable rule combining a relative PD deterioration threshold (for example, current lifetime PD more than double the PD estimated at origination) with the standard 30-days-past-due rebuttable presumption backstop, and implements Stage 3 as a 90-days-past-due / charge-off backstop. Both thresholds are set in `config/config.yaml` under `staging_rules`.

### 12-month vs lifetime PD

For Stage 1 accounts, the 12-month PD produced directly by the Stage 4 model is used. For Stage 2 and 3 accounts, this project extends the 12-month PD into a lifetime PD term structure using a simplified marginal-PD approach: the 12-month PD is treated as a constant annual hazard rate and compounded over the remaining contractual life of the loan, which is a common simplification for demonstration purposes. A production implementation would typically replace this with a full vintage-curve or Markov transition-matrix-based term structure, noted in [Assumptions and Limitations](#assumptions-and-limitations).

### Discounting

Lifetime ECL is computed as the sum of expected shortfalls in each future period, discounted back to the reporting date at the loan's effective interest rate (EIR), consistent with the standard's requirement that ECL reflect the present value of expected cash shortfalls.

---

## The Macroeconomic Overlay in Depth

### Why a single PD estimate is not enough

IFRS 9 requires an unbiased and probability-weighted estimate of credit losses, evaluated using reasonable and supportable information about past events, current conditions, and forecasts of future economic conditions. A model that only reflects the "most likely" future path is not, by itself, an unbiased probability-weighted estimate, because it ignores the asymmetric downside risk that a recession scenario would materially increase losses.

### The three-scenario approach

This project implements the industry-standard simplification of three discrete scenarios:

| Scenario | Typical Weight (configurable) | Macro Direction |
|---|---|---|
| Baseline | 60% | Central economic forecast: modest GDP growth, stable unemployment |
| Optimistic | 20% | Stronger GDP growth, falling unemployment, easing rates |
| Downturn | 20% | GDP contraction, rising unemployment, credit tightening |

Weights are set in `config/config.yaml` under `macro_scenarios.weights` and must sum to 1.0.

### From macro variables to a PD adjustment

For each portfolio segment (typically loan grade or risk band), the project regresses the historical, segment-level realised default rate against the macro series (GDP growth, unemployment rate, interest rate), using a simple linear or logistic-link regression of the form:

```
logit(default_rate_t) = a + b1 * gdp_growth_t + b2 * unemployment_rate_t + b3 * interest_rate_t
```

Once fitted, the same regression is evaluated using each scenario's projected macro path instead of history, producing a scenario-specific multiplier that is applied to the account-level PD from Stage 4:

```
PD_scenario = PD_baseline_model x scenario_multiplier
```

### Blending into a single forward-looking PD

The final, IFRS-9-compliant PD used in the ECL calculation is the probability-weighted average across scenarios:

```
PD_final = (w_baseline x PD_baseline) + (w_optimistic x PD_optimistic) + (w_downturn x PD_downturn)
```

This blended PD, not any single scenario's PD, is what feeds into the ECL engine described above.

### Why this matters for the ECL number

Because the Downturn scenario is constructed to always produce a PD at or above the Baseline (validated automatically, see Stage 7 above), the blended PD is always at least as conservative as a naive single-scenario estimate would be, which is the entire point of the requirement: it protects against understating losses in an optimistic single forecast.

---

## Model Evaluation and Validation Metrics

| Metric | Applies To | What it Measures | Rule of Thumb |
|---|---|---|---|
| ROC AUC | PD | Overall ability to rank-order defaulters above non-defaulters | Greater than 0.70 is generally considered acceptable for consumer credit; greater than 0.80 is strong |
| KS Statistic | PD | Maximum separation between the cumulative distributions of good and bad accounts across score deciles | Greater than 30 is often treated as an internal minimum in retail credit scoring |
| Gini Coefficient | PD | `2 x AUC - 1`, the industry-conventional way discrimination is reported to credit committees | Greater than 0.4 to 0.5 is a common informal threshold |
| Precision / Recall / F1 | PD (at a chosen threshold) | Trade-off between false positives and false negatives at an operational cutoff | Threshold choice depends on the business use of the score, not a universal rule |
| Confusion Matrix | PD (at a chosen threshold) | Raw counts underlying precision/recall, useful for communicating impact to non-technical stakeholders | N/A |
| Calibration Curve / Brier Score | PD, LGD | Whether predicted probabilities match observed outcome rates in absolute terms, not just rank order | Brier score should be materially better than a naive constant-rate baseline |
| Population Stability Index (PSI) | PD, LGD, EAD, and underlying features | Whether the scored population's score or feature distribution has shifted materially since model build, a leading indicator of drift | Below 0.10 is stable, 0.10 to 0.25 warrants investigation, above 0.25 typically triggers a recalibration or rebuild |
| Mean Absolute Error / R-squared | LGD, EAD | Point-estimate accuracy for the two continuous-outcome models | Compared against a naive average-LGD baseline as a floor |

The full evaluation suite is implemented in `src/evaluation/metrics.py` and every metric above is written into `reports/model_validation_report.md` alongside the plot that supports it in `reports/figures/`.

---

## Assumptions and Limitations

This project is a demonstration of methodology and engineering practice, not a regulatory submission. The following assumptions and limitations are documented explicitly, as a bank's model validation function would require:

- **Proxy portfolios, not a real bank book.** Lending Club is unsecured consumer instalment credit and Home Credit is a mix of consumer and point-of-sale credit. Neither fully represents a diversified bank balance sheet spanning mortgages, corporate lending, and revolving retail credit.
- **LGD is a proxy, not a true workout LGD.** Public datasets rarely include full post-default recovery cash flow histories. LGD here is estimated from available charge-off / recovery fields, which is a simplification of the discounted, cost-inclusive workout LGD a bank would calculate from its own recovery ledger.
- **Simplified lifetime PD term structure.** As noted above, the lifetime PD extension for Stage 2/3 accounts uses a constant-hazard-rate compounding assumption rather than a full vintage curve or transition matrix, which would better capture how default risk actually evolves over a loan's life.
- **Independence assumption between PD, LGD and EAD.** The ECL formula multiplies three separately-modelled components. In reality, especially in a downturn, PD, LGD, and EAD are correlated (defaults rise and recoveries fall together), a phenomenon sometimes called "wrong-way risk." This project's macro overlay partially addresses this for PD but does not model a joint macro-conditional LGD.
- **Three discrete macro scenarios.** IFRS 9 does not mandate exactly three scenarios; some institutions use more granular, simulation-based approaches (for example, Monte Carlo over a continuous macro distribution). Three scenarios is a widely used, tractable simplification, not a requirement of the standard itself.
- **No expert overlay / post-model adjustment layer.** Real-world ECL processes typically include a governance step where model output can be manually adjusted (with documentation) to reflect risks the model cannot yet see. This project does not implement that governance layer.
- **Not validated by an independent model risk function.** The evaluation suite in this project performs the technical checks an independent validator would run, but does not substitute for genuine independent review, sign-off, and ongoing monitoring by people separate from the model's developers.

---

## Troubleshooting

### Installation issues

**`pip install xgboost` fails to build on Windows**
This almost always means pip is falling back to building from source because no prebuilt wheel matches your Python version. Upgrade pip first (`pip install --upgrade pip`), then retry; if it still fails, install the Microsoft C++ Build Tools from the Visual Studio installer and retry, or switch to the Conda install path (`environment.yml`), which ships a prebuilt binary.

**`ModuleNotFoundError: No module named 'src'` inside a notebook**
The project package was not installed in editable mode, or the notebook is running under a different kernel than the project's virtual environment. Run `pip install -e .` from the project root with the environment activated, then re-select the `ifrs9-ecl-model` kernel in Jupyter.

**SSL certificate errors on macOS when installing packages**
Run the "Install Certificates.command" script that ships inside the Python.app bundle (usually under `/Applications/Python 3.11/`), or update `certifi` explicitly: `pip install --upgrade certifi`.

### Dependency conflicts

**Conflicting `numpy` versions between `scikit-learn`, `statsmodels`, and `xgboost`**
This is why `requirements.txt` pins exact, mutually-compatible versions rather than using loose `>=` constraints. If you have modified `requirements.txt`, revert to the pinned versions first before troubleshooting further, and install into a fresh virtual environment rather than trying to resolve conflicts in place.

### Dataset problems

**Row count assertion fails after ingestion**
Almost always means the downloaded file is incomplete (a partial download) or was accidentally modified (for example, opened and re-saved in Excel, which can truncate or reformat large CSVs). Re-download the file directly from the source link and avoid opening it in any spreadsheet application before placing it in `data/raw/`.

**`KeyError` on a column during feature engineering**
Usually means you are running the Home Credit feature-engineering path against a Lending Club file, or vice versa. Check the `dataset` key in `config/config.yaml` matches the file actually present under `data/raw/`.

### Missing files

**`FileNotFoundError` for `data/external/macro_series.csv`**
The macro overlay stage requires this file and it is not bundled with the repository, since macro series are jurisdiction- and vintage-specific. See [Macroeconomic Data](#macroeconomic-data) above for the required column format.

### Runtime errors

**`MemoryError` during Home Credit feature engineering**
The auxiliary tables (particularly `bureau_balance.csv` and `installments_payments.csv`) are large. Reduce memory pressure by downcasting numeric dtypes (`pd.to_numeric(..., downcast=...)`), reading in chunks, or running on a machine with more RAM. `src/data/preprocess.py` includes a `low_memory` config flag that trades some feature richness for a smaller memory footprint.

**Calibration produces probabilities that do not sum sensibly across a portfolio**
This is expected at the account level (each account's PD is independent) but if the portfolio-level average predicted PD diverges sharply from the portfolio's actual historical default rate, first check that calibration was fit on a representative, sufficiently large sample, and that the same WOE bins used at training time are being applied at scoring time.

---

## Extending This Project

### Replacing the dataset

Add a new key under `datasets:` in `config/config.yaml` pointing to the new file location(s), and add a matching ingestion branch in `src/data/ingest.py` that maps the new dataset's raw column names onto this project's internal, dataset-agnostic schema (documented in `docs/methodology_notes.md`). Everything downstream of ingestion is dataset-agnostic and requires no further changes.

### Adding a new macroeconomic variable

Add the new series as a column in `data/external/macro_series.csv`, add its name to the `macro_variables` list in `config/config.yaml`, and re-run Stage 7. `src/macro/scenario_overlay.py` automatically includes any variable listed in the config in its regression, so no code change is required for a simple additive variable; a genuinely non-linear relationship would need a corresponding change to the regression specification in that file.

### Testing a different machine learning model

Every model module (`pd_model.py`, `lgd_model.py`, `ead_model.py`) implements a small common interface (`fit`, `predict`, `predict_proba` where relevant, `save`, `load`). Adding a new candidate model (for example, LightGBM or a neural network) means implementing that same interface in a new file and registering it in the relevant model's factory function, without touching the ECL engine, evaluation suite, or reporting code, all of which depend only on the interface, not on the specific model class.

### Integrating into a production environment

This repository is structured to make a later production integration straightforward, though it does not implement one directly:

- The `src/` package is already installable and import-safe, so it can be wrapped by a scoring service (for example, a FastAPI app that loads the serialized models and exposes a `/score` endpoint).
- Config-driven paths and thresholds mean environment-specific settings (development, UAT, production) are a matter of swapping `config.yaml`, not code changes.
- The clean separation between model training (`src/models/`) and the ECL engine (`ecl_engine.py`) means the engine can be pointed at models retrained on a production data warehouse without modification.

---

## Coding Standards and Contribution Guidelines

### Style

- Follow PEP 8. Formatting is enforced with `black` and linting with `ruff`; both are configured in `pyproject.toml`.
- All public functions carry type hints and a NumPy-style docstring (Parameters, Returns, Raises).
- No bare `except:` clauses. Catch specific exceptions and either handle or re-raise with additional context.
- Configuration values (paths, thresholds, hyperparameters) belong in `config/config.yaml`, never hardcoded in `src/`.

### Testing

- Every function in `src/` that contains non-trivial logic should have at least one corresponding test in `tests/`.
- Run the full suite with `pytest -v` before opening a pull request. `pytest --cov=src` reports coverage; the project targets at least 80 percent line coverage on `src/`.

### Branching and Pull Requests

- `main` is protected. All changes land through a pull request from a feature branch.
- Branch naming: `feature/<short-description>`, `fix/<short-description>`, or `docs/<short-description>`.
- Commit messages follow the Conventional Commits format (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`), which keeps the git history readable and enables automated changelog generation.
- Every pull request should include: a short description of the change, the reason for the change, and confirmation that `pytest` passes locally.
- Non-trivial modelling changes (a new feature, a new model, a changed staging rule) should be accompanied by a note in `docs/methodology_notes.md` explaining the rationale, so the reasoning behind a modelling choice is never only recoverable from a commit diff.

---

## Roadmap

Planned or potential future enhancements, roughly ordered by how directly they extend the current codebase:

- **Explainable AI dashboard**: an interactive SHAP-based dashboard for exploring individual account-level PD explanations, beyond the static plots currently exported to `reports/figures/`.
- **Stress testing module**: extending the three-scenario macro overlay into a configurable stress-testing tool that can run arbitrary, user-defined macro shocks beyond the built-in Baseline / Optimistic / Downturn set.
- **Model monitoring**: a scheduled job that recomputes PSI and calibration metrics against newly scored data and raises an alert when a configurable threshold is breached.
- **Containerization**: a `Dockerfile` and `docker-compose.yml` so the entire pipeline runs identically regardless of host machine, removing the installation guide's platform-specific steps entirely for anyone using the container.
- **CI/CD**: a GitHub Actions workflow (`.github/workflows/ci.yml` is scaffolded but not yet wired up) that runs linting and the test suite on every pull request, and optionally fails the build if a key metric such as OOT AUC regresses beyond a set tolerance.
- **Scoring API**: a FastAPI service wrapping the trained models for real-time or batch scoring requests.
- **Dashboard**: a Streamlit or Dash application for interactively exploring portfolio-level ECL, staging movement, and scenario sensitivity without needing to open a notebook.
- **Automated reporting**: extending `validation_report.py` to export a formatted PDF alongside the current markdown report, using the project's existing [PDF tooling conventions].
- **Cloud deployment**: reference deployment guides for running the scoring API and dashboard on AWS, GCP, or Azure.
- **Multi-portfolio support**: extending the ingestion and feature engineering layer to support additional asset classes beyond unsecured consumer credit, such as mortgages or SME lending, each with their own staging and LGD segmentation logic.

---

## References

**Accounting and regulatory standards**
- IFRS Foundation. [IFRS 9 Financial Instruments](https://www.ifrs.org/issued-standards/list-of-standards/ifrs-9-financial-instruments/).
- Basel Committee on Banking Supervision. [Guidance on credit risk and accounting for expected credit losses (BCBS 350, December 2015)](https://www.bis.org/bcbs/publ/d350.htm).

**Datasets**
- [Lending Club Loan Data, Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
- [Home Credit Default Risk, Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data).

**Library documentation**
- [pandas documentation](https://pandas.pydata.org/docs/)
- [NumPy documentation](https://numpy.org/doc/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [statsmodels documentation](https://www.statsmodels.org/stable/index.html)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [SHAP documentation](https://shap.readthedocs.io/)
- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [Optuna documentation](https://optuna.readthedocs.io/)

**Further reading on credit scoring and risk modelling**
- Thomas, L.C., *Consumer Credit Models: Pricing, Profit and Portfolios*, Oxford University Press.
- Baesens, B., Rösch, D., and Scheule, H., *Credit Risk Analytics: Measurement Techniques, Applications, and Examples in SAS*, Wiley.

---

## License

This project is released under the MIT License. See `LICENSE` for the full text.

---

## A Note on Scope

This README documents the intended, complete architecture of the project. If you are viewing this repository at an early stage of development, some modules described above may still be under construction. The [Roadmap](#roadmap) section separates confirmed future work from what is already implemented; check open issues and recent commits for the current state of any specific component.
