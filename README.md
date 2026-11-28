# Credit default and expected loss prediction on real consumer loans

Diploma thesis (WIP). Comparing machine-learning models for predicting
**probability of default (PD)** and **loss given default (LGD)** on ~620,000 Lending Club
consumer loans, combined into **expected loss = PD × LGD × EAD**.

## Approach
- **Data:** Lending Club accepted loans 2007–2018 ([Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)), restricted to resolved 36-month loans whose full term elapsed within the data to avoid bias.
- **Out-of-time validation:** train on loans issued 2007–2014, test on 2015, the way a lender would use the model.
- **Lender perspective:** models use only borrower and credit-bureau data. Lending Club's own grade and interest rate are excluded as inputs because they were calculated by LendingClub`s own model; the interest rate serves as an external benchmark.
- **Leakage prevention:** post-origination variables are used only to build targets; imputation and scaling are fitted on training data only.

## Results so far (test set, 2015)
| Model | PD AUC | PD Gini |
|---|---|---|
| Logistic regression (baseline) | 0.661 | 0.322 |
| Random Forest | 0.666 | 0.331 |
| Lending Club interest rate (benchmark) | 0.678 | 0.357 |

LGD proves hard to predict from origin data (R² ≈ 0 across models), which suggests recoveries depend mostly on what happens after default.

## Repository structure
- `notebooks/01_load_data` – sample construction and target definitions
- `notebooks/02_eda` – exploratory data analysis
- `notebooks/03_prepare` – cleaning and the out-of-time split
- `notebooks/04_baseline` – logistic regression (PD), linear regression (LGD)
- `notebooks/05_random_forest` – Random Forest with time-based tuning
- `src/common.py` – shared features, preprocessing and metrics
- `reports/figures/` – plots

## How to run
1. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`
2. Download `accepted_2007_to_2018Q4.csv.gz` from Kaggle into `data/raw/`
3. Run the notebooks in order.