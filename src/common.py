"""
Shared code used by all modelling notebooks (05_random_forest, 06_gradient_boosting,
07_comparison).

Why a separate file?
- The same input columns, data loading, preprocessing and metrics are needed by several
  notebooks. Defining them once here guarantees that every model gets IDENTICAL inputs and
  preprocessing and is evaluated with IDENTICAL metrics -> a fair comparison.
- If something has to change (e.g. a feature), it changes in one place only.

Notebooks import it with:
    import sys; sys.path.append("..")
    from src.common import X_COLS, load_data, make_preprocess, pd_metrics, lgd_metrics
"""

import numpy as np    # numerical functions (log1p, clip)
import pandas as pd   # tables (DataFrames)
from sklearn.compose import ColumnTransformer   # different preprocessing for different columns
from sklearn.pipeline import Pipeline           # chain several steps into one object
from sklearn.impute import SimpleImputer        # fill missing values
from sklearn.preprocessing import StandardScaler, OneHotEncoder  # scaling / categories -> 0/1 columns
from sklearn.metrics import (
    roc_auc_score,            # AUC: ranking quality of PDs
    roc_curve,                # true/false positive rates at every threshold (used for KS)
    average_precision_score,  # PR-AUC: precision-recall area, focuses on defaulters
    brier_score_loss,         # mean squared error of predicted probabilities
    mean_absolute_error,      # MAE for LGD
    root_mean_squared_error,  # RMSE for LGD
    r2_score,                 # R² for LGD: share of variation explained
)

# ---------------------------------------------------------------------------------------
# Model inputs (lender perspective): only borrower-reported and credit-bureau information
# known when the loan was issued. Lending Club's own risk outputs (grade, sub_grade,
# int_rate) and process decisions (verification_status, initial_list_status) are excluded.
# ---------------------------------------------------------------------------------------

# Numeric inputs
NUM_COLS = [
    "loan_amnt",              # amount requested by the borrower
    "log_annual_inc",         # log(1 + annual income) - created in load_data()
    "dti",                    # debt-to-income ratio (monthly debt payments / monthly income, %)
    "delinq_2yrs",            # number of 30+ days late payments in the last 2 years
    "fico",                   # FICO credit score (average of the low/high range, notebook 03)
    "inq_last_6mths",         # credit inquiries in the last 6 months (recent credit hunger)
    "open_acc",               # number of currently open credit lines
    "pub_rec",                # number of derogatory public records
    "log_revol_bal",          # log(1 + revolving balance, e.g. credit-card debt)
    "revol_util",             # revolving utilisation: % of available revolving credit used
    "total_acc",              # total number of credit lines ever opened
    "mort_acc",               # number of mortgage accounts (not recorded before mid-2012)
    "pub_rec_bankruptcies",   # number of bankruptcies on public record
    "emp_length",             # years of employment, 0-10 (notebook 03)
    "credit_hist_years",      # years since the first credit line (notebook 03)
]
# Categorical (text) inputs
CAT_COLS = ["home_ownership", "purpose"]
# All inputs given to the models
X_COLS = NUM_COLS + CAT_COLS


def load_data(path="../data/processed/"):
    """Load the train (2007-2014) and test (2015) sets from notebook 03 and add the
    log-transformed columns.

    np.log1p(x) = log(1 + x). Income and revolving balance are extremely right-skewed
    (a few borrowers have millions). The log compresses large values so they don't dominate,
    and the "+1" avoids log(0) for zero balances. It is a fixed formula that learns nothing
    from the data, so applying it to train and test separately cannot cause leakage.
    """
    train = pd.read_pickle(path + "train.pkl")
    test = pd.read_pickle(path + "test.pkl")
    for d in (train, test):
        d["log_annual_inc"] = np.log1p(d["annual_inc"])
        d["log_revol_bal"] = np.log1p(d["revol_bal"])
    return train, test


def make_preprocess(scale=True):
    """Build (but do not fit) the preprocessing step that turns the raw inputs into a table
    of numbers without gaps.

    Numeric columns:
      1. SimpleImputer(strategy="median") - fills missing values with the column median
         (the median is not pulled up by extreme values, unlike the mean).
         add_indicator=True adds a 0/1 column "this value was missing" for every column that
         had gaps - important for mort_acc, which LC did not record before 2012, so the model
         can treat "not recorded" differently from a real median value.
      2. StandardScaler (only if scale=True) - rescales to mean 0, standard deviation 1.
         Needed for logistic/linear regression (fair regularisation, faster convergence).
         Tree models (Random Forest, gradient boosting) don't need it: a tree only asks
         "is x above some value?", which does not depend on units -> scale=False there.

    Categorical columns:
      OneHotEncoder - models only understand numbers. Numbering categories (car=1,
      wedding=2, ...) would invent an order that doesn't exist, so instead one 0/1 column is
      created per category (purpose_car, purpose_wedding, ...).
      handle_unknown="ignore": a category never seen in training becomes all zeros instead
      of an error. sparse_output=False returns a normal (dense) table, which
      HistGradientBoosting requires.

    Leakage prevention: the medians, means/standard deviations and the list of categories
    are LEARNED when the pipeline is fitted - on the training data only - and then applied
    unchanged to validation/test data.
    """
    # Numeric steps: impute (+ missing flags), then optionally scale
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    # Apply the numeric steps to NUM_COLS and one-hot encoding to CAT_COLS
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )


def pd_metrics(y, p):
    """Evaluate predicted probabilities of default p against actual outcomes y (0/1).

    AUC   - probability that a random defaulter gets a higher PD than a random
            non-defaulter (0.5 = random, 1 = perfect ranking).
    Gini  - 2*AUC - 1, the same information on a 0-1 scale (standard in banking).
    KS    - largest gap between the true positive rate and false positive rate over all
            thresholds (max separation between defaulters and non-defaulters).
    PR-AUC- area under the precision-recall curve; random model = the default rate.
    Brier - mean squared difference between predicted probability and outcome (lower =
            better); rewards correct probability LEVELS, not just ranking.
    Mean predicted PD vs actual default rate - simple calibration check (matters because
            PD feeds directly into expected loss).
    """
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)   # false/true positive rate at every threshold
    return {
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "KS": max(tpr - fpr),
        "PR-AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Mean predicted PD": p.mean(),
        "Actual default rate": y.mean(),
    }


def lgd_metrics(y, pred):
    """Evaluate predicted LGDs against actual LGDs (defaulted loans only).

    Predictions are first clipped to [0, 1] - a loss share cannot be negative or above 100%.
    MAE  - average absolute error (0.08 = off by 8 percentage points on average).
    RMSE - square root of the average squared error; large errors count more.
    R2   - share of the variation in LGD explained by the model (0 = no better than always
           predicting the mean, negative = worse than the mean).
    """
    pred = np.clip(pred, 0, 1)
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": root_mean_squared_error(y, pred),
        "R2": r2_score(y, pred),
    }
