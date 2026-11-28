import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

NUM_COLS = [
    "loan_amnt",
    "log_annual_inc",
    "dti",
    "delinq_2yrs",
    "fico",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "log_revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "emp_length",
    "credit_hist_years",
]
CAT_COLS = ["home_ownership", "purpose"]
X_COLS = NUM_COLS + CAT_COLS


def load_data(path="../data/processed/"):
    """Load train/test and add the log-transformed columns."""
    train = pd.read_pickle(path + "train.pkl")
    test = pd.read_pickle(path + "test.pkl")
    for d in (train, test):
        d["log_annual_inc"] = np.log1p(d["annual_inc"])
        d["log_revol_bal"] = np.log1p(d["revol_bal"])
    return train, test


def make_preprocess(scale=True):
    """Median imputation (+ missing indicators), optional scaling, one-hot encoding.
    Everything is learned from the data the pipeline is fitted on (no leakage)."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )


def pd_metrics(y, p):
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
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
    pred = np.clip(pred, 0, 1)
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": root_mean_squared_error(y, pred),
        "R2": r2_score(y, pred),
    }
