"""Shared helpers for the course-feature scripts (split, scaled preprocessing, metrics)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)

RANDOM_SEED = 42
FEATURES_PATH = 'data/features/dataco_features.csv'
INTEGRATED_PATH = 'data/integrated/dataco_integrated_phase5.csv'
EXPECTED_ROWS = 176530


def load_split(extra_integrated_cols=None):
    """Same group-aware 70/15/15 split (by order_id, seed 42) as phase9_train_models.py.

    Returns X (41 features), y (late_delivery_risk), (train_idx, val_idx, test_idx),
    and the integrated frame (order_id plus any extra columns requested).
    """
    df = pd.read_csv(FEATURES_PATH)
    cols = ['order_id'] + list(extra_integrated_cols or [])
    integ = pd.read_csv(INTEGRATED_PATH, low_memory=False, usecols=cols)
    assert len(df) == len(integ) == EXPECTED_ROWS, "Feature/integrated row alignment failed"
    assert df['late_delivery_risk'].isin([0, 1]).all(), "Invalid target values"
    assert df.isna().sum().sum() == 0, "Unexpected missing values in feature matrix"

    groups = integ['order_id'].values
    gss = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss.split(df, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=RANDOM_SEED)
    val_rel, test_rel = next(gss2.split(df.iloc[temp_idx], groups=groups[temp_idx]))
    idx = (train_idx, temp_idx[val_rel], temp_idx[test_rel])

    X = df.drop(columns=['late_delivery_risk'])
    y = df['late_delivery_risk'].values
    return X, y, idx, integ


def build_scaled_preprocessor(X_train, max_levels=60, exclude_numeric=()):
    """Standardize numerics, one-hot categoricals with <= max_levels levels.

    High-cardinality categoricals (order_city, order_state, ...) are dropped for the
    distance/linear/NN models because one-hot of thousands of levels is impractical and
    ordinal codes are meaningless to them. Returns (preprocessor, dropped_columns).
    """
    numeric_cols = [c for c in X_train.select_dtypes(exclude=['object']).columns if c not in exclude_numeric]
    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    keep = [c for c in cat_cols if X_train[c].nunique() <= max_levels]
    dropped = [c for c in cat_cols if c not in keep]
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), keep),
    ])
    return pre, dropped


def classification_metrics(y_true, score, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall_sensitivity': recall_score(y_true, y_pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else 0.0,
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, score),
        'pr_auc': average_precision_score(y_true, score),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }
