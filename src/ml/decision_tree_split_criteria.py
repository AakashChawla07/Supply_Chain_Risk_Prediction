"""
Feature 6: Decision tree with split criteria (information gain vs. Gini).

Trains a single decision tree twice, once with criterion='entropy'
(information gain) and once with criterion='gini', over a grid of depths.
Depth is chosen on the validation set; the chosen trees are evaluated once
on the held-out test set. The root split is also re-derived by hand so the
two impurity measures can be compared directly.

Uses the same group-aware split and preprocessing as phase9_train_models.py,
so results are directly comparable with the other classifiers.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)

RANDOM_SEED = 42
CRITERIA = ['entropy', 'gini']
DEPTHS = [2, 3, 4, 5, 6, 8, 10, 12, None]
OUT_DIR = 'results/ml/decision_tree'


# ---------- impurity measures (hand-computed, for the root-split analysis) ----------
def entropy(y):
    p = np.bincount(y, minlength=2) / len(y)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return float(1.0 - np.sum(p ** 2))


def impurity_gain(y, left_mask, measure):
    """Parent impurity minus the weighted impurity of the two child nodes."""
    n = len(y)
    y_left, y_right = y[left_mask], y[~left_mask]
    weighted_child = (len(y_left) / n) * measure(y_left) + (len(y_right) / n) * measure(y_right)
    return measure(y) - weighted_child


# ---------- data ----------
def load_and_split():
    df = pd.read_csv('data/features/dataco_features.csv')
    df_integrated = pd.read_csv('data/integrated/dataco_integrated_phase5.csv', low_memory=False,
                                usecols=['order_id'])
    assert len(df) == len(df_integrated) == 176530, "Row alignment between feature and integrated files failed"
    assert df['late_delivery_risk'].isin([0, 1]).all(), "Target has invalid values"
    assert df.isna().sum().sum() == 0, "Unexpected missing values in feature matrix"

    order_ids = df_integrated['order_id'].values
    gss = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss.split(df, groups=order_ids))
    gss_temp = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=RANDOM_SEED)
    val_rel, test_rel = next(gss_temp.split(df.iloc[temp_idx], groups=order_ids[temp_idx]))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    X = df.drop(columns=['late_delivery_risk'])
    y = df['late_delivery_risk'].values
    return X, y, train_idx, val_idx, test_idx


def build_preprocessor(X_train):
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = X_train.select_dtypes(exclude=['object']).columns.tolist()
    return ColumnTransformer([
        ('num', 'passthrough', numeric_cols),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols),
    ])


def clean_name(name):
    return name.split('__', 1)[-1]


# ---------- metrics ----------
def classification_metrics(y_true, y_prob, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall_sensitivity': recall_score(y_true, y_pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else 0.0,
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading data and splitting (group-aware, seed 42)...")
    X, y, train_idx, val_idx, test_idx = load_and_split()
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    print(f"Splits: train {len(X_train)}, val {len(X_val)}, test {len(X_test)}")

    preprocessor = build_preprocessor(X_train)
    Xtr = preprocessor.fit_transform(X_train)
    Xva = preprocessor.transform(X_val)
    Xte = preprocessor.transform(X_test)
    feature_names = [clean_name(n) for n in preprocessor.get_feature_names_out()]

    # ---- depth sweep for each criterion, selected on validation ROC-AUC ----
    sweep_rows = []
    fitted = {}
    for criterion in CRITERIA:
        for depth in DEPTHS:
            t0 = time.time()
            clf = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=RANDOM_SEED)
            clf.fit(Xtr, y_train)
            fit_seconds = time.time() - t0
            val_prob = clf.predict_proba(Xva)[:, 1]
            row = {
                'criterion': criterion,
                'max_depth': 'None' if depth is None else depth,
                'val_roc_auc': roc_auc_score(y_val, val_prob),
                'val_pr_auc': average_precision_score(y_val, val_prob),
                'depth_reached': clf.get_depth(),
                'n_leaves': clf.get_n_leaves(),
                'fit_seconds': round(fit_seconds, 3),
            }
            sweep_rows.append(row)
            fitted[(criterion, row['max_depth'])] = clf
            print(f"  {criterion:8s} depth={str(row['max_depth']):>4s}  "
                  f"val ROC-AUC={row['val_roc_auc']:.4f}  leaves={row['n_leaves']}")

    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(f"{OUT_DIR}/depth_sweep.csv", index=False)

    best = {}
    for criterion in CRITERIA:
        s = sweep[sweep['criterion'] == criterion].copy()
        s['_depth_order'] = s['max_depth'].apply(lambda d: 10**6 if d == 'None' else int(d))
        s = s.sort_values(['val_roc_auc', '_depth_order'], ascending=[False, True])
        best[criterion] = s.iloc[0]['max_depth']

    # ---- final evaluation on test set (chosen depth, trained on train only) ----
    test_rows = []
    chosen = {}
    for criterion in CRITERIA:
        clf = fitted[(criterion, best[criterion])]
        chosen[criterion] = clf
        prob = clf.predict_proba(Xte)[:, 1]
        pred = clf.predict(Xte)
        m = classification_metrics(y_test, prob, pred)
        m.update({'criterion': criterion, 'max_depth': best[criterion],
                  'n_leaves': clf.get_n_leaves(), 'depth_reached': clf.get_depth()})
        test_rows.append(m)
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(f"{OUT_DIR}/test_metrics.csv", index=False)

    # ---- root split: what each measure would pick over all candidate splits ----
    # Candidate thresholds per feature: 49 quantiles (2nd-98th percentile).
    # Categoricals are ordinal-encoded, so their thresholds are code-order cuts.
    root_rows = []
    for measure_name, measure in [('entropy', entropy), ('gini', gini)]:
        best_gain, best_split = -1.0, None
        for j, fname in enumerate(feature_names):
            col = Xtr[:, j]
            for t in np.unique(np.quantile(col, np.linspace(0.02, 0.98, 49))):
                gain = impurity_gain(y_train, col <= t, measure)
                if gain > best_gain:
                    best_gain, best_split = gain, (fname, float(t))
        fname, t = best_split
        j = feature_names.index(fname)
        left_mask = Xtr[:, j] <= t
        root_rows.append({
            'measure_used_to_pick': measure_name,
            'root_feature': fname,
            'threshold': round(t, 4),
            'info_gain_entropy': round(impurity_gain(y_train, left_mask, entropy), 5),
            'gini_decrease': round(impurity_gain(y_train, left_mask, gini), 5),
        })
    root_df = pd.DataFrame(root_rows)
    root_df.to_csv(f"{OUT_DIR}/root_split.csv", index=False)

    # ---- plots ----
    plt.figure(figsize=(7, 4.5))
    for criterion in CRITERIA:
        s = sweep[sweep['criterion'] == criterion].copy()
        xs = [d if d != 'None' else 14 for d in s['max_depth']]
        plt.plot(xs, s['val_roc_auc'], marker='o', label=criterion)
    plt.xticks([2, 3, 4, 5, 6, 8, 10, 12, 14], ['2', '3', '4', '5', '6', '8', '10', '12', 'None'])
    plt.xlabel('max_depth')
    plt.ylabel('Validation ROC-AUC')
    plt.title('Decision tree: depth sweep, entropy vs. Gini')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/depth_sweep.png", dpi=120)
    plt.close()

    for criterion in CRITERIA:
        shallow = DecisionTreeClassifier(criterion=criterion, max_depth=3, random_state=RANDOM_SEED)
        shallow.fit(Xtr, y_train)
        plt.figure(figsize=(16, 7))
        plot_tree(shallow, feature_names=feature_names, class_names=['On time', 'Late'],
                  filled=True, fontsize=7, impurity=True)
        plt.title(f"Decision tree (depth 3, criterion={criterion})")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/tree_depth3_{criterion}.png", dpi=120)
        plt.close()

    # ---- text report ----
    lines = []
    lines.append("DECISION TREE: ENTROPY (INFORMATION GAIN) vs. GINI")
    lines.append("=" * 60)
    lines.append(f"Split: train {len(X_train)}, val {len(X_val)}, test {len(X_test)} (GroupShuffleSplit by order_id, seed {RANDOM_SEED})")
    lines.append(f"Features: {len(feature_names)} (categoricals ordinal-encoded, fit on train)")
    lines.append("")
    lines.append("Depth selection (validation ROC-AUC):")
    for criterion in CRITERIA:
        lines.append(f"  {criterion}: best max_depth = {best[criterion]}")
    lines.append("")
    lines.append("Test-set metrics (threshold 0.5):")
    cols = ['criterion', 'max_depth', 'n_leaves', 'accuracy', 'precision', 'recall_sensitivity',
            'specificity', 'f1', 'roc_auc', 'pr_auc', 'tn', 'fp', 'fn', 'tp']
    lines.append(test_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    lines.append("")
    lines.append("Best root split under each measure (searched over candidate thresholds, train data):")
    lines.append(root_df.to_string(index=False))
    lines.append("")
    for criterion in CRITERIA:
        lines.append(f"Top 3 levels of the {criterion} tree (depth-3 view):")
        shallow = DecisionTreeClassifier(criterion=criterion, max_depth=3, random_state=RANDOM_SEED)
        shallow.fit(Xtr, y_train)
        lines.append(export_text(shallow, feature_names=feature_names, max_depth=3))
    lines.append("Feature importance (chosen entropy tree), top 10:")
    imp = pd.Series(chosen['entropy'].feature_importances_, index=feature_names).sort_values(ascending=False)
    lines.append(imp.head(10).to_string(float_format=lambda v: f"{v:.4f}"))

    report = "\n".join(lines)
    with open(f"{OUT_DIR}/decision_tree_report.txt", 'w') as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\nWrote outputs to {OUT_DIR}/")


if __name__ == '__main__':
    main()
