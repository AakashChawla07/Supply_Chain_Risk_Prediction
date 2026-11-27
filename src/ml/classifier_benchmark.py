"""
Feature 5: Naive Bayes, K-NN and SVM benchmark for late-delivery risk.

Same group-aware split and scaled preprocessing for every model, so the results are
directly comparable. Logistic Regression is included as a reference point.
K-NN and the RBF SVM are fit on a random training subsample (they do not scale to
123k rows); hyperparameters are chosen on the validation set only.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import roc_auc_score, roc_curve

from common import (RANDOM_SEED, load_split, build_scaled_preprocessor, classification_metrics)

OUT_DIR = 'results/ml/classifier_benchmark'
KNN_TRAIN_N = 40000
RBF_TRAIN_N = 15000
K_GRID = [5, 15, 31, 61]
C_GRID_RBF = [0.5, 2.0]


def score_of(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.RandomState(RANDOM_SEED)
    X, y, (tr, va, te), _ = load_split()
    pre, dropped = build_scaled_preprocessor(X.iloc[tr])
    Xtr, Xva, Xte = pre.fit_transform(X.iloc[tr]), pre.transform(X.iloc[va]), pre.transform(X.iloc[te])
    ytr, yva, yte = y[tr], y[va], y[te]
    print(f"Design matrix: {Xtr.shape[1]} columns (dropped high-cardinality: {dropped})")

    results, roc_data, notes = [], {}, []

    def evaluate(name, model, fit_seconds, extra=None):
        t0 = time.time()
        s_val, s_te = score_of(model, Xva), score_of(model, Xte)
        pred_te = model.predict(Xte)
        m = classification_metrics(yte, s_te, pred_te)
        m.update({'model': name, 'val_roc_auc': roc_auc_score(yva, s_val),
                  'fit_seconds': round(fit_seconds, 1), 'score_seconds': round(time.time() - t0, 1)})
        if extra:
            m.update(extra)
        results.append(m)
        fpr, tpr, _ = roc_curve(yte, s_te)
        roc_data[name] = (fpr, tpr, m['roc_auc'])
        print(f"  {name:32s} test ROC-AUC={m['roc_auc']:.4f}  acc={m['accuracy']:.4f}  "
              f"recall={m['recall_sensitivity']:.3f}  spec={m['specificity']:.3f}")

    # --- Logistic regression (reference) ---
    t0 = time.time()
    lr = LogisticRegression(max_iter=300).fit(Xtr, ytr)
    evaluate('Logistic Regression (reference)', lr, time.time() - t0)

    # --- Gaussian Naive Bayes ---
    t0 = time.time()
    nb = GaussianNB().fit(Xtr, ytr)
    evaluate('Gaussian Naive Bayes', nb, time.time() - t0)

    # --- K-NN: choose k on a validation subsample, train on a subsample ---
    sub = rng.choice(len(Xtr), size=min(KNN_TRAIN_N, len(Xtr)), replace=False)
    val_sub = rng.choice(len(Xva), size=6000, replace=False)
    knn_scores = {}
    for k in K_GRID:
        knn_k = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(Xtr[sub], ytr[sub])
        knn_scores[k] = roc_auc_score(yva[val_sub], knn_k.predict_proba(Xva[val_sub])[:, 1])
        print(f"  KNN k={k}: val-subsample ROC-AUC={knn_scores[k]:.4f}")
    best_k = max(knn_scores, key=knn_scores.get)
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1).fit(Xtr[sub], ytr[sub])
    evaluate(f'K-NN (k={best_k}, {len(sub)//1000}k train)', knn, time.time() - t0, {'chosen_k': best_k})
    notes.append(f"K-NN k grid {K_GRID} -> chosen k={best_k} (validation subsample ROC-AUC: "
                 + ", ".join(f"{k}:{v:.4f}" for k, v in knn_scores.items()) + ")")

    # --- Linear SVM (full train) ---
    t0 = time.time()
    lsvm = LinearSVC(C=1.0, dual=False, max_iter=2000).fit(Xtr, ytr)
    evaluate('Linear SVM', lsvm, time.time() - t0)

    # --- RBF SVM (subsample), C chosen on validation subsample ---
    sub2 = rng.choice(len(Xtr), size=RBF_TRAIN_N, replace=False)
    svm_scores = {}
    for C in C_GRID_RBF:
        m_ = SVC(kernel='rbf', C=C, gamma='scale').fit(Xtr[sub2], ytr[sub2])
        svm_scores[C] = roc_auc_score(yva[val_sub], m_.decision_function(Xva[val_sub]))
        print(f"  RBF SVM C={C}: val-subsample ROC-AUC={svm_scores[C]:.4f}")
    best_C = max(svm_scores, key=svm_scores.get)
    t0 = time.time()
    rbf = SVC(kernel='rbf', C=best_C, gamma='scale').fit(Xtr[sub2], ytr[sub2])
    evaluate(f'RBF SVM (C={best_C}, {RBF_TRAIN_N//1000}k train)', rbf, time.time() - t0, {'chosen_C': best_C})
    notes.append(f"RBF SVM C grid {C_GRID_RBF} -> chosen C={best_C} (validation subsample ROC-AUC: "
                 + ", ".join(f"{k}:{v:.4f}" for k, v in svm_scores.items()) + ")")

    # --- outputs ---
    df = pd.DataFrame(results)
    cols = ['model', 'accuracy', 'precision', 'recall_sensitivity', 'specificity', 'f1', 'roc_auc',
            'pr_auc', 'val_roc_auc', 'tn', 'fp', 'fn', 'tp', 'fit_seconds', 'score_seconds']
    df[cols].to_csv(f"{OUT_DIR}/test_metrics.csv", index=False)

    plt.figure(figsize=(6.5, 5.5))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
    plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
    plt.title('ROC curves on test set'); plt.legend(fontsize=7); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/roc_curves.png", dpi=120); plt.close()

    lines = ["CLASSIFIER BENCHMARK: NAIVE BAYES, K-NN, SVM (late_delivery_risk)", "=" * 64,
             f"Split: train {len(tr)}, val {len(va)}, test {len(te)} (GroupShuffleSplit by order_id, seed {RANDOM_SEED})",
             f"Design matrix: {Xtr.shape[1]} columns; dropped high-cardinality categoricals: {dropped}",
             f"K-NN trained on {len(sub)} rows; RBF SVM on {len(sub2)} rows (subsampled for speed).", ""]
    lines += notes + ["", "Test-set metrics (default decision threshold):",
                      df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    with open(f"{OUT_DIR}/benchmark_report.txt", 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == '__main__':
    main()
