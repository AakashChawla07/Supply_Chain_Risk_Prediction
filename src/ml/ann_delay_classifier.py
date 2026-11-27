"""
Feature 4: Neural network (multi-layer perceptron) late-delivery classifier.

1. Compares activation functions (ReLU, tanh, logistic/sigmoid) on a fixed architecture.
2. Compares hidden-layer architectures using the best activation.
Everything is selected on the validation set; the chosen network is evaluated on the test set.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

from common import (RANDOM_SEED, load_split, build_scaled_preprocessor, classification_metrics)

OUT_DIR = 'results/ml/ann'
ACTIVATIONS = ['relu', 'tanh', 'logistic']
ARCHITECTURES = [(32,), (64, 32), (128, 64, 32)]
BASE_ARCH = (64, 32)


def make_mlp(arch, activation):
    return MLPClassifier(hidden_layer_sizes=arch, activation=activation, solver='adam',
                         alpha=1e-4, batch_size=256, learning_rate_init=1e-3, max_iter=60,
                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
                         random_state=RANDOM_SEED)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y, (tr, va, te), _ = load_split()
    pre, dropped = build_scaled_preprocessor(X.iloc[tr])
    Xtr, Xva, Xte = pre.fit_transform(X.iloc[tr]), pre.transform(X.iloc[va]), pre.transform(X.iloc[te])
    ytr, yva, yte = y[tr], y[va], y[te]
    n_in = Xtr.shape[1]
    print(f"Input layer: {n_in} units (dropped high-cardinality: {dropped})")

    rows, models = [], {}
    def fit_eval(arch, act):
        t0 = time.time()
        m = make_mlp(arch, act).fit(Xtr, ytr)
        secs = time.time() - t0
        val_auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        rows.append({'stage': 'activation' if arch == BASE_ARCH else 'architecture',
                     'architecture': str(arch), 'activation': act, 'val_roc_auc': val_auc,
                     'epochs_run': m.n_iter_, 'fit_seconds': round(secs, 1)})
        models[(arch, act)] = m
        print(f"  arch={arch} act={act:8s} val ROC-AUC={val_auc:.4f} epochs={m.n_iter_} ({secs:.0f}s)")
        return val_auc

    print("Stage 1: activation functions")
    act_auc = {a: fit_eval(BASE_ARCH, a) for a in ACTIVATIONS}
    best_act = max(act_auc, key=act_auc.get)

    print(f"Stage 2: architectures with activation={best_act}")
    arch_auc = {BASE_ARCH: act_auc[best_act]}
    for arch in ARCHITECTURES:
        if arch != BASE_ARCH:
            arch_auc[arch] = fit_eval(arch, best_act)
    best_arch = max(arch_auc, key=arch_auc.get)
    best = models[(best_arch, best_act)]

    # test evaluation: chosen network, plus all activations for the comparison table
    test_rows = []
    for (arch, act), m in models.items():
        if arch == BASE_ARCH or (arch, act) == (best_arch, best_act):
            s = m.predict_proba(Xte)[:, 1]
            met = classification_metrics(yte, s, m.predict(Xte))
            met.update({'architecture': str(arch), 'activation': act,
                        'chosen': (arch, act) == (best_arch, best_act)})
            test_rows.append(met)
    test_df = pd.DataFrame(test_rows).drop_duplicates(subset=['architecture', 'activation'])
    sweep = pd.DataFrame(rows)
    sweep.to_csv(f"{OUT_DIR}/validation_sweep.csv", index=False)
    test_df.to_csv(f"{OUT_DIR}/test_metrics.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for act in ACTIVATIONS:
        ax[0].plot(models[(BASE_ARCH, act)].loss_curve_, label=act)
    ax[0].set_title(f'Training loss by activation, arch={BASE_ARCH}')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('log-loss'); ax[0].legend(); ax[0].grid(alpha=0.3)
    labels = [str(a) for a in arch_auc]
    ax[1].bar(labels, list(arch_auc.values()))
    ax[1].set_ylim(min(arch_auc.values()) - 0.01, max(arch_auc.values()) + 0.005)
    ax[1].set_title(f'Validation ROC-AUC by architecture ({best_act})'); ax[1].set_ylabel('ROC-AUC')
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/ann_comparison.png", dpi=120); plt.close()

    cols = ['architecture', 'activation', 'chosen', 'accuracy', 'precision', 'recall_sensitivity',
            'specificity', 'f1', 'roc_auc', 'pr_auc', 'tn', 'fp', 'fn', 'tp']
    lines = ["ANN (MLP) LATE-DELIVERY CLASSIFIER", "=" * 50,
             f"Network: input {n_in} -> hidden {best_arch} ({best_act}) -> output 1 (sigmoid). Optimizer: Adam, early stopping.",
             f"Chosen on validation: activation={best_act}, architecture={best_arch}",
             "Validation ROC-AUC by activation (arch %s): " % (BASE_ARCH,) +
             ", ".join(f"{a}={v:.4f}" for a, v in act_auc.items()),
             "Validation ROC-AUC by architecture (%s): " % best_act +
             ", ".join(f"{a}={v:.4f}" for a, v in arch_auc.items()), "",
             "Test-set metrics (threshold 0.5):",
             test_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    with open(f"{OUT_DIR}/ann_report.txt", 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == '__main__':
    main()
