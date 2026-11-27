"""
Feature 1: Delivery delay (days) prediction with the syllabus regression family.

Models: Dummy mean, Simple LR (scheduled days only), Multiple LR, Polynomial (degree 2 on a core
numeric subset), Ridge and Lasso (on the polynomial design), plus XGBoost for reference.
Weather (Open-Meteo, cached JSONs) is joined on DataCo store coordinates (rounded to 0.1 deg, the
grid used by clean_open_meteo.py) + order date. The cache covers only part of the coordinates, so
unmatched rows are median-imputed; the matched share is printed and written to the report.
Metrics: MAE, RMSE, R^2, Pearson correlation. Hyperparameters are chosen on validation RMSE.

The delay target is max(0, 'Days for shipping (real)' - days_shipping_scheduled), the same
definition as train_delay_regression.py. 'Days for shipping (real)' is NOT in the repo's cleaned
data, so the raw DataCo CSV must be supplied (default path below).

Usage:
  python src/ml/delay_regression_linear.py [--raw-path PATH] [--out-dir DIR]
"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from xgboost import XGBRegressor

from common import RANDOM_SEED, load_split

DEFAULT_RAW = 'data/raw/dataco/DataCoSupplyChainDataset.csv'
WEATHER_DIR = 'data/external/environmental/open_meteo/raw'
WEATHER_COLS = ['weather_temp_mean', 'weather_precip', 'weather_wind_max', 'weather_snow']
POLY_CORE = ['days_shipping_scheduled', 'diesel_price_usd_per_liter', 'lpi_overall',
             'wgi_political_stability', 'order_item_quantity'] + WEATHER_COLS
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
LASSO_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1]


def load_weather():
    frames = []
    for f in glob.glob(f'{WEATHER_DIR}/*.json'):
        j = json.load(open(f))
        d = j['daily']
        w = pd.DataFrame({
            'date': pd.to_datetime(d['time']),
            'weather_temp_mean': d['temperature_2m_mean'], 'weather_precip': d['precipitation_sum'],
            'weather_wind_max': d['wind_speed_10m_max'], 'weather_snow': d['snowfall_sum']})
        w['lat1'], w['lon1'] = round(j['requested_latitude'], 1), round(j['requested_longitude'], 1)
        frames.append(w)
    return pd.concat(frames, ignore_index=True).drop_duplicates(['lat1', 'lon1', 'date'])


def metrics(y_true, y_pred):
    y_pred = np.maximum(0, y_pred)  # a delay cannot be negative
    return {'mae': mean_absolute_error(y_true, y_pred),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'r2': r2_score(y_true, y_pred),
            'pearson_r': float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else 0.0,
            'within_1_day': float(np.mean(np.abs(y_true - y_pred) <= 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-path', default=DEFAULT_RAW)
    ap.add_argument('--out-dir', default='results/ml/delay_regression')
    args = ap.parse_args()
    if not os.path.exists(args.raw_path):
        sys.exit(f"Raw DataCo file not found: {args.raw_path}\n"
                 "It holds 'Days for shipping (real)', which is needed to build the delay target "
                 "and is not part of the repo's cleaned data. Place the Kaggle DataCo CSV there "
                 "(or pass --raw-path) and rerun.")
    os.makedirs(args.out_dir, exist_ok=True)

    X, _, (tr, va, te), integ = load_split(['order_item_id', 'order_date', 'latitude', 'longitude',
                                            'days_shipping_scheduled'])
    # --- delay target ---
    raw = pd.read_csv(args.raw_path, usecols=['Order Item Id', 'Days for shipping (real)'], encoding='latin1')
    merged = integ[['order_item_id', 'days_shipping_scheduled']].merge(
        raw, left_on='order_item_id', right_on='Order Item Id', how='left')
    assert len(merged) == len(integ), "Target merge changed the row count (duplicate order_item_id?)"
    y = np.maximum(0, merged['Days for shipping (real)'] - merged['days_shipping_scheduled']).values
    assert not np.isnan(y).any(), "Missing delay targets after merge"

    # --- weather features (store coordinates + order date) ---
    w = load_weather()
    keys = pd.DataFrame({'lat1': integ['latitude'].round(1), 'lon1': integ['longitude'].round(1),
                         'date': pd.to_datetime(integ['order_date']).dt.normalize()})
    wj = keys.merge(w, on=['lat1', 'lon1', 'date'], how='left')
    assert len(wj) == len(X)
    for c in WEATHER_COLS:
        X[c] = wj[c].values
    match = X[WEATHER_COLS[0]].notna().mean()
    print(f"Weather matched for {match:.1%} of rows (rest median-imputed from train)")

    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]

    numeric_all = Xtr.select_dtypes(exclude=['object']).columns.tolist()
    cat_low = [c for c in Xtr.select_dtypes(include=['object']).columns if Xtr[c].nunique() <= 60]
    numeric_rest = [c for c in numeric_all if c not in POLY_CORE]
    num_pipe = lambda: Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
    onehot = lambda: OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    linear_design = lambda: ColumnTransformer([('num', num_pipe(), numeric_all), ('cat', onehot(), cat_low)])
    poly_design = lambda: ColumnTransformer([
        ('poly', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                           ('pf', PolynomialFeatures(degree=2, include_bias=False)),
                           ('sc2', StandardScaler())]), POLY_CORE),
        ('num', num_pipe(), numeric_rest), ('cat', onehot(), cat_low)])
    simple_design = lambda: ColumnTransformer([('s', StandardScaler(), ['days_shipping_scheduled'])])

    def val_rmse(pipe):
        pipe.fit(Xtr, ytr)
        return metrics(yva, pipe.predict(Xva))['rmse']

    rows, fitted = [], {}
    def run(name, pipe, extra=None):
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        secs = time.time() - t0
        mv, mt = metrics(yva, pipe.predict(Xva)), metrics(yte, pipe.predict(Xte))
        rows.append({'model': name, **{f'test_{k}': v for k, v in mt.items()},
                     'val_rmse': mv['rmse'], 'fit_seconds': round(secs, 1), **(extra or {})})
        fitted[name] = pipe
        print(f"  {name:34s} test RMSE={mt['rmse']:.4f} MAE={mt['mae']:.4f} R2={mt['r2']:.4f} r={mt['pearson_r']:.3f}")

    run('Dummy (train mean)', Pipeline([('d', simple_design()), ('m', DummyRegressor())]))
    run('Simple linear (scheduled days)', Pipeline([('d', simple_design()), ('m', LinearRegression())]))
    run('Multiple linear', Pipeline([('d', linear_design()), ('m', LinearRegression())]))
    run('Polynomial (deg 2, core features)', Pipeline([('d', poly_design()), ('m', LinearRegression())]))

    ridge_val = {a: val_rmse(Pipeline([('d', poly_design()), ('m', Ridge(alpha=a))])) for a in RIDGE_ALPHAS}
    a_r = min(ridge_val, key=ridge_val.get)
    run(f'Ridge (alpha={a_r}, poly design)', Pipeline([('d', poly_design()), ('m', Ridge(alpha=a_r))]),
        {'chosen_alpha': a_r})
    lasso_val = {a: val_rmse(Pipeline([('d', poly_design()), ('m', Lasso(alpha=a, max_iter=5000))]))
                 for a in LASSO_ALPHAS}
    a_l = min(lasso_val, key=lasso_val.get)
    lasso_pipe = Pipeline([('d', poly_design()), ('m', Lasso(alpha=a_l, max_iter=5000))])
    run(f'Lasso (alpha={a_l}, poly design)', lasso_pipe, {'chosen_alpha': a_l})
    run('XGBoost (reference)', Pipeline([('d', linear_design()), ('m', XGBRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_SEED, n_jobs=-1))]))

    res = pd.DataFrame(rows)
    res.to_csv(f"{args.out_dir}/regression_metrics.csv", index=False)

    # coefficients of multiple LR and Lasso sparsity
    ml = fitted['Multiple linear']
    names = [n.split('__', 1)[-1] for n in ml.named_steps['d'].get_feature_names_out()]
    coef = pd.Series(ml.named_steps['m'].coef_, index=names)
    coef.reindex(coef.abs().sort_values(ascending=False).index).to_csv(f"{args.out_dir}/multiple_lr_coefficients.csv",
                                                                        header=['standardized_coef'])
    lcoef = lasso_pipe.named_steps['m'].coef_
    lines = ["DELAY-DAYS REGRESSION (linear family)", "=" * 50,
             f"Target: max(0, real - scheduled shipping days). Split: train {len(tr)}, val {len(va)}, test {len(te)}.",
             f"Weather matched for {match:.1%} of rows. Target mean={y.mean():.3f}, share with delay>0={np.mean(y > 0):.3f}",
             f"Ridge alpha by validation RMSE: " + ", ".join(f"{a}:{v:.4f}" for a, v in ridge_val.items()),
             f"Lasso alpha by validation RMSE: " + ", ".join(f"{a}:{v:.4f}" for a, v in lasso_val.items()),
             f"Lasso kept {int((lcoef != 0).sum())} of {len(lcoef)} coefficients (alpha={a_l})", "",
             "Test metrics (predictions clamped at 0):",
             res[['model', 'test_mae', 'test_rmse', 'test_r2', 'test_pearson_r', 'test_within_1_day',
                  'val_rmse', 'fit_seconds']].to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             "Top 10 multiple-LR standardized coefficients:",
             coef.reindex(coef.abs().sort_values(ascending=False).index).head(10).to_string(float_format=lambda v: f"{v:.4f}")]
    with open(f"{args.out_dir}/regression_report.txt", 'w') as f:
        f.write("\n".join(lines) + "\n")

    best = res.loc[res['test_rmse'].idxmin(), 'model']
    pred = np.maximum(0, fitted[best].predict(Xte))
    plt.figure(figsize=(5, 5))
    plt.scatter(yte + np.random.RandomState(0).uniform(-.1, .1, len(yte)), pred, s=4, alpha=0.2)
    plt.xlabel('Actual delay days'); plt.ylabel('Predicted'); plt.title(f'{best}\n(test set)')
    plt.tight_layout(); plt.savefig(f"{args.out_dir}/pred_vs_actual.png", dpi=120); plt.close()
    print("\n" + "\n".join(lines))


if __name__ == '__main__':
    main()
