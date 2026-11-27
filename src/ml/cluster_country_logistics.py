"""
Feature 2: Logistics-performance clustering of destination countries.

Countries are described by logistics infrastructure (LPI), governance (WGI) and
economy (GDP, CPI) only. Late-delivery rate is deliberately NOT a clustering input;
it is used afterwards to check whether the logistics "tiers" line up with delivery
performance. Compares k-Means, hierarchical (Ward) and DBSCAN.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram

from common import RANDOM_SEED, INTEGRATED_PATH

OUT_DIR = 'results/ml/clustering'
LPI = ['lpi_overall', 'lpi_customs', 'lpi_infrastructure', 'lpi_international_shipments',
       'lpi_logistics_competence', 'lpi_tracking_tracing', 'lpi_timeliness']
WGI = ['wgi_control_corruption', 'wgi_political_stability', 'wgi_government_effectiveness',
       'wgi_voice_accountability', 'wgi_rule_of_law', 'wgi_regulatory_quality']
ECON = ['gdp', 'cpi_general']
K_RANGE = range(2, 9)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ['order_country_iso3', 'order_country', 'late_delivery_risk'] + LPI + WGI + ECON
    df = pd.read_csv(INTEGRATED_PATH, usecols=cols, low_memory=False)
    assert df[LPI + WGI + ECON].notna().all().all(), "Unexpected missing indicator values"

    g = df.groupby('order_country_iso3')
    countries = g[LPI + WGI + ECON].mean()
    countries['n_orders'] = g.size()
    countries['late_rate'] = g['late_delivery_risk'].mean()
    countries['country_name'] = g['order_country'].first()
    # Skewed economic scale: log-transform GDP so it does not dominate after scaling
    countries['log_gdp'] = np.log1p(countries['gdp'])
    # CPI is also heavily skewed (Venezuela ~3000 vs ~100 elsewhere) and would form a singleton cluster
    countries['log_cpi'] = np.log1p(countries['cpi_general'])
    # Winsorize the two skewed economic features (2nd-98th percentile) so a single
    # extreme country does not become its own cluster.
    for c in ['log_gdp', 'log_cpi']:
        lo, hi = countries[c].quantile([0.02, 0.98])
        countries[c] = countries[c].clip(lo, hi)
    feats = LPI + WGI + ['log_gdp', 'log_cpi']
    Z = StandardScaler().fit_transform(countries[feats])
    print(f"{len(countries)} countries, {len(feats)} clustering features")

    # --- k-Means: elbow + silhouette ---
    inertia, sil = {}, {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED).fit(Z)
        inertia[k], sil[k] = km.inertia_, silhouette_score(Z, km.labels_)
    # choose among k>=3 so the result is a tiering, not a trivial high/low split
    best_k = max([k for k in K_RANGE if k >= 3], key=lambda k: sil[k])
    km = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_SEED).fit(Z)
    lab_km = km.labels_

    # --- Hierarchical (Ward) at the same k ---
    lab_h = AgglomerativeClustering(n_clusters=best_k, linkage='ward').fit_predict(Z)

    # --- DBSCAN: eps grid, keep configs with >=2 clusters and <=35% noise ---
    best_db = None
    for eps in np.arange(1.0, 4.01, 0.25):
        lab = DBSCAN(eps=eps, min_samples=4).fit_predict(Z)
        n_cl, noise = len(set(lab)) - (1 if -1 in lab else 0), np.mean(lab == -1)
        if n_cl >= 2 and noise <= 0.35:
            mask = lab != -1
            s = silhouette_score(Z[mask], lab[mask])
            if best_db is None or s > best_db['sil']:
                best_db = {'eps': float(eps), 'labels': lab, 'sil': s, 'n_clusters': n_cl, 'noise': float(noise)}
    lab_db = best_db['labels'] if best_db else np.full(len(Z), -1)

    # --- order tiers by mean LPI so labels read low -> high ---
    def relabel(lab):
        means = {c: countries.loc[lab == c, 'lpi_overall'].mean() for c in set(lab) if c != -1}
        order = {c: i for i, c in enumerate(sorted(means, key=means.get))}
        return np.array([order.get(c, -1) for c in lab])
    countries['kmeans_tier'] = relabel(lab_km)
    countries['hier_tier'] = relabel(lab_h)
    countries['dbscan_cluster'] = relabel(lab_db)
    countries.to_csv(f"{OUT_DIR}/country_clusters.csv")

    # --- cluster profiles (k-Means) ---
    prof = countries.groupby('kmeans_tier').apply(lambda d: pd.Series({
        'n_countries': len(d), 'n_orders': int(d['n_orders'].sum()),
        'late_rate_order_weighted': (d['late_rate'] * d['n_orders']).sum() / d['n_orders'].sum(),
        'mean_lpi_overall': d['lpi_overall'].mean(),
        'mean_wgi_rule_of_law': d['wgi_rule_of_law'].mean(),
        'mean_wgi_political_stability': d['wgi_political_stability'].mean(),
        'median_gdp': d['gdp'].median(), 'mean_cpi': d['cpi_general'].mean(),
        'examples': ', '.join(d.sort_values('n_orders', ascending=False)['country_name'].head(4)),
    }), include_groups=False)
    prof.to_csv(f"{OUT_DIR}/kmeans_tier_profiles.csv")

    ari_kh = adjusted_rand_score(lab_km, lab_h)
    ari_kd = adjusted_rand_score(lab_km, lab_db) if best_db else float('nan')
    sil_h = silhouette_score(Z, lab_h)

    # --- plots ---
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(list(inertia), list(inertia.values()), 'o-'); ax[0].set_title('Elbow (k-Means inertia)')
    ax[0].set_xlabel('k'); ax[0].grid(alpha=0.3)
    ax[1].plot(list(sil), list(sil.values()), 'o-'); ax[1].axvline(best_k, color='r', ls='--', lw=0.8)
    ax[1].set_title('Silhouette score'); ax[1].set_xlabel('k'); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/elbow_silhouette.png", dpi=120); plt.close()

    pcs = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(Z)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, lab, title in zip(ax, [countries['kmeans_tier'], countries['hier_tier'], countries['dbscan_cluster']],
                             [f'k-Means (k={best_k})', f'Hierarchical Ward (k={best_k})',
                              'DBSCAN' + (f" (eps={best_db['eps']})" if best_db else ' (no valid config)')]):
        sc = a.scatter(pcs[:, 0], pcs[:, 1], c=lab, cmap='viridis', s=22)
        a.set_title(title); a.set_xlabel('PC1'); a.set_ylabel('PC2'); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/cluster_scatter_pca.png", dpi=120); plt.close()

    plt.figure(figsize=(14, 5))
    dendrogram(linkage(Z, method='ward'), labels=countries.index.tolist(), leaf_font_size=6,
               color_threshold=None)
    plt.title('Ward dendrogram of countries'); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/dendrogram.png", dpi=120); plt.close()

    lines = ["LOGISTICS-PERFORMANCE CLUSTERING OF COUNTRIES", "=" * 52,
             f"{len(countries)} countries; features: {len(LPI)} LPI + {len(WGI)} WGI + log GDP + log CPI (winsorized 2-98%, standardized)",
             "Late-delivery rate is NOT a clustering input; it is used only to profile the tiers.", "",
             "k-Means: silhouette by k: " + ", ".join(f"{k}:{v:.3f}" for k, v in sil.items()),
             f"  chosen k = {best_k} (best silhouette among k>=3), silhouette={sil[best_k]:.3f}",
             f"Hierarchical (Ward, k={best_k}): silhouette={sil_h:.3f}",
             (f"DBSCAN: eps={best_db['eps']}, min_samples=4 -> {best_db['n_clusters']} clusters, "
              f"{best_db['noise']:.0%} noise, silhouette (non-noise)={best_db['sil']:.3f}") if best_db else
             "DBSCAN: no eps in grid gave >=2 clusters with <=35% noise",
             f"Agreement (adjusted Rand): k-Means vs Hierarchical={ari_kh:.3f}; k-Means vs DBSCAN={ari_kd:.3f}", "",
             "k-Means tier profiles (tier 0 = lowest mean LPI):",
             prof.to_string(float_format=lambda v: f"{v:.3f}")]
    with open(f"{OUT_DIR}/clustering_report.txt", 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
