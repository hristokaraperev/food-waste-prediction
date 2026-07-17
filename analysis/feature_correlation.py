"""Feature correlation, redundancy, and target-relevance analysis.

The 48 features do not improve performance much over the pruned 20, which raises the
question of how much redundancy the full set carries. This script quantifies redundancy
among the 48 engineered features (train panel only, no test leakage) via Pearson/Spearman
correlation, hierarchical clustering, VIF, and mutual information with the target.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.patches
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_regression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "artifacts" / "train" / "train_features_final.csv"
# Only the canonical 48-feature LIST is read from the full-regime run's metadata
# (written by models/train.py, see the README's reproduction protocol).
METADATA_PATH = ROOT / "results" / "h1_full_48" / "run_metadata.json"
OUT_DIR = ROOT / "results" / "analysis"
TARGET = "waste_qty_target"
SEED = 42

# Paper-defined feature groups (same six groups as ablation/group_addition.py), used only to
# color-annotate the dendrogram-ordered heatmap: the dendrogram's own leaf order does not follow
# these groups, so annotate with a color strip rather than literal boundary lines, which would
# misleadingly imply contiguous blocks.
FEATURE_GROUPS = {
    **{f: "Raw ERP" for f in [
        "delivery_qty", "sale_qty", "delivery_count", "sale_count",
        "avg_price_in", "avg_price_out", "discount_sum",
    ]},
    **{f: "Inventory" for f in ["stock_level", "weighted_stock_age"]},
    **{f: "Supplier" for f in [
        "delivery_schedule_vol_90d", "delivery_qty_cv_90d", "price_in_vol_30d",
        "procurement_shock_30d", "discount_momentum_3d", "historical_fragility_90d",
        "days_out_of_stock", "country_del_vol_14d", "country_del_vol_90d",
        "country_macro_drop_ratio", "days_since_last_delivery",
    ]},
    **{f: "KM survival" for f in [
        "km_survival_prob", "km_hazard_rate", "km_high_risk_flag", "km_risk_tier",
    ]},
    **{f: "Weather" for f in [
        "temp_volatility_7d", "water_balance_7d", "thermal_stress_index", "dew_point_spread",
        "temp_diurnal_range", "cooling_degree_days", "wet_bulb_temp_mean", "wind_speed_max",
        "is_rainy", "is_extreme_precip", "consecutive_days_above_25c",
    ]},
    **{f: "Calendar" for f in [
        "days_since_major_holiday", "is_national_holiday", "days_to_orthodox_easter",
        "is_day_before_holiday", "is_day_after_holiday", "is_bridge_day",
        "wholesale_holiday_buildup", "is_major_name_day", "is_payday_window",
        "post_holiday_hangover_3d", "school_transition_week",
        "day_of_week_sin", "day_of_week_cos",
    ]},
}
GROUP_COLORS = {
    "Raw ERP": "#8c564b", "Inventory": "#1f77b4", "Supplier": "#ff7f0e",
    "KM survival": "#d62728", "Weather": "#2ca02c", "Calendar": "#9467bd",
}


def load_feature_list() -> list[str]:
    """Read the canonical 48-feature list from the full-regime run's metadata."""
    with open(METADATA_PATH) as f:
        meta = json.load(f)
    return meta["features"]


def main():
    """Compute correlation matrices, redundancy clusters, VIF, and mutual information.

    Outputs (results/analysis/): corr_pearson.csv, corr_spearman.csv,
    redundancy_clusters.csv, corr_heatmap.png, vif.csv, mi_target.csv.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    features = load_feature_list()
    print(f"Loaded {len(features)} canonical features from run_metadata.json")

    df = pd.read_csv(TRAIN_PATH, usecols=features + [TARGET])
    df[features] = df[features].fillna(0)
    print(f"Train panel: {len(df)} rows x {len(features)} features")

    # --- Correlation matrices ---
    print("Computing Pearson and Spearman correlation matrices...")
    corr_pearson = df[features].corr(method="pearson")
    corr_spearman = df[features].corr(method="spearman")
    corr_pearson.to_csv(OUT_DIR / "corr_pearson.csv")
    corr_spearman.to_csv(OUT_DIR / "corr_spearman.csv")

    # --- Hierarchical clustering on 1 - |spearman rho| ---
    print("Hierarchical clustering (redundancy groups)...")
    dist_arr = (1 - corr_spearman.abs()).to_numpy(copy=True)
    np.fill_diagonal(dist_arr, 0)
    dist_arr = np.clip(dist_arr, 0, None)  # guard tiny negative floating-point residue
    condensed = squareform(dist_arr, checks=False)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=0.3, criterion="distance")  # cut at |rho| > 0.7
    cluster_df = pd.DataFrame({"feature": features, "cluster_id": cluster_ids}).sort_values(
        ["cluster_id", "feature"]
    )
    cluster_df.to_csv(OUT_DIR / "redundancy_clusters.csv", index=False)

    redundant_groups = cluster_df.groupby("cluster_id").filter(lambda g: len(g) > 1)
    print("\nRedundant feature groups (|Spearman rho| > 0.7, average linkage):")
    for cid, g in redundant_groups.groupby("cluster_id"):
        print(f"  cluster {cid}: {list(g['feature'])}")

    # --- Dendrogram-ordered heatmap, with a paper-feature-group color annotation strip ---
    print("Rendering correlation heatmap with group annotations...")
    dendro = dendrogram(Z, labels=features, no_plot=True)
    order = dendro["ivl"]
    ordered_corr = corr_spearman.loc[order, order]
    group_colors_by_pos = [GROUP_COLORS[FEATURE_GROUPS[f]] for f in order]

    fig = plt.figure(figsize=(15, 12.5))
    # Narrow strip axes (left of + above the main heatmap) showing each feature's paper-defined
    # group as a color, so the reader can see how the correlation-driven clustering relates to
    # the paper's Table 1 groups without implying the dendrogram itself is group-contiguous.
    ax_top = fig.add_axes([0.12, 0.91, 0.75, 0.02])
    ax_left = fig.add_axes([0.09, 0.08, 0.02, 0.80])
    ax_main = fig.add_axes([0.12, 0.08, 0.75, 0.80])
    ax_cbar = fig.add_axes([0.89, 0.08, 0.02, 0.80])

    strip = np.arange(len(order)).reshape(1, -1)
    cmap_groups = matplotlib.colors.ListedColormap([group_colors_by_pos[i] for i in range(len(order))])
    ax_top.imshow(strip, aspect="auto", cmap=cmap_groups)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_left.imshow(strip.T, aspect="auto", cmap=cmap_groups)
    ax_left.set_xticks([])
    ax_left.set_yticks([])

    im = ax_main.imshow(ordered_corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_main.set_xticks(range(len(order)))
    ax_main.set_yticks(range(len(order)))
    ax_main.set_xticklabels(order, rotation=90, fontsize=6)
    ax_main.set_yticklabels(order, fontsize=6)
    ax_main.set_title(
        "Feature correlation (dendrogram-ordered), 48-feature train panel\n"
        "(color strips show paper-defined feature group, not dendrogram-contiguous)",
        fontsize=10,
    )
    fig.colorbar(im, cax=ax_cbar, label="Spearman rho")

    legend_handles = [
        matplotlib.patches.Patch(color=c, label=g) for g, c in GROUP_COLORS.items()
    ]
    ax_main.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(1.08, 1.15),
        fontsize=8, title="Feature group", frameon=True,
    )
    plt.savefig(OUT_DIR / "corr_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # --- VIF ---
    print("Computing VIF (may be inf for deterministic/near-duplicate features)...")
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools.tools import add_constant

    X = df[features].copy()
    # Standardize to stabilize VIF computation.
    X_std = (X - X.mean()) / X.std().replace(0, 1)
    X_std = X_std.fillna(0)
    X_const = add_constant(X_std)

    vif_rows = []
    for i, col in enumerate(features):
        try:
            vif = variance_inflation_factor(X_const.values, i + 1)  # +1 for the constant column
        except Exception:
            vif = np.nan
        vif_rows.append({"feature": col, "VIF": vif})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    vif_df.to_csv(OUT_DIR / "vif.csv", index=False)

    # --- Mutual information with target (seeded subsample) ---
    print("Computing mutual information with target (50k-row subsample)...")
    rng = np.random.RandomState(SEED)
    sample_idx = rng.choice(len(df), size=min(50_000, len(df)), replace=False)
    X_sample = df[features].iloc[sample_idx]
    y_sample = df[TARGET].iloc[sample_idx]
    mi = mutual_info_regression(X_sample, y_sample, random_state=SEED)
    spearman_target = df[features].corrwith(df[TARGET], method="spearman")

    mi_df = pd.DataFrame({
        "feature": features,
        "mutual_info": mi,
        "spearman_with_target": spearman_target.values,
    }).sort_values("mutual_info", ascending=False)
    mi_df.to_csv(OUT_DIR / "mi_target.csv", index=False)

    # --- Narrative summary ---
    top_mi = mi_df.head(10)
    inf_vif = vif_df[~np.isfinite(vif_df["VIF"])]["feature"].tolist()
    high_vif = vif_df[(vif_df["VIF"] > 10) & np.isfinite(vif_df["VIF"])]

    summary_lines = [
        "# Feature correlation & redundancy summary (train panel, 48 features)\n",
        f"- {len(redundant_groups['cluster_id'].unique())} redundant clusters "
        f"(|Spearman rho| > 0.7) covering {len(redundant_groups)} of {len(features)} features.\n",
        "## Redundant clusters\n",
    ]
    for cid, g in redundant_groups.groupby("cluster_id"):
        summary_lines.append(f"- Cluster {cid}: {', '.join(g['feature'])}\n")

    summary_lines.append("\n## VIF\n")
    summary_lines.append(
        f"- {len(inf_vif)} features have non-finite VIF (exact/near-linear dependence): "
        f"{', '.join(inf_vif) if inf_vif else 'none'}.\n"
    )
    summary_lines.append(
        f"- {len(high_vif)} additional features have VIF > 10 (high multicollinearity): "
        f"{', '.join(high_vif['feature'].tolist()) if len(high_vif) else 'none'}.\n"
    )

    summary_lines.append("\n## Top 10 features by mutual information with target\n")
    for _, row in top_mi.iterrows():
        summary_lines.append(
            f"- {row['feature']}: MI={row['mutual_info']:.4f}, "
            f"Spearman(target)={row['spearman_with_target']:.3f}\n"
        )

    with open(OUT_DIR / "summary.md", "w") as f:
        f.writelines(summary_lines)

    print(f"\nAll outputs saved to {OUT_DIR}")
    print("".join(summary_lines))


if __name__ == "__main__":
    main()
