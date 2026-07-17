"""Why do the Kaplan-Meier features help in the pruned 20-feature regime but not the full 48?

Read-only over saved artifacts -- no retraining. Assembles four strands of existing
evidence into one place, each independently checkable:

  1. FEATURE-SET MEMBERSHIP (run_metadata.json of the saved runs):
     `weighted_stock_age` -- the lagged quantity-weighted stock age from which every KM
     feature is computed (paper section 3.4) -- is IN the full 48-feature set but NOT in the pruned
     20-feature set. In the pruned regime the two retained KM features
     (km_hazard_rate, km_survival_prob) are therefore the model's only carriers of the
     stock-age/perishability signal; in the full regime the model can read stock age
     directly, plus its close correlates.

  2. REDUNDANCY STRUCTURE (analysis/feature_correlation.py outputs):
     Spearman correlations of each KM feature with `weighted_stock_age` and with the
     strongest available base-feature proxy in EACH regime's base set (the new number
     this script adds: max |rho| against the pruned-18-base vs the full-44-base pool),
     plus VIF and mutual-information rows.

  3. SHAP RANK SHIFTS (saved SHAP rankings of the models/train.py runs, no retraining):
     per-KM-feature rank and mean |SHAP| in the 20- vs 48-feature regime, per model.

  4. ABLATION SIGNIFICANCE (analysis/significance_tests.py outputs):
     cluster-bootstrap CIs and per-good DM counts for the KM vs no-KM pairs.

Output: results/analysis/{feature_set_membership.csv, km_base_proxy_correlations.csv,
km_shap_rank_shift.csv, km_vif_mi.csv, km_ablation_significance.csv} and a summary.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = REPO / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "pruned_20": REPO / "results" / "h1_pruned_20",
    "full_48": REPO / "results" / "h1_full_48",
}
# Inputs produced by the sibling analysis scripts (run them first):
# corr_spearman.csv, vif.csv, mi_target.csv from analysis/feature_correlation.py;
# bootstrap_delta_ci.csv, dm_main_comparisons_summary.csv from analysis/significance_tests.py.
ANALYSIS_DIR = REPO / "results" / "analysis"

KM_FEATURES = ["km_survival_prob", "km_hazard_rate", "km_high_risk_flag", "km_risk_tier"]


def load_features(run: str) -> list[str]:
    """Read the feature list recorded in a saved run's metadata."""
    meta = json.load(open(RUNS[run] / "run_metadata.json"))
    return meta["features"]


def main() -> None:
    """Assemble the four strands of KM-mechanism evidence into CSVs and a summary.md."""
    pruned = load_features("pruned_20")
    full = load_features("full_48")
    assert len(pruned) == 20 and len(full) == 48

    # --- 1. membership -------------------------------------------------------------
    tracked = ["weighted_stock_age"] + KM_FEATURES
    membership = pd.DataFrame(
        {
            "feature": tracked,
            "in_pruned_20": [f in pruned for f in tracked],
            "in_full_48": [f in full for f in tracked],
        }
    )
    membership.to_csv(OUT / "feature_set_membership.csv", index=False)
    print(membership.to_string(index=False), "\n")
    assert not membership.loc[0, "in_pruned_20"] and membership.loc[0, "in_full_48"], (
        "mechanism premise broken: expected weighted_stock_age in full-48 only"
    )

    # --- 2. redundancy: best base-set proxy per regime ------------------------------
    corr = pd.read_csv(ANALYSIS_DIR / "corr_spearman.csv", index_col=0)
    pruned_base = [f for f in pruned if f not in KM_FEATURES]  # 18 features
    full_base = [f for f in full if f not in KM_FEATURES]  # 44 features
    rows = []
    for km in KM_FEATURES:
        s = corr.loc[km].drop(labels=[km])
        for pool_name, pool in [("pruned_18_base", pruned_base), ("full_44_base", full_base)]:
            sp = s[[c for c in pool if c in s.index]].astype(float)
            best = sp.abs().idxmax()
            rows.append(
                {
                    "km_feature": km,
                    "base_pool": pool_name,
                    "best_proxy": best,
                    "spearman_rho": sp[best],
                    "abs_rho": abs(sp[best]),
                    "rho_weighted_stock_age": corr.loc[km, "weighted_stock_age"],
                }
            )
    proxy = pd.DataFrame(rows)
    proxy.to_csv(OUT / "km_base_proxy_correlations.csv", index=False)
    print(proxy.to_string(index=False), "\n")

    vif = pd.read_csv(ANALYSIS_DIR / "vif.csv")
    mi = pd.read_csv(ANALYSIS_DIR / "mi_target.csv")
    vif_col = [c for c in vif.columns if c.lower() in ("vif", "vif_value")][0]
    feat_col_v = [c for c in vif.columns if "feat" in c.lower()][0]
    feat_col_m = [c for c in mi.columns if "feat" in c.lower()][0]
    mi_col = [c for c in mi.columns if c.lower().startswith("mi") or "mutual" in c.lower()][0]
    mi = mi.sort_values(mi_col, ascending=False).reset_index(drop=True)
    mi["mi_rank"] = mi.index + 1
    vif_mi = (
        vif[vif[feat_col_v].isin(KM_FEATURES)][[feat_col_v, vif_col]]
        .rename(columns={feat_col_v: "feature", vif_col: "vif"})
        .merge(
            mi[mi[feat_col_m].isin(KM_FEATURES)][[feat_col_m, mi_col, "mi_rank"]].rename(
                columns={feat_col_m: "feature", mi_col: "mi"}
            ),
            on="feature",
        )
    )
    vif_mi.to_csv(OUT / "km_vif_mi.csv", index=False)
    print(vif_mi.to_string(index=False), "\n")

    # --- 3. SHAP rank shifts ---------------------------------------------------------
    shap_rows = []
    for run in RUNS:
        for model in ["xgb", "lgb", "rf"]:
            imp = pd.read_csv(RUNS[run] / "shap" / f"shap_importance_{model}.csv")
            for km in KM_FEATURES:
                r = imp[imp["feature"] == km]
                shap_rows.append(
                    {
                        "regime": run,
                        "model": model,
                        "feature": km,
                        "rank": int(r["rank"].iloc[0]) if len(r) else np.nan,
                        "mean_abs_shap": float(r["mean_abs_shap"].iloc[0]) if len(r) else np.nan,
                        "n_features_in_regime": 20 if run == "pruned_20" else 48,
                    }
                )
    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(OUT / "km_shap_rank_shift.csv", index=False)
    pivot = shap_df.pivot_table(index=["feature", "model"], columns="regime", values="rank")
    print(pivot.to_string(), "\n")

    # --- 4. ablation significance (from analysis/significance_tests.py) ----------------
    boot = pd.read_csv(ANALYSIS_DIR / "bootstrap_delta_ci.csv")
    dm = pd.read_csv(ANALYSIS_DIR / "dm_main_comparisons_summary.csv")
    abl_boot = boot[boot["family"].str.startswith("D_km_ablation")]
    abl_dm = dm[dm["family"].str.startswith("D_km_ablation")]
    abl = abl_boot.merge(
        abl_dm[["comparison", "n_goods", "a_better_raw", "b_better_raw", "no_diff_raw", "a_better_bh", "b_better_bh"]],
        on="comparison",
    )
    abl["delta_ci_excludes_zero"] = (abl["delta_lo"] > 0) | (abl["delta_hi"] < 0)
    abl.to_csv(OUT / "km_ablation_significance.csv", index=False)
    print(
        abl[["comparison", "delta", "delta_lo", "delta_hi", "delta_ci_excludes_zero",
             "a_better_raw", "b_better_raw"]].round(3).to_string(index=False)
    )

    # --- summary.md -------------------------------------------------------------------
    km_in_pruned = [f for f in KM_FEATURES if f in pruned]
    lines = [
        "# KM mechanism evidence summary (auto-generated, read-only over saved artifacts)",
        "",
        "1. `weighted_stock_age` (the input from which all four KM features are computed) is "
        f"in the full-48 set: {membership.loc[0, 'in_full_48']}; in the pruned-20 set: "
        f"{membership.loc[0, 'in_pruned_20']}. KM features retained in the pruned set: "
        f"{', '.join(km_in_pruned) if km_in_pruned else 'none'}.",
        "",
        "2. Best base-set Spearman proxy for each KM feature (abs rho, pruned-18 vs full-44):",
    ]
    for km in KM_FEATURES:
        p = proxy[(proxy.km_feature == km) & (proxy.base_pool == "pruned_18_base")].iloc[0]
        f = proxy[(proxy.km_feature == km) & (proxy.base_pool == "full_44_base")].iloc[0]
        lines.append(
            f"   - {km}: pruned best |rho|={p.abs_rho:.3f} ({p.best_proxy}) vs "
            f"full best |rho|={f.abs_rho:.3f} ({f.best_proxy})"
        )
    lines += [
        "",
        "3. SHAP rank shifts (see km_shap_rank_shift.csv) and 4. ablation significance "
        "(km_ablation_significance.csv) written alongside.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote evidence CSVs + summary.md to {OUT}")


if __name__ == "__main__":
    main()
