"""
Step 1: Comprehensive Data Quality Audit, Missingness Mechanism Testing (MNAR/MAR),
Target Distribution Diagnostics, and Multicollinearity Forensics
Dataset: UCI Communities and Crime (ID=183)
"""
import re
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
NAMES_PATH = f"{DATA_DIR}/communities.names"
DATA_PATH = f"{DATA_DIR}/communities.data"

# 1. Parse attribute names from communities.names
cols = []
with open(NAMES_PATH, "r", encoding="utf-8") as f:
    for line in f:
        m = re.match(r"@attribute\s+(\S+)\s+", line.strip())
        if m:
            cols.append(m.group(1))

print(f"Parsed {len(cols)} columns from communities.names")
df = pd.read_csv(DATA_PATH, header=None, names=cols, na_values="?")
print(f"Loaded dataset shape: {df.shape}")

# Save clean CSV with headers for downstream scripts
df.to_csv(f"{DATA_DIR}/communities_with_header.csv", index=False)

# 2. Split metadata, predictors, target
meta_cols = ["state", "county", "community", "communityname", "fold"]
target_col = "ViolentCrimesPerPop"
pred_cols = [c for c in cols if c not in meta_cols + [target_col]]
print(f"Meta cols ({len(meta_cols)}): {meta_cols}")
print(f"Predictor cols: {len(pred_cols)}, Target: {target_col}")

# 3. Duplicates & basic sanity
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate (state, communityname): {df.duplicated(subset=['state', 'communityname']).sum()}")
print(f"Unique states: {df['state'].nunique()} -> min={df['state'].min()}, max={df['state'].max()}")
print(f"Top 10 states by community count:\n{df['state'].value_counts().head(10).to_dict()}")
print(f"States with <10 communities: {(df['state'].value_counts() < 10).sum()}")

# 4. Missingness Audit
miss = df[pred_cols + [target_col]].isna().sum()
miss_nonzero = miss[miss > 0].sort_values(ascending=False)
print(f"\nColumns with missing values ({len(miss_nonzero)}):")
for col, cnt in miss_nonzero.items():
    print(f"  {col:25s}: {cnt:4d} ({cnt/len(df)*100:.2f}%)")

lemas_missing_cols = miss_nonzero[miss_nonzero > 100].index.tolist()
census_cols = [c for c in pred_cols if c not in lemas_missing_cols]
print(f"\nLEMAS high-missing cols ({len(lemas_missing_cols)})")
print(f"Complete/near-complete census cols ({len(census_cols)})")

# Check exact pattern of LEMAS missingness (is it block-missing?)
lemas_na_count_per_row = df[lemas_missing_cols].isna().sum(axis=1)
print(f"LEMAS missing count per row value_counts:\n{lemas_na_count_per_row.value_counts().to_dict()}")

# Check LemasPctOfficDrugUn (0 missing!) vs LEMAS missingness!
has_lemas = (lemas_na_count_per_row == 0).astype(int)
print("\nCross-check LemasPctOfficDrugUn when LEMAS is missing vs observed:")
print("  When LEMAS missing -> LemasPctOfficDrugUn nonzero count:",
      (df.loc[has_lemas == 0, "LemasPctOfficDrugUn"] > 0).sum(),
      "max:", df.loc[has_lemas == 0, "LemasPctOfficDrugUn"].max())
print("  When LEMAS observed -> LemasPctOfficDrugUn nonzero count:",
      (df.loc[has_lemas == 1, "LemasPctOfficDrugUn"] > 0).sum(),
      "mean:", df.loc[has_lemas == 1, "LemasPctOfficDrugUn"].mean())

# 5. Formal Hypothesis Test of Missingness Mechanism (MCAR vs MAR/MNAR)
print("\n=== Missingness Mechanism Hypothesis Tests (LEMAS Observed [n=319] vs Missing [n=1675]) ===")
test_vars = ["population", "numbUrban", "ViolentCrimesPerPop", "medIncome", "PctPopUnderPov", "PctKids2Par", "PopDens"]
miss_test_results = []
for v in test_vars:
    g1 = df.loc[has_lemas == 1, v].dropna()
    g0 = df.loc[has_lemas == 0, v].dropna()
    u_stat, p_mwu = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    t_stat, p_welch = stats.ttest_ind(g1, g0, equal_var=False)
    # Rank-biserial correlation as nonparametric effect size
    rbc = 1 - (2 * u_stat) / (len(g1) * len(g0))
    # Cohen's d
    pooled_sd = np.sqrt((g1.var(ddof=1) + g0.var(ddof=1)) / 2)
    cohen_d = (g1.mean() - g0.mean()) / pooled_sd
    res = {
        "variable": v,
        "observed_mean": round(float(g1.mean()), 4),
        "observed_median": round(float(g1.median()), 4),
        "missing_mean": round(float(g0.mean()), 4),
        "missing_median": round(float(g0.median()), 4),
        "mannwhitney_p": float(p_mwu),
        "welch_t": round(float(t_stat), 3),
        "welch_p": float(p_welch),
        "cohen_d": round(float(cohen_d), 3),
    }
    miss_test_results.append(res)
    print(f"  {v:22s} | Obs med={g1.median():.3f} (mean={g1.mean():.3f}) vs Miss med={g0.median():.3f} (mean={g0.mean():.3f}) | MWU p={p_mwu:.2e} | d={cohen_d:+.3f}")

# 6. Target Variable Diagnostics
y = df[target_col]
print("\n=== Target Variable (ViolentCrimesPerPop) Diagnostics ===")
print(f"Mean={y.mean():.4f}, SD={y.std():.4f}, Median={y.median():.4f}, IQR={y.quantile(0.75)-y.quantile(0.25):.4f}")
print(f"Min={y.min():.4f}, Max={y.max():.4f}, Skewness={y.skew():.4f}, Excess Kurtosis={y.kurt():.4f}")
print(f"Count at exact 0.00: {(y == 0.0).sum()} ({(y == 0.0).mean()*100:.2f}%)")
print(f"Count at exact 1.00 (upper 3-SD winsorized cap!): {(y == 1.0).sum()} ({(y == 1.0).mean()*100:.2f}%)")
sw_stat, sw_p = stats.shapiro(y)
print(f"Shapiro-Wilk normality test: W={sw_stat:.4f}, p={sw_p:.2e}")

# Compare candidate transformations of y
y_log = np.log1p(y)
y_sqrt = np.sqrt(y)
y_yj, yj_lambda = stats.yeojohnson(y)
print(f"After log1p(y): skew={pd.Series(y_log).skew():.4f}, kurt={pd.Series(y_log).kurt():.4f}, W={stats.shapiro(y_log)[0]:.4f}")
print(f"After sqrt(y):  skew={pd.Series(y_sqrt).skew():.4f}, kurt={pd.Series(y_sqrt).kurt():.4f}, W={stats.shapiro(y_sqrt)[0]:.4f}")
print(f"After Yeo-Johnson (lambda={yj_lambda:.4f}): skew={pd.Series(y_yj).skew():.4f}, kurt={pd.Series(y_yj).kurt():.4f}, W={stats.shapiro(y_yj)[0]:.4f}")

# 7. Multicollinearity Forensics on the 100 census features (excluding LemasPctOfficDrugUn if zero-imputed, let's check!)
# Notice census_cols currently includes LemasPctOfficDrugUn!
print("\nChecking whether LemasPctOfficDrugUn is in census_cols:", "LemasPctOfficDrugUn" in census_cols)
# Wait: LemasPctOfficDrugUn has 0 missing, and when LEMAS is missing it's ALWAYS 0! That's a classic hidden zero-imputation encoding of LEMAS!
X_100 = df[census_cols].copy()
X_100["OtherPerCap"] = X_100["OtherPerCap"].fillna(X_100["OtherPerCap"].median())
X_std = (X_100 - X_100.mean()) / X_100.std(ddof=0)

# Correlation matrix stats
corr_mat = X_100.corr().abs()
upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
pairs_95 = [(col, row, upper.loc[row, col]) for col in upper.columns for row in upper.index if upper.loc[row, col] >= 0.95]
pairs_90 = [(col, row, upper.loc[row, col]) for col in upper.columns for row in upper.index if upper.loc[row, col] >= 0.90]
pairs_80 = [(col, row, upper.loc[row, col]) for col in upper.columns for row in upper.index if upper.loc[row, col] >= 0.80]
print(f"\n=== Multicollinearity Forensics (p={X_100.shape[1]} features) ===")
print(f"Feature pairs with |r| >= 0.95: {len(pairs_95)}")
print(f"Feature pairs with |r| >= 0.90: {len(pairs_90)}")
print(f"Feature pairs with |r| >= 0.80: {len(pairs_80)}")
for a, b, r in sorted(pairs_95, key=lambda x: -x[2])[:15]:
    print(f"  |r|={r:.4f}: {b} <--> {a}")

# Eigenvalues & Condition number of signed correlation matrix (X_std^T X_std / n)
signed_corr = X_100.corr().values
eigvals = np.linalg.eigvalsh(signed_corr)
eigvals_sorted = np.sort(eigvals)[::-1]
cond_num_x = np.sqrt(eigvals_sorted[0] / eigvals_sorted[-1])
cond_num_xtx = eigvals_sorted[0] / eigvals_sorted[-1]
print(f"Largest eigenvalue: {eigvals_sorted[0]:.4f}, Smallest eigenvalue: {eigvals_sorted[-1]:.6f}")
print(f"Condition number kappa(X) = {cond_num_x:.2f}, kappa(X^T X) = {cond_num_xtx:.2f}")
print(f"Eigenvalues < 0.01 count: {(eigvals_sorted < 0.01).sum()} / {len(eigvals_sorted)}")

# Compute VIF for all 100 features
vifs = []
X_vals = X_std.values
for i, col in enumerate(X_std.columns):
    vifs.append((col, variance_inflation_factor(X_vals, i)))
vif_df = pd.DataFrame(vifs, columns=["feature", "VIF"]).sort_values("VIF", ascending=False)
print(f"\nVIF Summary:")
print(f"  VIF > 10:   {(vif_df['VIF'] > 10).sum()} / {len(vif_df)}")
print(f"  VIF > 50:   {(vif_df['VIF'] > 50).sum()} / {len(vif_df)}")
print(f"  VIF > 100:  {(vif_df['VIF'] > 100).sum()} / {len(vif_df)}")
print(f"  VIF > 500:  {(vif_df['VIF'] > 500).sum()} / {len(vif_df)}")
print(f"  Median VIF: {vif_df['VIF'].median():.2f}, Max VIF: {vif_df['VIF'].max():.2f}")
print("Top 15 VIF features:")
print(vif_df.head(15).to_string(index=False))

# Check top univariate correlations with target
target_corr = X_100.corrwith(y).sort_values(key=abs, ascending=False)
print("\nTop 15 features by |Pearson r| with ViolentCrimesPerPop:")
for feat, r in target_corr.head(15).items():
    print(f"  {feat:25s}: r = {r:+.4f}")

# Save audit summary JSON
audit_summary = {
    "n_samples": int(df.shape[0]),
    "n_total_cols": int(df.shape[1]),
    "n_predictors": int(len(pred_cols)),
    "n_lemas_missing_cols": int(len(lemas_missing_cols)),
    "n_census_cols": int(len(census_cols)),
    "n_lemas_observed_rows": int(has_lemas.sum()),
    "n_lemas_missing_rows": int((has_lemas == 0).sum()),
    "n_states": int(df["state"].nunique()),
    "target_stats": {
        "mean": round(float(y.mean()), 4),
        "sd": round(float(y.std()), 4),
        "median": round(float(y.median()), 4),
        "skew": round(float(y.skew()), 4),
        "kurt": round(float(y.kurt()), 4),
        "exact_zero_count": int((y == 0.0).sum()),
        "exact_one_count": int((y == 1.0).sum()),
        "yj_lambda": round(float(yj_lambda), 4),
        "yj_skew": round(float(pd.Series(y_yj).skew()), 4),
    },
    "multicollinearity": {
        "pairs_gt_095": len(pairs_95),
        "pairs_gt_090": len(pairs_90),
        "pairs_gt_080": len(pairs_80),
        "cond_num_X": round(float(cond_num_x), 2),
        "cond_num_XtX": round(float(cond_num_xtx), 2),
        "vif_gt_10": int((vif_df["VIF"] > 10).sum()),
        "vif_gt_50": int((vif_df["VIF"] > 50).sum()),
        "vif_gt_100": int((vif_df["VIF"] > 100).sum()),
        "vif_median": round(float(vif_df["VIF"].median()), 2),
        "vif_max": round(float(vif_df["VIF"].max()), 2),
    },
    "missing_tests": miss_test_results,
}
with open(f"{DATA_DIR}/audit_summary.json", "w", encoding="utf-8") as f:
    json.dump(audit_summary, f, indent=2, ensure_ascii=False)
vif_df.to_csv(f"{DATA_DIR}/vif_table.csv", index=False)
print("\nSaved audit_summary.json and vif_table.csv successfully.")
