"""
Step 2: Core Statistical Modeling Experiments (Leak-Free Pipelines)
Models: OLS, Ridge (L2), Lasso (L1, min & 1-SE), Elastic Net (L1+L2), PCR (PCA+OLS), Huber (Robust)
Evaluations:
  1. Random 5-Fold CV vs. Spatial State-Grouped 5-Fold CV (GroupKFold)
  2. Preprocessing Ablation: 99 Pure Census vs. +has_lemas_survey vs. +LemasPctOfficDrugUn
  3. Dual-Track LEMAS Subcohort (n=319): Census-Only (99) vs. Census+LEMAS (122)
  4. OLS Sign-Flip & Variance-Inflation Forensics
  5. Regularization Path Data & Grouping Effect
  6. Paired Statistical Significance Tests (Paired t-test & Wilcoxon signed-rank)
"""
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

df = pd.read_csv(f"{DATA_DIR}/communities_with_header.csv")
meta_cols = ["state", "county", "community", "communityname", "fold"]
target_col = "ViolentCrimesPerPop"
pred_cols = [c for c in df.columns if c not in meta_cols + [target_col]]

# Identify 22 block-missing LEMAS cols and 1 silently zero-imputed LEMAS col
lemas_missing_cols = [c for c in pred_cols if df[c].isna().sum() > 100]
pure_census_cols = [c for c in pred_cols if c not in lemas_missing_cols and c != "LemasPctOfficDrugUn"]
has_lemas = (df[lemas_missing_cols].isna().sum(axis=1) == 0).astype(int)
df["has_lemas_survey"] = has_lemas

print(f"Pure census cols: {len(pure_census_cols)}, LEMAS missing cols: {len(lemas_missing_cols)}")

y = df[target_col].values
groups = df["state"].values

# Main feature set: 99 pure census + has_lemas_survey (binary indicator, unscaled!)
X_main = df[pure_census_cols + ["has_lemas_survey"]].copy()
cont_cols = pure_census_cols
bin_cols = ["has_lemas_survey"]

def make_prep(continuous_cols, binary_cols=None):
    transformers = [
        ("cont", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), continuous_cols)
    ]
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    return ColumnTransformer(transformers)

# Helper: evaluate fixed pipeline across CV folds, return fold metrics + oof predictions
def eval_cv(pipe, X_df, y_arr, cv_splitter, groups_arr=None):
    mses, rmses, maes, r2s = [], [], [], []
    oof = np.zeros_like(y_arr, dtype=float)
    splits = list(cv_splitter.split(X_df, y_arr, groups_arr))
    for tr_idx, te_idx in splits:
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y_arr[tr_idx], y_arr[te_idx]
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        oof[te_idx] = preds
        mse = mean_squared_error(y_te, preds)
        mses.append(mse)
        rmses.append(np.sqrt(mse))
        maes.append(mean_absolute_error(y_te, preds))
        r2s.append(r2_score(y_te, preds))
    return {
        "fold_mse": [float(v) for v in mses],
        "mse_mean": float(np.mean(mses)),
        "mse_sd": float(np.std(mses, ddof=1)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_sd": float(np.std(rmses, ddof=1)),
        "mae_mean": float(np.mean(maes)),
        "mae_sd": float(np.std(maes, ddof=1)),
        "r2_mean": float(np.mean(r2s)),
        "r2_sd": float(np.std(r2s, ddof=1)),
        "oof_rmse": float(np.sqrt(mean_squared_error(y_arr, oof))),
        "oof_mae": float(mean_absolute_error(y_arr, oof)),
        "oof_r2": float(r2_score(y_arr, oof)),
        "neg_pred_count": int((oof < 0).sum()),
        "gt1_pred_count": int((oof > 1).sum()),
        "oof_preds": oof,
    }

# ==============================================================================
# PART A: Coarse-to-Fine Hyperparameter Tuning on Random 5-Fold CV
# ==============================================================================
cv_rand = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_group = GroupKFold(n_splits=5)

print("\n=== Tuning Ridge (L2) ===")
ridge_alphas = np.logspace(-2, 4.5, 66)
ridge_curve = []
for a in ridge_alphas:
    pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", Ridge(alpha=a))])
    res = eval_cv(pipe, X_main, y, cv_rand)
    ridge_curve.append({"alpha": float(a), "mse_mean": res["mse_mean"], "mse_se": res["mse_sd"] / np.sqrt(5)})
ridge_df = pd.DataFrame(ridge_curve)
best_ridge_row = ridge_df.loc[ridge_df["mse_mean"].idxmin()]
best_ridge_alpha = float(best_ridge_row["alpha"])
# 1-SE rule for Ridge: largest alpha with mse_mean <= min_mse + se_at_min
ridge_1se_thresh = best_ridge_row["mse_mean"] + best_ridge_row["mse_se"]
ridge_1se_alpha = float(ridge_df[ridge_df["mse_mean"] <= ridge_1se_thresh]["alpha"].max())
print(f"Best Ridge alpha={best_ridge_alpha:.3f} (MSE={best_ridge_row['mse_mean']:.6f}), 1-SE alpha={ridge_1se_alpha:.3f}")

print("\n=== Tuning Lasso (L1) ===")
lasso_alphas = np.logspace(-4.5, -0.5, 65)
lasso_curve = []
for a in lasso_alphas:
    pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", Lasso(alpha=a, max_iter=30000))])
    res = eval_cv(pipe, X_main, y, cv_rand)
    # Fit on full data to count nonzero coefs for curve display
    pipe.fit(X_main, y)
    nnz = int(np.sum(np.abs(pipe.named_steps["model"].coef_) > 1e-8))
    lasso_curve.append({"alpha": float(a), "mse_mean": res["mse_mean"], "mse_se": res["mse_sd"] / np.sqrt(5), "nnz": nnz})
lasso_df = pd.DataFrame(lasso_curve)
best_lasso_row = lasso_df.loc[lasso_df["mse_mean"].idxmin()]
best_lasso_alpha = float(best_lasso_row["alpha"])
lasso_1se_thresh = best_lasso_row["mse_mean"] + best_lasso_row["mse_se"]
lasso_1se_row = lasso_df[lasso_df["mse_mean"] <= lasso_1se_thresh].sort_values("alpha", ascending=False).iloc[0]
lasso_1se_alpha = float(lasso_1se_row["alpha"])
print(f"Best Lasso alpha_min={best_lasso_alpha:.6f} (MSE={best_lasso_row['mse_mean']:.6f}, nnz={int(best_lasso_row['nnz'])})")
print(f"1-SE Lasso alpha_1se={lasso_1se_alpha:.6f} (MSE={lasso_1se_row['mse_mean']:.6f}, nnz={int(lasso_1se_row['nnz'])})")

print("\n=== Tuning ElasticNet (L1+L2) 2D Grid ===")
en_alphas = np.logspace(-4, -0.5, 25)
en_l1_ratios = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]
en_curve = []
for l1 in en_l1_ratios:
    for a in en_alphas:
        pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", ElasticNet(alpha=a, l1_ratio=l1, max_iter=30000))])
        res = eval_cv(pipe, X_main, y, cv_rand)
        en_curve.append({"alpha": float(a), "l1_ratio": float(l1), "mse_mean": res["mse_mean"], "mse_se": res["mse_sd"] / np.sqrt(5)})
en_df = pd.DataFrame(en_curve)
best_en_row = en_df.loc[en_df["mse_mean"].idxmin()]
best_en_alpha = float(best_en_row["alpha"])
best_en_l1 = float(best_en_row["l1_ratio"])
print(f"Best ElasticNet alpha={best_en_alpha:.6f}, l1_ratio={best_en_l1:.2f} (MSE={best_en_row['mse_mean']:.6f})")

# Fine-tune ElasticNet around optimum
fine_alphas = np.linspace(max(1e-4, best_en_alpha * 0.4), best_en_alpha * 2.2, 15)
fine_l1s = sorted(set([max(0.01, round(best_en_l1 + d, 2)) for d in [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15] if 0.01 <= best_en_l1 + d <= 0.99]))
for l1 in fine_l1s:
    for a in fine_alphas:
        pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", ElasticNet(alpha=a, l1_ratio=l1, max_iter=30000))])
        res = eval_cv(pipe, X_main, y, cv_rand)
        if res["mse_mean"] < best_en_row["mse_mean"]:
            best_en_row = {"alpha": float(a), "l1_ratio": float(l1), "mse_mean": res["mse_mean"], "mse_se": res["mse_sd"] / np.sqrt(5)}
            best_en_alpha = float(a)
            best_en_l1 = float(l1)
print(f"Fine-tuned ElasticNet alpha={best_en_alpha:.6f}, l1_ratio={best_en_l1:.2f} (MSE={best_en_row['mse_mean']:.6f})")

print("\n=== Tuning PCR (PCA + OLS) ===")
pcr_ks = list(range(5, 96, 5)) + [99]
pcr_curve = []
for k in pcr_ks:
    pipe = Pipeline([
        ("prep", make_prep(cont_cols, bin_cols)),
        ("pca", PCA(n_components=k, random_state=SEED)),
        ("model", LinearRegression())
    ])
    res = eval_cv(pipe, X_main, y, cv_rand)
    pcr_curve.append({"n_components": int(k), "mse_mean": res["mse_mean"], "mse_se": res["mse_sd"] / np.sqrt(5)})
pcr_df = pd.DataFrame(pcr_curve)
best_pcr_k = int(pcr_df.loc[pcr_df["mse_mean"].idxmin(), "n_components"])
print(f"Best PCR n_components={best_pcr_k} (MSE={pcr_df['mse_mean'].min():.6f})")

print("\n=== Tuning HuberRegressor (Robust) ===")
huber_alphas = np.logspace(-1, 3, 17)
best_huber_alpha, best_huber_mse = None, 1e9
for a in huber_alphas:
    pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", HuberRegressor(alpha=a, epsilon=1.35, max_iter=5000))])
    res = eval_cv(pipe, X_main, y, cv_rand)
    if res["mse_mean"] < best_huber_mse:
        best_huber_mse = res["mse_mean"]
        best_huber_alpha = float(a)
print(f"Best Huber alpha={best_huber_alpha:.3f} (MSE={best_huber_mse:.6f})")

# ==============================================================================
# PART B: Full Evaluation under Random 5-Fold CV AND Spatial State GroupKFold
# ==============================================================================
models_spec = {
    "OLS": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", LinearRegression())]),
    "Ridge (L2)": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", Ridge(alpha=best_ridge_alpha))]),
    "Lasso (min)": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", Lasso(alpha=best_lasso_alpha, max_iter=30000))]),
    "Lasso (1-SE)": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", Lasso(alpha=lasso_1se_alpha, max_iter=30000))]),
    "ElasticNet": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", ElasticNet(alpha=best_en_alpha, l1_ratio=best_en_l1, max_iter=30000))]),
    "PCR (PCA+OLS)": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("pca", PCA(n_components=best_pcr_k, random_state=SEED)), ("model", LinearRegression())]),
    "Huber (Robust)": Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", HuberRegressor(alpha=best_huber_alpha, epsilon=1.35, max_iter=5000))]),
}

print("\n=== Summary Table: Random 5-Fold CV vs. State-Grouped 5-Fold CV ===")
summary_rows = []
oof_dict_rand = {}
oof_dict_group = {}
coef_table = pd.DataFrame({"feature": cont_cols + bin_cols})

for name, pipe in models_spec.items():
    r_rand = eval_cv(pipe, X_main, y, cv_rand)
    r_grp = eval_cv(pipe, X_main, y, cv_group, groups)
    oof_dict_rand[name] = r_rand["oof_preds"]
    oof_dict_group[name] = r_grp["oof_preds"]

    # Fit on full data for non-zero count & coefficients
    pipe.fit(X_main, y)
    if name != "PCR (PCA+OLS)":
        coefs = pipe.named_steps["model"].coef_
        nnz = int(np.sum(np.abs(coefs) > 1e-8))
        coef_table[name] = coefs
    else:
        nnz = best_pcr_k

    summary_rows.append({
        "Model": name,
        "Active_Features": nnz,
        "Rand_MSE_mean": r_rand["mse_mean"],
        "Rand_MSE_sd": r_rand["mse_sd"],
        "Rand_RMSE_mean": r_rand["rmse_mean"],
        "Rand_RMSE_sd": r_rand["rmse_sd"],
        "Rand_MAE_mean": r_rand["mae_mean"],
        "Rand_R2_mean": r_rand["r2_mean"],
        "Rand_R2_sd": r_rand["r2_sd"],
        "Rand_NegPreds": r_rand["neg_pred_count"],
        "Group_MSE_mean": r_grp["mse_mean"],
        "Group_MSE_sd": r_grp["mse_sd"],
        "Group_RMSE_mean": r_grp["rmse_mean"],
        "Group_RMSE_sd": r_grp["rmse_sd"],
        "Group_MAE_mean": r_grp["mae_mean"],
        "Group_R2_mean": r_grp["r2_mean"],
        "Group_R2_sd": r_grp["r2_sd"],
        "RMSE_Gap_Pct": (r_grp["rmse_mean"] - r_rand["rmse_mean"]) / r_rand["rmse_mean"] * 100,
    })
    print(f"{name:15s} | k={nnz:3d} | Rand RMSE={r_rand['rmse_mean']:.4f}±{r_rand['rmse_sd']:.4f} (R2={r_rand['r2_mean']:.4f}, Neg={r_rand['neg_pred_count']:3d}) | Group RMSE={r_grp['rmse_mean']:.4f}±{r_grp['rmse_sd']:.4f} (R2={r_grp['r2_mean']:.4f}, Gap={((r_grp['rmse_mean']-r_rand['rmse_mean'])/r_rand['rmse_mean']*100):+.2f}%)")

# ==============================================================================
# PART C: Nested Cross-Validation Verification (Unbiased Generalization Check)
# ==============================================================================
print("\n=== Nested 5x5 Cross-Validation Verification (Zero Selection Bias) ===")
nested_results = {}
inner_cv = KFold(n_splits=5, shuffle=True, random_state=SEED + 1)
for mname, est, grid in [
    ("Ridge", Ridge(), {"model__alpha": np.logspace(0, 3.5, 25)}),
    ("Lasso", Lasso(max_iter=30000), {"model__alpha": np.logspace(-4, -1.5, 25)}),
    ("ElasticNet", ElasticNet(max_iter=30000), {"model__alpha": np.logspace(-3.5, -1.5, 10), "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
]:
    outer_mses, outer_r2s = [], []
    for tr_idx, te_idx in cv_rand.split(X_main, y):
        pipe = Pipeline([("prep", make_prep(cont_cols, bin_cols)), ("model", est)])
        gs = GridSearchCV(pipe, grid, cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=-1)
        gs.fit(X_main.iloc[tr_idx], y[tr_idx])
        preds = gs.predict(X_main.iloc[te_idx])
        outer_mses.append(mean_squared_error(y[te_idx], preds))
        outer_r2s.append(r2_score(y[te_idx], preds))
    nested_results[mname] = {
        "nested_rmse_mean": float(np.mean(np.sqrt(outer_mses))),
        "nested_rmse_sd": float(np.std(np.sqrt(outer_mses), ddof=1)),
        "nested_r2_mean": float(np.mean(outer_r2s)),
        "nested_r2_sd": float(np.std(outer_r2s, ddof=1)),
    }
    print(f"  Nested {mname:10s}: RMSE = {nested_results[mname]['nested_rmse_mean']:.4f} ± {nested_results[mname]['nested_rmse_sd']:.4f}, R2 = {nested_results[mname]['nested_r2_mean']:.4f} ± {nested_results[mname]['nested_r2_sd']:.4f}")

# ==============================================================================
# PART D: Statistical Significance Tests on Out-of-Fold Squared Errors
# ==============================================================================
print("\n=== Paired Statistical Significance Tests (Sample-level Out-of-Fold Squared Errors, n=1994) ===")
sig_tests = []
pairs_to_test = [
    ("OLS", "ElasticNet"),
    ("OLS", "Ridge (L2)"),
    ("OLS", "Lasso (min)"),
    ("PCR (PCA+OLS)", "ElasticNet"),
    ("Lasso (1-SE)", "ElasticNet"),
    ("Ridge (L2)", "ElasticNet"),
    ("Lasso (min)", "ElasticNet"),
    ("ElasticNet", "Huber (Robust)"),
]
for m1, m2 in pairs_to_test:
    se1 = (y - oof_dict_rand[m1]) ** 2
    se2 = (y - oof_dict_rand[m2]) ** 2
    diff = se1 - se2  # positive means m2 has lower error
    t_stat, p_t = stats.ttest_rel(se1, se2)
    w_stat, p_w = stats.wilcoxon(se1, se2)
    sig_tests.append({
        "model_A": m1, "model_B": m2,
        "mean_se_diff": float(diff.mean()),
        "paired_t": float(t_stat), "paired_t_p": float(p_t),
        "wilcoxon_p": float(p_w)
    })
    print(f"  {m1:15s} vs {m2:15s} | delta_MSE={diff.mean():+.6f} | paired t={t_stat:+.3f} (p={p_t:.3e}) | Wilcoxon p={p_w:.3e}")

# ==============================================================================
# PART E: Preprocessing Ablation & Dual-Track LEMAS Subcohort (n=319)
# ==============================================================================
print("\n=== Preprocessing Ablation on Full Dataset (n=1994, ElasticNet) ===")
ablation_sets = {
    "A1: 99 Pure Census Only": (pure_census_cols, []),
    "A2: 99 Census + has_lemas_survey": (pure_census_cols, ["has_lemas_survey"]),
    "A3: 99 Census + LemasPctOfficDrugUn (raw)": (pure_census_cols + ["LemasPctOfficDrugUn"], []),
    "A4: 99 Census + has_lemas + DrugUn": (pure_census_cols + ["LemasPctOfficDrugUn"], ["has_lemas_survey"]),
}
ablation_rows = []
for label, (c_cols, b_cols) in ablation_sets.items():
    X_sub = df[c_cols + b_cols].copy()
    pipe = Pipeline([("prep", make_prep(c_cols, b_cols)), ("model", ElasticNet(alpha=best_en_alpha, l1_ratio=best_en_l1, max_iter=30000))])
    r = eval_cv(pipe, X_sub, y, cv_rand)
    ablation_rows.append({"Experiment": label, "p": len(c_cols) + len(b_cols), "RMSE": r["rmse_mean"], "RMSE_sd": r["rmse_sd"], "R2": r["r2_mean"]})
    print(f"  {label:42s} (p={len(c_cols)+len(b_cols):3d}) | RMSE={r['rmse_mean']:.5f}±{r['rmse_sd']:.5f}, R2={r['r2_mean']:.4f}")

print("\n=== Dual-Track LEMAS Complete Subcohort Experiment (n=319, High p/n Ratio!) ===")
df_lemas = df[has_lemas == 1].reset_index(drop=True)
y_lemas = df_lemas[target_col].values
cv_lemas = KFold(n_splits=5, shuffle=True, random_state=SEED)

subcohort_results = []
for track_name, cols_use in [
    ("Subcohort: 99 Pure Census Only", pure_census_cols),
    ("Subcohort: 99 Census + 23 LEMAS Police (p=122)", pure_census_cols + ["LemasPctOfficDrugUn"] + lemas_missing_cols),
]:
    X_sc = df_lemas[cols_use].copy()
    for mlabel, m_est in [
        ("OLS", LinearRegression()),
        ("Ridge(CV)", None),
        ("Lasso(CV)", None),
        ("ElasticNet(CV)", None),
    ]:
        if mlabel == "OLS":
            pipe = Pipeline([("prep", make_prep(cols_use)), ("model", m_est)])
            r = eval_cv(pipe, X_sc, y_lemas, cv_lemas)
        elif mlabel == "Ridge(CV)":
            best_r = None
            for a in np.logspace(0, 4, 25):
                pipe = Pipeline([("prep", make_prep(cols_use)), ("model", Ridge(alpha=a))])
                rr = eval_cv(pipe, X_sc, y_lemas, cv_lemas)
                if best_r is None or rr["mse_mean"] < best_r["mse_mean"]:
                    best_r = rr
            r = best_r
        elif mlabel == "Lasso(CV)":
            best_r = None
            for a in np.logspace(-3.5, -1, 25):
                pipe = Pipeline([("prep", make_prep(cols_use)), ("model", Lasso(alpha=a, max_iter=30000))])
                rr = eval_cv(pipe, X_sc, y_lemas, cv_lemas)
                if best_r is None or rr["mse_mean"] < best_r["mse_mean"]:
                    best_r = rr
            r = best_r
        else:
            best_r = None
            for l1 in [0.1, 0.3, 0.5, 0.7, 0.9]:
                for a in np.logspace(-3.5, -1, 15):
                    pipe = Pipeline([("prep", make_prep(cols_use)), ("model", ElasticNet(alpha=a, l1_ratio=l1, max_iter=30000))])
                    rr = eval_cv(pipe, X_sc, y_lemas, cv_lemas)
                    if best_r is None or rr["mse_mean"] < best_r["mse_mean"]:
                        best_r = rr
            r = best_r
        subcohort_results.append({"Track": track_name, "Model": mlabel, "p": len(cols_use), "RMSE": r["rmse_mean"], "RMSE_sd": r["rmse_sd"], "R2": r["r2_mean"]})
        print(f"  {track_name:48s} | {mlabel:14s} | RMSE={r['rmse_mean']:.4f}±{r['rmse_sd']:.4f} | R2={r['r2_mean']:.4f}")

# ==============================================================================
# PART F: OLS Coefficient Sign-Flip Forensics on Collinear Blocks
# ==============================================================================
print("\n=== OLS Multicollinearity Sign-Flip Forensics ===")
univ_r = X_main.corrwith(pd.Series(y)).values
coef_table["Univariate_r"] = univ_r
coef_table["SignFlip_OLS"] = (np.sign(coef_table["Univariate_r"]) != np.sign(coef_table["OLS"])) & (np.abs(coef_table["Univariate_r"]) > 0.3)
sign_flips = coef_table[coef_table["SignFlip_OLS"]].sort_values("OLS", key=abs, ascending=False)
print(f"Features with |r|>0.30 whose OLS coefficient FLIPPED sign: {len(sign_flips)}")
print(sign_flips[["feature", "Univariate_r", "OLS", "Ridge (L2)", "Lasso (min)", "ElasticNet"]].head(12).to_string(index=False))

# Check largest OLS coefficient magnitudes vs Ridge/ElasticNet
print("\nTop 10 Largest |OLS Coefficients| vs Regularized Models:")
print(coef_table.reindex(coef_table["OLS"].abs().sort_values(ascending=False).index)[["feature", "Univariate_r", "OLS", "Ridge (L2)", "Lasso (min)", "ElasticNet"]].head(10).to_string(index=False))

# ==============================================================================
# Save all outputs for plotting & downstream scripts
# ==============================================================================
pd.DataFrame(summary_rows).to_csv(f"{DATA_DIR}/model_summary_main.csv", index=False)
ridge_df.to_csv(f"{DATA_DIR}/ridge_tuning_curve.csv", index=False)
lasso_df.to_csv(f"{DATA_DIR}/lasso_tuning_curve.csv", index=False)
en_df.to_csv(f"{DATA_DIR}/en_tuning_grid.csv", index=False)
pcr_df.to_csv(f"{DATA_DIR}/pcr_tuning_curve.csv", index=False)
coef_table.to_csv(f"{DATA_DIR}/coefficients_comparison.csv", index=False)
pd.DataFrame(ablation_rows).to_csv(f"{DATA_DIR}/preprocessing_ablation.csv", index=False)
pd.DataFrame(subcohort_results).to_csv(f"{DATA_DIR}/lemas_subcohort_results.csv", index=False)
pd.DataFrame(sig_tests).to_csv(f"{DATA_DIR}/significance_tests.csv", index=False)

oof_save = pd.DataFrame({"y_true": y, "state": groups})
for k, v in oof_dict_rand.items():
    oof_save[f"rand_{k}"] = v
for k, v in oof_dict_group.items():
    oof_save[f"group_{k}"] = v
oof_save.to_csv(f"{DATA_DIR}/oof_predictions.csv", index=False)

best_params = {
    "ridge_alpha_min": best_ridge_alpha,
    "ridge_alpha_1se": ridge_1se_alpha,
    "lasso_alpha_min": best_lasso_alpha,
    "lasso_alpha_1se": lasso_1se_alpha,
    "en_alpha_min": best_en_alpha,
    "en_l1_ratio_min": best_en_l1,
    "pcr_best_k": best_pcr_k,
    "huber_alpha": best_huber_alpha,
    "nested_cv": nested_results,
}
with open(f"{DATA_DIR}/best_params.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2)
print("\nAll Step 2 modeling results saved successfully!")
