"""
Step 3: Deep Statistical Diagnostics, Target Transformations, Bootstrap Stability Selection,
Unsupervised Community Archetype Clustering + Fusion Ablation, and Applied High-Risk Classification Extension.
"""
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.cluster import KMeans, DBSCAN
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
)
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, silhouette_score,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

df = pd.read_csv(f"{DATA_DIR}/communities_with_header.csv")
with open(f"{DATA_DIR}/best_params.json", "r", encoding="utf-8") as f:
    best_params = json.load(f)

meta_cols = ["state", "county", "community", "communityname", "fold"]
target_col = "ViolentCrimesPerPop"
pred_cols = [c for c in df.columns if c not in meta_cols + [target_col]]
lemas_missing_cols = [c for c in pred_cols if df[c].isna().sum() > 100]
pure_census_cols = [c for c in pred_cols if c not in lemas_missing_cols and c != "LemasPctOfficDrugUn"]
df["has_lemas_survey"] = (df[lemas_missing_cols].isna().sum(axis=1) == 0).astype(int)

X_main = df[pure_census_cols + ["has_lemas_survey"]].copy()
cont_cols = pure_census_cols
bin_cols = ["has_lemas_survey"]
y = df[target_col].values

def make_prep(continuous_cols=cont_cols, binary_cols=bin_cols):
    transformers = [
        ("cont", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), continuous_cols)
    ]
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    return ColumnTransformer(transformers)

cv_rand = KFold(n_splits=5, shuffle=True, random_state=SEED)

# ==============================================================================
# MODULE 1: Target Transformations & Residual Assumption Diagnostics
# ==============================================================================
print("=== MODULE 1: Target Transformation & Residual Assumption Diagnostics ===")

# Custom Duan-smearing sqrt & log1p wrappers + Yeo-Johnson inside fold
def eval_target_transform(mode):
    oof_orig = np.zeros_like(y)
    oof_trans_resid = np.zeros_like(y)
    oof_trans_fitted = np.zeros_like(y)
    fold_rmses, fold_maes, fold_r2s = [], [], []
    bp_pvals, sw_stats = [], []

    for tr_idx, te_idx in cv_rand.split(X_main, y):
        X_tr, X_te = X_main.iloc[tr_idx], X_main.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        prep = make_prep()
        X_tr_p = prep.fit_transform(X_tr)
        X_te_p = prep.transform(X_te)

        if mode == "Raw Y (ElasticNet)":
            z_tr, z_te = y_tr, y_te
            m = ElasticNet(alpha=best_params["en_alpha_min"], l1_ratio=best_params["en_l1_ratio_min"], max_iter=30000)
            m.fit(X_tr_p, z_tr)
            z_pred_tr = m.predict(X_tr_p)
            z_pred_te = m.predict(X_te_p)
            y_pred_te = z_pred_te

        elif mode == "Sqrt(Y) + Variance Correction":
            z_tr, z_te = np.sqrt(y_tr), np.sqrt(y_te)
            # Quick internal tuning on transformed scale
            m = ElasticNet(alpha=0.002, l1_ratio=0.3, max_iter=30000)
            m.fit(X_tr_p, z_tr)
            z_pred_tr = m.predict(X_tr_p)
            z_pred_te = m.predict(X_te_p)
            sigma2 = np.var(z_tr - z_pred_tr, ddof=1)
            # Second-order unbiased back-transform: E[Z^2] = mu_Z^2 + Var(eps)
            y_pred_te = np.clip(z_pred_te, 0, None) ** 2 + sigma2

        elif mode == "Log(Y+0.01) + Duan Smearing":
            eps = 0.01
            z_tr, z_te = np.log(y_tr + eps), np.log(y_te + eps)
            m = ElasticNet(alpha=0.005, l1_ratio=0.3, max_iter=30000)
            m.fit(X_tr_p, z_tr)
            z_pred_tr = m.predict(X_tr_p)
            z_pred_te = m.predict(X_te_p)
            smear = np.mean(np.exp(z_tr - z_pred_tr))
            y_pred_te = np.clip(np.exp(z_pred_te) * smear - eps, 0, None)

        elif mode == "Yeo-Johnson (Fold-Safe)":
            pt = PowerTransformer(method="yeo-johnson", standardize=False)
            z_tr = pt.fit_transform(y_tr.reshape(-1, 1)).ravel()
            z_te = pt.transform(y_te.reshape(-1, 1)).ravel()
            m = ElasticNet(alpha=0.001, l1_ratio=0.3, max_iter=30000)
            m.fit(X_tr_p, z_tr)
            z_pred_tr = m.predict(X_tr_p)
            z_pred_te = m.predict(X_te_p)
            # Clip z_pred_te to observed domain to avoid numerical overflow in inverse
            z_min, z_max = z_tr.min(), z_tr.max()
            y_pred_te = pt.inverse_transform(np.clip(z_pred_te, z_min, z_max).reshape(-1, 1)).ravel()

        oof_orig[te_idx] = y_pred_te
        oof_trans_fitted[te_idx] = z_pred_te
        oof_trans_resid[te_idx] = z_te - z_pred_te

        fold_rmses.append(np.sqrt(mean_squared_error(y_te, y_pred_te)))
        fold_maes.append(mean_absolute_error(y_te, y_pred_te))
        fold_r2s.append(r2_score(y_te, y_pred_te))

    # Residual assumption tests on out-of-fold modeling-scale residuals
    sw_w, sw_p = stats.shapiro(oof_trans_resid)
    # Breusch-Pagan test of residual^2 against fitted values (linear + quadratic)
    exog_bp = sm.add_constant(np.column_stack([oof_trans_fitted, oof_trans_fitted ** 2]))
    bp_lm, bp_p, _, _ = het_breuschpagan(oof_trans_resid, exog_bp)
    resid_skew = float(pd.Series(oof_trans_resid).skew())

    res = {
        "Transform": mode,
        "Orig_RMSE_mean": float(np.mean(fold_rmses)),
        "Orig_RMSE_sd": float(np.std(fold_rmses, ddof=1)),
        "Orig_MAE_mean": float(np.mean(fold_maes)),
        "Orig_R2_mean": float(np.mean(fold_r2s)),
        "Neg_Preds": int((oof_orig < 0).sum()),
        "Resid_Skew": resid_skew,
        "Shapiro_W": float(sw_w),
        "Shapiro_p": float(sw_p),
        "BP_LM_stat": float(bp_lm),
        "BP_p": float(bp_p),
    }
    print(f"  {mode:30s} | Orig RMSE={res['Orig_RMSE_mean']:.4f}±{res['Orig_RMSE_sd']:.4f} | MAE={res['Orig_MAE_mean']:.4f} | R2={res['Orig_R2_mean']:.4f} | Neg={res['Neg_Preds']:3d} | Resid W={sw_w:.4f}, skew={resid_skew:+.3f}, BP={bp_lm:.1f} (p={bp_p:.2e})")
    return res, oof_orig, oof_trans_fitted, oof_trans_resid

# First fine-tune alpha on Sqrt(Y) to make sure it's properly tuned (fair comparison!)
best_sqrt_a, best_sqrt_l1, best_sqrt_rmse = 0.002, 0.3, 999
for l1 in [0.1, 0.3, 0.5, 0.7]:
    for a in np.logspace(-4, -1.5, 12):
        rmses = []
        for tr_idx, te_idx in cv_rand.split(X_main, y):
            prep = make_prep()
            X_tr_p = prep.fit_transform(X_main.iloc[tr_idx])
            X_te_p = prep.transform(X_main.iloc[te_idx])
            z_tr = np.sqrt(y[tr_idx])
            m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=30000).fit(X_tr_p, z_tr)
            z_p = m.predict(X_te_p)
            sigma2 = np.var(z_tr - m.predict(X_tr_p), ddof=1)
            y_p = np.clip(z_p, 0, None) ** 2 + sigma2
            rmses.append(np.sqrt(mean_squared_error(y[te_idx], y_p)))
        if np.mean(rmses) < best_sqrt_rmse:
            best_sqrt_rmse, best_sqrt_a, best_sqrt_l1 = np.mean(rmses), a, l1
print(f"Tuned Sqrt(Y) ElasticNet: alpha={best_sqrt_a:.5f}, l1_ratio={best_sqrt_l1:.2f} -> Orig RMSE={best_sqrt_rmse:.4f}")

# Re-run cleanly with tuned sqrt parameters
transform_rows = []
oof_diag = pd.DataFrame({"y_true": y, "communityname": df["communityname"], "state": df["state"]})
for mode in ["Raw Y (ElasticNet)", "Sqrt(Y) + Variance Correction", "Log(Y+0.01) + Duan Smearing", "Yeo-Johnson (Fold-Safe)"]:
    if mode == "Sqrt(Y) + Variance Correction":
        # Override with tuned params
        oof_orig = np.zeros_like(y)
        oof_trans_resid = np.zeros_like(y)
        oof_trans_fitted = np.zeros_like(y)
        fold_rmses, fold_maes, fold_r2s = [], [], []
        for tr_idx, te_idx in cv_rand.split(X_main, y):
            prep = make_prep()
            X_tr_p = prep.fit_transform(X_main.iloc[tr_idx])
            X_te_p = prep.transform(X_main.iloc[te_idx])
            z_tr, z_te = np.sqrt(y[tr_idx]), np.sqrt(y[te_idx])
            m = ElasticNet(alpha=best_sqrt_a, l1_ratio=best_sqrt_l1, max_iter=30000).fit(X_tr_p, z_tr)
            z_pred_tr = m.predict(X_tr_p)
            z_pred_te = m.predict(X_te_p)
            sigma2 = np.var(z_tr - z_pred_tr, ddof=1)
            y_pred_te = np.clip(z_pred_te, 0, None) ** 2 + sigma2
            oof_orig[te_idx] = y_pred_te
            oof_trans_fitted[te_idx] = z_pred_te
            oof_trans_resid[te_idx] = z_te - z_pred_te
            fold_rmses.append(np.sqrt(mean_squared_error(y[te_idx], y_pred_te)))
            fold_maes.append(mean_absolute_error(y[te_idx], y_pred_te))
            fold_r2s.append(r2_score(y[te_idx], y_pred_te))
        sw_w, sw_p = stats.shapiro(oof_trans_resid)
        exog_bp = sm.add_constant(np.column_stack([oof_trans_fitted, oof_trans_fitted ** 2]))
        bp_lm, bp_p, _, _ = het_breuschpagan(oof_trans_resid, exog_bp)
        res = {
            "Transform": mode,
            "Orig_RMSE_mean": float(np.mean(fold_rmses)),
            "Orig_RMSE_sd": float(np.std(fold_rmses, ddof=1)),
            "Orig_MAE_mean": float(np.mean(fold_maes)),
            "Orig_R2_mean": float(np.mean(fold_r2s)),
            "Neg_Preds": int((oof_orig < 0).sum()),
            "Resid_Skew": float(pd.Series(oof_trans_resid).skew()),
            "Shapiro_W": float(sw_w),
            "Shapiro_p": float(sw_p),
            "BP_LM_stat": float(bp_lm),
            "BP_p": float(bp_p),
        }
        print(f"  [Tuned] {mode:24s} | Orig RMSE={res['Orig_RMSE_mean']:.4f}±{res['Orig_RMSE_sd']:.4f} | MAE={res['Orig_MAE_mean']:.4f} | R2={res['Orig_R2_mean']:.4f} | Neg={res['Neg_Preds']:3d} | Resid W={sw_w:.4f}, skew={res['Resid_Skew']:+.3f}, BP={bp_lm:.1f} (p={bp_p:.2e})")
        oof_diag["sqrt_pred_orig"] = oof_orig
        oof_diag["sqrt_fitted_z"] = oof_trans_fitted
        oof_diag["sqrt_resid_z"] = oof_trans_resid
    else:
        res, oof_orig, oof_tf, oof_tr = eval_target_transform(mode)
        if mode == "Raw Y (ElasticNet)":
            oof_diag["raw_pred"] = oof_orig
            oof_diag["raw_resid"] = oof_tr
    transform_rows.append(res)

# Paired test: Raw Y vs Sqrt(Y) ElasticNet on original-scale squared errors!
se_raw = (y - oof_diag["raw_pred"].values) ** 2
se_sqrt = (y - oof_diag["sqrt_pred_orig"].values) ** 2
t_tr, p_tr = stats.ttest_rel(se_raw, se_sqrt)
_, pw_tr = stats.wilcoxon(se_raw, se_sqrt)
print(f"Paired test Raw Y vs Sqrt(Y) ElasticNet: delta_MSE={(se_raw-se_sqrt).mean():+.6f}, t={t_tr:+.3f} (p={p_tr:.3e}), Wilcoxon p={pw_tr:.3e}")

# ==============================================================================
# MODULE 2: Cook's Distance & Influential Outlier Forensics
# ==============================================================================
print("\n=== MODULE 2: Cook's Distance & Influential Communities Forensics ===")
prep_full = make_prep()
X_full_std = prep_full.fit_transform(X_main)
X_sm = sm.add_constant(X_full_std)
ols_sm = sm.OLS(y, X_sm).fit()
infl = ols_sm.get_influence()
cooks_d, _ = infl.cooks_distance
hat_diag = infl.hat_matrix_diag
oof_diag["cooks_d"] = cooks_d
oof_diag["leverage"] = hat_diag
cooks_thresh = 4.0 / len(y)
print(f"Cook's D > 4/n ({cooks_thresh:.5f}) count: {(cooks_d > cooks_thresh).sum()} ({(cooks_d > cooks_thresh).mean()*100:.2f}%)")
top_infl = oof_diag.sort_values("cooks_d", ascending=False).head(10)
print("Top 10 Most Influential Communities (Cook's D):")
print(top_infl[["communityname", "state", "y_true", "raw_pred", "raw_resid", "cooks_d", "leverage"]].to_string(index=False))
print(f"Among top 50 worst |raw_resid| communities, how many have y_true == 1.00 (winsorized cap)? "
      f"{(oof_diag.reindex(oof_diag['raw_resid'].abs().sort_values(ascending=False).index).head(50)['y_true'] == 1.0).sum()} / 50")

# ==============================================================================
# MODULE 3: Bootstrap Stability Selection (B=200) — Lasso vs. ElasticNet
# ==============================================================================
print("\n=== MODULE 3: Bootstrap Stability Selection (B=200) ===")
B = 200
n_samples, n_feats = X_main.shape
feat_names = cont_cols + bin_cols

boot_lasso_min = np.zeros((B, n_feats))
boot_lasso_1se = np.zeros((B, n_feats))
boot_en = np.zeros((B, n_feats))

rng = np.random.RandomState(SEED)
for b in range(B):
    idx = rng.choice(n_samples, size=n_samples, replace=True)
    X_b = X_main.iloc[idx]
    y_b = y[idx]
    prep_b = make_prep()
    X_b_p = prep_b.fit_transform(X_b)

    m_lmin = Lasso(alpha=best_params["lasso_alpha_min"], max_iter=20000).fit(X_b_p, y_b)
    m_l1se = Lasso(alpha=best_params["lasso_alpha_1se"], max_iter=20000).fit(X_b_p, y_b)
    m_en = ElasticNet(alpha=best_params["en_alpha_min"], l1_ratio=best_params["en_l1_ratio_min"], max_iter=20000).fit(X_b_p, y_b)

    boot_lasso_min[b] = m_lmin.coef_
    boot_lasso_1se[b] = m_l1se.coef_
    boot_en[b] = m_en.coef_

stab_df = pd.DataFrame({
    "feature": feat_names,
    "lasso_min_freq": (np.abs(boot_lasso_min) > 1e-6).mean(axis=0),
    "lasso_1se_freq": (np.abs(boot_lasso_1se) > 1e-6).mean(axis=0),
    "en_freq": (np.abs(boot_en) > 1e-6).mean(axis=0),
    "en_mean": boot_en.mean(axis=0),
    "en_sd": boot_en.std(axis=0, ddof=1),
    "en_ci_low": np.percentile(boot_en, 2.5, axis=0),
    "en_ci_high": np.percentile(boot_en, 97.5, axis=0),
    "lasso_1se_mean": boot_lasso_1se.mean(axis=0),
    "lasso_1se_ci_low": np.percentile(boot_lasso_1se, 2.5, axis=0),
    "lasso_1se_ci_high": np.percentile(boot_lasso_1se, 97.5, axis=0),
})
stab_df["en_abs_mean"] = stab_df["en_mean"].abs()
stab_df["en_ci_nonzero"] = (stab_df["en_ci_low"] > 0) | (stab_df["en_ci_high"] < 0)
stab_df = stab_df.sort_values("en_abs_mean", ascending=False)

print(f"Features with 95% Bootstrap CI strictly excluding 0 (ElasticNet): {stab_df['en_ci_nonzero'].sum()}")
print("\nTop 15 Most Important & Stable Features (Bootstrap B=200):")
print(stab_df[["feature", "en_mean", "en_ci_low", "en_ci_high", "en_freq", "lasso_min_freq", "lasso_1se_freq"]].head(15).to_string(index=False))

# Showcase Grouping Effect on Collinear Blocks
print("\nCollinear Block Stability Comparison (Lasso 1-SE vs ElasticNet Selection Frequency):")
blocks = {
    "Two-Parent Family": ["PctKids2Par", "PctFam2Par", "PctYoungKids2Par", "PctTeen2Par"],
    "Divorce Structure": ["TotalPctDiv", "FemalePctDiv", "MalePctDivorce"],
    "Rent / Housing Value": ["MedRent", "RentMedian", "RentHighQ", "OwnOccMedVal"],
    "Urban Scale": ["population", "numbUrban", "HousVacant"],
}
for bname, blist in blocks.items():
    sub = stab_df[stab_df["feature"].isin(blist)][["feature", "lasso_1se_freq", "lasso_min_freq", "en_freq", "en_mean"]]
    print(f"\n  [{bname}]")
    print(sub.to_string(index=False))

# ==============================================================================
# MODULE 4: Regularization Path (for Figure 5)
# ==============================================================================
print("\n=== MODULE 4: Computing Regularization Paths ===")
path_alphas_l1 = np.logspace(-4, -0.5, 45)
path_alphas_l2 = np.logspace(-1, 4.5, 45)
path_l1_rows, path_l2_rows = [], []
for a in path_alphas_l1:
    m = Lasso(alpha=a, max_iter=30000).fit(X_full_std, y)
    row = {"alpha": float(a)}
    for fn, cv_val in zip(feat_names, m.coef_):
        row[fn] = float(cv_val)
    path_l1_rows.append(row)
for a in path_alphas_l2:
    m = Ridge(alpha=a).fit(X_full_std, y)
    row = {"alpha": float(a)}
    for fn, cv_val in zip(feat_names, m.coef_):
        row[fn] = float(cv_val)
    path_l2_rows.append(row)
pd.DataFrame(path_l1_rows).to_csv(f"{DATA_DIR}/path_lasso.csv", index=False)
pd.DataFrame(path_l2_rows).to_csv(f"{DATA_DIR}/path_ridge.csv", index=False)

# ==============================================================================
# MODULE 5: Unsupervised Community Archetypes (PCA + K-Means + DBSCAN) & Fusion Ablation
# ==============================================================================
print("\n=== MODULE 5: Unsupervised Learning (PCA + K-Means + DBSCAN) & Cluster Feature Fusion ===")
pca_full = PCA(random_state=SEED).fit(X_full_std)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_pc_80 = int(np.searchsorted(cum_var, 0.80) + 1)
n_pc_90 = int(np.searchsorted(cum_var, 0.90) + 1)
print(f"PCA explained variance: PC1={pca_full.explained_variance_ratio_[0]*100:.2f}%, PC2={pca_full.explained_variance_ratio_[1]*100:.2f}%, Top-5={cum_var[4]*100:.2f}%")
print(f"Components needed for 80% variance: {n_pc_80}, for 90% variance: {n_pc_90}")

# K-Means on PCA-15 space (captures ~80% variance cleanly without curse of dimensionality)
X_pca15 = pca_full.transform(X_full_std)[:, :15]
km_eval = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED)
    lbls = km.fit_predict(X_pca15)
    km_eval.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(X_pca15, lbls))})
km_eval_df = pd.DataFrame(km_eval)
print("K-Means Evaluation (PCA-15):")
print(km_eval_df.to_string(index=False))

# Use K=4 (interpretable community archetypes; check Silhouette & profile)
best_k = int(km_eval_df.loc[km_eval_df["silhouette"].idxmax(), "k"])
# Also profile K=4 for clear socio-economic archetypes (let's check both best_k and 4)
km4 = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=SEED).fit(X_pca15)
df["cluster_k4"] = km4.labels_
print(f"\nBest Silhouette K={best_k}. Profiling K=4 Community Archetypes:")
profile_cols = ["ViolentCrimesPerPop", "medIncome", "PctPopUnderPov", "PctKids2Par", "PctIlleg", "PctForeignBorn", "population", "has_lemas_survey"]
cluster_profile = df.groupby("cluster_k4")[profile_cols].agg(["count", "mean"])
print(df.groupby("cluster_k4")[profile_cols].mean().round(3).to_string())
print("Cluster sizes:", df["cluster_k4"].value_counts().sort_index().to_dict())

# ANOVA / Kruskal-Wallis test of ViolentCrimesPerPop across K=4 clusters
groups_y = [df.loc[df["cluster_k4"] == c, target_col].values for c in range(4)]
kw_stat, kw_p = stats.kruskal(*groups_y)
print(f"Kruskal-Wallis test of ViolentCrimesPerPop across 4 socio-economic clusters: H={kw_stat:.2f}, p={kw_p:.2e}")

# DBSCAN outlier detection on PCA-10 space
X_pca10 = pca_full.transform(X_full_std)[:, :10]
db = DBSCAN(eps=5.5, min_samples=10).fit(X_pca10)
n_db_noise = int((db.labels_ == -1).sum())
print(f"DBSCAN (eps=5.5, min_samples=10) structural outlier communities: {n_db_noise} ({n_db_noise/len(df)*100:.2f}%)")
print(f"  Mean ViolentCrimesPerPop: DBSCAN outliers={y[db.labels_ == -1].mean():.3f} vs core={y[db.labels_ != -1].mean():.3f}")

# Leak-free Cluster Feature Fusion Ablation inside 5-fold CV
print("\nLeak-Free Cluster Feature Fusion Ablation (K-Means fit strictly inside each training fold):")
fusion_rows = []
for k_fuse in [4, 6, 8]:
    rmses_oh, rmses_dist = [], []
    for tr_idx, te_idx in cv_rand.split(X_main, y):
        prep = make_prep()
        X_tr_p = prep.fit_transform(X_main.iloc[tr_idx])
        X_te_p = prep.transform(X_main.iloc[te_idx])
        pca_f = PCA(n_components=15, random_state=SEED)
        Z_tr = pca_f.fit_transform(X_tr_p)
        Z_te = pca_f.transform(X_te_p)
        km_f = KMeans(n_clusters=k_fuse, init="k-means++", n_init=15, random_state=SEED).fit(Z_tr)
        # 1) One-Hot cluster labels
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        c_tr_oh = ohe.fit_transform(km_f.labels_.reshape(-1, 1))
        c_te_oh = ohe.transform(km_f.predict(Z_te).reshape(-1, 1))
        # 2) Distance to cluster centroids (smooth nonlinear RBF-like feature!)
        d_tr = StandardScaler().fit_transform(km_f.transform(Z_tr))
        sc_d = StandardScaler().fit(km_f.transform(Z_tr))
        d_te = sc_d.transform(km_f.transform(Z_te))

        m1 = ElasticNet(alpha=best_params["en_alpha_min"], l1_ratio=best_params["en_l1_ratio_min"], max_iter=30000)
        m1.fit(np.hstack([X_tr_p, c_tr_oh]), y[tr_idx])
        rmses_oh.append(np.sqrt(mean_squared_error(y[te_idx], m1.predict(np.hstack([X_te_p, c_te_oh])))))

        m2 = ElasticNet(alpha=best_params["en_alpha_min"], l1_ratio=best_params["en_l1_ratio_min"], max_iter=30000)
        m2.fit(np.hstack([X_tr_p, d_tr]), y[tr_idx])
        rmses_dist.append(np.sqrt(mean_squared_error(y[te_idx], m2.predict(np.hstack([X_te_p, d_te])))))

    print(f"  K={k_fuse} | +OneHot Cluster RMSE={np.mean(rmses_oh):.5f}±{np.std(rmses_oh, ddof=1):.5f} | +Centroid Distances RMSE={np.mean(rmses_dist):.5f}±{np.std(rmses_dist, ddof=1):.5f}")
    fusion_rows.append({"K": k_fuse, "OneHot_RMSE": float(np.mean(rmses_oh)), "OneHot_SD": float(np.std(rmses_oh, ddof=1)), "Dist_RMSE": float(np.mean(rmses_dist)), "Dist_SD": float(np.std(rmses_dist, ddof=1))})

# ==============================================================================
# MODULE 6: Applied Extension — High-Risk Community Early Warning (Top-25%, y >= Q75)
# Models: Logistic Regression (Unreg / L2 / L1 / ElasticNet) + GaussianNB (raw & PCA)
# ==============================================================================
print("\n=== MODULE 6: Applied Policy Extension — Top-25% High-Risk Community Classification ===")
q75 = float(np.quantile(y, 0.75))
y_bin = (y >= q75).astype(int)
print(f"High-Risk Threshold Q75 = {q75:.4f} -> Positive (High-Risk) = {y_bin.sum()} ({y_bin.mean()*100:.2f}%), Negative = {(1-y_bin).sum()}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
clf_specs = {
    "Logistic (Unregularized)": Pipeline([("prep", make_prep()), ("clf", LogisticRegression(alpha=1e-6, l1_ratio=0.0, max_iter=5000))]),
    "Logistic (L2 Ridge)": Pipeline([("prep", make_prep()), ("clf", LogisticRegression(alpha=20.0, l1_ratio=0.0, max_iter=5000))]),
    "Logistic (L1 Lasso)": Pipeline([("prep", make_prep()), ("clf", LogisticRegression(alpha=10.0, l1_ratio=1.0, solver="saga", max_iter=5000, random_state=SEED))]),
    "Logistic (ElasticNet)": Pipeline([("prep", make_prep()), ("clf", LogisticRegression(alpha=10.0, l1_ratio=0.5, solver="saga", max_iter=5000, random_state=SEED))]),
    "Gaussian Naive Bayes (Raw)": Pipeline([("prep", make_prep()), ("clf", GaussianNB())]),
    "Gaussian Naive Bayes (PCA-15)": Pipeline([("prep", make_prep()), ("pca", PCA(n_components=15, random_state=SEED)), ("clf", GaussianNB())]),
}

clf_rows = []
roc_curves_data = {}
for cname, pipe in clf_specs.items():
    accs, baccs, precs, recs, f1s, aucs = [], [], [], [], [], []
    oof_prob = np.zeros_like(y, dtype=float)
    for tr_idx, te_idx in skf.split(X_main, y_bin):
        pipe.fit(X_main.iloc[tr_idx], y_bin[tr_idx])
        prob = pipe.predict_proba(X_main.iloc[te_idx])[:, 1]
        pred = (prob >= 0.5).astype(int)
        oof_prob[te_idx] = prob
        accs.append(accuracy_score(y_bin[te_idx], pred))
        baccs.append(balanced_accuracy_score(y_bin[te_idx], pred))
        precs.append(precision_score(y_bin[te_idx], pred))
        recs.append(recall_score(y_bin[te_idx], pred))
        f1s.append(f1_score(y_bin[te_idx], pred))
        aucs.append(roc_auc_score(y_bin[te_idx], prob))
    fpr, tpr, _ = roc_curve(y_bin, oof_prob)
    roc_curves_data[cname] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(np.mean(aucs))}
    row = {
        "Model": cname,
        "Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f}",
        "Balanced_Acc": f"{np.mean(baccs):.4f} ± {np.std(baccs, ddof=1):.4f}",
        "Precision": f"{np.mean(precs):.4f} ± {np.std(precs, ddof=1):.4f}",
        "Recall": f"{np.mean(recs):.4f} ± {np.std(recs, ddof=1):.4f}",
        "F1": f"{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}",
        "ROC_AUC_mean": float(np.mean(aucs)),
        "ROC_AUC_sd": float(np.std(aucs, ddof=1)),
    }
    clf_rows.append(row)
    print(f"  {cname:30s} | Acc={np.mean(accs):.4f} | BAcc={np.mean(baccs):.4f} | F1={np.mean(f1s):.4f} | AUC={np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f}")

# Save all Module 1-6 artifacts
pd.DataFrame(transform_rows).to_csv(f"{DATA_DIR}/target_transform_results.csv", index=False)
oof_diag.to_csv(f"{DATA_DIR}/oof_diagnostics.csv", index=False)
stab_df.to_csv(f"{DATA_DIR}/bootstrap_stability.csv", index=False)
km_eval_df.to_csv(f"{DATA_DIR}/kmeans_eval.csv", index=False)
pd.DataFrame(fusion_rows).to_csv(f"{DATA_DIR}/cluster_fusion_ablation.csv", index=False)
pd.DataFrame(clf_rows).to_csv(f"{DATA_DIR}/classification_extension.csv", index=False)
df[["communityname", "state", target_col, "cluster_k4"]].to_csv(f"{DATA_DIR}/cluster_assignments.csv", index=False)
with open(f"{DATA_DIR}/roc_curves.json", "w", encoding="utf-8") as f:
    json.dump(roc_curves_data, f)
with open(f"{DATA_DIR}/pca_meta.json", "w", encoding="utf-8") as f:
    json.dump({
        "explained_variance_ratio": pca_full.explained_variance_ratio_.tolist(),
        "n_pc_80": n_pc_80,
        "n_pc_90": n_pc_90,
        "kw_stat": float(kw_stat),
        "kw_p": float(kw_p),
        "dbscan_noise_count": n_db_noise,
        "q75_threshold": q75,
        "tuned_sqrt_alpha": float(best_sqrt_a),
        "tuned_sqrt_l1": float(best_sqrt_l1),
        "raw_vs_sqrt_t": float(t_tr),
        "raw_vs_sqrt_p": float(p_tr),
        "raw_vs_sqrt_wilcoxon_p": float(pw_tr),
    }, f, indent=2)
print("\nAll Step 3 deep diagnostics & extension artifacts saved successfully!")
