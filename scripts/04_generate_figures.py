"""
Step 4: Generate 8 Clean Direct-Output Academic Figures (300 DPI, No Manual Callout Annotations)
"""
import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean Academic Matplotlib Styling (Direct Code Output)
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

NAVY = "#1B365D"
TEAL = "#2A9D8F"
CORAL = "#D64545"
AMBER = "#E9A03B"
SLATE = "#6C7A89"
PURPLE = "#6A4C93"

# Load saved datasets and results
df = pd.read_csv(f"{DATA_DIR}/communities_with_header.csv")
vif_df = pd.read_csv(f"{DATA_DIR}/vif_table.csv")
model_sum = pd.read_csv(f"{DATA_DIR}/model_summary_main.csv")
ridge_curve = pd.read_csv(f"{DATA_DIR}/ridge_tuning_curve.csv")
lasso_curve = pd.read_csv(f"{DATA_DIR}/lasso_tuning_curve.csv")
en_grid = pd.read_csv(f"{DATA_DIR}/en_tuning_grid.csv")
pcr_curve = pd.read_csv(f"{DATA_DIR}/pcr_tuning_curve.csv")
coef_df = pd.read_csv(f"{DATA_DIR}/coefficients_comparison.csv")
subcohort_df = pd.read_csv(f"{DATA_DIR}/lemas_subcohort_results.csv")
oof_diag = pd.read_csv(f"{DATA_DIR}/oof_diagnostics.csv")
stab_df = pd.read_csv(f"{DATA_DIR}/bootstrap_stability.csv")
path_l1 = pd.read_csv(f"{DATA_DIR}/path_lasso.csv")
path_l2 = pd.read_csv(f"{DATA_DIR}/path_ridge.csv")
cluster_df = pd.read_csv(f"{DATA_DIR}/cluster_assignments.csv")
clf_df = pd.read_csv(f"{DATA_DIR}/classification_extension.csv")
km_sel = pd.read_csv(f"{DATA_DIR}/kmeans_selection.csv")
db_kdist = pd.read_csv(f"{DATA_DIR}/dbscan_kdist.csv")

with open(f"{DATA_DIR}/best_params.json", "r", encoding="utf-8") as f:
    best_params = json.load(f)
with open(f"{DATA_DIR}/roc_curves.json", "r", encoding="utf-8") as f:
    roc_data = json.load(f)
with open(f"{DATA_DIR}/pca_meta.json", "r", encoding="utf-8") as f:
    pca_meta = json.load(f)

meta_cols = ["state", "county", "community", "communityname", "fold"]
target_col = "ViolentCrimesPerPop"
pred_cols = [c for c in df.columns if c not in meta_cols + [target_col]]
lemas_missing_cols = [c for c in pred_cols if df[c].isna().sum() > 100]
pure_census_cols = [c for c in pred_cols if c not in lemas_missing_cols and c != "LemasPctOfficDrugUn"]
has_lemas = (df[lemas_missing_cols].isna().sum(axis=1) == 0).astype(int)

# ==============================================================================
# FIGURE 1: Missingness Mechanism & Target Distribution / Sqrt Transform
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

# (a) Block missingness matrix sorted by has_lemas
ax = axes[0, 0]
order = np.argsort(-has_lemas.values)
cols_show = ["population", "medIncome", "PctKids2Par", "LemasPctOfficDrugUn"] + lemas_missing_cols[:10]
miss_mat = df.iloc[order][cols_show].isna().astype(int).values
drug_idx = cols_show.index("LemasPctOfficDrugUn")
miss_mat_vis = miss_mat.astype(float)
miss_mat_vis[has_lemas.values[order] == 0, drug_idx] = 0.5
cmap_miss = matplotlib.colors.ListedColormap([NAVY, AMBER, "#E8ECEF"])
ax.imshow(miss_mat_vis, aspect="auto", cmap=cmap_miss, interpolation="nearest")
ax.set_xticks(range(len(cols_show)))
short_labels = ["population", "medIncome", "PctKids2Par", "LemasPctOfficDrugUn",
                "SwornFT", "SwFT/Pop", "FieldOps", "TotalReq", "Polic/Pop",
                "RacialMtch", "PolicWht", "PolicCars", "OperBudg", "GangUnit"]
ax.set_xticklabels(short_labels, rotation=42, ha="right", fontsize=8.2)
ax.set_ylabel("社区样本序号（按 LEMAS 观测状态排序，n=1994）", fontsize=9.2)
ax.set_title("(a) 多源数据块状缺失结构与隐蔽零填充分布", fontsize=11.2, fontweight="bold", pad=8)
ax.axhline(319, color=CORAL, linestyle="--", linewidth=1.2)
handles_a = [
    matplotlib.patches.Patch(facecolor=NAVY, label="有效观测值"),
    matplotlib.patches.Patch(facecolor=AMBER, label="缺失组静默零填充"),
    matplotlib.patches.Patch(facecolor="#E8ECEF", edgecolor="#CCCCCC", label="缺失值 (NaN)"),
]
ax.legend(handles=handles_a, loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

# (b) Boxplot comparing LEMAS observed vs missing
ax = axes[0, 1]
plot_df_b = pd.DataFrame({
    "指标值（归一化 0~1）": np.concatenate([df["population"].values, df[target_col].values, df["PctKids2Par"].values]),
    "变量": (["人口规模\n(population)"] * len(df) + ["暴力犯罪率\n(ViolentCrimes)"] * len(df) + ["双亲家庭比例\n(PctKids2Par)"] * len(df)),
    "LEMAS 分组": np.tile(np.where(has_lemas == 1, "LEMAS 观测组 (n=319)", "LEMAS 缺失组 (n=1675)"), 3)
})
sns.boxplot(data=plot_df_b, x="变量", y="指标值（归一化 0~1）", hue="LEMAS 分组", palette=[CORAL, TEAL], width=0.55, fliersize=2, ax=ax)
ax.set_title("(b) LEMAS 观测组与缺失组核心变量分布对比", fontsize=11.2, fontweight="bold", pad=8)
ax.set_xlabel("")
ax.grid(axis="y")
ax.set_ylim(-0.05, 1.08)
ax.legend(frameon=True, facecolor="white", fontsize=8.4, loc="upper left")

# (c) Target Raw Distribution
ax = axes[1, 0]
y_val = df[target_col].values
sns.histplot(y_val, bins=30, kde=True, color=NAVY, edgecolor="white", alpha=0.75, ax=ax)
ax.axvline(y_val.mean(), color=CORAL, linestyle="--", linewidth=1.5, label=f"均值 = {y_val.mean():.3f}")
ax.axvline(np.median(y_val), color=AMBER, linestyle="-.", linewidth=1.5, label=f"中位数 = {np.median(y_val):.3f}")
ax.set_title("(c) 因变量 ViolentCrimesPerPop 原始分布直方图", fontsize=11.2, fontweight="bold", pad=8)
ax.set_xlabel("归一化暴力犯罪率 Y")
ax.set_ylabel("社区频数")
ax.legend(fontsize=8.5, loc="upper right")
ax.grid(axis="y")

# (d) Sqrt(Y) Transformed Distribution
ax = axes[1, 1]
y_sqrt = np.sqrt(y_val)
sns.histplot(y_sqrt, bins=30, kde=False, stat="density", color=TEAL, edgecolor="white", alpha=0.72, ax=ax, label="√Y 经验分布")
xs = np.linspace(0, 1.02, 200)
ax.plot(xs, stats.norm.pdf(xs, y_sqrt.mean(), y_sqrt.std()), color=CORAL, linewidth=1.8, linestyle="--", label="正态参考曲线")
ax.set_title("(d) 平方根变换 √Y 后的分布密度图", fontsize=11.2, fontweight="bold", pad=8)
ax.set_xlabel("平方根变换后暴力犯罪率 √Y")
ax.set_ylabel("概率密度")
ax.legend(fontsize=8.5, loc="upper right")
ax.grid(axis="y")

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig1_missing_mechanism_target.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 2: Multicollinearity Diagnostics (Heatmap + Top-15 VIF)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

# (a) Correlation heatmap of 24 key collinear block features
ax = axes[0]
block_feats = [
    "TotalPctDiv", "FemalePctDiv", "MalePctDivorce",
    "PctKids2Par", "PctFam2Par", "PctYoungKids2Par", "PctIlleg",
    "OwnOccMedVal", "OwnOccLowQuart", "OwnOccHiQuart", "RentMedian", "MedRent", "RentHighQ",
    "PctPersOwnOccup", "PctHousOwnOcc",
    "medIncome", "medFamInc", "perCapInc", "PctPopUnderPov",
    "PctRecImmig5", "PctRecImmig8", "PctRecImmig10",
    "population", "numbUrban"
]
corr_sub = df[block_feats].corr()
sns.heatmap(corr_sub, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
            cbar_kws={"shrink": 0.78, "label": "Pearson 相关系数 r"}, ax=ax, xticklabels=True, yticklabels=True)
ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha="right", fontsize=7.8)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=7.8)
ax.set_title("(a) 关键共线性特征团块相关矩阵热力图（24 维）", fontsize=11.2, fontweight="bold", pad=8)

# (b) Top 15 VIF barh
ax = axes[1]
top15_vif = vif_df.head(15).iloc[::-1]
colors_vif = [CORAL if v > 500 else (AMBER if v > 300 else NAVY) for v in top15_vif["VIF"]]
ax.barh(top15_vif["feature"], top15_vif["VIF"], color=colors_vif, alpha=0.88, edgecolor="none")
ax.axvline(10, color=TEAL, linestyle="--", linewidth=1.3, label="严重共线性参考线 VIF = 10")
ax.set_xlim(0, 1120)
ax.set_xlabel("方差膨胀因子（VIF）", fontsize=10)
ax.set_title("(b) Top-15 方差膨胀因子（VIF）分布", fontsize=11.2, fontweight="bold", pad=8)
ax.legend(loc="lower right", fontsize=8.6)
ax.grid(axis="x")

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig2_multicollinearity_forensics.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 3: Hyperparameter Tuning Curves (Ridge, Lasso, ElasticNet 2D, PCR)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))

# (a) Ridge Tuning Curve
ax = axes[0, 0]
ax.plot(np.log10(ridge_curve["alpha"]), ridge_curve["mse_mean"], color=NAVY, lw=2.0, label="5 折 CV 均值 MSE")
ax.fill_between(np.log10(ridge_curve["alpha"]),
                ridge_curve["mse_mean"] - ridge_curve["mse_se"],
                ridge_curve["mse_mean"] + ridge_curve["mse_se"],
                color=NAVY, alpha=0.16, label="±1 标准误带 (SE)")
ax.axvline(np.log10(best_params["ridge_alpha_min"]), color=CORAL, linestyle="--", lw=1.4, label=f"α_min = {best_params['ridge_alpha_min']:.2f}")
ax.axvline(np.log10(best_params["ridge_alpha_1se"]), color=TEAL, linestyle=":", lw=1.5, label=f"α_1se = {best_params['ridge_alpha_1se']:.0f}")
ax.set_xlabel("log10(α)")
ax.set_ylabel("5 折交叉验证 MSE")
ax.set_title("(a) 岭回归 (Ridge) 交叉验证曲线", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.2, loc="upper left")
ax.grid(True)

# (b) Lasso Tuning Curve with top nnz axis
ax = axes[0, 1]
log_a = np.log10(lasso_curve["alpha"])
ax.plot(log_a, lasso_curve["mse_mean"], color=TEAL, lw=2.0, label="5 折 CV 均值 MSE")
ax.fill_between(log_a,
                lasso_curve["mse_mean"] - lasso_curve["mse_se"],
                lasso_curve["mse_mean"] + lasso_curve["mse_se"],
                color=TEAL, alpha=0.18, label="±1 标准误带 (SE)")
ax.axvline(np.log10(best_params["lasso_alpha_min"]), color=CORAL, linestyle="--", lw=1.4, label=f"α_min = {best_params['lasso_alpha_min']:.4f} (75 特征)")
ax.axvline(np.log10(best_params["lasso_alpha_1se"]), color=PURPLE, linestyle="-.", lw=1.5, label=f"α_1se = {best_params['lasso_alpha_1se']:.4f} (11 特征)")
ax.set_xlabel("log10(α)")
ax.set_ylabel("5 折交叉验证 MSE")
ax.set_title("(b) Lasso 交叉验证曲线与 1-SE 准则", fontsize=11, fontweight="bold", pad=22)
ax.legend(fontsize=8.0, loc="upper left")
ax.grid(True)
ax_top = ax.twiny()
ax_top.spines["top"].set_visible(True)
ax_top.spines["top"].set_color(SLATE)
tick_indices = [0, 12, 24, 36, 48, 60]
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks([log_a.iloc[i] for i in tick_indices])
ax_top.set_xticklabels([f"{int(lasso_curve['nnz'].iloc[i])}" for i in tick_indices], fontsize=8, color=SLATE)
ax_top.set_xlabel("非零特征数", fontsize=8.5, color=SLATE)

# (c) ElasticNet 2D Grid Heatmap
ax = axes[1, 0]
piv = en_grid.pivot(index="l1_ratio", columns="alpha", values="mse_mean")
sub_cols = piv.columns[::2]
piv_sub = piv[sub_cols]
sns.heatmap(piv_sub * 1000, cmap="viridis_r", vmin=18.5, vmax=26.0, ax=ax, cbar_kws={"label": "CV MSE ($\\times 10^{-3}$)"})
ax.set_xticklabels([f"{c:.1e}" for c in sub_cols], rotation=50, ha="right", fontsize=7.5)
ax.set_yticklabels([f"{r:.2f}" for r in piv_sub.index], rotation=0, fontsize=8.5)
ax.set_xlabel("惩罚强度 α")
ax.set_ylabel("L1 混合比例 (l1_ratio)")
ax.set_title("(c) 弹性网络二维网格搜索热力图", fontsize=11, fontweight="bold")

# (d) PCR Tuning Curve
ax = axes[1, 1]
ax.plot(pcr_curve["n_components"], pcr_curve["mse_mean"], marker="o", ms=4.5, color=PURPLE, lw=2.0, label="5 折 CV 均值 MSE")
ax.fill_between(pcr_curve["n_components"],
                pcr_curve["mse_mean"] - pcr_curve["mse_se"],
                pcr_curve["mse_mean"] + pcr_curve["mse_se"],
                color=PURPLE, alpha=0.16, label="±1 标准误带 (SE)")
ax.axvline(best_params["pcr_best_k"], color=CORAL, linestyle="--", lw=1.4, label=f"最优主成分数 k = {best_params['pcr_best_k']}")
ax.set_xlabel("保留主成分数量 k")
ax.set_ylabel("5 折交叉验证 MSE")
ax.set_title("(d) 主成分回归 (PCR) 交叉验证曲线", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.2, loc="upper right")
ax.grid(True)

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig3_cv_tuning_curves.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 4: Regularization Paths (Ridge & Lasso) + OLS Sign-Flip Comparison
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
key_path_feats = ["PctKids2Par", "PctIlleg", "racepctblack", "racePctWhite", "PctPersDenseHous",
                  "MalePctDivorce", "TotalPctDiv", "PctHousOwnOcc", "PctPersOwnOccup", "MedRent", "HousVacant"]
palette_path = sns.color_palette("tab10", len(key_path_feats))

# (a) Ridge Path
ax = axes[0]
for feat, col in zip(key_path_feats, palette_path):
    ax.plot(np.log10(path_l2["alpha"]), path_l2[feat], lw=1.6, label=feat, color=col)
ax.axhline(0, color="#333333", lw=0.8, linestyle="--")
ax.axvline(np.log10(best_params["ridge_alpha_min"]), color=CORAL, lw=1.3, linestyle="--", label=f"α_min={best_params['ridge_alpha_min']:.1f}")
ax.set_xlabel("log10(α)")
ax.set_ylabel("标准化回归系数 β")
ax.set_title("(a) 岭回归系数收缩路径", fontsize=11.2, fontweight="bold")
ax.legend(fontsize=7.0, ncol=2, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
ax.grid(True)

# (b) Lasso Path
ax = axes[1]
for feat, col in zip(key_path_feats, palette_path):
    ax.plot(np.log10(path_l1["alpha"]), path_l1[feat], lw=1.6, label=feat, color=col)
ax.axhline(0, color="#333333", lw=0.8, linestyle="--")
ax.axvline(np.log10(best_params["lasso_alpha_min"]), color=CORAL, lw=1.3, linestyle="--", label="α_min")
ax.axvline(np.log10(best_params["lasso_alpha_1se"]), color=PURPLE, lw=1.3, linestyle="-.", label="α_1se")
ax.set_xlabel("log10(α)")
ax.set_ylabel("标准化回归系数 β")
ax.set_title("(b) Lasso 系数稀疏收缩路径", fontsize=11.2, fontweight="bold")
ax.legend(fontsize=7.0, ncol=2, loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
ax.grid(True)

# (c) OLS Sign-Flip Comparison
ax = axes[2]
flip_feats = ["PctHousOwnOcc", "TotalPctDiv", "medFamInc", "PctEmploy", "PctPopUnderPov", "numbUrban", "perCapInc"]
sub_f = coef_df[coef_df["feature"].isin(flip_feats)].set_index("feature").loc[flip_feats]
y_pos = np.arange(len(flip_feats))
h = 0.26
ax.barh(y_pos + h, sub_f["Univariate_r"] * 0.15, height=h, color=SLATE, alpha=0.55, label="单变量相关方向 (0.15×r)")
ax.barh(y_pos, sub_f["OLS"], height=h, color=CORAL, alpha=0.9, label="OLS 系数")
ax.barh(y_pos - h, sub_f["ElasticNet"], height=h, color=TEAL, alpha=0.92, label="ElasticNet 系数")
ax.axvline(0, color="#222222", lw=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(flip_feats, fontsize=8.8)
ax.set_xlim(-0.115, 0.118)
ax.set_xlabel("系数值 / 缩放相关方向")
ax.set_title("(c) OLS 共线性系数符号反转与正则化对比", fontsize=11.2, fontweight="bold")
ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
ax.grid(axis="x")

plt.tight_layout(pad=1.8)
plt.savefig(f"{FIG_DIR}/fig4_regularization_paths_signflip.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 5: Random CV vs Spatial State GroupKFold + LEMAS High-p/n Dual-Track
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

# (a) 7 models: Random CV vs GroupKFold
ax = axes[0]
m_labels = ["OLS\n(100维)", "Ridge\n(100维)", "Lasso min\n(75维)", "Lasso 1-SE\n(11维)", "ElasticNet\n(75维)", "PCR\n(90主成分)", "Huber\n(100维)"]
x = np.arange(len(m_labels))
w = 0.36
ax.bar(x - w/2, model_sum["Rand_RMSE_mean"], yerr=model_sum["Rand_RMSE_sd"], width=w,
       color=NAVY, alpha=0.88, capsize=3.5, label="随机 5 折 CV (Random KFold)")
b2 = ax.bar(x + w/2, model_sum["Group_RMSE_mean"], yerr=model_sum["Group_RMSE_sd"], width=w,
            color=CORAL, alpha=0.85, capsize=3.5, label="跨州空间 5 折 CV (State GroupKFold)")
b2[3].set_color(TEAL)
ax.set_ylim(0.11, 0.195)
ax.set_xticks(x)
ax.set_xticklabels(m_labels, fontsize=8.5)
ax.set_ylabel("5 折交叉验证 RMSE（均值 ± 标准差）")
ax.set_title("(a) 随机 5 折与跨州空间 GroupKFold 泛化性能对比", fontsize=11.2, fontweight="bold", pad=8)
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(axis="y")

# (b) LEMAS Complete Subcohort (n=319) Dual-Track R2 Comparison
ax = axes[1]
sc_models = ["OLS", "Ridge(CV)", "Lasso(CV)", "ElasticNet(CV)"]
r2_census = subcohort_df[subcohort_df["Track"].str.contains("99 Pure")].set_index("Model").loc[sc_models, "R2"].values
r2_lemas = subcohort_df[subcohort_df["Track"].str.contains("23 LEMAS")].set_index("Model").loc[sc_models, "R2"].values
x2 = np.arange(len(sc_models))
w2 = 0.35
ax.bar(x2 - w2/2, r2_census, width=w2, color=NAVY, alpha=0.88, label="仅 99 维普查特征 (p/n = 0.31)")
ax.bar(x2 + w2/2, r2_lemas, width=w2, color=AMBER, alpha=0.88, label="99 普查 + 23 警务特征 (p/n = 0.38)")
ax.set_ylim(0.20, 0.75)
ax.set_xticks(x2)
ax.set_xticklabels(["OLS", "Ridge", "Lasso", "ElasticNet"], fontsize=9.2)
ax.set_ylabel("5 折交叉验证决定系数 R²")
ax.set_title("(b) LEMAS 完整子样本 (n=319) 高维双轨对照", fontsize=11.2, fontweight="bold", pad=8)
ax.legend(fontsize=8.4, loc="lower right")
ax.grid(axis="y")

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig5_model_comparison_validation.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 6: Bootstrap Stability Selection (Forest Plot + Grouping Effect)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

# (a) Top-15 ElasticNet Bootstrap 95% CI Forest Plot
ax = axes[0]
top15_s = stab_df.head(15).iloc[::-1]
y_idx = np.arange(len(top15_s))
for idx_i, (_, r) in enumerate(top15_s.iterrows()):
    color = CORAL if r["en_mean"] > 0 else TEAL
    ax.plot([r["en_ci_low"], r["en_ci_high"]], [idx_i, idx_i], color=color, lw=2.2, alpha=0.85)
    ax.scatter(r["en_mean"], idx_i, color=color, s=44, zorder=5, edgecolor="white", linewidth=0.6)
ax.axvline(0, color="#333333", linestyle="--", lw=1.0)
ax.set_yticks(y_idx)
ax.set_yticklabels(top15_s["feature"], fontsize=8.8)
ax.set_xlim(-0.10, 0.12)
ax.set_xlabel("Bootstrap 标准化回归系数均值及 95% 经验置信区间 (B = 200)")
ax.set_title("(a) ElasticNet Top-15 特征系数 95% 置信区间", fontsize=11.2, fontweight="bold", pad=8)
ax.grid(axis="x")
ax.scatter([], [], color=CORAL, label="正向关联因子 (β > 0)")
ax.scatter([], [], color=TEAL, label="负向关联因子 (β < 0)")
ax.legend(fontsize=8.3, loc="lower right")

# (b) Collinear Block Selection Frequency: Lasso 1-SE vs ElasticNet
ax = axes[1]
grp_feats = [
    "PctKids2Par", "PctYoungKids2Par", "PctTeen2Par", "PctFam2Par",
    "MalePctDivorce", "FemalePctDiv", "TotalPctDiv",
    "MedRent", "RentHighQ", "RentMedian",
    "HousVacant", "numbUrban", "population"
]
sub_g = stab_df.set_index("feature").loc[grp_feats].iloc[::-1]
y_g = np.arange(len(grp_feats))
h_g = 0.36
ax.barh(y_g + h_g/2, sub_g["lasso_1se_freq"] * 100, height=h_g, color=PURPLE, alpha=0.82, label="Lasso (1-SE) 入选频率 (%)")
ax.barh(y_g - h_g/2, sub_g["en_freq"] * 100, height=h_g, color=NAVY, alpha=0.88, label="ElasticNet 入选频率 (%)")
for sep in [2.5, 5.5, 8.5]:
    ax.axhline(sep, color=SLATE, linestyle=":", lw=1.0)
ax.set_yticks(y_g)
ax.set_yticklabels(sub_g.index, fontsize=8.6)
ax.set_xlim(0, 108)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("200 次 Bootstrap 重抽样特征入选频率 (%)")
ax.set_title("(b) 强共线团块验证：Lasso 单一选择 vs. 弹性网络分组效应", fontsize=11.2, fontweight="bold", pad=8)
ax.legend(fontsize=8.3, loc="lower right")
ax.grid(axis="x")

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig6_bootstrap_stability.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 7: Out-of-Fold Residual, Heteroscedasticity & Cook's Distance Diagnostics
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

# (a) Raw Y ElasticNet Residuals vs Fitted
ax = axes[0, 0]
ax.scatter(oof_diag["raw_pred"], oof_diag["raw_resid"], alpha=0.35, s=14, color=NAVY, edgecolor="none", label="常规样本")
cap_mask = oof_diag["y_true"] == 1.0
ax.scatter(oof_diag.loc[cap_mask, "raw_pred"], oof_diag.loc[cap_mask, "raw_resid"], s=22, color=CORAL, alpha=0.85, label="上尾截尾样本 (y=1.00, n=44)")
ax.axhline(0, color="#222222", linestyle="--", lw=1.1)
ax.axvline(0, color=AMBER, linestyle=":", lw=1.3, label="非负边界 ŷ = 0")
ax.set_xlabel("折外拟合值 ŷ（原始尺度 ElasticNet）")
ax.set_ylabel("折外残差 e = y - ŷ")
ax.set_title("(a) 原始尺度 ElasticNet 折外残差散点图", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.0, loc="upper left")
ax.grid(True)

# (b) Sqrt(Y) ElasticNet Residuals vs Fitted (Modeling Scale)
ax = axes[0, 1]
ax.scatter(oof_diag["sqrt_fitted_z"], oof_diag["sqrt_resid_z"], alpha=0.35, s=14, color=TEAL, edgecolor="none", label="常规样本")
ax.scatter(oof_diag.loc[cap_mask, "sqrt_fitted_z"], oof_diag.loc[cap_mask, "sqrt_resid_z"], s=22, color=CORAL, alpha=0.85, label="上尾截尾样本 (y=1.00)")
ax.axhline(0, color="#222222", linestyle="--", lw=1.1)
ax.set_xlabel("折外拟合值 ẑ（平方根变换尺度 √Y）")
ax.set_ylabel("折外残差 e_z = √y - ẑ")
ax.set_title("(b) √Y 变换后折外残差散点图", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.0, loc="upper left")
ax.grid(True)

# (c) Q-Q Plot Comparison (Standardized residuals)
ax = axes[1, 0]
r_raw_std = (oof_diag["raw_resid"] - oof_diag["raw_resid"].mean()) / oof_diag["raw_resid"].std()
r_sq_std = (oof_diag["sqrt_resid_z"] - oof_diag["sqrt_resid_z"].mean()) / oof_diag["sqrt_resid_z"].std()
osm1, osr1 = stats.probplot(r_raw_std, dist="norm")[0]
osm2, osr2 = stats.probplot(r_sq_std, dist="norm")[0]
ax.scatter(osm1, osr1, s=10, alpha=0.55, color=CORAL, label="原始尺度残差 (W = 0.936)")
ax.scatter(osm2, osr2, s=10, alpha=0.55, color=TEAL, label="√Y 变换残差 (W = 0.982)")
ax.plot([-3.5, 3.5], [-3.5, 3.5], color="#222222", linestyle="--", lw=1.2, label="标准正态参考线")
ax.set_xlabel("标准正态理论分位数")
ax.set_ylabel("标准化折外残差分位数")
ax.set_title("(c) 折外残差正态 Q-Q 对比图", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.2, loc="upper left")
ax.grid(True)

# (d) Cook's Distance Diagnostic Plot
ax = axes[1, 1]
cd = oof_diag["cooks_d"].values
thresh = 4.0 / len(cd)
ax.vlines(np.arange(len(cd)), 0, cd, color=NAVY, alpha=0.45, lw=0.7)
high_cd = cd > thresh
ax.scatter(np.where(high_cd)[0], cd[high_cd], color=CORAL, s=15, zorder=4, label=f"强影响社区 (D > 4/n, n={high_cd.sum()})")
ax.axhline(thresh, color=CORAL, linestyle="--", lw=1.2, label=f"经验阈值 4/n = {thresh:.4f}")
ax.set_ylim(0, 0.034)
ax.set_xlabel("社区样本序号")
ax.set_ylabel("Cook's Distance (D_i)")
ax.set_title("(d) Cook's Distance 强影响点分布", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.2, loc="upper right")
ax.grid(axis="y")

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig7_residual_diagnostics.png", bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 8: Clustering Parameter Selection (Elbow/Silhouette + DBSCAN k-dist),
#           PCA-KMeans Archetypes & High-Risk ROC Curves (Clean 2x2)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))

# (a) K-Means Elbow (Inertia) + Silhouette Score (Dual-Axis)
ax = axes[0, 0]
l1 = ax.plot(km_sel["k"], km_sel["inertia"] / 1e4, marker="o", color=NAVY, lw=2.0, label="簇内平方和 Inertia (×10⁴)")
ax.set_xlabel("聚类簇数 K")
ax.set_ylabel("簇内平方和 Inertia (×10⁴)", color=NAVY)
ax.tick_params(axis="y", labelcolor=NAVY)
ax.set_xticks(km_sel["k"])
ax.grid(True)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
l2 = ax2.plot(km_sel["k"], km_sel["silhouette"], marker="s", color=TEAL, lw=2.0, linestyle="--", label="轮廓系数 Silhouette")
ax2.set_ylabel("轮廓系数 (Silhouette Score)", color=TEAL)
ax2.tick_params(axis="y", labelcolor=TEAL)
ax.axvline(4, color=CORAL, linestyle=":", lw=1.3)
lines = l1 + l2
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, fontsize=8.2, loc="upper right")
ax.set_title("(a) K-Means 肘部法与轮廓系数寻优 (PCA-15)", fontsize=11, fontweight="bold", pad=8)

# (b) DBSCAN k-distance plot (k=10, PCA-10)
ax = axes[0, 1]
ax.plot(db_kdist["sorted_idx"], db_kdist["k_dist_10"], color=NAVY, lw=1.8, label="第 10 最近邻欧氏距离")
ax.axhline(5.5, color=CORAL, linestyle="--", lw=1.3, label="拐点参考半径 eps = 5.5")
ax.set_xlabel("按距离升序排列的社区样本序号")
ax.set_ylabel("第 10 最近邻距离")
ax.set_title("(b) DBSCAN 10-距离拐点图 (PCA-10)", fontsize=11, fontweight="bold", pad=8)
ax.legend(fontsize=8.3, loc="upper left")
ax.grid(True)

# (c) PCA 2D Scatter colored by K=4 community archetypes
ax = axes[1, 0]
X_p = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[pure_census_cols]))
Z_2d = PCA(n_components=2, random_state=42).fit_transform(X_p)
cluster_names = {
    3: "簇 3：富裕郊区型 (n=374, 均犯罪=0.110)",
    1: "簇 1：中产小城型 (n=663, 均犯罪=0.121)",
    0: "簇 0：低收入承压型 (n=763, 均犯罪=0.347)",
    2: "簇 2：高密度都市型 (n=194, 均犯罪=0.453)",
}
c_palette = {3: TEAL, 1: NAVY, 0: AMBER, 2: CORAL}
for cid in [3, 1, 0, 2]:
    mask = cluster_df["cluster_k4"].values == cid
    ax.scatter(Z_2d[mask, 0], Z_2d[mask, 1], s=14, alpha=0.62, color=c_palette[cid], label=cluster_names[cid], edgecolor="none")
evr = pca_meta["explained_variance_ratio"]
ax.set_xlabel(f"主成分 PC1（解释方差 {evr[0]*100:.1f}%）")
ax.set_ylabel(f"主成分 PC2（解释方差 {evr[1]*100:.1f}%）")
ax.set_title("(c) PCA-KMeans 社区画像分布 (K=4)", fontsize=11, fontweight="bold", pad=8)
ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
ax.grid(True)

# (d) ROC Curves for Top-25% High-Risk Early Warning
ax = axes[1, 1]
roc_styles = [
    ("Logistic (L2 Ridge)", NAVY, "-", 2.1),
    ("Logistic (ElasticNet)", TEAL, "--", 2.0),
    ("Logistic (L1 Lasso)", PURPLE, "-.", 1.9),
    ("Logistic (Unregularized)", SLATE, ":", 1.7),
    ("Gaussian Naive Bayes (PCA-15)", AMBER, "--", 1.8),
    ("Gaussian Naive Bayes (Raw)", CORAL, ":", 1.8),
]
for cname, col, ls, lw in roc_styles:
    if cname in roc_data:
        rd = roc_data[cname]
        row_c = clf_df[clf_df["Model"] == cname].iloc[0]
        ax.plot(rd["fpr"], rd["tpr"], color=col, linestyle=ls, lw=lw,
                label=f"{cname} (AUC={row_c['ROC_AUC_mean']:.4f}±{row_c['ROC_AUC_sd']:.4f})")
ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", lw=1.0, label="随机基线 (AUC=0.5000)")
ax.set_xlabel("假阳性率 (False Positive Rate)")
ax.set_ylabel("真阳性率 (True Positive Rate)")
ax.set_title("(d) Top-25% 高危暴力犯罪社区预警 ROC 曲线", fontsize=11, fontweight="bold", pad=8)
ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
ax.grid(True)

plt.tight_layout(pad=2.0)
plt.savefig(f"{FIG_DIR}/fig8_unsupervised_and_classification.png", bbox_inches="tight")
plt.close()

print("Generated all 8 clean direct-output figures in:", FIG_DIR)
