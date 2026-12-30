<div align="center">

<h1>Communities and Crime</h1>
<h3>Statistical Modeling, Feature Stability &amp; Cross-State Validation</h3>

<p>
  <a href="https://chenhaotian124.github.io/communities-crime-statistical-modeling/">
    <img src="https://img.shields.io/badge/Interactive_Report-GitHub_Pages-0F766E?style=flat-square&logo=githubpages&logoColor=white" alt="Interactive HTML Report" />
  </a>
  <a href="https://doi.org/10.24432/C53W3X">
    <img src="https://img.shields.io/badge/Dataset-UCI_Communities_%26_Crime-1D4ED8?style=flat-square&logo=readthedocs&logoColor=white" alt="UCI Dataset" />
  </a>
  <a href="requirements.txt">
    <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
  </a>
</p>

<p>
  <a href="README.md">
    <img src="https://img.shields.io/badge/English-Current-1E293B?style=flat-square&logo=googletranslate&logoColor=white" alt="English" />
  </a>
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%88%87%E6%8D%A2%E4%B8%AD%E6%96%87-2563EB?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" />
  </a>
</p>

<p>
  <a href="#key-highlights--findings">Key Findings</a> &middot;
  <a href="#selected-visual-outputs">Visual Outputs</a> &middot;
  <a href="#repository-structure">Structure</a> &middot;
  <a href="#reproduction">Reproduction</a> &middot;
  <a href="#methodological-boundaries">Methodology</a>
</p>

</div>

---

An end-to-end, leak-free statistical modeling and diagnostic study on the UCI *Communities and Crime* dataset (`n = 1,994` communities across `46` US states, `128` raw attributes integrating the 1990 US Census, 1990 LEMAS police survey, and 1995 FBI UCR).

> **Interactive HTML Report**: View online via GitHub Pages at **[https://chenhaotian124.github.io/communities-crime-statistical-modeling/](https://chenhaotian124.github.io/communities-crime-statistical-modeling/)** (source in [`docs/index.html`](docs/index.html)).

---

## Key Highlights & Findings

| Analytical Stage | Method / Design | Main Quantitative Result |
| :--- | :--- | :--- |
| **1. Data Audit & Missingness** | Block missingness audit + Mann–Whitney U / Welch t / Cohen's *d* | 22 LEMAS police variables are jointly missing in **1,675 communities (84.00%)**; group tests reject MCAR ($p = 2.26 \times 10^{-149}$ for `population`). `LemasPctOfficDrugUn` is identically `0` when LEMAS is missing, indicating suspected zero-imputation. |
| **2. Multicollinearity Diagnostics** | Pairwise correlation, VIF, design matrix condition number | **65%** of 100 diagnostic predictors have $\text{VIF} > 10$ (max $\text{VIF} = 1,037.4$, $\kappa(X^T X) = 39,978$); **15** strongly correlated features exhibit OLS coefficient sign flips. |
| **3. Regularization & Cross-State CV** | OLS, Ridge, Lasso (`min` & `1-SE`), ElasticNet, PCR, Huber; Random 5-Fold + 5×5 Nested CV + 46-State GroupKFold | On Random 5-Fold CV, ElasticNet and Lasso(`min`) tie at **RMSE = 0.1356** ($R^2 = 0.6581$). On 46-State **GroupKFold**, **Lasso 1-SE** achieves the lowest **RMSE = 0.1468** ($R^2 = 0.5722$) while retaining only **11 features** in full-sample fit. |
| **4. LEMAS Subcohort Ablation** | Dual-track evaluation on complete subcohort (`n = 319`, `p = 99` vs `122`) | Under high $p/n = 0.38$, ElasticNet lifts $R^2$ from OLS's `0.3488` to **`0.6196` (+27.1 pp)**; adding 23 police features does not improve predictive accuracy over 99 census features (`0.6230` vs `0.6196`). |
| **5. Bootstrap Stability (`B = 200`)** | Nonparametric bootstrap selection frequencies & 95% empirical intervals | **24 features** have 95% empirical intervals strictly excluding zero under ElasticNet, illustrating the L1+L2 grouping effect compared to Lasso 1-SE's single-representative selection. |
| **6. Variance Stabilization & Diagnostics** | Fold-safe $\sqrt{Y}$ + variance correction, $\log(Y+0.01)$ + Duan smearing, Yeo–Johnson; Shapiro–Wilk, Breusch–Pagan, Cook's *D* | $\sqrt{Y}$ with second-order variance correction lowers original-scale **RMSE to 0.1340** ($R^2 = 0.6659$), eliminates all **69** negative predictions, and reduces the BP test statistic from `212.61` to `50.01` (though heteroscedasticity and non-normality persist). |
| **7. PCA, Clustering & Classification** | PCA, K-Means (`K = 2..10`), DBSCAN, fold-safe cluster-feature fusion, Stratified 5-Fold classification ($Q_{75} = 0.33$) | Top 11/22 PCs explain 80.47%/90.21% of variance; cluster distance fusion reduces RMSE by only `0.24%`. For upper-quartile binary classification (`505` positive / `25.33%`), **L2 Logistic Regression** reaches **ROC-AUC = 0.9240**, outperforming Gaussian Naive Bayes (`0.8957`). |

---

## Selected Visual Outputs

### Missingness Mechanism & Target Distribution
![Missingness Mechanism and Target Distribution](figures/fig1_missing_mechanism_target.png)

### Random CV vs. Cross-State GroupKFold & High-$p/n$ Subcohort
![Model Comparison and Cross-State Validation](figures/fig5_model_comparison_validation.png)

### Bootstrap Stability (`B = 200`) & Grouping Effect
![Bootstrap Stability](figures/fig6_bootstrap_stability.png)

### Residual Diagnostics, $\sqrt{Y}$ Transformation & Cook's Distance
![Residual Diagnostics](figures/fig7_residual_diagnostics.png)

---

## Repository Structure

```text
communities-crime-statistical-modeling/
├── README.md                       # English README
├── README_zh.md                    # Simplified Chinese README
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── index.html                  # Interactive HTML statistical analysis report (GitHub Pages)
│   └── assets/                     # Report figures (img_01.png ~ img_12.png)
├── scripts/
│   ├── 01_data_audit.py            # Missingness tests, target audit, VIF & condition number
│   ├── 02_core_modeling.py         # Regularized regression, Random/Nested/GroupKFold CV, ablations & paired tests
│   ├── 03_deep_diagnostics.py      # Bootstrap stability, target transforms, residual diagnostics, PCA/clustering/classification
│   └── 04_generate_figures.py      # Direct-output academic figures (300 DPI)
├── data/
│   ├── communities.data            # Raw UCI dataset
│   ├── communities.names           # Raw UCI attribute definitions
│   └── *.csv / *.json              # Reproducible intermediate tables and metrics
└── figures/
    └── fig1_*.png ~ fig8_*.png     # 8 high-resolution figures
```

---

## Reproduction

All preprocessing steps (median imputation, Z-score scaling, PCA, clustering, and target transforms) are encapsulated inside `scikit-learn` fold-level `Pipeline`s with a fixed random seed (`SEED = 42`) and pure relative paths.

```bash
pip install -r requirements.txt

python3 scripts/01_data_audit.py
python3 scripts/02_core_modeling.py
python3 scripts/03_deep_diagnostics.py
python3 scripts/04_generate_figures.py
```

---

## Methodological Boundaries

- All findings are based on historical 1990/1995 cross-sectional observational data and represent **predictive and statistical associations**, not causal effects.
- Community-level aggregates should not be extrapolated to individual-level risk (ecological fallacy).
- The upper-quartile binary threshold ($Q_{75} = 0.33$) is a statistical benchmark defined on historical samples rather than an operational public-safety threshold.

---

## Data Source & License

- **Dataset**: Redmond, M. (2009). *Communities and Crime* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53W3X
- **License**: [MIT License](LICENSE)
