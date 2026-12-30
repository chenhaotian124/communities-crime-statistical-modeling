<div align="center">

<h1>社区暴力犯罪率统计建模研究</h1>
<h3>多源高维社会经济特征下的统计建模、特征稳定性与跨州验证</h3>

<p>
  <a href="https://chenhaotian124.github.io/communities-crime-statistical-modeling/">
    <img src="https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E4%BA%A4%E4%BA%92%E6%8A%A5%E5%91%8A-GitHub_Pages-0F766E?style=flat-square&logo=githubpages&logoColor=white" alt="在线交互式 HTML 报告" />
  </a>
  <a href="https://doi.org/10.24432/C53W3X">
    <img src="https://img.shields.io/badge/%E6%95%B0%E6%8D%AE%E9%9B%86-UCI_Communities_%26_Crime-1D4ED8?style=flat-square&logo=readthedocs&logoColor=white" alt="UCI 数据集" />
  </a>
  <a href="requirements.txt">
    <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/%E5%BC%80%E6%BA%90%E5%8D%8F%E8%AE%AE-MIT-475569?style=flat-square" alt="MIT 开源协议" />
  </a>
</p>

<p>
  <a href="README.md">
    <img src="https://img.shields.io/badge/English-Switch-2563EB?style=flat-square&logo=googletranslate&logoColor=white" alt="English" />
  </a>
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-1E293B?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" />
  </a>
</p>

<p>
  <a href="#核心亮点与主要定量结论">核心结论</a> &middot;
  <a href="#精选可视化成果">可视化成果</a> &middot;
  <a href="#仓库目录结构">目录结构</a> &middot;
  <a href="#一键复现">一键复现</a> &middot;
  <a href="#方法学边界声明">方法学边界</a>
</p>

</div>

---

基于 UCI *Communities and Crime* 数据集（涵盖美国 `46` 个州共 `n = 1,994` 个社区、`128` 个原始属性，融合 1990 年美国人口普查、1990 年 LEMAS 警务调查与 1995 年 FBI UCR 犯罪统计数据）开展的端到端、无数据泄漏的统计建模与深度诊断研究。

> **在线交互式 HTML 报告**：可直接通过 GitHub Pages 浏览 **[https://chenhaotian124.github.io/communities-crime-statistical-modeling/](https://chenhaotian124.github.io/communities-crime-statistical-modeling/)**（源文件位于 [`docs/index.html`](docs/index.html)）。

---

## 核心亮点与主要定量结论

| 分析阶段 | 方法与实验设计 | 主要定量结论 |
| :--- | :--- | :--- |
| **1. 数据审计与缺失机制检验** | 块状缺失模式审计 + Mann–Whitney U / Welch t 检验 / Cohen's *d* | 22 个 LEMAS 警务变量在 **1,675 个社区（84.00%）** 中呈现同步块状缺失；分组检验强烈拒绝 MCAR 假设（如 `population` 的 $p = 2.26 \times 10^{-149}$）。此外，`LemasPctOfficDrugUn` 在 LEMAS 缺失社区中恒为 `0`，存在疑似零值填补现象。 |
| **2. 多重共线性取证诊断** | 两两相关性分析、方差膨胀因子（VIF）、设计矩阵条件数 | 100 个诊断预测变量中有 **65%** 满足 $\text{VIF} > 10$（最大 $\text{VIF} = 1,037.4$，条件数 $\kappa(X^T X) = 39,978$）；**15** 个强相关特征在 OLS 回归中出现系数符号翻转。 |
| **3. 正则化回归与跨州交叉验证** | OLS、Ridge、Lasso（`min` 与 `1-SE`）、ElasticNet、PCR、Huber；随机 5 折 + 5×5 嵌套 CV + 46 州 GroupKFold | 随机 5 折 CV 中，ElasticNet 与 Lasso（`min`）并列取得 **RMSE = 0.1356**（$R^2 = 0.6581$）。在 46 州 **GroupKFold** 跨州泛化评估下，**Lasso 1-SE** 取得最低 **RMSE = 0.1468**（$R^2 = 0.5722$），且全样本拟合仅保留 **11 个核心特征**。 |
| **4. LEMAS 完整子队列消融实验** | 在完整警务子队列（`n = 319`）对比纯普查 `p = 99` 与普查+警务 `p = 122` | 在高维小样本比 $p/n = 0.38$ 条件下，ElasticNet 将 $R^2$ 从 OLS 的 `0.3488` 提升至 **`0.6196`（+27.1 个百分点）**；引入 23 个警务特征并未带来优于 99 个普查特征的预测增益（`0.6230` vs `0.6196`）。 |
| **5. Bootstrap 稳定性分析（`B = 200`）** | 非参数重抽样特征入选频率与 95% 经验置信区间 | ElasticNet 下有 **24 个特征** 的 95% 经验区间严格不含零，体现 L1+L2 惩罚在强共线性特征群上的分组保留效应，与 Lasso 1-SE 倾向单一代表筛选形成对照。 |
| **6. 方差稳定化变换与残差诊断** | 折内安全 $\sqrt{Y}$ + 二阶方差修正、$\log(Y+0.01)$ + Duan smearing、Yeo–Johnson；Shapiro–Wilk、Breusch–Pagan、Cook's *D* | $\sqrt{Y}$ 结合二阶方差修正将原始尺度 **RMSE 降至 0.1340**（$R^2 = 0.6659$），彻底消除全部 **69** 个负值预测，并将 Breusch–Pagan 统计量从 `212.61` 大幅降至 `50.01`（但仍存在一定异方差与非正态性）。 |
| **7. PCA、聚类结构与高风险分类** | PCA、K-Means（`K = 2..10`）、DBSCAN、折内安全聚类距离融合、分层 5 折二分类（上四分位阈值 $Q_{75} = 0.33$） | 前 11 / 22 个主成分分别解释 80.47% / 90.21% 的方差；引入聚类距离特征仅使 RMSE 降低 `0.24%`。在上四分位高犯罪风险二分类任务中（正类 `505` 个，占比 `25.33%`），**L2 逻辑回归**取得 **ROC-AUC = 0.9240**，显著优于高斯朴素贝叶斯（`0.8957`）。 |

---

## 精选可视化成果

### 缺失机制审计与目标变量分布
![缺失机制与目标分布](figures/fig1_missing_mechanism_target.png)

### 随机交叉验证 vs. 跨州 GroupKFold 与高 $p/n$ 子队列对比
![模型对比与跨州验证](figures/fig5_model_comparison_validation.png)

### Bootstrap 稳定性（`B = 200`）与分组效应
![Bootstrap 稳定性分析](figures/fig6_bootstrap_stability.png)

### 残差诊断、$\sqrt{Y}$ 变换与 Cook 距离强影响点分析
![残差诊断与目标变换](figures/fig7_residual_diagnostics.png)

---

## 仓库目录结构

```text
communities-crime-statistical-modeling/
├── README.md                       # 英文说明文档
├── README_zh.md                    # 简体中文说明文档
├── LICENSE                         # MIT 开源协议
├── requirements.txt                # Python 依赖清单
├── .gitignore
├── docs/
│   ├── index.html                  # 在线交互式 HTML 统计分析报告（GitHub Pages）
│   └── assets/                     # 报告静态配图（img_01.png ~ img_12.png）
├── scripts/
│   ├── 01_data_audit.py            # 缺失机制检验、目标变量审计、VIF 与条件数计算
│   ├── 02_core_modeling.py         # 正则化回归、随机/嵌套/跨州 GroupKFold CV、消融与配对检验
│   ├── 03_deep_diagnostics.py      # Bootstrap 稳定性、目标变换、残差诊断、PCA/聚类/分类建模
│   └── 04_generate_figures.py      # 直接输出 300 DPI 学术图表
├── data/
│   ├── communities.data            # UCI 原始数据集
│   ├── communities.names           # UCI 原始属性定义文件
│   └── *.csv / *.json              # 可复现中间统计表与评估指标
└── figures/
    └── fig1_*.png ~ fig8_*.png     # 8 张高分辨率核心结果图
```

---

## 一键复现

全部预处理步骤（中位数插补、Z-score 标准化、PCA、聚类距离计算及目标变量变换参数估计）均严格封装在 `scikit-learn` 折内 `Pipeline` 中，固定随机种子（`SEED = 42`）并使用纯相对路径，确保零数据泄漏、结果完全可复现：

```bash
pip install -r requirements.txt

python3 scripts/01_data_audit.py
python3 scripts/02_core_modeling.py
python3 scripts/03_deep_diagnostics.py
python3 scripts/04_generate_figures.py
```

---

## 方法学边界声明

- 本研究全部结论均基于 1990 / 1995 年历史横截面观测数据，仅反映**统计相关性与预测关联**，不构成因果推断。
- 社区层面的聚合特征关联不得直接外推至个体层面的风险判断（避免生态谬误）。
- 上四分位高风险二分类阈值（$Q_{75} = 0.33$）仅作为历史样本上的统计评估基准，而非现实公共安全决策或执法阈值。

---

## 数据来源与许可协议

- **数据集来源**：Redmond, M. (2009). *Communities and Crime* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53W3X
- **开源协议**：[MIT License](LICENSE)
