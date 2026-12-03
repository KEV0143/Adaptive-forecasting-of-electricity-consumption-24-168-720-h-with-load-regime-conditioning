<div align="center">

<h1>考虑负荷状态的 24、168 和 720 小时逐小时用电量自适应预测</h1>

<p>2012–2023 年逐小时观测 · 周周期基线、梯度提升与组合预测</p>

<p>
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey?style=flat-square" alt="Windows and Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://github.com/KEV0143/Adaptive-forecasting-of-electricity-consumption-24-168-720-h-with-load-regime-conditioning/stargazers"><img src="https://img.shields.io/github/stars/KEV0143/Adaptive-forecasting-of-electricity-consumption-24-168-720-h-with-load-regime-conditioning?style=flat-square&amp;color=yellow" alt="GitHub stars"></a>
</p>

<p>
  <a href="README.md"><b>Русский</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="README.EN.md"><b>English</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="README.zh-CN.md"><b>简体中文</b></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/XGBoost-Gradient%20Boosting-3377AA?style=flat-square" alt="XGBoost">
  <img src="https://img.shields.io/badge/LightGBM-Gradient%20Boosting-3B8E5B?style=flat-square" alt="LightGBM">
  <img src="https://img.shields.io/badge/CatBoost-Gradient%20Boosting-yellow?style=flat-square" alt="CatBoost">
  <img src="https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=flat-square&amp;logo=pandas&amp;logoColor=white" alt="pandas">
</p>

<p>
  <b>A. E. Dzgoev, A. D. Lagunova, T. E. Saratova, P. G. Zaitsev, E. V. Klimkin</b><br>
  <i>俄罗斯技术大学（MIREA），莫斯科</i>
</p>

</div>

<p align="center"><a href="#data-method">数据与方法</a> &nbsp;·&nbsp; <a href="#point-results">测试结果</a> &nbsp;·&nbsp; <a href="#regime-effect">负荷状态的作用</a> &nbsp;·&nbsp; <a href="#reproduce">复现实验</a> &nbsp;·&nbsp; <a href="#registration">登记证书</a></p>

<h2 align="center">摘要</h2>

在逐小时用电量的组合预测中，各模型的权重取决于预测时域、提前量和最后一个观测小时的负荷状态。根据验证集上的平均绝对误差（MAE）分别估计稳定、过渡和峰值状态的权重，在测试前固定。测试期为 2022 年 1 月 1 日至 2023 年 1 月 31 日。

**测试集对称平均绝对百分比误差（sMAPE，%）**

| 预测时域 | 周周期重复基线 | 最优梯度提升模型 | 自适应组合 |
| --- | ---: | ---: | ---: |
| 24 小时 | 4.71 | 1.85 (LightGBM) | 1.74 |
| 168 小时 | 4.75 | 3.44 (XGBoost) | 3.10 |
| 720 小时 | 6.08 | 5.62 (CatBoost) | 4.79 |

相对于周周期重复基线，1 天、7 天和 30 天时域的 sMAPE 分别下降 63.0%、34.6% 和 21.2%。配对实验固定基模型预测后，考虑负荷状态使日前预测的 MAE 降低 0.95 MWh（95% 区间为 0.36 至 1.72）。一周和 30 天时域的区间均包含零。 [完整测试指标](results/paper/test_metrics_overall.csv) · [配对比较方法](#regime-effect)

<a name="registration"></a>

<h2 align="center">软件登记</h2>

俄罗斯联邦知识产权局（Rospatent）签发的软件登记证书 **第 2026697817 号**，于 **2026 年 11 月 30 日** 记入软件登记簿。登记软件的作者及权利人为 Egor V. Klimkin。

<p align="center">
  <a href="docs/registration/software-registration-2026697817.png"><img src="docs/registration/software-registration-2026697817.png" alt="俄罗斯软件国家登记证书，第 2026697817 号" width="345"></a>
</p>

<h2 align="center">引用格式</h2>

Dzgoev, A. E., Lagunova, A. D., Saratova, T. E., Zaitsev, P. G., and Klimkin, E. V. Adaptive forecasting of hourly electricity consumption for 24-, 168-, and 720-hour horizons with load-regime conditioning. Manuscript, 2026.

<a name="data-method"></a>

<h2 align="center">预测任务与原始数据</h2>

设 <i>y</i><sub>t</sub> 为第 <i>t</i> 小时用电量（MWh），<i>T</i><sub>t</sub> 为室外气温，τ 为最后一个已观测小时。对 <i>H</i> ∈ {24, 168, 720} 和 <i>h</i> = 1, …, <i>H</i>，预测量 <i>ŷ</i><sub>τ+h∣τ</sub> 由截至 τ 的观测与已知日历特征计算。递归过程使用此前预测的负荷。未来气温按季节性滞后估计。

<p align="center">
  <img src="docs/formulas/temperature-recursion.svg" alt="温度递推。τ 之后，前 24 小时和前 168 小时的温度分别取 0.7 和 0.3 加权。τ 及其之前采用实测温度。">
</p>

原始表含 97,177 行，覆盖 2012 年 1 月 1 日至 2023 年 1 月 31 日。对一个重复时间戳的用电量和气温取均值后，共得 97,176 个逐小时观测。[工作簿格式](data/README.md) · [数据汇总](results/paper/dataset_description.csv)

| 变量 | 单位 | 均值 | 标准差 | 中位数 | 最小值 | 最大值 | 偏度 | 超额峰度 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 用电量 | MWh | 4,681.3 | 987.7 | 4,649.0 | 2,293.8 | 7,755.2 | 0.090 | −0.530 |
| 室外气温 | °C | 6.8 | 10.6 | 6.3 | −29.9 | 34.4 | −0.084 | −0.567 |

<p align="center">
  <img src="docs/figures/load_distribution.png" alt="逐小时用电量的分布" width="950"><br>
  <em>图 1　 逐小时用电量的分布</em>
</p>

<p align="center">
  <img src="docs/figures/temperature_distribution.png" alt="室外气温分布" width="950"><br>
  <em>图 2　 室外气温分布</em>
</p>

<p align="center">
  <img src="docs/figures/dataset_overview.png" alt="月度用电量与连续 28 天的逐小时样本" width="950"><br>
  <em>图 3　 月度用电量与连续 28 天的逐小时样本</em>
</p>

<h2 align="center">时间顺序评估</h2>

| 数据集 | 日期 | 小时数 | 用途 |
| --- | --- | ---: | --- |
| 训练集 | 2012-01-01 至 2019-12-31 | 70,128 | 估计基模型参数 |
| 验证集 | 2020-01-01 至 2021-12-31 | 17,544 | 拟合集成权重、校准区间 |
| 测试集 | 2022-01-01 至 2023-01-31 | 9,504 | 评估误差和覆盖率 |

24 小时预测每天发布一次，168 和 720 小时预测每七天发布一次。测试集分别包含 396、56 和 53 条完整预测轨迹。由于轨迹重叠，720 小时预测的 38,160 组“起点—提前量”对应 9,456 个不同的目标小时。

<h2 align="center">负荷状态和组合权重</h2>

峰值状态要求相对于季节基准 <i>b</i><sub>t</sub> = 0.6 <i>y</i><sub>t−24</sub> + 0.4 <i>y</i><sub>t−168</sub> 的标准化偏差和比值 <i>y</i><sub>t</sub> / <i>b</i><sub>t</sub> 同时达到阈值。论文稿根据标准化的小时变化或日内波动判定过渡状态。程序还计算负荷二阶差分绝对值的日均值。稳定、过渡和峰值状态分别占 57.17%、27.49% 和 15.34%。集成权重采用发布时的状态 <i>c</i><sub>τ</sub>，实际目标时段的状态 <i>c</i><sub>τ+h</sub> 用于事后分组分析。[负荷状态分类器](energy_forecasting/regime_segmentation.py)

<p align="center">
  <img src="docs/figures/regime_segmentation_example.png" alt="基于阈值的负荷状态划分" width="950"><br>
  <em>图 4　 基于阈值的负荷状态划分</em>
</p>

论文稿列出四种基模型。Seasonal Naive 重复最近 168 小时的观测值。其余三种为 XGBoost、LightGBM 和 CatBoost 回归模型。梯度提升模型的综合特征重要性排名中，负荷的滞后 1、24 和 168 小时分量位列前三，分别为 38.0%、14.4% 和 6.4%。[特征重要性表](results/paper/feature_importance_consensus.csv)

<p align="center">
  <img src="docs/figures/feature_importance_ranking.png" alt="梯度提升模型的归一化特征重要性" width="950"><br>
  <em>图 5　 梯度提升模型的归一化特征重要性</em>
</p>

| 梯度提升模型 | 迭代次数 | 学习率 | 树结构约束 |
| --- | ---: | ---: | --- |
| XGBoost | 900 | 0.040 | 深度 8 |
| LightGBM | 1,200 | 0.035 | 最多 127 个叶节点 |
| CatBoost | 1,200 | 0.040 | 深度 8 |

设 <i>g</i> = (<i>H</i>, <i>b</i>(<i>h</i>), <i>c</i><sub>τ</sub>)，其中 <i>b</i>(<i>h</i>) 为提前量分组，<i>V</i><sub>g</sub> 为对应的验证预测集合。凸组合的计算如下。

<p align="center">
  <img src="docs/formulas/validation-weights.svg" alt="模型 m 在组 g 上的验证 MAE。各模型的权重取平滑 MAE 的倒数后归一化。ε = 10⁻⁶。">
</p>

<p align="center">
  <img src="docs/formulas/weighted-forecast.svg" alt="组合预测为基模型预测的加权和，权重之和为 1。">
</p>

主实验对 24 小时按每 6 小时分组，对 168 小时按天分组，对 720 小时按周分组。若验证集缺少相应组合，则先按时域和状态合并，再仅按时域合并。固定模型实验按单个预测小时确定权重。两种实验均在进入测试期前固定权重。存档的时序可用性检查表明，改变未来实测负荷和气温后，所检查的预测值及其发布状态保持不变。[检查结果](results/paper/methodology_audit.csv)

<a name="point-results"></a>

<h2 align="center">点预测精度</h2>

对每一组预测定义 <i>e</i><sub>i</sub> = <i>ŷ</i><sub>i</sub> − <i>y</i><sub>i</sub>。偏差为负表示平均低估。相对改进以同一时域的 Seasonal Naive 为基准。

<p align="center">
  <img src="docs/formulas/absolute-errors.svg" alt="MAE 为平均绝对误差，RMSE 为均方根误差，Bias 为平均误差。">
</p>

<p align="center">
  <img src="docs/formulas/smape-gain.svg" alt="sMAPE 为绝对误差除以观测值与预测值的绝对值之和，取均值后乘以 200。分母下限为 ε。Gain 为相对 Seasonal Naive 的 sMAPE 降幅百分比。">
</p>

<p align="center">
  <img src="docs/figures/forecast_quality_metrics.png" alt="预测误差指标" width="950"><br>
  <em>图 6　 预测误差指标</em>
</p>

| 时域 | 预测点数 | MAE（MWh） | RMSE（MWh） | 偏差（MWh） | sMAPE | sMAPE 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 小时 | 9,504 | 93.93 | 136.34 | −5.07 | 1.74% | 63.0% |
| 168 小时 | 9,408 | 164.07 | 220.19 | −29.59 | 3.10% | 34.6% |
| 720 小时 | 38,160 | 247.34 | 327.63 | −71.56 | 4.79% | 21.2% |

相对于各时域中表现最好的单独梯度提升模型，集成模型在 24、168 和 720 小时的 sMAPE 分别下降 0.10、0.33 和 0.83 个百分点。对应的比较模型是 LightGBM、XGBoost 和 CatBoost。[完整测试指标](results/paper/test_metrics_overall.csv)

<p align="center">
  <img src="docs/figures/model_metrics_heatmap.png" alt="各模型与时域的测试集 MAE 和 sMAPE" width="950"><br>
  <em>图 7　 各模型与时域的测试集 MAE 和 sMAPE</em>
</p>

<p align="center">
  <img src="docs/figures/gain_against_baseline.png" alt="相对于周周期重复基线的 sMAPE 降幅" width="950"><br>
  <em>图 8　 相对于周周期重复基线的 sMAPE 降幅</em>
</p>

<h2 align="center">预测轨迹</h2>

每个时域展示一条测试轨迹。程序先找出总体 sMAPE 最低的模型，再选取该模型单次 sMAPE 最接近其总体值的预测起点。各面板标题的 sMAPE 均基于相应模型的全部测试起点。

<p align="center">
  <img src="docs/figures/forecast_vs_actual_24_hours.png" alt="24 小时的实际负荷与预测轨迹" width="950"><br>
  <em>图 9　 24 小时的实际负荷与预测轨迹</em>
</p>

<p align="center">
  <img src="docs/figures/forecast_vs_actual_7_days.png" alt="168 小时的实际负荷与预测轨迹" width="950"><br>
  <em>图 10　 168 小时的实际负荷与预测轨迹</em>
</p>

<p align="center">
  <img src="docs/figures/forecast_vs_actual_1_month.png" alt="720 小时的实际负荷与预测轨迹" width="950"><br>
  <em>图 11　 720 小时的实际负荷与预测轨迹</em>
</p>

<h2 align="center">预测区间和状态分组</h2>

预测区间为 [<i>ŷ</i> − <i>q</i><sub>p</sub>, <i>ŷ</i> + <i>q</i><sub>p</sub>]，其中 <i>q</i><sub>p</sub> 是校准数据上绝对误差的经验分位数。分组变量包括模型、预测时域、发布时状态和提前量。

| 时域 | 80% 区间覆盖率 | 中位区间宽度（MWh） | 95% 区间覆盖率 | 中位区间宽度（MWh） |
| --- | ---: | ---: | ---: | ---: |
| 24 小时 | 83.4% | 390.10 | 96.2% | 622.34 |
| 168 小时 | 85.4% | 655.33 | 95.9% | 1,022.37 |
| 720 小时 | 86.6% | 1,039.53 | 96.9% | 1,564.99 |

[完整覆盖率与区间宽度表](results/paper/interval_coverage_overall.csv)

<p align="center">
  <img src="docs/figures/forecast_intervals_overview.png" alt="名义水平为 80% 与 95% 的预测区间" width="950"><br>
  <em>图 12　 名义水平为 80% 与 95% 的预测区间</em>
</p>

当预测发布时处于峰值状态，24 小时的 CatBoost（2.28% 对 2.49%）和 168 小时的 XGBoost（2.88% 对 3.43%）取得更低的 sMAPE。按目标小时状态分组，24 小时峰值组的最小 sMAPE 由 CatBoost 获得（2.59%）。720 小时的稳定和过渡目标组中，仅按时域设权的集成模型取得最低 sMAPE（4.52% 和 4.27%）。[发布时状态分组](results/paper/adaptive_gain_by_issue_regime.csv) · [目标小时状态分组](results/paper/best_models_by_target_regime.csv)

<p align="center">
  <img src="docs/figures/best_model_by_regime_and_horizon.png" alt="各目标小时负荷状态下的最低测试 sMAPE" width="760"><br>
  <em>图 13　 各目标小时负荷状态下的最低测试 sMAPE</em>
</p>

<p align="center">
  <img src="docs/figures/adaptive_gain_by_regime.png" alt="按预测发布时和目标小时负荷状态分组的 sMAPE 相对变化" width="950"><br>
  <em>图 14　 按预测发布时和目标小时负荷状态分组的 sMAPE 相对变化</em>
</p>

<a name="regime-effect"></a>

<h2 align="center">附加配对比较</h2>

本实验的所有组合均使用同一组 Seasonal Naive、XGBoost、LightGBM 和 CatBoost 预测。回归模型使用截至 2019 年 12 月的数据训练，组合权重利用 2020–2021 年全部验证数据估计。第一组比较在逐小时设权的基础上考察发布时负荷状态的作用。第二组对照在每个时域内选取一组非负且总和为 1 的静态权重，使验证 MAE 最小。

数据中的 `origin_timestamp` 为第一个预测小时，状态取前一小时的观测结果。对每个预测起点计算两种组合在各提前量上的绝对误差之差并取均值。24、168 和 720 小时时域分别以 7、5 和 5 个连续起点为一块进行重抽样。区间上下界取 4,000 次自助抽样的 2.5% 和 97.5% 分位数。差值为正表示自适应组合的 MAE 较小。

<p align="center">
  <a href="docs/figures/paired_mae.png"><img src="docs/figures/paired_mae.png" width="900" alt="对照组合与自适应组合的 MAE 之差。点表示跨起点的平均差值，线段表示各项比较的 95% 区间。"></a><br>
  <em>图 15 对照组合与自适应组合的 MAE 之差。点表示跨起点的平均差值，线段表示各项比较的 95% 区间。</em>
</p>

<details>
<summary>MAE 差值（MWh）、95% 区间与块长度</summary>

| 时域 | 块长度（起点数） | 按预测小时设权 | 静态 MAE 最优权重 |
| --- | ---: | ---: | ---: |
| 24 小时 | 7 | 0.95 [0.36, 1.72] | 1.03 [−4.09, 4.93] |
| 168 小时 | 5 | 0.36 [−0.05, 0.96] | 7.58 [−0.83, 14.22] |
| 720 小时 | 5 | −0.24 [−0.99, 0.68] | −9.40 [−19.36, −2.50] |

</details>

在 720 小时时域，静态权重组合与按提前量及状态设权的组合分别取得 267.64 和 277.04 MWh 的 MAE。对九项比较作 Bonferroni 校正后，差值区间为 −23.82 至 −0.13 MWh。24 小时时域中，与仅按提前量设权的组合相比，校正区间为 0.20 至 2.13 MWh。主实验在 720 小时时域得到 247.34 MWh，其基模型参数和提前量分组均有不同。

[各起点的误差差值](results/fixed_model/trajectory_comparisons.csv) · [配对区间](results/fixed_model/paired_comparisons.csv) · [本实验各模型的指标](results/fixed_model/metrics_overall.csv) · [Bonferroni 校正区间](results/fixed_model/bonferroni_intervals.csv)

<h2 align="center">结论和适用范围</h2>

在日前预测中，组合模型与 LightGBM 的 sMAPE 接近（1.74% 和 1.85%），周周期重复基线为 4.71%。固定基模型预测的配对比较表明，负荷状态在日前时域有助于降低 MAE。在 30 天时域，静态组合的 MAE 更低。研究覆盖一条负荷序列和一组气温记录。

<a name="reproduce"></a>

<h2 align="center">复现实验</h2>

### 快速开始

在代码仓库根目录使用 Python 3.11 或更高版本。以下命令使用合成数据检查三个预测时域的完整流程。

```bash
python -m pip install -r requirements.txt
python -m scripts.generate_demo_data
python -m energy_forecasting --data-path outputs/demo/hourly_energy.xlsx --profile fast --max-origins 2 --output-dir outputs/demo/forecast
python -m unittest discover -s tests -v
```

### 使用仓库中的数据复现配对比较

安装依赖后，运行以下命令，从 505 条预测轨迹重算六组 MAE 差值及其区间。结果会输出到终端，图像保存在 `outputs/paired_mae.png`。所需数据已包含在压缩包中。

```bash
python -m scripts.plot_paired_mae
```

### 研究实验

重新训练模型需要原始研究工作簿。上述合成示例用于检验程序流程。[存档汇总表](results/paper)提供文中报告的研究结果。

默认工作簿为 `data/hourly_energy.xlsx`，其他路径通过 `--data-path` 指定。

```bash
python -m energy_forecasting --profile final --models SeasonalNaive XGBoost LightGBM CatBoost --output-dir outputs/paper_reproduction
```

上述命令指定论文稿中的四种模型。`final` 默认配置额外加入指数平滑模型（ETS），并组合全部五种预测。论文稿描述了在验证集上选取状态阈值的方法。程序使用训练集估计阈值，以 2021 年之前的目标小时拟合权重，并用 2021 年开始的预测轨迹校准区间。运行清单记录设置、库版本和输入文件校验和。

### 固定模型实验

```bash
python -m scripts.run_fixed_model_experiment --output-dir outputs/fixed_model
python -m scripts.analyze_fixed_model_results --input-dir outputs/fixed_model --figure-dir outputs/fixed_model/analysis_figures
python -m scripts.check_fixed_model_robustness --input-dir outputs/fixed_model
python -m scripts.render_fixed_model_figures --input-dir outputs/fixed_model --figure-dir outputs/fixed_model/figures
```

<h2 align="center">参考文献与作者贡献</h2>

见俄文版[参考文献](README.md#список-литературы)和[作者贡献](README.md#вклад-авторов)。作者声明无利益冲突。代码采用 [Apache 2.0](LICENSE) 许可证。
