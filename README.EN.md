<div align="center">

<h1>Adaptive forecasting of hourly electricity consumption for 24-, 168-, and 720-hour horizons with load-regime conditioning</h1>

<p>Hourly observations, 2012–2023 · Weekly seasonal baseline, gradient boosting, and ensembles</p>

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
  <i>MIREA — Russian Technological University, Moscow</i>
</p>

</div>

<p align="center"><a href="#data-method">Data and method</a> &nbsp;·&nbsp; <a href="#point-results">Results</a> &nbsp;·&nbsp; <a href="#regime-effect">Regime effect</a> &nbsp;·&nbsp; <a href="#reproduce">Reproduction</a> &nbsp;·&nbsp; <a href="#registration">Certificate</a></p>

<h2 align="center">Abstract</h2>

The ensemble assigns each model a weight that depends on the forecast horizon, lead, and load regime in the last observed hour. We estimated weights for stable, transitional, and peak regimes from validation mean absolute error (MAE), then fixed them and evaluated forecasts from 1 January 2022 to 31 January 2023.

**Symmetric mean absolute percentage error (sMAPE) on the test set, %**

| Horizon | Weekly seasonal baseline | Best boosting model | Adaptive ensemble |
| --- | ---: | ---: | ---: |
| 24 h | 4.71 | 1.85 (LightGBM) | 1.74 |
| 168 h | 4.75 | 3.44 (XGBoost) | 3.10 |
| 720 h | 6.08 | 5.62 (CatBoost) | 4.79 |

Relative to the weekly baseline, sMAPE fell by 63.0% at one day, 34.6% at one week, and 21.2% at 30 days. In a paired experiment with identical base forecasts, conditioning on the regime reduced day-ahead MAE by 0.95 MWh (95% interval 0.36 to 1.72). The intervals at one week and at 30 days included zero. [All test metrics](results/paper/test_metrics_overall.csv) · [Paired comparison](#regime-effect)

<a name="registration"></a>

<h2 align="center">Software registration</h2>

Rospatent software registration certificate **No. 2026697817**, entered in the software register on **30 November 2026**. Author and rightsholder of the registered software — Egor V. Klimkin.

<p align="center">
  <a href="docs/registration/software-registration-2026697817.png"><img src="docs/registration/software-registration-2026697817.png" alt="Russian state software registration certificate No. 2026697817" width="345"></a>
</p>

<h2 align="center">Suggested citation</h2>

Dzgoev, A. E., Lagunova, A. D., Saratova, T. E., Zaitsev, P. G., and Klimkin, E. V. Adaptive forecasting of hourly electricity consumption for 24-, 168-, and 720-hour horizons with load-regime conditioning. Manuscript, 2026.

<a name="data-method"></a>

<h2 align="center">Forecasting problem and data</h2>

Let <i>y</i><sub>t</sub> denote electricity consumption in hour <i>t</i> in MWh, <i>T</i><sub>t</sub> outdoor temperature, and τ the last observed hour. For <i>H</i> ∈ {24, 168, 720} and <i>h</i> = 1, …, <i>H</i>, the forecast <i>ŷ</i><sub>τ+h∣τ</sub> uses observed history through τ and known calendar features. Subsequent recursive steps use earlier load predictions. Future temperature is reconstructed from seasonal lags.

<p align="center">
  <img src="docs/formulas/temperature-recursion.svg" alt="Temperature recursion. After τ, use 0.7 times the 24-hour lag and 0.3 times the 168-hour lag. Use observed temperature through τ.">
</p>

The source has 97,177 rows spanning 1 January 2012 to 31 January 2023. Averaging load and temperature at one repeated timestamp yields 97,176 hourly observations. [Workbook format](data/README.md) · [Data summary](results/paper/dataset_description.csv)

| Variable | Unit | Mean | Std. dev. | Median | Min | Max | Skewness | Excess kurtosis |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Electricity consumption | MWh | 4,681.3 | 987.7 | 4,649.0 | 2,293.8 | 7,755.2 | 0.090 | −0.530 |
| Outdoor temperature | °C | 6.8 | 10.6 | 6.3 | −29.9 | 34.4 | −0.084 | −0.567 |

<p align="center">
  <img src="docs/figures/load_distribution.png" alt="Distribution of hourly electricity consumption" width="950"><br>
  <em>Fig. 1. Distribution of hourly electricity consumption</em>
</p>

<p align="center">
  <img src="docs/figures/temperature_distribution.png" alt="Distribution of outdoor air temperature" width="950"><br>
  <em>Fig. 2. Distribution of outdoor air temperature</em>
</p>

<p align="center">
  <img src="docs/figures/dataset_overview.png" alt="Monthly electricity consumption and a 28-day hourly sample" width="950"><br>
  <em>Fig. 3. Monthly electricity consumption and a 28-day hourly sample</em>
</p>

<h2 align="center">Chronological evaluation</h2>

| Split | Period | Hours | Purpose |
| --- | --- | ---: | --- |
| Training | 2012-01-01 to 2019-12-31 | 70,128 | Estimate base-model parameters |
| Validation | 2020-01-01 to 2021-12-31 | 17,544 | Fit ensemble weights and calibrate intervals |
| Test | 2022-01-01 to 2023-01-31 | 9,504 | Measure forecast error and coverage |

The 24-hour forecast is issued daily. The two longer forecasts are issued every seven days. The test contains 396, 56, and 53 complete trajectories, respectively. The 38,160 origin–lead pairs at 720 hours cover 9,456 distinct target hours because their trajectories overlap.

<h2 align="center">Load regimes and combination weights</h2>

The peak rule compares both the standardized deviation from a seasonal baseline <i>b</i><sub>t</sub> = 0.6 <i>y</i><sub>t−24</sub> + 0.4 <i>y</i><sub>t−168</sub> and the ratio <i>y</i><sub>t</sub> / <i>b</i><sub>t</sub> with their thresholds. The manuscript identifies transitions from the normalized hourly change or daily volatility. The implementation also checks the daily mean absolute second difference of the load. The hourly series comprises 57.17% stable, 27.49% transitional, and 15.34% peak observations. The ensemble uses the regime <i>c</i><sub>τ</sub> at issuance. The realized regime <i>c</i><sub>τ+h</sub> is used for retrospective error analysis. [Regime classifier](energy_forecasting/regime_segmentation.py)

<p align="center">
  <img src="docs/figures/regime_segmentation_example.png" alt="Threshold-based classification of load regimes" width="950"><br>
  <em>Fig. 4. Threshold-based classification of load regimes</em>
</p>

The manuscript specifies four base models. Seasonal Naive repeats the last 168 hourly values. XGBoost, LightGBM, and CatBoost supply the three regression forecasts. For the boosting models, the consensus feature-importance ranking is led by load lags of 1 h (38.0%), 24 h (14.4%), and 168 h (6.4%). [Feature-importance table](results/paper/feature_importance_consensus.csv)

<p align="center">
  <img src="docs/figures/feature_importance_ranking.png" alt="Normalized feature importance in the boosting models" width="950"><br>
  <em>Fig. 5. Normalized feature importance in the boosting models</em>
</p>

| Boosting model | Iterations | Learning rate | Tree constraint |
| --- | ---: | ---: | --- |
| XGBoost | 900 | 0.040 | Depth 8 |
| LightGBM | 1,200 | 0.035 | At most 127 leaves |
| CatBoost | 1,200 | 0.040 | Depth 8 |

Let <i>g</i> = (<i>H</i>, <i>b</i>(<i>h</i>), <i>c</i><sub>τ</sub>), with <i>b</i>(<i>h</i>) the lead group and <i>V</i><sub>g</sub> its validation forecast pairs. The convex combination is

<p align="center">
  <img src="docs/formulas/validation-weights.svg" alt="Validation MAE for model m in group g. The weight is the inverse smoothed MAE normalized over all models. ε = 10⁻⁶.">
</p>

<p align="center">
  <img src="docs/formulas/weighted-forecast.svg" alt="The ensemble forecast is the weighted sum of the base forecasts. The weights sum to one.">
</p>

The main run uses six-hour lead groups for 24 h, days for 168 h, and weeks for 720 h. For groups missing in validation it pools errors first by horizon and regime, then by horizon. The fixed-model experiment uses individual lead hours. In both runs the weights are fixed before the test period. In the archived time-availability check, perturbing future observed load and temperature left the tested forecast and its issuance regime unchanged. [Audit table](results/paper/methodology_audit.csv)

<a name="point-results"></a>

<h2 align="center">Point forecast accuracy</h2>

For each forecast pair <i>i</i>, let <i>e</i><sub>i</sub> = <i>ŷ</i><sub>i</sub> − <i>y</i><sub>i</sub>. Bias below zero indicates underforecasting. Gain uses Seasonal Naive at the same horizon.

<p align="center">
  <img src="docs/formulas/absolute-errors.svg" alt="MAE is the mean absolute error. RMSE is the square root of the mean squared error. Bias is the mean error.">
</p>

<p align="center">
  <img src="docs/formulas/smape-gain.svg" alt="sMAPE averages 200 times absolute error divided by the sum of absolute observation and forecast, with a denominator floor of ε. Gain is the percentage reduction in sMAPE from Seasonal Naive.">
</p>

<p align="center">
  <img src="docs/figures/forecast_quality_metrics.png" alt="Forecast accuracy measures" width="950"><br>
  <em>Fig. 6. Forecast accuracy measures</em>
</p>

| Horizon | Forecast pairs | MAE, MWh | RMSE, MWh | Bias, MWh | sMAPE | sMAPE reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 h | 9,504 | 93.93 | 136.34 | −5.07 | 1.74% | 63.0% |
| 168 h | 9,408 | 164.07 | 220.19 | −29.59 | 3.10% | 34.6% |
| 720 h | 38,160 | 247.34 | 327.63 | −71.56 | 4.79% | 21.2% |

Against the best individual boosting model at each horizon, the ensemble reduces sMAPE by 0.10 percentage points at 24 h (LightGBM), 0.33 at 168 h (XGBoost), and 0.83 at 720 h (CatBoost). [Full test metrics](results/paper/test_metrics_overall.csv)

<p align="center">
  <img src="docs/figures/model_metrics_heatmap.png" alt="Test MAE and sMAPE by model and horizon" width="950"><br>
  <em>Fig. 7. Test MAE and sMAPE by model and horizon</em>
</p>

<p align="center">
  <img src="docs/figures/gain_against_baseline.png" alt="Relative sMAPE reduction against the weekly seasonal baseline" width="950"><br>
  <em>Fig. 8. Relative sMAPE reduction against the weekly seasonal baseline</em>
</p>

<h2 align="center">Forecast trajectories</h2>

Each figure shows one test trajectory. For each horizon, the program selects the model with the lowest overall sMAPE, then the origin whose sMAPE for that model is closest to its overall value. Each panel title reports the corresponding model’s sMAPE over all test origins.

<p align="center">
  <img src="docs/figures/forecast_vs_actual_24_hours.png" alt="Observed load and model forecasts at 24 h" width="950"><br>
  <em>Fig. 9. Observed load and model forecasts at 24 h</em>
</p>

<p align="center">
  <img src="docs/figures/forecast_vs_actual_7_days.png" alt="Observed load and model forecasts at 168 h" width="950"><br>
  <em>Fig. 10. Observed load and model forecasts at 168 h</em>
</p>

<p align="center">
  <img src="docs/figures/forecast_vs_actual_1_month.png" alt="Observed load and model forecasts at 720 h" width="950"><br>
  <em>Fig. 11. Observed load and model forecasts at 720 h</em>
</p>

<h2 align="center">Prediction intervals and errors by regime</h2>

Prediction intervals take the form [<i>ŷ</i> − <i>q</i><sub>p</sub>, <i>ŷ</i> + <i>q</i><sub>p</sub>], where <i>q</i><sub>p</sub> is the empirical quantile of absolute errors on the calibration portion of validation. Calibration groups are defined by model, horizon, regime at issuance, and lead group.

| Horizon | Coverage at 80% | Median width, MWh | Coverage at 95% | Median width, MWh |
| --- | ---: | ---: | ---: | ---: |
| 24 h | 83.4% | 390.10 | 96.2% | 622.34 |
| 168 h | 85.4% | 655.33 | 95.9% | 1,022.37 |
| 720 h | 86.6% | 1,039.53 | 96.9% | 1,564.99 |

[Coverage and width table](results/paper/interval_coverage_overall.csv)

<p align="center">
  <img src="docs/figures/forecast_intervals_overview.png" alt="Prediction intervals at the 80% and 95% nominal levels" width="950"><br>
  <em>Fig. 12. Prediction intervals at the 80% and 95% nominal levels</em>
</p>

For origins in a peak regime, CatBoost has a lower sMAPE at 24 h (2.28% versus 2.49%), and XGBoost at 168 h (2.88% versus 3.43%). Grouped by the regime of the target hour, the smallest 24-hour peak error is from CatBoost (2.59%). At 720 h, the horizon-only weighted ensemble attains the lowest sMAPE on stable and transitional target hours (4.52% and 4.27%). [Issue-time groups](results/paper/adaptive_gain_by_issue_regime.csv) · [Target-hour groups](results/paper/best_models_by_target_regime.csv)

<p align="center">
  <img src="docs/figures/best_model_by_regime_and_horizon.png" alt="Lowest test sMAPE by target-hour regime" width="760"><br>
  <em>Fig. 13. Lowest test sMAPE by target-hour regime</em>
</p>

<p align="center">
  <img src="docs/figures/adaptive_gain_by_regime.png" alt="Relative sMAPE change by issue-time and target-hour regime" width="950"><br>
  <em>Fig. 14. Relative sMAPE change by issue-time and target-hour regime</em>
</p>

<a name="regime-effect"></a>

<h2 align="center">Additional paired comparison</h2>

All ensemble variants in this experiment share the same Seasonal Naive, XGBoost, LightGBM, and CatBoost forecasts. The regressors were fitted through December 2019 and the ensemble weights on all of 2020–2021. The first comparison isolates the effect of conditioning lead-specific weights on the issue-time regime. The second control uses one nonnegative weight vector per horizon, constrained to sum to one and optimized for validation MAE.

In the data, `origin_timestamp` is the first forecast hour. The regime is evaluated one hour earlier. For each origin, the absolute-error difference between the two ensembles was averaged over leads. Consecutive origins were resampled in blocks of 7, 5, and 5 for the 24-, 168-, and 720-hour horizons. Intervals give the 2.5th and 97.5th percentiles over 4,000 bootstrap samples. A positive difference favors the adaptive ensemble.

<p align="center">
  <a href="docs/figures/paired_mae.png"><img src="docs/figures/paired_mae.png" width="900" alt="Control minus adaptive MAE. Points are mean differences across origins. Lines show pointwise 95% intervals."></a><br>
  <em>Fig. 15. Control minus adaptive MAE. Points are mean differences across origins. Lines show pointwise 95% intervals.</em>
</p>

<details>
<summary>MAE differences (MWh), 95% intervals, and block lengths</summary>

| Horizon | Block length in origins | Hour-specific, no regime | Static MAE optimum |
| --- | ---: | ---: | ---: |
| 24 h | 7 | 0.95 [0.36, 1.72] | 1.03 [−4.09, 4.93] |
| 168 h | 5 | 0.36 [−0.05, 0.96] | 7.58 [−0.83, 14.22] |
| 720 h | 5 | −0.24 [−0.99, 0.68] | −9.40 [−19.36, −2.50] |

</details>

At 720 h, the static combination had an MAE of 267.64 MWh and the regime-conditioned ensemble 277.04 MWh. The Bonferroni-adjusted interval for the difference was −23.82 to −0.13 MWh across a family of nine comparisons. At 24 h, the corresponding adjusted interval against lead-specific weights was 0.20 to 2.13 MWh. The main experiment yielded 247.34 MWh at 720 h with different base-model settings and lead groups.

[Origin-level error differences](results/fixed_model/trajectory_comparisons.csv) · [Paired intervals](results/fixed_model/paired_comparisons.csv) · [Model metrics for this experiment](results/fixed_model/metrics_overall.csv) · [Bonferroni-adjusted intervals](results/fixed_model/bonferroni_intervals.csv)

<h2 align="center">Conclusion and limitations</h2>

For day-ahead forecasts, the ensemble and LightGBM attained similar sMAPE (1.74% and 1.85%) against 4.71% for the weekly baseline. The paired comparison on identical base forecasts supports a day-ahead gain from including the regime. Static weights attained lower MAE at 30 days. The evaluation covers one load series and one temperature record.

<a name="reproduce"></a>

<h2 align="center">Reproduction</h2>

### Quick start

Run from the repository root with Python 3.11 or later. This exercises the pipeline at all three horizons on a synthetic sample.

```bash
python -m pip install -r requirements.txt
python -m scripts.generate_demo_data
python -m energy_forecasting --data-path outputs/demo/hourly_energy.xlsx --profile fast --max-origins 2 --output-dir outputs/demo/forecast
python -m unittest discover -s tests -v
```

### Reproduce the paired comparison from the repository

After installing the dependencies, run the following command to recompute six MAE differences and their intervals from 505 forecast trajectories. It prints the estimates and writes `outputs/paired_mae.png`. The archive contains the required data.

```bash
python -m scripts.plot_paired_mae
```

### Research run

Refitting the models requires the original research workbook. The synthetic example above exercises the pipeline. The [archived tables](results/paper) contain the reported research results.

The default workbook is `data/hourly_energy.xlsx`. Use `--data-path` for another file.

```bash
python -m energy_forecasting --profile final --models SeasonalNaive XGBoost LightGBM CatBoost --output-dir outputs/paper_reproduction
```

The command above selects the four models specified in the manuscript. By default, the `final` profile adds exponential smoothing (ETS) and combines all five forecasts. The manuscript selects regime thresholds on validation data. The CLI estimates them on the training set, fits weights using targets before 1 January 2021, and calibrates intervals on trajectories starting in 2021. The run manifest records settings, library versions, and the input checksum.

### Fixed-model experiment

```bash
python -m scripts.run_fixed_model_experiment --output-dir outputs/fixed_model
python -m scripts.analyze_fixed_model_results --input-dir outputs/fixed_model --figure-dir outputs/fixed_model/analysis_figures
python -m scripts.check_fixed_model_robustness --input-dir outputs/fixed_model
python -m scripts.render_fixed_model_figures --input-dir outputs/fixed_model --figure-dir outputs/fixed_model/figures
```

<h2 align="center">References and author contributions</h2>

See [references](README.md#список-литературы) and [author contributions](README.md#вклад-авторов). The authors declare no conflict of interest. The code is licensed under [Apache 2.0](LICENSE).
