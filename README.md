# Human-Centred Explainable AI for Enterprise Data Quality and Anomaly Investigation

MSc Computing (Human-Centred AI), Technological University Dublin, 2026.

Enterprise transaction data contains data-quality errors such as missing values, duplicates, wrong balances and typos. ML models can flag suspicious records, but a data steward also needs to know **which column is wrong and why**. This project injects data-quality errors with a known cause into clean transaction data (1.09 million rows), compares how well five models detect them, and tests whether the explanations (SHAP, LIME, occlusion and permutation importance) are stable and point to the true cause.

## Research questions

1. **RQ1.** How do statistical ML models perform in detecting data-quality anomalies in enterprise transactional data?
   *Measured as:* five detectors, six error types, 1/5/10% error rates, with and without check features; PR-AUC, precision, recall and recall per error type.
2. **RQ2.** How do different data-quality anomalies affect the stability and consistency of XAI explanations?
   *Measured as:* models retrained with three seeds; Spearman rank correlation, top-5 Jaccard overlap and same top column, per error type.
3. **RQ3.** How can XAI provide meaningful explanations of model decisions for data-quality anomaly detection?
   *Measured as:* does the top-ranked column match the true, injected cause (top-1 and top-3)? Plus remediation cards that turn the top column into an action for the steward.

## Method in brief

| Step | What happens | Code |
| --- | --- | --- |
| 1. Prepare | Remove the 1,411 money-laundering rows (correctly recorded data, kept aside as a false-alarm test), unpack the nested metadata (22 fields screened, 11 kept), drop leakage and unused columns, verify the data is clean | `src/prepare.py` |
| 2. Inject | Six error types (missing, duplicate, balance, numerical, categorical, cross-field) in equal shares, at 1%, 5% and 10%, three seeds each (nine datasets), each with its label and true cause | `src/inject.py` |
| 3. Features | 63 features: 13 rule-based check features (e.g. repeat flag, balance difference, invalid-category flags) plus log amount, numeric fields and one-hot categories. "Raw only" drops the checks (50 features) | `src/features.py` |
| 4. Models | Isolation Forest, LOF, One-Class SVM (unsupervised); Random Forest, XGBoost (supervised, weighted for rare errors). Median imputation inside each pipeline, stratified 70/30 split, default settings | `src/models.py` |
| 5. Explain | TreeSHAP, LIME, occlusion (all five models) and grouped permutation importance; correctness against the true cause and stability across seeds; remediation cards | `src/explain.py` |

## Headline results (full data, 5% errors)

- **Detection (RQ1).** With check features, Random Forest and XGBoost reach PR-AUC 1.0, the same as a rules-only baseline. Raw only, XGBoost is best (PR-AUC 0.62) and Isolation Forest is at the random level (0.05); duplicate and balance errors are almost never found, because they are relationships between rows or columns, not unusual values. Raw-only models also flag far more of the genuine laundering rows than models with checks (4%).
- **Stability (RQ2).** SHAP is the most stable across seeds (Spearman 0.92–0.98 with checks); occlusion is the least stable. LIME is stable but often wrong.
- **Meaningful explanations (RQ3).** With checks, SHAP and occlusion name the true cause for every detected error with Random Forest and XGBoost; default LIME is right only about a third of the time even though its local fit looks good. Occlusion explains One-Class SVM correctly 78% of the time.

## Sensitivity checks

| Check | Notebook | Result |
| --- | --- | --- |
| Clean baseline on the full data | 01F | 0 missing, 0 duplicates, 0 balance errors on all 1,088,589 rows |
| Injected labels are correct on the full data | 02F | Every error changes exactly one column; each check fires on its own error type |
| 50k sample vs full data | 04 | Same ranking of models |
| Retraining and 50k subsample for explaining unsupervised models | 06C | Same models reproduced; 99% same top column |
| Hyperparameter tuning (equal budget per model, 50k sample) | 05T | PR-AUC changes ≤ 0.05 raw only; model ranking unchanged |
| Skewed error mix instead of equal shares | 07 (section 13) | Model ranking unchanged |
| Laundering rows kept in as genuine data | 05L | PR-AUC change ≤ 0.013 |

## Project structure

```
config.py                settings: paths, sample size, error rates, seeds, screening thresholds
src/                     all project logic (imported by notebooks and scripts)
tests/                   26 unit tests (preparation, injection, features, models, explanations)
scripts/run_pipeline.py  runs prepare -> inject -> baseline from the command line
notebooks/               step-by-step runs with outputs, plots and interpretation
data/raw/                AMLNet_v2_transactions.csv (download from Zenodo; not committed)
data/processed/          generated samples and dirty datasets (not committed)
results/                 tables and figures produced by the notebooks and pipeline
```

### Notebooks

| Notebook | Purpose |
| --- | --- |
| 01_EDA | Data understanding, metadata screening, quality checks, correlations |
| 01F_Full_Data_EDA | The same EDA and quality checks on all 1.09M rows |
| 02_Injection | Error injection on the 50k sample |
| 02F_Full_Data_Labels | Label validation on the full data |
| 03_Baseline | First run of the five models, two feature sets, timing |
| 04_Full_Data_Check | 50k results compared with the full data |
| 05_Main_Experiment | Three rates × three seeds on the 50k sample |
| 05F_Full_Data_Experiment | Main experiment on the full data (nine datasets) |
| 05T_Tuning_Check | Default vs tuned settings |
| 05L_Laundering_Kept_In | Laundering rows kept in as genuine data |
| 06_XAI | SHAP, LIME, occlusion, permutation importance, correctness, stability, remediation cards, group false-alarm audit |
| 06C_XAI_Checks | Reproducibility and subsample checks for notebook 06 |
| 07_Figures | All report figures |

## How to run

```bash
pip install -r requirements.txt
# download AMLNet_v2_transactions.csv from https://zenodo.org/records/21237971 into data/raw/
pytest                                   # 26 tests, no data needed
python scripts/run_pipeline.py           # prepare -> inject -> baseline
```

Or open the notebooks in `notebooks/` in the order above. The full-data notebooks (05F, 06) take several hours.

## Data

AMLNet v2 synthetic Australian transaction dataset, Zenodo record [21237971](https://zenodo.org/records/21237971). The data is synthetic; the EDA notes artefacts (identical median amounts across transaction types, activity spread evenly across all hours) that limit how far results transfer to real banking data.

## Limitations and future work

Synthetic data and injected errors, hand-written check features and no user study. Next steps: real error logs or resolved data-quality tickets, check features learned from data, and a study with data stewards.

## Status

- [x] Data preparation and EDA
- [x] Data-quality injection and check features (with tests)
- [x] Baseline, main experiment (three rates × three seeds) on the 50k sample and the full data
- [x] Sensitivity checks: Hypertuning, error mix, laundering rows, label validation
- [x] SHAP, LIME, occlusion and permutation explanations; correctness and stability
- [x] Figures
- [ ] Paper

## Acknowledgements

Code was developed with assistance from Claude (Anthropic); design decisions, analysis and interpretation are the author's.
