# Enhancing Multi-Organ Adverse Drug Reaction Detection Using a Drug Co-Prescription Network

A machine learning framework that uses FDA Adverse Event Reporting System (FAERS) data to classify adverse event reports as **single-organ** or **multi-organ**, and tests whether **drug co-prescription network features** improve this classification beyond simple demographic and drug-count features.

---

## Research Question

> **Can drug co-prescription network features improve the prediction of multi-organ ADR reports compared to using demographic and drug features alone?**

This project does **not** claim to predict whether a real patient will experience an adverse drug reaction. It detects patterns in how adverse events are *reported* in FAERS. All results should be interpreted as **pharmacovigilance signal-detection in reporting data**, not as clinical diagnoses or causal claims about drug safety.

---

## Background

### What is FAERS?
The FDA Adverse Event Reporting System (FAERS) is a publicly available database of spontaneous adverse event reports submitted by doctors, pharmacists, patients, and manufacturers. This project uses the **Q1 2025 quarterly release**, containing approximately 400,000 case reports and 1.43 million reaction records, linked across files by a unique case identifier (`primaryid`).

### What is a multi-organ ADR?
Every adverse reaction term (Preferred Term, PT) in FAERS belongs to a **System Organ Class (SOC)** under the MedDRA medical dictionary — there are 27 SOCs, each representing one organ system (e.g., Cardiac Disorders, Renal Disorders, Nervous System Disorders).

For each case, all reported PTs are mapped to their SOCs and the number of **unique** SOCs involved is counted:

- **Label = 1 (multi-organ ADR):** the case has reactions spanning **2 or more** SOCs
- **Label = 0 (single-organ ADR):** the case has reactions in only **1** SOC

Across the full dataset of **797,467 cases**:
- Label = 1 (multi-organ): **558,180 cases (~70%)**
- Label = 0 (single-organ): **239,287 cases (~30%)**

### What is the Drug Co-Prescription Network?
This is the core novelty of the project. A graph is built where:

- **Nodes** = individual drug names
- **Edges** = two drugs appearing together in the same FAERS case
- **Edge weight** = number of cases in which that drug pair co-occurs

From this network, two structural metrics are computed per drug:

- **Weighted Degree** — total co-prescription frequency of a drug
- **PageRank** — how centrally connected a drug is within the network

For each patient case, these metrics are aggregated across all of the patient's drugs into **6 network features**:

`avg_drug_degree`, `max_drug_degree`, `std_drug_degree`, `avg_drug_pagerank`, `max_drug_pagerank`, `std_drug_pagerank`

---

## Methodology / Pipeline

The full pipeline is implemented in **`Enhancing_Multiorgan.ipynb`** (PDF export: `Enhancing_Multiorgan.pdf`). Steps:

1. **Data loading & cleaning** — load DEMO/DRUG/REACTION tables, clean ages, deduplicate cases by `caseid` + `caseversion` (keeping the latest version only).
2. **PT → SOC mapping** — map every reported reaction (PT) to its MedDRA System Organ Class using `PT_SOC.csv`.
3. **Label generation** — count unique SOCs per case and assign `label = 1` (multi-organ, ≥2 SOCs) or `label = 0` (single-organ, 1 SOC).
4. **Feature construction** — derive `age`, `age_missing`, `sex`, and `poly` (polypharmacy = number of unique drugs per case), plus a per-case drug list.
5. **Train/test split (first)** — an 80/20 stratified split is performed **before** any network construction, to prevent data leakage.
6. **Drug Co-Prescription Network** — built using **training cases only**. Edge weights = co-occurrence counts of drug pairs within the same case.
7. **Network feature extraction** — `avg/max/std` of drug degree and PageRank are computed per case via dictionary lookup against the training-derived network, applied separately to train and test sets.
8. **Feature matrix construction** — one-hot encoding of `sex`, alignment of train/test columns, and definition of two feature sets:
   - **Baseline features**: `age`, `age_missing`, `poly`, `sex_F`, `sex_M`, `sex_UNK`
   - **Network features**: baseline features + the 6 network-derived features
9. **Model training (class-weighted)** — three models are trained, all accounting for the ~70/30 class imbalance.
10. **Evaluation** — Accuracy, ROC-AUC, PR-AUC, F1, Precision, Recall on the held-out test set.
11. **5-fold cross-validation** — confirms results are stable and not dependent on a single split.
12. **Sensitivity analysis** — re-runs the network model with the `sex_UNK` feature removed, to confirm network features carry signal independent of this data-quality artifact.

---

## Models

| Model | Features Used | Class Imbalance Handling |
|---|---|---|
| Logistic Regression | age, age_missing, poly, sex (one-hot) | `class_weight='balanced'` |
| XGBoost Baseline | age, age_missing, poly, sex (one-hot) | `scale_pos_weight` |
| XGBoost Network | Baseline features + 6 drug co-prescription network features | `scale_pos_weight` |

**Important — Data Leakage Prevention:** the drug co-prescription network is built using only the training split. Test cases never contribute nodes, edges, or weights to the network — their network feature values are obtained purely through lookup against the training-derived network. This is essential, since building the network on the full dataset would let test-case co-prescription patterns leak into the features used to predict those same test cases.

---

## Results

### Model Comparison (`model_comparison_results_FIXED.csv`)

| Model | Accuracy | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.5750 | 0.6168 | 0.7801 | 0.6505 | 0.7664 | 0.5650 |
| XGBoost Baseline | 0.5782 | 0.6362 | 0.7919 | 0.6450 | 0.7847 | 0.5475 |
| XGBoost Network | 0.6697 | **0.7169** | 0.8437 | 0.7450 | 0.8105 | 0.6893 |
| XGBoost Network (no `sex_UNK`) | 0.6693 | 0.7166 | 0.8436 | 0.7442 | 0.8114 | 0.6873 |

The **XGBoost Network model outperforms the XGBoost Baseline by ~0.081 ROC-AUC** (0.6362 → 0.7169), the central result of this project.

### 5-Fold Cross-Validation (`cv_results_FIXED.csv`)

| Model | CV AUC (mean ± std) | Test AUC | Diff |
|---|---|---|---|
| Logistic Regression | 0.6166 ± 0.0024 | 0.6168 | -0.0002 |
| XGBoost Baseline | 0.6346 ± 0.0021 | 0.6362 | -0.0016 |
| XGBoost Network | 0.7139 ± 0.0006 | 0.7169 | -0.0030 |

Cross-validated performance is highly stable (std ≤ 0.0024 for all models) and closely matches held-out test performance for all three models, confirming the AUC gap is not an artifact of a single split.

### Feature Importance (`feature_importance_FIXED.csv` / `feature_importance_no_sex_unk_FIXED.csv`)

In the full network model, `sex_UNK` ranks as the top feature (~20.3%). This is suspected to be a **data-quality artifact**: cases with unknown sex tend to have fewer reported reactions overall, which correlates mechanically with single-organ labels rather than reflecting a genuine clinical signal.

The sensitivity analysis removes `sex_UNK` entirely and re-trains the network model:
- ROC-AUC barely changes: **0.7169 → 0.7166**
- With `sex_UNK` removed, network-derived features (`std_drug_degree`, `avg_drug_degree`, `max_drug_pagerank`, `avg_drug_pagerank`, `std_drug_pagerank`) occupy most of the top positions in feature importance.

This indicates the network-based features carry **genuine predictive signal**, independent of the `sex_UNK` artifact.

---

## Key Takeaways

1. Adding drug co-prescription network features (degree- and PageRank-based statistics) improves multi-organ ADR classification by **~8 ROC-AUC points** over a demographic + polypharmacy baseline.
2. Class-weighting was essential — without it, both Logistic Regression and XGBoost Baseline collapsed to near-dummy classifiers (Recall ≈ 0.999, simply predicting the majority class).
3. The improvement is stable across 5-fold cross-validation and robust to removing a known data-quality artifact (`sex_UNK`).
4. All results describe **associations in FAERS reporting patterns**, not clinical drug-drug interactions or causal relationships.

---

## Repository Contents

| File | Description |
|---|---|
| `Enhancing_Multiorgan.ipynb` | Full analysis notebook: data loading, preprocessing, network construction, model training, evaluation, cross-validation, and sensitivity analysis |
| `Enhancing_Multiorgan.pdf` | PDF export of the notebook for easy viewing without running code |
| `Info_Data.txt` | Notes/documentation describing the source FAERS data and field definitions |
| `PT_SOC.csv` | MedDRA mapping from Preferred Terms (PT) to System Organ Classes (SOC), used for label generation |
| `baseline_dataset_FIXED.csv` | Final baseline feature matrix (age, age_missing, poly, sex one-hot, label), split into train/test via `dataset_split` column |
| `baseline_drug_dataset.csv` | Intermediate/legacy baseline dataset (pre-correction); retained for reference |
| `drug_network_dataset_FIXED.csv` | Final network-enhanced feature matrix (baseline features + 6 drug co-prescription network features, label, `dataset_split`) |
| `model_comparison_results_FIXED.csv` | Final performance metrics (Accuracy, ROC-AUC, PR-AUC, F1, Precision, Recall) for all four model configurations |
| `cv_results_FIXED.csv` | 5-fold cross-validation ROC-AUC results (mean, std, and comparison to test AUC) for all three core models |
| `feature_importance_FIXED.csv` | XGBoost Network model feature importances (full feature set, including `sex_UNK`) |
| `feature_importance_no_sex_unk_FIXED.csv` | XGBoost Network model feature importances after removing `sex_UNK` (sensitivity analysis) |
| `.gitignore` | Standard ignore rules for the repository |

---

## How to Reproduce

1. Set up a PostgreSQL database loaded with the FAERS Q1 2025 `DEMO`, `DRUG`, and `REACTION` tables.
2. Place `PT_SOC.csv` in the working directory (MedDRA PT → SOC mapping).
3. Install dependencies:
   ```bash
   pip install pandas numpy networkx sqlalchemy scikit-learn xgboost matplotlib seaborn
   ```
4. Open and run `Enhancing_Multiorgan.ipynb` top to bottom. Each stage prints progress (dataset shapes, graph statistics, model metrics).
5. Output CSVs (`*_FIXED.csv`) are written to the working directory and summarized at the end of the notebook, along with automated sanity checks (e.g., confirming the network model outperforms the baseline and that cross-validation results are stable).

---

## Limitations

- **FAERS reporting limitations**: spontaneous reports are subject to under-reporting, reporting bias, duplication, and missing data — findings reflect *associations*, not causal relationships.
- **Network interpretation**: the drug co-prescription network reflects *co-reporting* patterns, not biological drug-drug interactions or pharmacological mechanisms.
- **Network construction**: degree and PageRank were computed only from the training split and applied to test cases via lookup. Future work could explore rebuilding the network within each cross-validation fold for additional rigor.
- **Generalizability**: results are based on FAERS alone; external validation against other pharmacovigilance databases (e.g., EudraVigilance, VigiBase) was not performed.

---

## Future Work

- Additional network metrics: closeness centrality, eigenvector centrality, community detection, drug embeddings
- Alternative/ensemble models: LightGBM, CatBoost, Graph Neural Networks
- External validation on other pharmacovigilance databases
- Clinical interpretation of which highly central drugs are associated with specific multi-organ safety signals

---

## Disclaimer

This project is for **research purposes only**. It analyzes patterns in spontaneous adverse event *reports* and does not constitute medical advice, a diagnostic tool, or a clinical decision-support system. Results should not be used to make decisions about patient care or drug safety without further validation by qualified professionals.
