# EnsCVDD-Net-PPG

Non-invasive cardiovascular disease (CVD) detection using photoplethysmography (PPG) waveform features and clinical vitals (SBP, DBP, HR), implemented in `PROJECT.py`.

## Overview & Code Pipeline
- **Data Loading & Preprocessing:** Loads subject-level CSV files from the parent directory (`glob`), parses `sbp` (col 5), `dbp` (col 6), and `hr` (col 7), and constructs binary targets from diagnostic/treatment indicators (cols 3–4).
- **Feature Extraction:** Extracts PPG waveform segments (`iloc[:, 10:]`), time-domain statistics (mean, std, min, max, median, skewness, kurtosis), FFT magnitudes (first 60 components), first/second derivatives, and signal energy.
- **Feature Selection & Fusion:** Runs 5-fold `StratifiedKFold` cross-validation (`seed = 42`) with parallel `SelectKBest(f_classif, k=120)` (ANOVA) and `MinMaxScaler` + `SelectKBest(chi2, k=120)` (Chi-Square), averaging both representations before `StandardScaler` normalization.
- **Model Architecture (`LeNet + GRU`):** Multimodal Keras `Model` with two inputs—a PPG branch (`Conv1D(16, 5)` → `AveragePooling1D(2)` → `Conv1D(32, 5)` → `AveragePooling1D(2)` → `GRU(32)`) and a clinical branch (`Dense(16)` on SBP, DBP, HR)—concatenated into `Dense(32)` + `Dropout(0.4)` + `Dense(1, sigmoid)`.
- **Training & Evaluation:** Uses balanced class weights, `Adam(0.0003)`, binary cross-entropy loss, `EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)`, and aggregates accuracy, ROC-AUC, confusion matrix, and classification report across folds.

## System Architecture
![System Architecture](System_architecture.png)

## Dataset
Evaluated on subject-level PPG waveform CSV files paired with SBP, DBP, and HR (**56 total samples** evaluated across 5-fold stratified cross-validation). Raw dataset files are intentionally omitted from this repository due to size and data-use restrictions.

## Results
- **Total Evaluated Samples:** 56 (5-fold stratified CV)
- **Mean Accuracy:** 0.93
- **Mean AUC:** 0.933

![Classification Report](Classification_report.png)

## Requirements & Running
- Python 3.10 with `numpy`, `pandas`, `scikit-learn`, and `tensorflow` (Keras).
- Place subject `.csv` files in the parent folder of `PROJECT.py` (or adjust `base_dir`), then run:

```bash
python PROJECT.py

