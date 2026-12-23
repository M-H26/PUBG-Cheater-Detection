# PUBG Cheater Detection

A Machine Learning course project that detects potentially cheating PUBG players by analyzing gameplay telemetry and behavioral match statistics rather than scanning game files.

## Project Overview

This project is framed as a **binary classification** problem:

- **Input:** Normalized player/match-level gameplay behavior and engineered features (aim accuracy, angle error, movement speed, damage received, health, and ammo usage).
- **Output:** A cheat probability score mapped to a binary label using a tunable decision threshold to minimize false bans on legitimate players:
  - `0` — Legitimate Player
  - `1` — Cheater

## Dataset

- **Source:** [Mendeley Data — PUBG Cheat Detection](https://data.mendeley.com/datasets/bx3y8ktrsf/1)
- **Raw Shape:** `3,584` rows × `18` columns (`0` missing values, `0` duplicate rows)
- **Target (`es_trampa_max`):** Well-balanced (`51.65%` Legitimate vs. `48.35%` Cheater)
- **Pre-Scaled Inputs:** Original numeric columns are Min-Max normalized to `[0, 1]`.

### Data Leakage Prevention & Feature Engineering

- **Dropped Columns:**
  - Cheat sub-labels (`isAimbot_max`, `isVidaInfinita_max`, `isMunicionInfinita_max`, `isSuperVelocidad_max`) to prevent direct target leakage.
  - `timestamp` metadata to prevent temporal overfitting.
- **Engineered Features:** Built domain-specific behavioral features across Aimbot, Speed Hack, Infinite Health, Infinite Ammo, and Combat Engagement (`aim_efficiency`, `angle_error_diff`, `angle_spike_ratio`, `missed_shots`, `speed_diff`, `speed_ratio`, `hit_while_fast`, `damage_to_health_ratio`, `ammo_drop`, `combat_activity`, `aggression_index`).
- **Validation & Pruning:** Verified zero `NaN`/`inf` values, evaluated signal with Pearson correlation and Mutual Information, and pruned 3 redundant engineered features (`|r| > 0.97`: `shots_per_ammo_drop`, `ammo_shot_discrepancy`, `damage_health_product`).
- **Final Processed Split:** `23` features + target saved to unified stratified `train.csv` (80%) and `test.csv` (20%) splits (`random_state=42`) so all models are evaluated on the exact same test set.

## Model Results

### Main Models

Sorted by **ROC-AUC** descending.

| Model Family | Model | Status | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Notes / Best Params |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Decision Tree | **Decision Tree (GridSearchCV)** | Finished | **90.24%** | 95.41% | 83.86% | **89.26%** | **94.93%** | Best main model; Train Acc: 91.42%, FPR: 3.78% (14 FP) |
| SVM | Tuned SVM | Finished | 89.12% | 95.29% | 81.56% | 87.89% | 94.28% | `C=100`, `gamma='scale'`, `kernel='rbf'`; Train Acc: 90.72%, FPR: 3.78%, 10-Fold CV Acc: 88.28% |
| Logistic Regression | LogisticRegression (Baseline) | Finished | 87.87% | 93.92% | 80.12% | 86.47% | 93.93% | Tied on ROC-AUC with Baseline SVM; higher Accuracy & F1 |
| SVM | Baseline SVM | Finished | 86.75% | 95.32% | 76.37% | 84.80% | 93.93% | `kernel='rbf'`, `C=1`, `gamma='scale'`; Train Acc: 87.55%, FPR: 3.51%, 10-Fold CV Acc: 86.99% (±1.60%) |
| Logistic Regression | LogisticRegression (GridSearchCV) | Finished | 87.31% | 92.67% | 80.12% | 85.94% | 93.90% | `C=100`, `penalty='l2'`, `solver='liblinear'` |
| Logistic Regression | SGD Logistic (GridSearchCV) | Finished | 86.89% | 90.94% | 80.98% | 85.67% | 93.90% | `alpha=0.001`, `penalty='l1'` |
| Naive Bayes | Baseline GaussianNB | Finished | 79.78% | **96.33%** | 60.52% | 74.34% | 89.60% | `var_smoothing=1.00e-09`; Train Acc: 78.86%, FPR: 2.16%, 10-Fold CV Acc: 78.79% |
| Naive Bayes | Tuned GaussianNB | Finished | 79.78% | **96.33%** | 60.52% | 74.34% | 89.60% | `var_smoothing=2.31e-09`; Train Acc: 78.83%, FPR: 2.16%, 10-Fold CV Acc: 78.79% |
| Decision Tree | Decision Tree (Baseline) | Finished | 84.52% | 82.42% | **86.46%** | 84.39% | 85.81% | Overfitted (Depth: 32, Leaves: 247); Train Acc: 99.30%, FPR: 17.30% (64 FP), 10-Fold CV Acc: 86.68% (±1.87%) |

### New Version Models (Gradient Boosting — B1)

Sorted by **ROC-AUC** descending.

| Model Family | Model | Status | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Notes / Best Params |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Gradient Boosting | LightGBM | Finished | 90.10% | 92.33% | **86.74%** | 89.45% | **96.41%** | Highest test ROC-AUC (+0.02% over Tuned XGBoost) |
| Gradient Boosting | **XGBoost (Tuned)** | Finished | **91.91%** | 96.17% | **86.74%** | **91.21%** | 96.39% | 5-fold CV ROC-AUC: 96.54% (`learning_rate=0.05`, `max_depth=4`, `n_estimators=250`, `subsample=0.8`) |
| Gradient Boosting | XGBoost (Baseline) | Finished | **91.91%** | **96.76%** | 86.17% | 91.16% | 96.27% | Highest overall Precision |

## Winner Selection & Reason for Choosing

**Final Winner (Overall): XGBoost (Tuned)**

- **Best overall balance across threshold metrics:** Although LightGBM edges out Tuned XGBoost on test ROC-AUC by **0.02%** (`96.41%` vs. `96.39%`), Tuned XGBoost achieves a **96.54%** 5-fold CV ROC-AUC and beats LightGBM at the default threshold by **+1.81% Accuracy** (`91.91%` vs. `90.10%`), **+3.84% Precision** (`96.17%` vs. `92.33%`), and **+1.76% F1-Score** (`91.21%` vs. `89.45%`), while matching its Recall (`86.74%`).
- **Stronger fit for cheat detection (`es_trampa_max`):** High Precision (`96.17%`) keeps false positives low so legitimate players are rarely flagged, while `86.74%` Recall catches substantially more cheaters than the Decision Tree (`83.86%`), SVM (`76.37%–81.56%`), linear (`80.12%–80.98%`), or Gaussian Naive Bayes (`60.52%`) models.
- **Improves on Baseline XGBoost:** Tuning preserves Accuracy (`91.91%`) and improves Recall (`+0.57%`), F1-Score (`+0.05%`), and ROC-AUC (`+0.12%`) with only a slight Precision drop (`-0.59%`).
- **Clear margin over all core studied models:** Tuned XGBoost outperforms `Decision Tree (GridSearchCV)` by **+1.67% Accuracy**, **+1.95% F1-Score**, **+2.88% Recall**, and **+1.46% ROC-AUC**; outperforms `Tuned SVM` by **+2.79% Accuracy**, **+3.32% F1-Score**, **+5.18% Recall**, and **+2.11% ROC-AUC**; outperforms `LogisticRegression (Baseline)` by **+4.04% Accuracy**, **+4.74% F1-Score**, and **+2.46% ROC-AUC**; and outperforms GaussianNB by **+12.13% Accuracy**, **+16.87% F1-Score**, **+26.22% Recall**, and **+6.79% ROC-AUC**.
- **Decision Threshold Tuning:** Increasing the classification threshold from `0.50` to **`0.60`** reduces false bans (`False Positives`) from **12** to **9** (`-25%`) while boosting **Precision** from `96.17%` to **`96.98%`** (`Recall = 83.29%`, `Accuracy = 90.66%`).

> **Core Studied Models Leader (excluding Gradient Boosting):** `Decision Tree (GridSearchCV)` leads with **ROC-AUC `94.93%`**, **Accuracy `90.24%`**, **F1-Score `89.26%`**, **Precision `95.41%`**, and **Recall `83.86%`**, ahead of `Tuned SVM` (`94.28%` ROC-AUC, `89.12%` Accuracy), `LogisticRegression (Baseline)` (`93.93%` ROC-AUC, `87.87%` Accuracy), and `GaussianNB` (`89.60%` ROC-AUC, `79.78%` Accuracy).

## How to Run the Streamlit App (B2)

1. **Clone the repository** and navigate into the project folder:
   ```bash
   git clone https://github.com/M-H26/PUBG-Cheater-Detection.git
   cd PUBG-Cheater-Detection
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib ipykernel
   ```

4. **Launch the Streamlit GUI:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL displayed in the terminal (usually `http://localhost:8501`).

### GUI Features
- Manual input fields for the 12 normalized raw gameplay telemetry metrics (`0.0` – `1.0`), with automatic background calculation of all engineered features.
- One-click **Legitimate Player** and **Cheater** preset samples.
- Interactive **Decision Threshold Slider** (default `0.60`) to explore the False Ban vs. Recall trade-off in real time.
- **Quick Copy & Paste** tester: paste any row directly from `test.csv` or Excel (23 feature values, or 24 values including `es_trampa_max` for automatic actual-vs-predicted verification).

## Team

| Member | Role / Responsibilities |
| :--- | :--- |
| **Mohamed Hany** | Data Preprocessing & Feature Engineering, Gradient Boosting (New Version Models — B1), Streamlit GUI (B2) |
| **Mahmoud Gad** | Decision Tree |
| **Marwan Alaa** | Logistic Regression |
| **Ahmed Wael** | Exploratory Data Analysis (EDA) |
| **Abdelrahman Ahmed** | Support Vector Machine (SVM) |
| **Omar Mohamed Elnabil** | Naive Bayes (`GaussianNB`) |

## Project Workflow

1. Dataset selection and understanding
2. Exploratory Data Analysis (EDA)
3. Data cleaning, leakage prevention, and feature engineering
4. Unified stratified `train.csv` / `test.csv` split
5. Training and tuning all course classification models (`Decision Tree`, `SVM`, `Logistic Regression`, `Naive Bayes`)
6. Training and tuning upgraded Gradient Boosting models (`XGBoost`, `LightGBM`)
7. Threshold tuning to minimize false bans
8. Interactive Streamlit web app deployment for live inference

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix & False Positive Rate (FPR)

## Technologies

- Python
- Jupyter Notebook
- pandas & NumPy
- Matplotlib & Seaborn
- scikit-learn
- XGBoost & LightGBM
- Streamlit
- joblib

## Repository Structure

```text
PUBG-Cheater-Detection/
├── README.md
├── .gitignore
├── app.py
├── Data/
│   ├── Raw/
│   │   └── dataset_Cheat_Detection.csv
│   └── Processed/
│       ├── dataset_engineered.csv
│       ├── train.csv
│       └── test.csv
├── Models/
│   ├── best_cheater_model.pkl
│   ├── feature_columns.pkl
│   └── model_config.pkl
└── notebooks/
    ├── EDA.ipynb
    ├── 01_feature_engineering.ipynb
    ├── 02_newer_models_b1.ipynb
    ├── Naive-Bayes.ipynb
    ├── Logistic_Regression.ipynb
    ├── SVM.ipynb
    └── Decision_Tree.ipynb
```

## Project Status

**Completed** — all required models, bonus Gradient Boosting models (B1), and interactive Streamlit GUI (B2) are implemented and evaluated.

## Author

**Mohamed Hany**

Computer Science – Data Science

GitHub: [M-H26](https://github.com/M-H26)

LinkedIn: [Mohamed Hany](https://www.linkedin.com/in/mohamed-hamouda06/)
