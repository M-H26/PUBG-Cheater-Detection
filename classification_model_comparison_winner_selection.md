# Classification Model Comparison & Winner Selection

## Model Comparison Table

Finished models are sorted by **ROC-AUC** descending; pending models are listed at the bottom until their results are ready.

| Model Family | Model | Status | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Notes / Best Params |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Gradient Boosting | LightGBM | Finished | 90.10% | 92.33% | 86.74% | 89.45% | **96.41%** | Highest test ROC-AUC (+0.02% over Tuned XGBoost) |
| Gradient Boosting | **XGBoost (Tuned)** | Finished | **91.91%** | 96.17% | **86.74%** | **91.21%** | 96.39% | 5-fold CV ROC-AUC: 96.54% (`learning_rate=0.05`, `max_depth=4`, `n_estimators=250`, `subsample=0.8`) |
| Gradient Boosting | XGBoost (Baseline) | Finished | **91.91%** | **96.76%** | 86.17% | 91.16% | 96.27% | Highest overall Precision |
| Logistic Regression | LogisticRegression (Baseline) | Finished | 87.87% | 93.92% | 80.12% | 86.47% | 93.93% | Best finished non-boosting model |
| Logistic Regression | LogisticRegression (GridSearchCV) | Finished | 87.31% | 92.67% | 80.12% | 85.94% | 93.90% | `C=100`, `penalty='l2'`, `solver='liblinear'` |
| Logistic Regression | SGD Logistic (GridSearchCV) | Finished | 86.89% | 90.94% | 80.98% | 85.67% | 93.90% | `alpha=0.001`, `penalty='l1'` |
| Naive Bayes | Baseline GaussianNB | Finished | 79.78% | 96.33% | 60.52% | 74.34% | 89.60% | `var_smoothing=1.00e-09`; Train Acc: 78.86%, FPR: 2.16%, 10-Fold CV Acc: 78.79% |
| Naive Bayes | Tuned GaussianNB | Finished | 79.78% | 96.33% | 60.52% | 74.34% | 89.60% | `var_smoothing=2.31e-09`; Train Acc: 78.83%, FPR: 2.16%, 10-Fold CV Acc: 78.79% |
| Decision Tree | Decision Tree | **Not finished yet** | — | — | — | — | — | Pending |
| SVM | SVM | **Not finished yet** | — | — | — | — | — | Pending |

---

## Winner Selection & Reason for Choosing

**Provisional Winner (Overall): XGBoost (Tuned)** *(pending Decision Tree and SVM)*

* **Best overall balance across threshold metrics:** Although LightGBM edges out Tuned XGBoost on test ROC-AUC by **0.02%** (`96.41%` vs. `96.39%`), Tuned XGBoost achieves a **96.54%** 5-fold CV ROC-AUC and beats LightGBM at the default threshold by **+1.81% Accuracy** (`91.91%` vs. `90.10%`), **+3.84% Precision** (`96.17%` vs. `92.33%`), and **+1.76% F1-Score** (`91.21%` vs. `89.45%`), while matching its Recall (`86.74%`).
* **Stronger fit for cheat detection (`es_trampa_max`):** High Precision (`96.17%`) keeps false positives low so legitimate players are rarely flagged, while `86.74%` Recall catches substantially more cheaters than the linear (`80.12%–80.98%`) or Gaussian Naive Bayes (`60.52%`) models.
* **Improves on Baseline XGBoost:** Tuning preserves Accuracy (`91.91%`) and improves Recall (`+0.57%`), F1-Score (`+0.05%`), and ROC-AUC (`+0.12%`) with only a slight Precision drop (`-0.59%`).
* **Clear margin over linear and probabilistic models:** Tuned XGBoost outperforms `LogisticRegression (Baseline)` by **+4.04% Accuracy**, **+4.74% F1-Score**, and **+2.46% ROC-AUC**, and outperforms GaussianNB by **+12.13% Accuracy**, **+16.87% F1-Score**, **+26.22% Recall**, and **+6.79% ROC-AUC**.

> **Core Studied Models Leader (excluding Gradient Boosting):** `LogisticRegression (Baseline)` currently leads with **ROC-AUC `93.93%`**, **F1-Score `86.47%`**, and **Accuracy `87.87%`** *(pending Decision Tree and SVM)*.