# CodeAlpha Task 1: Credit Scoring Model

Predicts an applicant's creditworthiness (good vs. bad credit) from financial history.

## Approach
- **Feature engineering:** debt-to-income, limit-to-income, late-payments-per-credit-line.
- **Preprocessing:** median/most-frequent imputation, scaling, one-hot encoding (inside a scikit-learn `Pipeline`, so there is no train/test leakage).
- **Models:** Logistic Regression, Decision Tree, Random Forest (class-balanced).
- **Evaluation:** Precision, Recall, F1-Score, ROC-AUC on a stratified 20% hold-out set, plus 5-fold cross-validated ROC-AUC.

## Run
```bash
pip install -r requirements.txt
python credit_scoring.py                                   # built-in synthetic demo data
python credit_scoring.py --csv data.csv --target default   # your real dataset (target: 1 = bad credit)
```
Outputs (tables and plots) are written to `outputs/`.

## Results (synthetic demo data, 5,000 applicants)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.471 | 0.680 | 0.557 | 0.741 |
| Decision Tree | 0.468 | 0.563 | 0.511 | 0.693 |
| Random Forest | 0.483 | 0.607 | 0.538 | 0.726 |

> **Important:** the default dataset is **synthetically generated** (no real people), so these numbers only show the pipeline works. Logistic Regression winning is expected because the synthetic labels were generated from a logistic relationship. For your submission, run it on a real dataset (e.g. German Credit from the UCI repository, or "Give Me Some Credit" on Kaggle) and replace the table above with those results.

## Files
- `credit_scoring.py`: full pipeline
- `requirements.txt`
- `outputs/`: `model_comparison.csv`, `roc_curves.png`, `confusion_matrix_best.png`, `feature_importance.png`
