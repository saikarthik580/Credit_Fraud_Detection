# Credit Card Fraud Detection

End-to-end machine learning project that detects fraudulent credit card transactions on a real European bank dataset. Built with logistic regression, random forest, and XGBoost — and tuned for **business cost**, not just F1.

---

## Problem

Credit card fraud detection is a classic imbalanced classification problem:

- **284,807 transactions** in 2 days of real European bank data
- **0.17% are fraud** (492 of 284,807) — ~1 fraud for every 580 normal transactions
- Missing a fraud (false negative) costs the bank money directly
- Flagging a normal transaction (false positive) costs customer trust

A naive model predicting "normal" for everything would achieve 99.83% accuracy — and be utterly useless. This project demonstrates how to build, evaluate, and tune classifiers for genuine business value.

---

## Results

| Model | F1 | Recall | Precision | Business cost |
|---|---|---|---|---|
| Logistic Regression (default) | 0.72 | 0.63 | 0.83 | $7,291 |
| Logistic Regression (balanced) | 0.11 | 0.92 | 0.06 | $11,302 |
| Random Forest (balanced) | 0.84 | 0.74 | 0.96 | $5,021 |
| XGBoost (default threshold) | 0.85 | 0.84 | 0.85 | $3,298 |
| **XGBoost @ cost-optimal threshold (0.05)** | 0.72 | **0.90** | 0.59 | **$2,420** ⭐ |

**Final model performance:**

- **89.8% recall** — caught 88 of 98 fraud cases in the test set
- **PR-AUC 0.879**, **ROC-AUC 0.974**
- **~67% lower business cost** vs default logistic regression

Business cost computed as `$200 × missed fraud + $7 × false alarm`.

---

## Approach

### 1. EDA-driven decisions

Discovered that fraud transactions cluster at small amounts ($9 median vs $22 for normal transactions), don't follow human circadian patterns (likely automated bots), and have visibly different distributions on V14, V17, V10, V4, and V11. These insights shaped every modeling choice that followed.

### 2. Stratified split + scaled features

Preserved the 0.17% fraud ratio across both train and test sets using stratified sampling. Applied `StandardScaler` for linear models (no effect on tree models, but kept for pipeline consistency).

### 3. Iterative model improvement

Built a progression of models — logistic regression → random forest → XGBoost. Each model documented the failure modes that motivated the next. Imbalance was handled via `class_weight='balanced'` (sklearn) and `scale_pos_weight` (XGBoost).

### 4. Cost-aware threshold tuning

Default classification thresholds (0.5) are suboptimal for imbalanced problems. Performed a threshold sweep weighted by business cost ($200 per missed fraud, $7 per false alarm) to identify the cost-optimal operating point of 0.05.

**The F1-optimal threshold (0.80) cost the bank $1,050 more than the cost-optimal threshold.**

---

## Key Insight

> **F1 is not the business answer.** The model with the highest F1 (0.857 at threshold 0.80) is *not* the model that minimizes business loss. Threshold selection should follow business cost structure, not generic metrics.

This is the kind of trade-off you can only see if you walk through cost analysis explicitly. Many ML tutorials report F1 and stop.

---

## Project Limitations (Honest Notes)

- **Anonymized features**: V1–V28 are PCA-transformed for privacy. Cannot translate feature importances into business-meaningful predictors.
- **V14 dominance**: 54.8% of model gain comes from a single feature. In production, this is a real risk — if V14 data quality degrades, performance crashes.
- **Cost values are estimates**: $200 (missed fraud) and $7 (false alarm) are realistic ballpark figures but would need calibration against the actual bank's loss data.

---

## What I Would Do Next

- **SMOTE oversampling** to synthesize additional fraud examples and reduce V14 over-reliance
- **Hyperparameter search** (Bayesian optimization or randomized grid search) over XGBoost parameters
- **Deployment** as a FastAPI service for real-time scoring
- **Production monitoring** — alert on V14 distribution drift and recall degradation
- **Interactive cost-curve dashboard** for business stakeholders to adjust FN/FP cost weights and re-tune thresholds on the fly

---

## Technical Stack

- **Language**: Python 3
- **Libraries**: pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn
- **Environment**: Google Colab
- **Dataset**: [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — Université Libre de Bruxelles

---

## How to Run

1. Clone this repository
2. Download `creditcard.csv` from the [Kaggle dataset link](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
3. Open the notebook in Google Colab or Jupyter
4. Upload `creditcard.csv` to the runtime
5. Run all cells top to bottom

Total runtime: ~5 minutes on Colab's free CPU.

---

## Project Structure

```
.
├── README.md
├── Credit_Card_Fraud_Detection.ipynb
└── (creditcard.csv — downloaded from Kaggle, not committed)
```

---

## Acknowledgments

Dataset provided by the Machine Learning Group at Université Libre de Bruxelles (ULB). Inspired by Krish Naik's *Complete Data Science, Machine Learning, DL, NLP Bootcamp* — algorithms taught there were applied here on a real-world problem to build a portfolio piece.
