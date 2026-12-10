# 🏦 Beta Bank — Customer Churn Prediction

Predicting which bank customers are likely to close their accounts, so retention efforts can target the right people. Retaining an existing customer is far cheaper than acquiring a new one — if you can see the churn coming.

## 🎯 Objective

Build a binary classifier for `Exited` (customer left the bank) reaching **F1 ≥ 0.59** on the test set, with AUC-ROC as the secondary metric.

## 📁 Data

- 10,000 customers × 14 columns (credit score, geography, gender, age, tenure, balance, products, activity, estimated salary)
- Class imbalance: ~80% stayed / ~20% churned
- `Tenure` had 909 missing values (filled with the median); identifier columns (`RowNumber`, `CustomerId`, `Surname`) dropped

## 🛠️ Approach

- One-hot encoding (`drop_first=True`), `StandardScaler` fit on the training set only
- 60/20/20 train/validation/test split
- Baseline Logistic Regression with no imbalance handling, then two imbalance treatments compared head-to-head:
  - `class_weight='balanced'` (Logistic Regression and Random Forest)
  - Manual upsampling of the minority class (Random Forest, training set only)
- Random Forest hyperparameters searched over `n_estimators` × `max_depth`

## 📈 Results

| Model | Validation F1 | Validation AUC-ROC |
|---|---|---|
| Logistic Regression (no balancing) | 0.331 | 0.759 |
| Logistic Regression (`class_weight='balanced'`) | 0.489 | 0.764 |
| Random Forest (upsampling) | 0.628 | 0.853 |
| **Random Forest (`class_weight='balanced'`, 200 trees, depth 9)** | **0.636** | **0.857** |

**Final test set: F1 0.622 · AUC-ROC 0.858** — above the 0.59 F1 target. The untreated baseline shows why imbalance handling matters: it predicted "stayed" almost always (recall 0.23 on churners).

## 🧰 Technologies

Python · pandas · NumPy · scikit-learn · Jupyter Notebook

## 👩‍💻 Author

**Andreia Medeiros Lima** — [GitHub](https://github.com/Deialima) · [LinkedIn](https://www.linkedin.com/in/andreia-m-lima)
