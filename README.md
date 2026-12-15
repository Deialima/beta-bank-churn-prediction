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

**Final test set: F1 0.6219 · AUC-ROC 0.8579** — above the 0.59 F1 target. The untreated baseline shows why imbalance handling matters: it predicted "stayed" almost always (recall 0.23 on churners).

**Interpreting F1 vs AUC-ROC:** the two metrics measure different things and should not be compared as if one validated the other. F1 (0.6219) is computed at a single decision threshold: at that threshold the model reaches precision 0.60 (of the customers flagged as churners, 60% actually churned) and recall 0.65 (it catches 65% of the customers who actually churned), and F1 is the harmonic mean of those two. AUC-ROC (0.8579) instead evaluates ranking across all possible thresholds: it is the probability that a randomly chosen churner receives a higher score than a randomly chosen non-churner. Because AUC averages over thresholds — including ones that would never be used in practice — it is naturally higher than the threshold-specific F1 here; that gap is expected and is not, by itself, evidence of model quality. The operating quality at the chosen threshold is what F1, precision, and recall describe.

## 🧰 Technologies

Python · pandas · NumPy · scikit-learn · Jupyter Notebook

## 👩‍💻 Author

**Andreia Medeiros Lima** — [GitHub](https://github.com/Deialima) · [LinkedIn](https://www.linkedin.com/in/andreia-m-lima)

---

## Reproducibility

- **Environment:** Python 3.11+ with Jupyter Notebook.
- **Install dependencies:** `pip install pandas numpy scikit-learn matplotlib jupyter`.
- **Data access:** the Beta Bank customer dataset (10,000 customers × 14 columns) was provided by TripleTen for coursework and is not redistributed in this repository. The notebook loads it from the `/datasets/` directory; obtain the file through TripleTen and place it there, or update the path in the notebook's data-loading cell.
- **Execution sequence:** open `Projeto9.ipynb` and run the cells top to bottom — load and clean the data (median-fill missing `Tenure`, drop identifier columns), one-hot encode categoricals, split 60/20/20 into train/validation/test, fit `StandardScaler` on the training set only, compare the untreated baseline against `class_weight='balanced'` and manual upsampling, tune the Random Forest on validation, and evaluate once on the held-out test set.
- **Expected headline results:** final model (Random Forest, `class_weight='balanced'`, 200 trees, depth 9) reaches test F1 0.6219 and AUC-ROC 0.8579, above the 0.59 F1 target.
