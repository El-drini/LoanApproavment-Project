# 🏦 Loan Approval Prediction

A machine learning pipeline that predicts whether a loan application will be approved, using Support Vector Machines (SVM) combined with dimensionality reduction techniques (LDA and PCA).

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Models & Results](#models--results)
- [Requirements](#requirements)
- [Usage](#usage)
- [Predicting New Applications](#predicting-new-applications)

---

## Project Overview

This project tackles loan approval as a binary classification problem. Given an applicant's personal, financial, and credit information, the model predicts whether the loan will be **approved (1)** or **rejected (0)**.

The workflow covers the full ML lifecycle: data loading and inspection, exploratory data analysis (EDA), outlier handling, feature encoding, dimensionality reduction (LDA and PCA), hyperparameter tuning via GridSearchCV, model evaluation, and serialization for deployment.

---

## Dataset

**File:** `Loan_splited.csv`  
**Rows:** 19,960 applications  
**Features:** 36 columns  
**Target:** `LoanApproved` (binary: 1 = Approved, 0 = Rejected)

**Class distribution:**
| Class | Count | Share |
|-------|-------|-------|
| Rejected (0) | 15,190 | ~76% |
| Approved (1) | 4,770 | ~24% |

### Feature Groups

| Group | Features |
|-------|----------|
| **Personal / Demographic** | Age, MaritalStatus, NumberOfDependents, EmploymentStatus, Experience, EducationLevel |
| **Financial & Credit** | AnnualIncome, MonthlyIncome, CreditScore, BankruptcyHistory, PreviousLoanDefaults, PaymentHistory, LengthOfCreditHistory, NumberOfOpenCreditLines, NumberOfCreditInquiries, DebtToIncomeRatio, TotalDebtToIncomeRatio, CreditCardUtilizationRate |
| **Loan-Specific** | LoanAmount, LoanDuration, LoanPurpose, BaseInterestRate, InterestRate, MonthlyLoanPayment |
| **Assets & Liabilities** | HomeOwnershipStatus, SavingsAccountBalance, CheckingAccountBalance, TotalAssets, TotalLiabilities, NetWorth |
| **Behavioral** | UtilityBillsPaymentHistory, JobTenure, RiskScore |
| **Other** | ApplicationDate, MonthlyDebtPayments |

---

## Project Structure

```
.
├── Full_Code.ipynb          # Main notebook with full pipeline
├── Loan_splited.csv         # Training dataset
├── test.xlsx                # Sample file for new predictions
├── models/
│   └── model.pkl            # Saved model bundle (scaler + LDA + SVM)
└── README.md
```

---

## Pipeline

```
Raw CSV
   │
   ▼
Step 1 │ Import Libraries
   │
   ▼
Step 2 │ Load & Inspect Data
       │  - Check nulls, duplicates, dtypes
       │  - Inspect class distribution
   │
   ▼
Step 3 │ EDA — Numerical Features
       │  - Histograms
       │  - Boxplots before & after IQR clipping
       │  - IQR outlier capping (excludes binary flags)
   │
   ▼
Step 4 │ EDA — Categorical Features
       │  - Count plots per category
       │  - Correlation heatmap
   │
   ▼
Step 5 │ Feature Encoding
       │  - LabelEncoder for all categorical columns
       │  - Correlation analysis with target (LoanApproved)
   │
   ▼
Step 6 │ Train / Test Split  (80% train / 20% test, stratified)
   │
   ▼
Step 7 │ Standardization  (StandardScaler)
   │
   ▼
Step 8 │ Dimensionality Reduction
       │  ├── LDA  → 1 component  (supervised)
       │  └── PCA  → 95% variance explained (unsupervised)
   │
   ▼
Step 9 │ SVM + GridSearchCV
       │  - Params: C, kernel {linear, rbf, poly}, gamma
       │  - 5-fold cross-validation
       │  - Evaluated on both LDA and PCA projections
   │
   ▼
Step 10│ Evaluation
        │  - Accuracy, Classification Report, Confusion Matrix
        │  - LDA vs PCA accuracy comparison chart
   │
   ▼
Step 11│ Production Pipeline
        │  - sklearn Pipeline: Scaler → LDA → SVM
        │  - Second GridSearchCV on the full pipeline
   │
   ▼
Step 12│ Save Model
        │  - Pickle: scaler, LDA, best SVM, feature columns
   │
   ▼
Step 13│ Predict New Applications
        │  - Load Excel file → encode → scale → LDA → predict
```

---

## Models & Results

Three SVM configurations were trained and compared:

| Configuration | Dimensionality Reduction | Notes |
|---------------|--------------------------|-------|
| SVM (manual) | LDA (1 component) | Best params via GridSearchCV |
| SVM (manual) | PCA (95% variance) | Best params via GridSearchCV |
| SVM Pipeline | LDA (1 component) | End-to-end sklearn Pipeline |

**Hyperparameter search space:**
```python
param_grid = {
    'C':      [0.01, 0.1, 1],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma':  ['scale', 'auto']
}
```

The **LDA-based SVM** is saved as the production model since LDA leverages class label information, producing a more discriminative projection for binary classification than the unsupervised PCA.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
pickle (stdlib)
openpyxl          # for reading .xlsx prediction files
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

---

## Usage

1. **Clone / download** the repository and place `Loan_splited.csv` in the root directory.
2. **Open** `Full_Code.ipynb` in Jupyter Notebook or JupyterLab.
3. **Run all cells** sequentially — the notebook is self-contained.

The trained model bundle will be saved to `models/model.pkl` at the end.

---

## Predicting New Applications

Prepare a `.xlsx` file with the same feature columns as the training dataset (excluding `LoanApproved`), then call:

```python
result_df = predict_loan_approval("test.xlsx")
print(result_df)
```

The function returns the original data with an added `LoanApproved_Predicted` column (0 = Rejected, 1 = Approved).

**Note:** The prediction function uses `pd.get_dummies` for encoding, so categorical column names in the input file must match those in the training data exactly. Any missing columns are filled with zeros automatically.

---

## Key Design Decisions

- **IQR clipping instead of removal** — preserves all rows while capping extreme values; binary flag columns (`LoanApproved`, `PreviousLoanDefaults`, `BankruptcyHistory`) are excluded from clipping.
- **LDA over PCA as primary reducer** — LDA optimizes class separability directly, which is well-suited for a binary classification target.
- **Stratified split** — maintains the ~76/24 class ratio in both train and test sets.
- **Pipeline wrapping** — the final sklearn Pipeline bundles preprocessing and the model, making deployment and inference reproducible without manual intermediate steps.
