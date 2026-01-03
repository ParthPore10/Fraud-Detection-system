# Fraud Detection System
##  Overview
This project implements a **production-style fraud detection pipeline** using the IEEE-CIS dataset.  
It focuses on **realistic modeling decisions**: temporal validation, early stopping, experiment tracking, reproducibility, and inference-ready outputs.

Unlike toy ML projects, this system mirrors how fraud models are trained, evaluated, and consumed in real financial systems.

---

## Problem Statement
Given historical transaction data, predict the **probability of fraud** for each transaction while:
- avoiding temporal data leakage
- handling severe class imbalance
- ensuring reproducibility and traceability of experiments

---

##  System Architecture

Raw Data
└── Load & Merge (transaction + identity)
└── Temporal Split (Train / Val / Test)
└── Feature Preprocessing
└── Model Training (LightGBM + Early Stopping)
└── Evaluation (ROC-AUC, PR-AUC)
└── Inference & Decisioning


---

##  Dataset
- **Source**: IEEE-CIS Fraud Detection (Kaggle)
- **Size**: ~590k transactions
- **Fraud Rate**: ~3.4%
- **Key Challenge**: Strong temporal drift + extreme class imbalance
- **Local paths**: CSVs are expected in `src/data/dataset/` (override with `--train_tx` and `--train_id`)

---

##  Key Design Decisions

###  Temporal Validation (No Leakage)
Transactions are split using `TransactionDT`:
- Train → past
- Validation → near future
- Test → future

This prevents the model from learning patterns from the future — a common mistake in fraud modeling.

---

###  Feature Preprocessing
- Missing value imputation
- Categorical handling with ordinal encoding
- Numeric median imputation
- Single preprocessing pipeline reused for training and inference

---

###  Model Choice
- **LightGBM (Gradient Boosted Trees)**
- Chosen for:
  - strong tabular performance
  - fast training
  - native handling of non-linear interactions

---

### Early Stopping
Training uses validation-based early stopping to:
- prevent overfitting
- automatically select optimal number of trees
- reduce unnecessary computation

---
###  Metrics
Because fraud is highly imbalanced:
- **ROC-AUC** → ranking quality
- **PR-AUC** → precision/recall trade-off (more meaningful for fraud)

---

##  Results (Typical Run)

| Split | ROC-AUC | PR-AUC |
|------|--------|--------|
| Validation | ~0.92 | ~0.59 |
| Test | ~0.88 | ~0.48 |

> Performance drop on test is expected due to temporal drift — indicating realistic evaluation.

---

##  MLOps Stack

###  Metaflow
- Orchestrates the ML pipeline
- Ensures reproducible, versioned runs
- Stores trained models and preprocessors as artifacts

###  MLflow
- Tracks:
  - hyperparameters
  - metrics
  - best iteration (early stopping)
- Enables easy experiment comparison

---

##  Inference & Decisioning
The trained model outputs **fraud probabilities** which are mapped to actions:

| Probability | Action |
|------------|--------|
| ≥ 0.90 | BLOCK |
| ≥ 0.50 | REVIEW |
| < 0.50 | APPROVE |

This mirrors real fraud system behavior.

---

##  Example Inference Output
Transaction → Fraud Probability → Decision
0.9123 → BLOCK
0.6431 → REVIEW
0.0184 → APPROVE


---

##  Project Structure

fraud_flow.py
src/
├── data/
│   ├── load_data.py
│   └── split.py
├── features/
│   └── preprocess.py
├── model/
│   └── train.py
scripts/
└── inference.py
mlruns/



---

##  How to Run

### Train the pipeline
```bash
python fraud_flow.py run \
  --train_tx src/data/dataset/train_transaction.csv \
  --train_id src/data/dataset/train_identity.csv
```

### Run inference and decisioning
```bash
python scripts/inference.py
```
