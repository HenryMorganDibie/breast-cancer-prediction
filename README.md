# Breast Cancer Diagnosis (Logistic Regression)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-Toshine-green.svg)](#license)

A minimal, end-to-end machine learning pipeline that trains a Logistic Regression classifier to predict tumor diagnosis from tabular features. It covers data cleaning, feature scaling, train/test split, training, evaluation, and artifact serialization for inference.

> ⚠️ **Medical Disclaimer:** This project is for learning and demonstration. It is **not** a medical device and must **not** be used for clinical decisions.

---

## Table of Contents

* [Project Overview](#project-overview)
* [Dataset](#dataset)
* [Repository Structure](#repository-structure)
* [Getting Started](#getting-started)

  * [Prerequisites](#prerequisites)
  * [Installation](#installation)
  * [requirements.txt](#requirementstxt)
* [Usage](#usage)

  * [Train the model](#train-the-model)
  * [Evaluate metrics](#evaluate-metrics)
  * [Run inference](#run-inference)
* [Configuration](#configuration)
* [Evaluation Details](#evaluation-details)
* [Reproducibility](#reproducibility)
* [Common Pitfalls](#common-pitfalls)
* [Extending the Project](#extending-the-project)
* [License](#license)

---

## Project Overview

The training script:

* Loads a CSV from `data/data.csv`
* Drops non-informative columns (`Unnamed: 32`, `id`)
* Encodes the target label `diagnosis` (`M` → `1`, `B` → `0`)
* Scales features with `StandardScaler`
* Splits the data into train and test sets
* Trains `LogisticRegression`
* Prints Accuracy and a classification report
* Saves artifacts to `model/model.pkl` and `model/scaler.pkl`

Core libraries: `pandas`, `scikit-learn`, and `pickle` (or `pickle5` for older Python).

---

## Dataset

Expected input is a CSV at `data/data.csv` with:

* A target column named `diagnosis` using labels:

  * `M` (Malignant)
  * `B` (Benign)
* Feature columns are numeric.

The script drops the columns `Unnamed: 32` and `id` if present.

> Tip: This format matches the common “Breast Cancer Wisconsin (Diagnostic)” dataset. If your file differs, adjust `get_clean_data()` accordingly.

---

## Repository Structure

```
.
├── data/
│   └── data.csv                 # your training data (not tracked)
├── model/
│   ├── model.pkl                # trained Logistic Regression (created after training)
│   └── scaler.pkl               # fitted StandardScaler (created after training)
├── main.py                      # training script
├── predict.py                   # example inference script (optional)
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

* Python 3.8 or newer
* A CSV file at `data/data.csv` matching the schema described above

### Installation

```bash
# create and activate a virtual environment
python -m venv .venv
# Windows
. .venv/Scripts/activate
# macOS/Linux
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

### requirements.txt

```txt
pandas>=1.5
numpy>=1.24
scikit-learn>=1.3
# Only needed if you keep "import pickle5 as pickle" on Python < 3.8.
pickle5; python_version < "3.8"
```

> Using Python 3.8+? Replace `import pickle5 as pickle` with `import pickle` in code and remove `pickle5` from `requirements.txt`.

---

## Usage

### Train the model

Save the following as `main.py` (or use your file name) and run it.

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle5 as pickle  # use 'import pickle' on Python >= 3.8

def create_model(data):
    X = data.drop(['diagnosis'], axis=1)
    y = data['diagnosis']

    # Note: For strict practice, fit scaler on X_train only (see Common Pitfalls).
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print('Accuracy of our model: ', accuracy_score(y_test, y_pred))
    print("Classification report: \n", classification_report(y_test, y_pred))

    return model, scaler

def get_clean_data():
    data = pd.read_csv("data/data.csv")
    data = data.drop(['Unnamed: 32', 'id'], axis=1)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    return data

def main():
    data = get_clean_data()
    model, scaler = create_model(data)

    with open('model/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

if __name__ == '__main__':
    main()
```

Run:

```bash
python main.py
```

Artifacts will be saved to `model/`.

### Evaluate metrics

The script prints:

* Overall Accuracy
* Classification report (precision, recall, F1 per class)

Example output (numbers will differ):

```
Accuracy of our model:  0.96
Classification report:
              precision    recall  f1-score   support

           0       0.96      0.95      0.95        71
           1       0.96      0.97      0.96        73

    accuracy                           0.96       144
   macro avg       0.96      0.96      0.96       144
weighted avg       0.96      0.96      0.96       144
```

### Run inference

Create `predict.py`:

```python
import pandas as pd
import pickle  # use pickle5 as pickle if you trained with it

# load artifacts
with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

# load new samples (no 'diagnosis' column)
new_data = pd.read_csv('data/new_samples.csv')

# scale and predict
X_new = scaler.transform(new_data)
y_pred = model.predict(X_new)
y_prob = model.predict_proba(X_new)[:, 1]  # P(class=1, malignant)

# save results
out = new_data.copy()
out['pred_diagnosis'] = y_pred
out['pred_probability_malignant'] = y_prob
out.to_csv('predictions.csv', index=False)

print(out.head())
```

Run:

```bash
python predict.py
```

---

## Configuration

* `test_size=0.2`: 20 percent for testing
* `random_state=42`: deterministic split
* `LogisticRegression()`: default hyperparameters. For imbalanced data consider:

  ```python
  model = LogisticRegression(
      class_weight='balanced',
      solver='liblinear',
      max_iter=1000
  )
  ```

---

## Evaluation Details

Printed metrics:

* **Accuracy**: overall correctness
* **Precision**: fraction of predicted positives that are correct
* **Recall**: fraction of actual positives that are detected
* **F1-score**: harmonic mean of precision and recall

Optional extras:

```python
from sklearn.metrics import confusion_matrix, roc_auc_score

# after y_pred:
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

---

## Reproducibility

* Fixed `random_state=42`
* Pin packages in `requirements.txt`
* Save and reuse the exact `scaler.pkl` and `model.pkl`
* Keep feature columns and order **identical** between training and inference

---

## Common Pitfalls

1. **Data Leakage from Scaling**
   The provided script scales before splitting, which can leak information from the test set. For stricter practice:

   ```python
   # Strict approach: fit scaler on training only
   X = data.drop(['diagnosis'], axis=1)
   y = data['diagnosis']

   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42, stratify=y
   )

   scaler = StandardScaler()
   X_train = scaler.fit_transform(X_train)
   X_test  = scaler.transform(X_test)
   ```

2. **Mismatched Columns at Inference**
   The model and scaler expect the same columns, order, and dtypes as training. Enforce a consistent schema when preparing `new_samples.csv`.

3. **Imbalanced Classes**
   High accuracy can be misleading. Inspect precision, recall, F1, ROC-AUC and consider `class_weight='balanced'`.

4. **pickle5 vs pickle**
   On Python 3.8+, use the built-in `pickle`. Only use `pickle5` on older Python versions.

---

## Extending the Project

* Wrap preprocessing and model in a `Pipeline` (and `ColumnTransformer` if mixing numeric/categorical)
* Hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`
* Stratified cross-validation
* Track experiments with MLflow or Weights & Biases
* Validate input schema (e.g., `pydantic`) and save feature names to a JSON schema
* Provide a CLI or REST API (e.g., FastAPI) for real-time scoring

---
