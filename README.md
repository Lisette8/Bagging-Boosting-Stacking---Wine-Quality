# Ensemble Methods Workshop: Wine Quality

A hands-on workshop notebook that teaches **bagging**, **boosting**, and **stacking** using the UCI Wine Quality (red) dataset. It covers both **classification** (is the wine good or not?) and **regression** (predict the quality score).

The notebook is designed for teaching: short concept explanations, runnable code, a comparison table, and exercises for students.

## Dataset

[UCI Wine Quality, red wine](https://archive.ics.uci.edu/ml/datasets/wine+quality): 1,599 samples, 11 physicochemical features (acidity, sugar, chlorides, sulfur dioxide, density, pH, sulphates, alcohol, etc.) and a quality score from 3 to 8.

The notebook downloads the CSV directly from the UCI repository, so no manual download is needed.

- **Classification target:** `quality_label` = 1 if `quality >= 7` (good), else 0. The classes are imbalanced (about 13.6% good), so the train/test split is stratified.
- **Regression target:** the raw `quality` score.
- **Split:** 75% train / 25% test, `random_state=42`.

## What's covered

| Section | Topic |
|---|---|
| 1-2 | Setup, imports, loading the data |
| 3 | Brief exploratory data analysis |
| 4 | Feature preparation and train/test split |
| 5 | Baseline: Decision Tree |
| 6 | **Bagging:** Random Forest (plus feature importances) |
| 7 | **Boosting:** AdaBoost, Gradient Boosting, optional XGBoost |
| 8 | **Stacking:** `StackingClassifier` and `StackingRegressor` |
| 9 | Side-by-side comparison tables |

## Models compared

- Decision Tree (baseline)
- Random Forest
- AdaBoost
- Gradient Boosting
- XGBoost (optional)
- Stacking (Random Forest + Gradient Boosting + Decision Tree, with Logistic/Linear Regression as the meta-learner)

## Getting started

### Run in Google Colab

Upload `wine_ensemble_workshop.ipynb` to Colab and run the cells in order. Everything needed is preinstalled except possibly XGBoost.

### Run locally

```bash
git clone https://github.com/Lisette8/Bagging-Boosting-Stacking---Wine-Quality
cd Bagging-Boosting-Stacking---Wine-Quality

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook wine_ensemble_workshop.ipynb
```

## Troubleshooting

**`XGBoost Library (libxgboost.dylib) could not be loaded` (macOS)**
XGBoost needs the OpenMP runtime:
```bash
brew install libomp
```

**`SSL: CERTIFICATE_VERIFY_FAILED` when loading the dataset (macOS, python.org Python)**
Run the certificate installer that ships with Python (`Install Certificates.command` in `/Applications/Python 3.x/`), or:
```bash
pip install --upgrade certifi
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

**Very new Python versions**
If packages fail to install, use a more established Python (3.11-3.13), since prebuilt wheels may not exist yet for the newest releases.

## Notes on the notebook

- XGBoost is imported at the top. If you want it to be truly optional, wrap the import in `try/except` and set a `has_xgb` flag. The XGBoost cell already checks `has_xgb`.
- The metrics labelled **RMSE** in the printouts are computed with `mean_squared_error`, so they are actually **MSE**. For true RMSE, use `mean_squared_error(y_true, y_pred, squared=False)` or take the square root (`np.sqrt`).
