# Titanic Predictive Analytics Pipeline

Author: Swapnil Mishra

GitHub: https://github.com/swapnil-mishra/Titantic-PredictiveAnalytics

This project builds an end-to-end predictive analytics pipeline using scikit-learn to predict survival on the Titanic dataset.

Files
- `Titanic-Dataset.csv` - dataset (provided)
- `requirements.txt` - Python dependencies
- `src/train_pipeline.py` - main script to preprocess, train, evaluate, and save the pipeline
- `model_pipeline.joblib` - trained pipeline (created after running the script)

Usage

1. Create a Python virtual environment and activate it (PowerShell):

   python -m venv venv; .\venv\Scripts\Activate.ps1

2. Install dependencies:

   pip install -r requirements.txt

3. Configure Kaggle credentials (only required if you will use a Kaggle dataset URL):

   - Download `kaggle.json` from https://www.kaggle.com/me/account and place it at `%USERPROFILE%\.kaggle\kaggle.json`
   - Restrict permissions (recommended):
     icacls "%USERPROFILE%\.kaggle\kaggle.json" /inheritance:r
     icacls "%USERPROFILE%\.kaggle\kaggle.json" /grant:r "%USERNAME%:(R)"
   - Alternatively, export credentials in the current session (temporary):
     $env:KAGGLE_USERNAME = 'your_username'; $env:KAGGLE_KEY = 'your_key'

4. Run training (examples):

   - Use the Kaggle dataset page URL:
     python .\src\train_pipeline.py --data-path "https://www.kaggle.com/datasets/yasserh/titanic-dataset" --output model_pipeline.joblib

   - Use a direct CSV link:
     python .\src\train_pipeline.py --data-path "https://example.com/data.csv" --output model_pipeline.joblib

   - Use a local CSV file:
     python .\src\train_pipeline.py --data-path .\Titanic-Dataset.csv --output model_pipeline.joblib

What the script does
- Downloads and/or reads the CSV dataset (supports local paths, direct CSV HTTP links, and Kaggle dataset URLs)
- Performs basic feature engineering (Title extraction, FamilySize)
- Builds a preprocessing + RandomForest pipeline with numeric scaling and one-hot encoding of categoricals
- Runs GridSearchCV to find best hyperparameters
- Evaluates on a hold-out test set and prints metrics (accuracy, classification report, ROC AUC)
- Saves the trained pipeline to the path provided by `--output` (default `model_pipeline.joblib`)

Outputs
- `model_pipeline.joblib` — serialized scikit-learn Pipeline containing preprocessing and trained classifier (created in the project root when you run the script). Load it with `joblib.load('model_pipeline.joblib')`.
- `output/metrics.txt` — (optional) summary file created by the project with key metrics after a run.

Plots and tests
- After running the script, plots are saved to `output/`:
  - `output/roc_curve.png`
  - `output/feature_importances.png`

## Plots

The training run saves plots to `output/`. Below are the generated plots from the most recent run.

### ROC curve

![ROC curve](output/roc_curve.png)

### Feature importances

![Feature importances](output/feature_importances.png)

- Unit tests are provided under the `tests/` folder. To run them (PowerShell):

  .\venv\Scripts\Activate.ps1; pip install pytest; pytest -q

These tests exercise the feature preparation function, pipeline training on a tiny synthetic dataset, and model save/load.

Quick example to load and predict with the saved pipeline:

```python
import joblib
pipe = joblib.load('model_pipeline.joblib')
# X_new must be a DataFrame with the same feature columns used during training
preds = pipe.predict(X_new)
probs = pipe.predict_proba(X_new)[:, 1]
```

Troubleshooting
- If Kaggle download fails with authentication errors, verify `%USERPROFILE%\.kaggle\kaggle.json` contents or set env vars as shown above and test with `kaggle datasets list -s titanic`.
- If the dataset contains multiple CSV files the script will load the first CSV found. To control this, download/unzip manually and pass the specific CSV path to `--data-path`.

License
- This repository is intended for educational/demonstration use. Check Kaggle dataset license before redistribution.
