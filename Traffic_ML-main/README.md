# Traffic Accident Severity Prediction Using Machine Learning

This project provides an end-to-end starter pipeline to predict accident severity from tabular traffic accident data.

## Features
- CSV-based training pipeline
- Automatic preprocessing for numeric + categorical columns
- Baseline model comparison:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- Optional hyperparameter tuning with cross-validation
- Evaluation metrics and confusion matrix output
- Saved model for later inference
- EDA notebook for quick dataset profiling

## Project Structure
- `src/prepare_data.py`: merge and prepare raw accident + vehicle data
- `src/train.py`: train, evaluate, and save model
- `src/predict.py`: load model and run predictions
- `notebooks/eda.ipynb`: exploratory data analysis template
- `requirements.txt`: Python dependencies
- `data/accidents.csv`: prepared training dataset (created by prepare_data.py)
- `artifacts/`: trained models and evaluation reports

## 1) Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Prepare Data
If you have raw Accident_Information.csv and Vehicle_Information.csv files (e.g., UK STATS19 data), use the prepare script:

```powershell
python src/prepare_data.py --accidents artifacts/Accident_Information.csv --vehicles artifacts/Vehicle_Information.csv --output data/accidents.csv
```

This merges the two tables and creates a single training CSV.

Alternatively, prepare your own CSV with one row per accident and columns for:
- Target: severity label (e.g., "Slight", "Serious", "Fatal")
- Features: weather, road_condition, light_condition, speed_limit, vehicle_count, etc.

## 3) Train Model
```powershell
python src/train.py --data data/accidents.csv --target "Accident_Severity" --outdir artifacts
```

Optional arguments:
- `--test-size 0.2` — test set ratio (default 20%)
- `--random-state 42` — random seed
- `--tune` — enable hyperparameter tuning with GridSearchCV
- `--cv-folds 3` — number of CV folds when using `--tune`
- `--smote` — apply SMOTE oversampling on training folds
- `--fatal-threshold 0.15` — force Fatal prediction when P(Fatal) exceeds threshold
- `--drop-leaky-features` — drops post-accident leakage columns (recommended for realistic pre-accident modeling)

Example with tuning:
```powershell
python src/train.py --data data/accidents.csv --target "Accident_Severity" --outdir artifacts --tune --cv-folds 3
```

Example prioritizing Fatal recall:
```powershell
python src/train.py --data data/accidents.csv --target "Accident_Severity" --outdir artifacts --smote --fatal-threshold 0.15
```

Outputs:
- `artifacts/model.joblib`
- `artifacts/metrics.json`
- `artifacts/confusion_matrix.csv`

Tune-enabled example:
```powershell
python src/train.py --data data/accidents.csv --target severity --outdir artifacts --tune --cv-folds 3
```

## 4) Predict on New Data
```powershell
python src/predict.py --model artifacts/model.joblib --input data/new_accidents.csv --output artifacts/predictions.csv
```

The output file will include:
- `predicted_severity`
- `predicted_class_index`
- `probability_<class>` columns

## Notes
- The script handles missing values using median (numeric) and most frequent (categorical).
- String labels in the target are automatically encoded and decoded.
- `Number_of_Casualties` and `Number_of_Vehicles` can be leakage features depending on prediction timing; use `--drop-leaky-features` for stricter pre-accident scenarios.
- For best results, perform feature engineering specific to your dataset and location context.

## 5) Explore Data in Notebook
```powershell
jupyter notebook notebooks/eda.ipynb
```

Update `DATA_PATH` and `TARGET_COL` in the notebook to match your dataset.
