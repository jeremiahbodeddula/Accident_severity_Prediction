import argparse
import json
from pathlib import Path

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor


def get_models(random_state: int) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
    }


def get_param_grids() -> dict:
    return {
        "logistic_regression": {
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__solver": ["lbfgs"],
        },
        "random_forest": {
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_split": [2, 8],
        },
        "gradient_boosting": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [3, 5],
        },
    }


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray, class_names: list) -> dict:
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "classification_report": report,
    }
    return metrics


def add_preaccident_features(X: pd.DataFrame) -> pd.DataFrame:
    X_out = X.copy()

    if "Speed_limit" in X_out.columns:
        speed = pd.to_numeric(X_out["Speed_limit"], errors="coerce")
        X_out["Speed_zone"] = pd.cut(
            speed,
            bins=[-np.inf, 30, 50, np.inf],
            labels=["low", "medium", "high"],
        )

    if "Junction_Detail" in X_out.columns:
        junction = X_out["Junction_Detail"].astype(str).str.lower()
        X_out["Is_At_Junction"] = np.where(
            junction.str.contains("not at junction"),
            "no",
            "yes",
        )

    if "Time" in X_out.columns:
        dt = pd.to_datetime(X_out["Time"], format="%H:%M", errors="coerce")
        hour = dt.dt.hour
        X_out["Hour_Bin"] = pd.cut(
            hour,
            bins=[-1, 5, 11, 17, 21, 24],
            labels=["night", "morning", "afternoon", "evening", "late_night"],
        )

    return X_out


def get_threshold_predictions(model, X_test, fatal_idx, fatal_threshold):
    y_pred = model.predict(X_test)
    forced_fatal_rate = 0.0

    if fatal_idx is not None and fatal_threshold is not None and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        force_fatal = proba[:, fatal_idx] >= fatal_threshold
        y_pred = y_pred.copy()
        y_pred[force_fatal] = fatal_idx
        forced_fatal_rate = float(np.mean(force_fatal))

    return y_pred, forced_fatal_rate


def evaluate_model_with_threshold(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list,
    fatal_idx,
    fatal_threshold,
) -> dict:
    y_pred, forced_fatal_rate = get_threshold_predictions(
        model,
        X_test,
        fatal_idx,
        fatal_threshold,
    )
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "classification_report": report,
        "forced_fatal_rate": forced_fatal_rate,
    }
    return metrics


def run_threshold_sweep(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list,
    fatal_idx,
    thresholds: list,
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        y_pred, forced_rate = get_threshold_predictions(
            model,
            X_test,
            fatal_idx,
            threshold,
        )
        report = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        rows.append(
            {
                "threshold": float(threshold),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "fatal_precision": float(report.get("Fatal", {}).get("precision", 0.0)),
                "fatal_recall": float(report.get("Fatal", {}).get("recall", 0.0)),
                "fatal_f1": float(report.get("Fatal", {}).get("f1-score", 0.0)),
                "forced_fatal_rate": float(forced_rate),
            }
        )
    return pd.DataFrame(rows)


def save_class_distribution_plot(series: pd.Series, output_path: Path) -> None:
    counts = series.value_counts()
    ax = counts.plot(kind="bar", figsize=(8, 4), color=[
                     "#b22222", "#ff8c00", "#4682b4"])
    ax.set_title("Class Distribution")
    ax.set_xlabel("Accident Severity")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_feature_importance_artifacts(model: Pipeline, output_dir: Path) -> dict:
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return {"available": False}

    preprocessor = model.named_steps["preprocessor"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(
            len(classifier.feature_importances_))]

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    csv_path = output_dir / "feature_importance.csv"
    png_path = output_dir / "feature_importance_top20.png"

    importance.to_csv(csv_path, index=False)

    top20 = importance.head(20).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top20["feature"], top20["importance"], color="#2f6f9f")
    plt.title("Top 20 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(png_path, dpi=180)
    plt.close()

    return {
        "available": True,
        "csv": str(csv_path),
        "plot": str(png_path),
        "top_10": importance.head(10).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a traffic accident severity prediction model.")
    parser.add_argument("--data", required=True,
                        help="Path to input CSV dataset.")
    parser.add_argument("--target", required=True,
                        help="Target column name for severity label.")
    parser.add_argument("--outdir", default="artifacts",
                        help="Output directory for trained model and reports.")
    parser.add_argument("--test-size", type=float,
                        default=0.2, help="Test set ratio.")
    parser.add_argument("--random-state", type=int,
                        default=42, help="Random seed.")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning via GridSearchCV for each candidate model.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=3,
        help="Number of stratified CV folds for hyperparameter tuning (used with --tune).",
    )
    parser.add_argument(
        "--no-cv-report",
        action="store_true",
        help="Skip cross-validated macro F1 reporting for each model.",
    )
    parser.add_argument(
        "--smote",
        action="store_true",
        help="Apply SMOTE oversampling on the training folds.",
    )
    parser.add_argument(
        "--fatal-threshold",
        type=float,
        default=None,
        help="If set, classify as Fatal when P(Fatal) >= threshold.",
    )
    parser.add_argument(
        "--drop-leaky-features",
        "--drop-leaky",
        dest="drop_leaky_features",
        action="store_true",
        help="Drop likely post-accident leakage columns such as Number_of_Casualties.",
    )
    parser.add_argument(
        "--drop-near-empty-threshold",
        type=float,
        default=0.99,
        help="Drop columns with missing ratio strictly above this threshold.",
    )
    parser.add_argument(
        "--threshold-sweep",
        action="store_true",
        help="Run threshold sweep diagnostics for Fatal probability.",
    )
    parser.add_argument(
        "--threshold-grid",
        default="0.10,0.15,0.20,0.25,0.30,0.35",
        help="Comma-separated thresholds for Fatal sweep, used with --threshold-sweep.",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if args.target not in df.columns:
        raise ValueError(
            f"Target column '{args.target}' not found in dataset columns: {list(df.columns)}")

    df = df.dropna(subset=[args.target]).copy()

    X = df.drop(columns=[args.target])
    X = add_preaccident_features(X)

    suspected_leaky_columns = [
        c for c in ["Number_of_Casualties", "Number_of_Vehicles"] if c in X.columns
    ]
    if args.drop_leaky_features and suspected_leaky_columns:
        X = X.drop(columns=suspected_leaky_columns)

    near_empty_columns = [
        c for c in X.columns if float(X[c].isna().mean()) > args.drop_near_empty_threshold
    ]
    if near_empty_columns:
        print(
            f"Dropping {len(near_empty_columns)} near-empty columns: {near_empty_columns}"
        )
        X = X.drop(columns=near_empty_columns)

    y_raw = df[args.target].astype(str)
    class_counts = y_raw.value_counts()
    class_percent = (y_raw.value_counts(normalize=True) * 100).round(3)
    missing_percent = (X.isna().mean() * 100).round(3)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()
    fatal_idx = class_names.index("Fatal") if "Fatal" in class_names else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    models = get_models(args.random_state)
    param_grids = get_param_grids()

    best_name = None
    best_model = None
    best_metrics = None
    best_score = -1.0
    model_comparison = []
    tuning_details = {}
    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )

    for model_name, clf in models.items():
        if args.smote:
            pipeline = ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("smote", SMOTE(random_state=args.random_state)),
                    ("classifier", clf),
                ]
            )
        else:
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", clf),
                ]
            )

        trained_model = pipeline
        best_params = None

        cv_mean_f1 = None
        if not args.no_cv_report:
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
            )
            cv_mean_f1 = float(np.mean(cv_scores))

        if args.tune:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grids[model_name],
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            trained_model = search.best_estimator_
            best_params = search.best_params_
            tuning_details[model_name] = {
                "best_cv_f1_macro": float(search.best_score_),
                "best_params": {k: str(v) for k, v in best_params.items()},
            }
        else:
            trained_model.fit(X_train, y_train)

        if args.fatal_threshold is None:
            metrics = evaluate_model(
                trained_model, X_test, y_test, class_names)
            metrics["forced_fatal_rate"] = 0.0
        else:
            metrics = evaluate_model_with_threshold(
                trained_model,
                X_test,
                y_test,
                class_names,
                fatal_idx,
                args.fatal_threshold,
            )

        selection_score = float(
            f1_score(y_test, trained_model.predict(X_test), average="macro")
        )

        model_comparison.append(
            {
                "model": model_name,
                "cv_mean_f1_macro": cv_mean_f1,
                "selection_f1_macro": selection_score,
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "best_params": best_params,
                "classification_report": metrics["classification_report"],
                "forced_fatal_rate": metrics["forced_fatal_rate"],
            }
        )

        if selection_score > best_score:
            best_score = selection_score
            best_name = model_name
            best_model = trained_model
            best_metrics = metrics

    assert best_model is not None
    assert best_metrics is not None
    assert best_name is not None

    y_pred_best = best_model.predict(X_test)
    if args.fatal_threshold is not None:
        y_pred_best, _ = get_threshold_predictions(
            best_model,
            X_test,
            fatal_idx,
            args.fatal_threshold,
        )
    cm = confusion_matrix(y_test, y_pred_best)

    package = {
        "model": best_model,
        "label_encoder": label_encoder,
        "feature_columns": X.columns.tolist(),
        "target_column": args.target,
        "best_model_name": best_name,
        "tuning_enabled": args.tune,
        "smote_enabled": args.smote,
        "fatal_threshold": args.fatal_threshold,
    }

    model_path = outdir / "model.joblib"
    metrics_path = outdir / "metrics.json"
    cm_path = outdir / "confusion_matrix.csv"
    class_dist_path = outdir / "class_distribution.csv"
    class_dist_plot_path = outdir / "class_distribution.png"
    threshold_sweep_path = outdir / "threshold_sweep.csv"

    joblib.dump(package, model_path)

    class_dist_df = pd.DataFrame(
        {
            "class": class_counts.index,
            "count": class_counts.values,
            "percent": [float(class_percent[c]) for c in class_counts.index],
        }
    )
    class_dist_df.to_csv(class_dist_path, index=False)
    save_class_distribution_plot(y_raw, class_dist_plot_path)

    feature_importance_artifacts = save_feature_importance_artifacts(
        best_model, outdir)

    transformed_feature_count = None
    try:
        transformed_feature_count = int(
            len(best_model.named_steps["preprocessor"].get_feature_names_out())
        )
    except Exception:
        transformed_feature_count = None

    threshold_sweep_records = None
    if args.threshold_sweep and fatal_idx is not None and hasattr(best_model, "predict_proba"):
        thresholds = [
            float(x.strip())
            for x in args.threshold_grid.split(",")
            if x.strip()
        ]
        sweep_df = run_threshold_sweep(
            best_model,
            X_test,
            y_test,
            class_names,
            fatal_idx,
            thresholds,
        )
        sweep_df.to_csv(threshold_sweep_path, index=False)
        threshold_sweep_records = sweep_df.to_dict(orient="records")
        for rec in threshold_sweep_records:
            print(
                "t={threshold:.2f} macro_f1={macro_f1:.4f} fatal_recall={fatal_recall:.4f} "
                "fatal_f1={fatal_f1:.4f} forced_rate={forced_fatal_rate:.4f}".format(
                    **rec)
            )

    metrics_payload = {
        "best_model": best_name,
        "metrics": best_metrics,
        "model_comparison": model_comparison,
        "tuning": {
            "enabled": args.tune,
            "cv_folds": args.cv_folds if args.tune else None,
            "details": tuning_details,
        },
        "sampling": {
            "smote_enabled": args.smote,
        },
        "thresholding": {
            "fatal_threshold": args.fatal_threshold,
        },
        "leakage": {
            "suspected_post_accident_features_present": suspected_leaky_columns,
            "drop_leaky_features": args.drop_leaky_features,
        },
        "dropped_columns": {
            "near_empty_threshold": args.drop_near_empty_threshold,
            "near_empty_columns": near_empty_columns,
        },
        "classes": class_names,
        "class_distribution": {
            "counts": {k: int(v) for k, v in class_counts.to_dict().items()},
            "percents": {k: float(v) for k, v in class_percent.to_dict().items()},
            "csv": str(class_dist_path),
            "plot": str(class_dist_plot_path),
        },
        "missing_percentages": {k: float(v) for k, v in missing_percent.to_dict().items()},
        "test_size": args.test_size,
        "random_state": args.random_state,
        "n_rows": int(df.shape[0]),
        "n_features": int(X.shape[1]),
        "n_features_after_encoding": transformed_feature_count,
        "feature_importance": feature_importance_artifacts,
        "threshold_sweep": {
            "enabled": args.threshold_sweep,
            "grid": args.threshold_grid if args.threshold_sweep else None,
            "csv": str(threshold_sweep_path) if args.threshold_sweep else None,
            "results": threshold_sweep_records,
        },
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(cm_path)

    print("Training complete.")
    print(f"Best model: {best_name}")
    print(f"F1 macro: {best_metrics['f1_macro']:.4f}")
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {cm_path}")
    print(f"Class distribution saved to: {class_dist_path}")
    print(f"Model selection used threshold-free macro F1.")
    if args.smote:
        print("SMOTE oversampling was enabled.")
    if args.fatal_threshold is not None:
        print(f"Fatal threshold override enabled: {args.fatal_threshold}")
    if args.threshold_sweep and threshold_sweep_records is not None:
        print(f"Threshold sweep saved to: {threshold_sweep_path}")
    if feature_importance_artifacts.get("available"):
        print(
            f"Feature importance saved to: {feature_importance_artifacts['csv']}")
        print(
            f"Feature importance plot saved to: {feature_importance_artifacts['plot']}")


if __name__ == "__main__":
    main()