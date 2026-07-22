import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    plt.rcParams["axes.titleweight"] = "bold"


def load_inputs(artifacts_dir: Path) -> dict:
    metrics = json.loads(
        (artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
    class_dist = pd.read_csv(artifacts_dir / "class_distribution.csv")
    confusion = pd.read_csv(
        artifacts_dir / "confusion_matrix.csv", index_col=0)
    feature_importance = pd.read_csv(artifacts_dir / "feature_importance.csv")

    threshold_sweep_path = artifacts_dir / "threshold_sweep.csv"
    threshold_sweep = None
    if threshold_sweep_path.exists():
        threshold_sweep = pd.read_csv(threshold_sweep_path)

    return {
        "metrics": metrics,
        "class_dist": class_dist,
        "confusion": confusion,
        "feature_importance": feature_importance,
        "threshold_sweep": threshold_sweep,
    }


def save_class_distribution(class_dist: pd.DataFrame, out_dir: Path) -> None:
    class_dist = class_dist.sort_values("count", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        class_dist["class"],
        class_dist["count"],
        color=["#1f4e79", "#2f7d95", "#89c2d9"],
        edgecolor="#0d1b2a",
        linewidth=1.2,
    )

    for bar, pct in zip(bars, class_dist["percent"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{pct:.2f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title("Class Distribution of Accident Severity", pad=14)
    ax.set_xlabel("Severity Class")
    ax.set_ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_01_class_distribution.png")
    plt.close()


def save_confusion_matrix(confusion: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        ax=axes[0],
        linewidths=0.5,
    )
    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    row_sums = confusion.sum(axis=1).replace(0, np.nan)
    confusion_norm = confusion.div(row_sums, axis=0)

    sns.heatmap(
        confusion_norm,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        cbar=True,
        ax=axes[1],
        linewidths=0.5,
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Confusion Matrix (Row-normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(out_dir / "fig_02_confusion_matrices.png")
    plt.close()


def save_model_comparison(metrics: dict, out_dir: Path) -> None:
    rows = []
    for row in metrics["model_comparison"]:
        report = row.get("classification_report", {})
        rows.append(
            {
                "model": row.get("model"),
                "accuracy": row.get("accuracy"),
                "macro_f1": row.get("f1_macro"),
                "fatal_precision": report.get("Fatal", {}).get("precision", 0.0),
                "fatal_recall": report.get("Fatal", {}).get("recall", 0.0),
                "fatal_f1": report.get("Fatal", {}).get("f1-score", 0.0),
                "forced_fatal_rate": row.get("forced_fatal_rate", 0.0),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("macro_f1", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    x = np.arange(len(df))
    width = 0.35
    axes[0].bar(x - width / 2, df["accuracy"], width=width,
                label="Accuracy", color="#386641")
    axes[0].bar(x + width / 2, df["macro_f1"], width=width,
                label="Macro F1", color="#6a994e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=15)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Overall Model Performance")
    axes[0].set_ylabel("Score")
    axes[0].legend()

    axes[1].bar(x - width, df["fatal_precision"], width=width,
                label="Fatal Precision", color="#c1121f")
    axes[1].bar(x, df["fatal_recall"], width=width,
                label="Fatal Recall", color="#e5383b")
    axes[1].bar(x + width, df["fatal_f1"], width=width,
                label="Fatal F1", color="#f28482")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["model"], rotation=15)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Minority-Class (Fatal) Performance")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "fig_03_model_comparison.png")
    plt.close()

    df.to_csv(out_dir / "table_model_comparison.csv", index=False)


def save_feature_importance(feature_importance: pd.DataFrame, out_dir: Path) -> None:
    top = feature_importance.head(15).copy()
    top["feature_clean"] = (
        top["feature"].str.replace("^num__", "", regex=True).str.replace(
            "^cat__", "", regex=True)
    )
    top = top.iloc[::-1]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(top["feature_clean"], top["importance"],
            color="#003049", edgecolor="black")
    ax.set_title("Top 15 Feature Importances (Random Forest)", pad=14)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_04_feature_importance.png")
    plt.close()


def save_threshold_tradeoff(threshold_sweep: pd.DataFrame | None, out_dir: Path) -> None:
    if threshold_sweep is None or threshold_sweep.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(threshold_sweep["threshold"], threshold_sweep["macro_f1"],
                 marker="o", label="Macro F1", color="#1d3557")
    axes[0].plot(threshold_sweep["threshold"], threshold_sweep["fatal_f1"],
                 marker="o", label="Fatal F1", color="#e63946")
    axes[0].plot(threshold_sweep["threshold"], threshold_sweep["fatal_recall"],
                 marker="o", label="Fatal Recall", color="#f4a261")
    axes[0].set_title("Threshold vs Performance")
    axes[0].set_xlabel("Fatal Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].plot(
        threshold_sweep["threshold"],
        threshold_sweep["forced_fatal_rate"],
        marker="o",
        color="#6d597a",
        linewidth=2,
    )
    axes[1].axhline(0.15, linestyle="--", color="#d00000",
                    linewidth=1.5, label="Target forced rate <= 0.15")
    axes[1].set_title("Threshold vs Forced Fatal Prediction Rate")
    axes[1].set_xlabel("Fatal Threshold")
    axes[1].set_ylabel("Forced Fatal Rate")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "fig_05_threshold_tradeoff.png")
    plt.close()


def save_summary_panel(metrics: dict, out_dir: Path) -> None:
    best = metrics["best_model"]
    acc = metrics["metrics"]["accuracy"]
    mf1 = metrics["metrics"]["f1_macro"]
    leakage = metrics.get("leakage", {})
    smote = metrics.get("sampling", {}).get("smote_enabled", False)
    threshold = metrics.get("thresholding", {}).get("fatal_threshold", None)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")

    lines = [
        "Traffic Accident Severity Prediction - Experiment Summary",
        f"Best Model: {best}",
        f"Accuracy: {acc:.4f}",
        f"Macro F1: {mf1:.4f}",
        f"SMOTE Enabled: {smote}",
        f"Fatal Threshold: {threshold}",
        f"Leakage Drop Enabled: {leakage.get('drop_leaky_features')}",
        f"Suspected Leakage Features: {', '.join(leakage.get('suspected_post_accident_features_present', []))}",
    ]

    y = 0.95
    for i, text in enumerate(lines):
        size = 18 if i == 0 else 14
        weight = "bold" if i == 0 else "normal"
        ax.text(0.02, y, text, fontsize=size, fontweight=weight, va="top")
        y -= 0.11

    plt.tight_layout()
    plt.savefig(out_dir / "fig_00_experiment_summary.png")
    plt.close()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    artifacts_dir = root / "artifacts"
    out_dir = root / "submission_assets" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_style()
    data = load_inputs(artifacts_dir)

    save_summary_panel(data["metrics"], out_dir)
    save_class_distribution(data["class_dist"], out_dir)
    save_confusion_matrix(data["confusion"], out_dir)
    save_model_comparison(data["metrics"], out_dir)
    save_feature_importance(data["feature_importance"], out_dir)
    save_threshold_tradeoff(data["threshold_sweep"], out_dir)

    print(f"Publication visuals generated in: {out_dir}")


if __name__ == "__main__":
    main()
