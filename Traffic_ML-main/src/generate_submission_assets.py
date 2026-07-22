import json
from pathlib import Path
from datetime import datetime

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from pptx import Presentation
from pptx.util import Inches


def apply_body_style(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.5
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)


def add_heading(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5


def add_body(doc, text):
    p = doc.add_paragraph(text)
    apply_body_style(p)


def add_caption(doc, label: str, number: int, title: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(9)
    run = p.add_run(f"{label} {number}. {title}")
    run.italic = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def add_table_text_style(cell):
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.line_spacing = 1.5
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)


def add_table_of_contents(doc):
    add_heading(doc, "Table of Contents")

    toc_rows = [
        "Abstract",
        "1. Introduction",
        "1.1 Background of the Problem",
        "1.2 Objective of the Project",
        "2. Dataset Description",
        "2.1 Dataset Source",
        "2.2 Features and Attributes",
        "2.3 Data Preprocessing",
        "2.4 Class Distribution",
        "3. Methodology",
        "3.1 Machine Learning Algorithm Used",
        "3.2 Model Training Process",
        "3.3 Model Comparison Table",
        "4. Implementation",
        "4.1 Tools and Software Used",
        "4.2 Implementation Steps",
        "5. Results and Discussion",
        "5.1 Model Performance",
        "5.2 Result Analysis",
        "5.3 Per-Class Results for All Models",
        "5.4 Feature Importance",
        "5.5 Publication-Quality Visual Analysis",
        "6. Code Snippets",
        "7. Conclusion",
        "8. References",
    ]

    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Title"
    table.rows[0].cells[1].text = "Page No."
    add_table_text_style(table.rows[0].cells[0])
    add_table_text_style(table.rows[0].cells[1])

    for title in toc_rows:
        cells = table.add_row().cells
        cells[0].text = title
        cells[1].text = "____"
        add_table_text_style(cells[0])
        add_table_text_style(cells[1])

    add_body(
        doc,
        "Note: Fill page numbers after final pagination in Word.",
    )


def add_model_summary_table(doc, model_rows):
    table = doc.add_table(rows=1, cols=4)
    headers = ["Model", "CV Mean F1", "Test Accuracy", "Test Macro F1"]
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
        add_table_text_style(table.rows[0].cells[idx])

    for row in model_rows:
        cells = table.add_row().cells
        cells[0].text = str(row.get("model", "N/A"))
        cv_value = row.get("cv_mean_f1_macro")
        cells[1].text = "N/A" if cv_value is None else f"{cv_value:.4f}"
        cells[2].text = f"{row.get('accuracy', 0.0):.4f}"
        cells[3].text = f"{row.get('f1_macro', 0.0):.4f}"
        for c in cells:
            add_table_text_style(c)


def add_class_distribution_table(doc, class_dist):
    counts = class_dist.get("counts", {})
    percents = class_dist.get("percents", {})
    table = doc.add_table(rows=1, cols=3)
    headers = ["Class", "Count", "Percent"]
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
        add_table_text_style(table.rows[0].cells[idx])

    for cls_name, count in counts.items():
        cells = table.add_row().cells
        cells[0].text = str(cls_name)
        cells[1].text = str(count)
        cells[2].text = f"{float(percents.get(cls_name, 0.0)):.3f}%"
        for c in cells:
            add_table_text_style(c)


def add_per_class_table(doc, report_dict):
    target_classes = [k for k in report_dict.keys() if k not in {
        "accuracy", "macro avg", "weighted avg"}]
    table = doc.add_table(rows=1, cols=5)
    headers = ["Class", "Precision", "Recall", "F1", "Support"]
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
        add_table_text_style(table.rows[0].cells[idx])

    for cls_name in target_classes:
        vals = report_dict[cls_name]
        cells = table.add_row().cells
        cells[0].text = cls_name
        cells[1].text = f"{float(vals.get('precision', 0.0)):.4f}"
        cells[2].text = f"{float(vals.get('recall', 0.0)):.4f}"
        cells[3].text = f"{float(vals.get('f1-score', 0.0)):.4f}"
        cells[4].text = str(int(vals.get("support", 0)))
        for c in cells:
            add_table_text_style(c)


def safe_output_path(preferred_path: Path) -> Path:
    try:
        with preferred_path.open("ab"):
            pass
        return preferred_path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return preferred_path.with_name(f"{preferred_path.stem}_{stamp}{preferred_path.suffix}")


def clean_feature_name(name: str) -> str:
    cleaned = str(name)
    if cleaned.startswith("num__"):
        return cleaned.replace("num__", "", 1)
    if cleaned.startswith("cat__"):
        return cleaned.replace("cat__", "", 1)
    return cleaned


def create_report(metrics, outdir):
    doc = Document()
    figure_counter = 0
    table_counter = 0

    def add_figure(path_str: str, title: str, width_pt: int = 420):
        nonlocal figure_counter
        path = Path(path_str)
        if path.exists():
            doc.add_picture(str(path), width=Pt(width_pt))
            figure_counter += 1
            add_caption(doc, "Fig.", figure_counter, title)

    def add_table_caption(title: str):
        nonlocal table_counter
        table_counter += 1
        add_caption(doc, "Table", table_counter, title)

    model_rows = {row.get("model"): row for row in metrics.get(
        "model_comparison", [])}
    lr = model_rows.get("logistic_regression", {})
    rf = model_rows.get("random_forest", {})
    gb = model_rows.get("gradient_boosting", {})

    lr_report = lr.get("classification_report", {})
    rf_report = rf.get("classification_report", {})
    gb_report = gb.get("classification_report", {})

    lr_fatal_recall = float(lr_report.get("Fatal", {}).get("recall", 0.0))
    rf_fatal_recall = float(rf_report.get("Fatal", {}).get("recall", 0.0))
    rf_fatal_f1 = float(rf_report.get("Fatal", {}).get("f1-score", 0.0))
    rf_serious_f1 = float(rf_report.get("Serious", {}).get("f1-score", 0.0))
    gb_fatal_recall = float(gb_report.get("Fatal", {}).get("recall", 0.0))
    gb_fatal_f1 = float(gb_report.get("Fatal", {}).get("f1-score", 0.0))
    gb_serious_f1 = float(gb_report.get("Serious", {}).get("f1-score", 0.0))
    gb_slight_recall = float(gb_report.get("Slight", {}).get("recall", 0.0))
    fatal_support = int(rf_report.get("Fatal", {}).get("support", 0))
    smote_enabled = bool(metrics.get(
        "sampling", {}).get("smote_enabled", False))
    drop_leaky = bool(metrics.get("leakage", {}).get(
        "drop_leaky_features", False))

    add_heading(
        doc, "Traffic Accident Severity Prediction Using Machine Learning")
    add_table_of_contents(doc)

    add_heading(doc, "Abstract")
    add_body(
        doc,
        "This project implements an end-to-end machine learning pipeline to predict road accident severity using tabular traffic data. "
        "The system was successfully executed from data preparation to inference, but minority-class detection remains a major challenge. "
        f"In the current experiment, the best model was {metrics['best_model']} with accuracy {metrics['metrics']['accuracy']:.4f} "
        f"and macro F1 {metrics['metrics']['f1_macro']:.4f}, indicating that class imbalance still limits performance for Fatal and Serious cases.",
    )

    add_heading(doc, "1. Introduction")
    add_heading(doc, "1.1 Background of the Problem")
    add_body(
        doc,
        "Road accidents cause significant social and economic losses. Severity prediction helps emergency response planning, "
        "resource allocation, and preventive road safety interventions. Since accident outcomes are influenced by many factors "
        "such as weather, road condition, and traffic characteristics, machine learning methods are suitable for discovering "
        "hidden patterns in historical data.",
    )

    add_heading(doc, "1.2 Objective of the Project")
    add_body(
        doc,
        "The objective is to build an end-to-end predictive system for accident severity using historical records, compare multiple "
        "classification models, and deploy a reusable prediction pipeline for new accident data.",
    )

    add_heading(doc, "2. Dataset Description")
    add_heading(doc, "2.1 Dataset Source")
    add_body(
        doc,
        "The project uses two CSV files: Accident_Information.csv and Vehicle_Information.csv. These are merged using Accident_Index "
        "to create accident-level training records.",
    )

    add_heading(doc, "2.2 Features and Attributes")
    add_body(
        doc,
        "Target variable: Accident_Severity. Selected features include Number_of_Vehicles, Number_of_Casualties, Speed_limit, "
        "Weather_Conditions, Light_Conditions, Road_Surface_Conditions, Road_Type, Urban_or_Rural_Area, Junction_Detail, "
        "Age_of_Vehicle, Engine_Capacity_.CC., Male_Driver_Count, and Age_Band_of_Driver.",
    )

    add_heading(doc, "2.3 Data Preprocessing")
    add_body(
        doc,
        "Vehicle-level features are aggregated by Accident_Index and merged with accident-level records. Numeric missing values are "
        "imputed using median strategy and categorical missing values are imputed using most frequent strategy. Categorical columns "
        "are one-hot encoded and numeric columns are standardized.",
    )
    add_body(
        doc,
        f"Post-merge records used: {metrics.get('n_rows', 'N/A')}. Raw feature count: {metrics.get('n_features', 'N/A')}. "
        f"Feature count after encoding: {metrics.get('n_features_after_encoding', 'N/A')}.",
    )

    add_heading(doc, "2.4 Class Distribution")
    add_table_caption("Class distribution by severity label")
    add_class_distribution_table(doc, metrics.get("class_distribution", {}))

    class_plot = metrics.get("class_distribution", {}).get("plot")
    if class_plot:
        add_figure(class_plot, "Class distribution of accident severity", 400)

    add_heading(doc, "3. Methodology")
    add_heading(doc, "3.1 Machine Learning Algorithm Used")
    add_body(
        doc,
        "Three models were trained and compared: Logistic Regression, Random Forest, and Gradient Boosting Classifier. "
        "Class weighting was applied where supported to reduce imbalance impact.",
    )
    if smote_enabled:
        add_body(
            doc,
            "SMOTE-based oversampling was applied in this experiment to increase minority-class representation during model fitting.",
        )
    else:
        add_body(
            doc,
            "SMOTE-based oversampling was considered for imbalance mitigation but was not applied in this run; this remains a priority next-step experiment.",
        )

    add_heading(doc, "3.2 Model Training Process")
    add_body(
        doc,
        "Data was split into training and test sets using stratified split (80:20). Each model was trained in a shared preprocessing "
        "pipeline. Performance was evaluated using accuracy, macro F1 score, and class-wise precision/recall/F1. The best model was "
        "selected using macro F1 score.",
    )
    add_body(
        doc,
        "The --tune flag runs GridSearchCV with StratifiedKFold cross-validation and uses macro F1 as the selection metric. "
        "When tuning is disabled, fixed baseline hyperparameters are used.",
    )

    add_heading(doc, "3.3 Model Comparison Table")
    add_table_caption(
        "Model comparison using CV mean F1, test accuracy, and test macro F1")
    add_model_summary_table(doc, metrics.get("model_comparison", []))

    add_heading(doc, "4. Implementation")
    add_heading(doc, "4.1 Tools and Software Used")
    add_body(
        doc,
        "Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, and Seaborn were used. Development was done in Visual Studio Code.",
    )

    add_heading(doc, "4.2 Implementation Steps")
    add_body(
        doc,
        "Step 1 (Data integration): Raw accident-level and vehicle-level CSV files are loaded, vehicle records are aggregated by Accident_Index, "
        "and a single accident-level modeling table is generated.",
    )
    add_body(
        doc,
        "Step 2 (Preprocessing pipeline): Numeric and categorical columns are separated, missing values are imputed, categorical features are one-hot encoded, "
        "and numeric features are standardized inside a reproducible pipeline.",
    )
    add_body(
        doc,
        "Step 3 (Model development and selection): Logistic Regression, Random Forest, and Gradient Boosting models are trained on a stratified split; "
        "optional GridSearchCV tuning is available, and models are compared using macro F1, per-class metrics, and cross-validated F1.",
    )
    add_body(
        doc,
        "Step 4 (Artifact generation and inference): The best model, confusion matrix, class-distribution outputs, feature-importance files, and metrics JSON are saved; "
        "the prediction script then scores unseen accident records and exports class probabilities.",
    )

    add_heading(doc, "5. Results and Discussion")
    add_heading(doc, "5.1 Model Performance")
    add_body(
        doc,
        f"Best model: {metrics['best_model']}. Accuracy: {metrics['metrics']['accuracy']:.4f}. "
        f"Macro F1 score: {metrics['metrics']['f1_macro']:.4f}.",
    )

    add_heading(doc, "5.2 Result Analysis")
    add_body(
        doc,
        f"Random Forest provides the best macro F1 ({metrics['metrics']['f1_macro']:.4f}), but minority-class performance remains weak: "
        f"Serious F1 = {rf_serious_f1:.4f} and Fatal F1 = {rf_fatal_f1:.4f}. Fatal recall is only {rf_fatal_recall:.4f}, which means "
        f"approximately {int(round(rf_fatal_recall * fatal_support))} of {fatal_support} fatal cases are identified while most fatal incidents are missed. "
        "This performance is not production-safe for high-stakes decision support without substantial improvement.",
    )
    add_body(
        doc,
        f"A key finding is the trade-off across models: Logistic Regression achieves much higher Fatal recall ({lr_fatal_recall:.4f}) than Random Forest "
        f"({rf_fatal_recall:.4f}), despite lower overall accuracy. In contrast, Gradient Boosting reports high accuracy ({float(gb.get('accuracy', 0.0)):.4f}) "
        f"but collapses toward the majority class, with Fatal recall {gb_fatal_recall:.4f}, Fatal F1 {gb_fatal_f1:.4f}, Serious F1 {gb_serious_f1:.4f}, "
        f"and Slight recall {gb_slight_recall:.4f}. This indicates the decision boundary is strongly biased toward Slight outcomes.",
    )

    add_heading(doc, "5.3 Per-Class Results for All Models")
    gb_acc = float(gb.get("accuracy", 0.0))
    if gb_fatal_recall < 0.05:
        add_body(
            doc,
            f"Important warning: Gradient Boosting's accuracy ({gb_acc:.4f}) is misleading in this imbalanced setting. "
            "The model collapses toward the majority class, yielding near-zero recall for Fatal and weak minority detection.",
        )
    else:
        add_body(
            doc,
            f"Gradient Boosting does not collapse to zero Fatal recall in this run (Fatal recall {gb_fatal_recall:.4f}), but its overall accuracy ({gb_acc:.4f}) and "
            f"macro F1 ({float(gb.get('f1_macro', 0.0)):.4f}) remain weak under the current SMOTE plus threshold setting, indicating unstable class tradeoffs.",
        )
    for row in metrics.get("model_comparison", []):
        add_heading(doc, f"Model: {row.get('model', 'N/A')}")
        report_dict = row.get("classification_report")
        if report_dict:
            add_table_caption(
                f"Per-class precision, recall, F1, and support for {row.get('model', 'model')}"
            )
            add_per_class_table(doc, report_dict)
        else:
            add_body(doc, "Per-class report is unavailable for this model run.")

    add_heading(doc, "5.4 Feature Importance")
    feature_importance = metrics.get("feature_importance", {})
    if feature_importance.get("available"):
        top10 = feature_importance.get("top_10", [])

        def importance_for(name_fragment):
            for rec in top10:
                if name_fragment in str(rec.get("feature", "")):
                    return float(rec.get("importance", 0.0))
            return 0.0

        i_num_veh = importance_for("Number_of_Vehicles")
        i_num_cas = importance_for("Number_of_Casualties")
        i_speed = importance_for("Speed_limit")
        i_weather = importance_for("Weather_Conditions")
        i_surface = importance_for("Road_Surface_Conditions")

        add_body(
            doc,
            "Feature importance was extracted from the best Random Forest model. The top ranked features provide interpretable evidence "
            "of severity drivers in this dataset.",
        )
        if drop_leaky:
            top_clean = [clean_feature_name(
                rec.get("feature", "")) for rec in top10]
            top_val = [float(rec.get("importance", 0.0)) for rec in top10]
            lead_1 = top_clean[0] if top_clean else "Speed_limit"
            lead_2 = top_clean[1] if len(top_clean) > 1 else "Light_Conditions"
            lead_3 = top_clean[2] if len(
                top_clean) > 2 else "Weather_Conditions"
            v1 = top_val[0] if top_val else 0.0
            v2 = top_val[1] if len(top_val) > 1 else 0.0
            v3 = top_val[2] if len(top_val) > 2 else 0.0
            add_body(
                doc,
                "Number_of_Casualties and Number_of_Vehicles were excluded from this run as suspected post-accident leakage features.",
            )
            add_body(
                doc,
                f"With those removed, {lead_1} ({v1:.4f}) emerges as the dominant predictor, followed by {lead_2} ({v2:.4f}) and {lead_3} ({v3:.4f}), "
                "indicating that road and environmental context carries the strongest genuine pre-accident signal.",
            )
        else:
            add_body(
                doc,
                f"Number_of_Vehicles ({i_num_veh:.4f}) and Number_of_Casualties ({i_num_cas:.4f}) are the strongest drivers, which is consistent with "
                "their role as direct proxies for collision scale and impact intensity.",
            )
            add_body(
                doc,
                f"Speed_limit ({i_speed:.4f}) is the strongest single road-context predictor in the top features, while Weather_Conditions "
                f"({i_weather:.4f}) and Road_Surface_Conditions ({i_surface:.4f}) contribute smaller but meaningful effects.",
            )

        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Feature"
        table.rows[0].cells[1].text = "Importance"
        add_table_text_style(table.rows[0].cells[0])
        add_table_text_style(table.rows[0].cells[1])
        for rec in top10:
            cells = table.add_row().cells
            cells[0].text = clean_feature_name(rec.get("feature", ""))
            cells[1].text = f"{float(rec.get('importance', 0.0)):.6f}"
            add_table_text_style(cells[0])
            add_table_text_style(cells[1])
        add_table_caption(
            "Top 10 feature importances from the best Random Forest model")

        feature_plot = feature_importance.get("plot")
        if feature_plot:
            add_figure(
                feature_plot, "Top feature importances for the best model", 420)
    else:
        add_body(doc, "Feature importance is not available for this best model type.")

    figures_dir = outdir / "figures"
    fig_model_comparison = figures_dir / "fig_03_model_comparison.png"
    fig_threshold_tradeoff = figures_dir / "fig_05_threshold_tradeoff.png"
    if fig_model_comparison.exists() or fig_threshold_tradeoff.exists():
        add_heading(doc, "5.5 Publication-Quality Visual Analysis")
        if fig_model_comparison.exists():
            add_figure(
                str(fig_model_comparison),
                "Comparative model performance across overall and Fatal-specific metrics",
                430,
            )
        if fig_threshold_tradeoff.exists():
            add_figure(
                str(fig_threshold_tradeoff),
                "Fatal threshold tradeoff between macro F1, Fatal recall, and forced Fatal rate",
                430,
            )

    add_heading(doc, "6. Code Snippets")
    add_body(
        doc,
        "Data preparation command: python src/prepare_data.py --accidents artifacts/Accident_Information.csv --vehicles "
        "artifacts/Vehicle_Information.csv --output data/accidents.csv",
    )
    add_body(
        doc,
        "Training command: python src/train.py --data data/accidents.csv --target Accident_Severity --outdir artifacts --tune --cv-folds 3",
    )
    add_body(
        doc,
        "Prediction command: python src/predict.py --model artifacts/model.joblib --input data/new_accidents.csv --output artifacts/predictions.csv",
    )

    add_heading(doc, "7. Conclusion")
    next_step_line = (
        "The next mandatory steps are threshold optimization using the sweep diagnostics, maintaining leakage-safe feature sets, "
        "and evaluating stronger gradient-boosted tree baselines such as XGBoost/LightGBM with cost-sensitive objectives."
    )
    if not smote_enabled:
        next_step_line = (
            "The next mandatory steps are enabling imbalance-focused training (SMOTE/class-balanced resampling), threshold optimization, "
            "maintaining leakage-safe feature sets, and evaluating stronger gradient-boosted tree baselines such as XGBoost/LightGBM."
        )

    add_body(
        doc,
        f"The pipeline is operational end-to-end, but the current models are not adequate for reliable fatal-case detection. "
        f"Random Forest remains the best balanced option in this run, but Fatal F1 is still only {rf_fatal_f1:.4f}. "
        f"Logistic Regression shows a high-recall, low-precision trade-off (Fatal recall {lr_fatal_recall:.4f}) and Gradient Boosting shows unstable class tradeoffs. "
        f"{next_step_line}",
    )

    add_heading(doc, "8. References")
    add_body(doc, "Scikit-learn Documentation: https://scikit-learn.org/stable/")
    add_body(doc, "Pandas Documentation: https://pandas.pydata.org/docs/")
    add_body(
        doc,
        "Department for Transport (UK), Reported Road Casualties in Great Britain (STATS19): "
        "https://www.gov.uk/government/collections/road-accidents-and-safety-statistics",
    )

    report_path = safe_output_path(
        outdir / "Traffic_Accident_Case_Study_Report.docx")
    doc.save(report_path)
    return report_path


def create_ppt(metrics, outdir):
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])

    slide.shapes.title.text = "Traffic Accident Severity Prediction"

    body = slide.shapes.placeholders[1].text_frame
    body.clear()

    points = [
        "Problem: Predict severity class (Fatal, Serious, Slight)",
        "Dataset: Merged accident + vehicle records",
        "Models: Logistic Regression, Random Forest, Gradient Boosting",
        f"Best Model: {metrics['best_model']}",
        f"Accuracy: {metrics['metrics']['accuracy']:.4f}",
        f"Macro F1: {metrics['metrics']['f1_macro']:.4f}",
        "Per-class recall confirms minority-class underperformance",
        "Next step: SMOTE/threshold tuning + feature engineering",
    ]

    for i, point in enumerate(points):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = point
        p.level = 0

    left = Inches(0.6)
    top = Inches(6.8)
    width = Inches(12)
    height = Inches(0.5)
    footer = slide.shapes.add_textbox(left, top, width, height)
    footer.text_frame.text = "One-page summary for academic presentation"

    ppt_path = safe_output_path(
        outdir / "Traffic_Accident_One_Page_Summary.pptx")
    prs.save(ppt_path)
    return ppt_path


def create_viva_sheet(metrics, outdir):
    doc = Document()

    add_heading(doc, "Viva Q and A Sheet: Traffic Accident Severity Prediction")

    qa = [
        (
            "Q1. What is the objective of this project?",
            "To predict accident severity levels using machine learning based on structured accident and vehicle-related attributes.",
        ),
        (
            "Q2. Why is accident severity prediction important?",
            "It supports emergency planning, risk identification, and policy design for reducing road fatalities and serious injuries.",
        ),
        (
            "Q3. Which dataset did you use?",
            "Two CSV files were used: Accident_Information.csv and Vehicle_Information.csv, merged on Accident_Index.",
        ),
        (
            "Q4. Which algorithms were compared?",
            "Logistic Regression, Random Forest, and Gradient Boosting Classifier.",
        ),
        (
            "Q5. Which model performed best?",
            f"{metrics['best_model']} performed best for macro F1 in the current experiment.",
        ),
        (
            "Q6. What were the key performance values?",
            f"Accuracy was {metrics['metrics']['accuracy']:.4f} and macro F1 was {metrics['metrics']['f1_macro']:.4f}.",
        ),
        (
            "Q7. Why did you choose macro F1 as a key metric?",
            "The dataset is imbalanced, so macro F1 gives balanced importance to all classes including minority classes.",
        ),
        (
            "Q8. What preprocessing steps were applied?",
            "Missing value imputation, one-hot encoding for categorical features, standardization of numeric features, and label encoding for target labels.",
        ),
        (
            "Q9. What are the limitations of your current model?",
            "Minority classes, especially Fatal, are harder to predict due to class imbalance and limited discriminative features.",
        ),
        (
            "Q10. How can performance be improved further?",
            "Use class balancing techniques, expanded feature engineering, probability threshold tuning, and more extensive hyperparameter optimization.",
        ),
        (
            "Q11. What does the --tune flag do in your project?",
            "It runs GridSearchCV with StratifiedKFold cross-validation for each model and selects hyperparameters by macro F1 score.",
        ),
        (
            "Q12. Why is high accuracy not enough in this project?",
            "Because class imbalance can produce high accuracy while failing on minority classes; macro F1 and per-class recall reveal this issue.",
        ),
    ]

    for q, a in qa:
        add_heading(doc, q)
        add_body(doc, a)

    viva_path = safe_output_path(
        outdir / "Traffic_Accident_Viva_QA_Sheet.docx")
    doc.save(viva_path)
    return viva_path


def main():
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "artifacts" / "metrics.json"
    output_dir = root / "submission_assets"
    output_dir.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    report_path = create_report(metrics, output_dir)
    ppt_path = create_ppt(metrics, output_dir)
    viva_path = create_viva_sheet(metrics, output_dir)

    archive_dir = output_dir / "archive_reports"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for old_report in output_dir.glob("Traffic_Accident_Case_Study_Report*.docx"):
        if old_report.resolve() == report_path.resolve():
            continue
        target = archive_dir / old_report.name
        try:
            if target.exists():
                target.unlink()
            old_report.rename(target)
        except PermissionError:
            # Skip files currently open in Word or another process.
            pass

    print(f"Created: {report_path}")
    print(f"Created: {ppt_path}")
    print(f"Created: {viva_path}")
    print(f"Archived older reports in: {archive_dir}")


if __name__ == "__main__":
    main()
