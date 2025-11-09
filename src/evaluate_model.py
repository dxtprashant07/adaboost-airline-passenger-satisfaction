# src/evaluate_model.py
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def evaluate_and_explain(pipeline, X_test, y_test, report_dir="reports/"):
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    logger = logging.getLogger(__name__)

    # --- Metrics ---
    report = classification_report(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    logger.info("\n" + report)
    logger.info(f"ROC AUC: {roc:.4f}")

    with open(f"{report_dir}/metrics.txt", "w") as f:
        f.write(report)
        f.write(f"\nROC AUC: {roc:.4f}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title("Confusion Matrix - AdaBoost")
    plt.tight_layout()
    plt.savefig(f"{report_dir}/confusion_matrix.png")
    plt.close()

    # --- SHAP Analysis ---
    # Use the pipeline's preprocessing step to transform test data
    preprocessor = pipeline.named_steps['preprocessing']
    X_transformed = preprocessor.transform(X_test)

    # Extract feature names
    feature_names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'num':
            feature_names.extend(columns)
        elif name == 'cat':
            feature_names.extend(transformer.get_feature_names_out(columns))

    X_df = pd.DataFrame(X_transformed, columns=feature_names, index=X_test.index)

    # Sample data for SHAP analysis
    X_background = X_df.sample(100, random_state=42)
    X_sample = X_df.sample(300, random_state=42)

    # Initialize KernelExplainer with scalar-output wrapper (probability of class 1)
    classifier = pipeline.named_steps['classifier']
    explainer = shap.KernelExplainer(lambda x: classifier.predict_proba(x)[:, 1], X_background)

    # Compute SHAP values
    logger.info("Computing SHAP values (this may take a while)...")
    shap_values = explainer.shap_values(X_sample, nsamples=100)

    # Create plots
    logger.info("✅ SHAP computation complete — generating plots...")

    # Summary Plot (Beeswarm)
    plt.figure(figsize=(10, 6))
    plt.title("SHAP Summary Plot - AdaBoost Model")
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/shap_summary_dots.png")
    plt.close()

    # Bar Plot
    plt.figure(figsize=(10, 6))
    plt.title("Mean Absolute SHAP Values (Global Importance)")
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/shap_summary_bars.png")
    plt.close()

    logger.info(f"✅ Reports saved in {report_dir}")
