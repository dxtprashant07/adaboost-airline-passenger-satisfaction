# generate_shap_plots.py
import os
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.train_model import train_and_save_model
from src.data_preprocessing import load_and_preprocess_data

DATA_PATH = r"C:\Users\prash\OneDrive\Desktop\mlassignment  4\archive\train.csv"
MODEL_PATH = "models/tmp_shap_model.joblib"
REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

# (Re)train the pipeline the same way your main does
pipeline, X_test, y_test, _ = train_and_save_model(DATA_PATH, MODEL_PATH)

# Use the pipeline's preprocessing to produce transformed DataFrame (same as evaluate.py logic)
preproc = pipeline.named_steps['preprocessing']
X_trans = preproc.transform(X_test)

# build feature names
feature_names = []
for name, transformer, cols in preproc.transformers_:
    if name == 'num':
        feature_names.extend(cols)
    elif name == 'cat':
        feature_names.extend(transformer.get_feature_names_out(cols))

X_df = pd.DataFrame(X_trans, columns=feature_names, index=X_test.index)

# select background and sample (same sizes as notebook)
X_background = X_df.sample(100, random_state=42)
X_sample = X_df.sample(300, random_state=42)

# Use scalar-wrapper so explainer returns 2D shap arrays that match X_sample
classifier = pipeline.named_steps['classifier']
explainer = shap.KernelExplainer(lambda x: classifier.predict_proba(x)[:, 1], X_background)

print("Computing SHAP values (may take a while)...")
shap_values = explainer.shap_values(X_sample, nsamples=100)

# shap_values for scalar-wrapper is a 2D array of shape (n_samples, n_features)
print("shap_values.shape:", shap_values.shape)
print("X_sample.shape:", X_sample.shape)

# Dots (beeswarm)
plt.figure(figsize=(10,6))
plt.title("SHAP Summary Plot - AdaBoost Model")
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/shap_summary_dots.png")
plt.close()

# Bar plot
plt.figure(figsize=(10,6))
plt.title("Mean Absolute SHAP Values (Global Importance)")
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/shap_summary_bars.png")
plt.close()

print("SHAP plots saved to", REPORT_DIR)