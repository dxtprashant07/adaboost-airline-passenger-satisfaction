"""
Handles model training and saving.
"""
import logging
import joblib
from .data_preprocessing import load_and_preprocess_data
from .model_pipeline import build_model, evaluate_model

def train_and_save_model(data_path: str, model_path: str):
    X_train, X_test, y_train, y_test = load_and_preprocess_data(data_path)
    model = build_model()
    model.fit(X_train, y_train)
    acc, y_pred = evaluate_model(model, X_test, y_test)

    # Save model
    joblib.dump(model, model_path)
    logger = logging.getLogger(__name__)
    logger.info(f"✅ Model saved to {model_path} with accuracy: {acc:.3f}")
    return model, X_test, y_test, acc
