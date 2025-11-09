# main.py
import os
from src.train_model import train_and_save_model
from src.evaluate_model import evaluate_and_explain
from src.utils import ensure_dirs
from src.log import configure_logging, get_logger

def main():
    ensure_dirs(["models", "reports"])

    # Setup logging via centralized helper; brief=True keeps logs concise
    configure_logging(log_dir="reports", log_name="run.log", brief=True)
    logger = get_logger(__name__)
    logger.info("Starting pipeline")

    data_path = r"C:\Users\prash\OneDrive\Desktop\mlassignment  4\archive\train.csv"
    model_path = "models/adaboost_pipeline.joblib"

    # Train + Save Model
    pipeline, X_test, y_test, _ = train_and_save_model(data_path, model_path)

    # Evaluate + Explain
    evaluate_and_explain(pipeline, X_test, y_test, report_dir="reports")
    logger.info("Pipeline complete")

if __name__ == "__main__":
    main()
