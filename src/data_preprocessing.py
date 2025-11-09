"""
Handles loading and preprocessing of the airline passenger satisfaction dataset.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess_data(path: str):
    df = pd.read_csv(path)

    # Drop irrelevant columns
    df.drop(columns=['id'], errors='ignore', inplace=True)

    # Handle missing values
    df = df.dropna()

    # Encode categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    # Split features and target
    X = df.drop('satisfaction', axis=1)
    y = df['satisfaction']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test
