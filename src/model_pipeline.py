"""
Defines model pipeline including preprocessing and classifier.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score

def build_model():
    # Define the preprocessing for numerical and categorical columns
    numeric_features = ['Age', 'Flight Distance', 'Departure Delay in Minutes', 'Arrival Delay in Minutes',
                       'Inflight wifi service', 'Departure/Arrival time convenient', 'Ease of Online booking',
                       'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort', 'Inflight entertainment',
                       'On-board service', 'Leg room service', 'Baggage handling', 'Checkin service', 'Inflight service',
                       'Cleanliness']
    categorical_features = ['Gender', 'Customer Type', 'Type of Travel', 'Class']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ])

    # Create the pipeline
    model = Pipeline([
        ('preprocessing', preprocessor),
        ('classifier', AdaBoostClassifier(n_estimators=200, random_state=42))
    ])
    
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return acc, y_pred
