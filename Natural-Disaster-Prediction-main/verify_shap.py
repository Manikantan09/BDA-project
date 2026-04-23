import pandas as pd
import numpy as np
import joblib
from src.explainability import explain_model
from src.data_processing import preprocess_data

# Load dummy data
df = pd.read_csv('data/dummy_data.csv')
target_column = 'target'

# Preprocess
X_train, X_test, y_train, y_test, scaler, label_encoders, imputer = preprocess_data(df, target_column)

# Load model
pipeline_data = joblib.load('best_model.pkl')
model = pipeline_data['model']

try:
    print("Testing explain_model...")
    explain_model(model, X_test, "test_shap.png")
    print("SHAP test passed!")
except Exception as e:
    print(f"SHAP test failed: {e}")
    exit(1)
