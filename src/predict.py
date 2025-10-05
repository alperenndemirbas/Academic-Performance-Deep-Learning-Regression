import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from train import preprocess_data
import joblib

def predict(file_path, model_path="models/model.keras"):
    # Load the data
    df = pd.read_csv(file_path)
    df = preprocess_data(df)

    # Remove target column if present
    if "exam_score" in df.columns:
        df = df.drop(columns=["exam_score"])

    # Scale numerical columns using the trained scaler
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    ss = joblib.load("models/ss.pkl")
    df_scaled = df.copy()
    df_scaled[numeric_cols] = ss.transform(df[numeric_cols])

    # Load the trained model
    model = load_model(model_path)

    # Make predictions
    preds = model.predict(df_scaled.values.astype(np.float32))
    return preds.flatten()

if __name__ == "__main__":
    preds = predict("/home/alperendmrbs/projects/Academic-Performance-Deep-Learning-Regression/data/student_habits_performance (1).csv")
    print("Predictions:", preds)