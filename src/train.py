import numpy as np
import pandas as pd
import joblib
import os

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    df = df.drop(columns=["student_id"])

    most_frequent = df["parental_education_level"].mode()[0]
    df["parental_education_level"].fillna(most_frequent, inplace=True)

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df

def split_features_target(df, target_column):
    x = df.drop(columns=[target_column])
    y = df[target_column]
    return x, y

def train_model(x, y):
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.optimizers import Adam
    from sklearn.preprocessing import StandardScaler


    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    numeric_cols = x_train.select_dtypes(include=['int64', 'float64']).columns

    ss = StandardScaler()

    x_train_scaled = x_train.copy()
    x_train_scaled[numeric_cols] = ss.fit_transform(x_train[numeric_cols])

    x_test_scaled = x_test.copy()
    x_test_scaled[numeric_cols] = ss.transform(x_test[numeric_cols])
    os.makedirs("models", exist_ok=True)
    joblib.dump(ss, "models/ss.pkl")

    model = Sequential()
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1, activation='linear'))

    model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
    )

    from tensorflow.keras.callbacks import EarlyStopping

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
    x_train_scaled.values.astype(np.float32),
    y_train.values.astype(np.float32),
    epochs=100,
    batch_size=32,
    validation_data=(x_test_scaled.values.astype(np.float32), y_test.values.astype(np.float32)),
    callbacks=[early_stop],
    verbose=1
)
    
    
    model.save("models/model.keras")
    return history