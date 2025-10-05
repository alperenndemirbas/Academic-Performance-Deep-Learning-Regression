from train import load_data, preprocess_data, split_features_target, train_model

def main():
    df = load_data("/home/alperendmrbs/projects/Academic-Performance-Deep-Learning-Regression/data/student_habits_performance (1).csv")
    df = preprocess_data(df)
    x, y = split_features_target(df, target_column="exam_score")
    history = train_model(x, y)
    val_mae = history.history['val_mae'][-1]
    print(f"Son doğrulama MAE (Mean Absolute Error): {val_mae:.4f}")

if __name__ == "__main__":
    main()