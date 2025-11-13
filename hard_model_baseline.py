import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def main():
    # 1) Load the hard dataset
    df = pd.read_csv("churn_data_hard.csv")
    print("✅ Loaded churn_data_hard.csv")
    print("Shape:", df.shape)

    # 2) Select features (X) and label (y)
    feature_cols = [
        "total_orders",
        "total_spent",
        "days_since_last_order",
        "email_open_rate",
        "email_click_rate",
        "used_discount_before",
        "responded_to_last_campaign"
        # country exists but is categorical – we can handle later
    ]

    X = df[feature_cols]
    y = df["churn"]

    print("\n📌 Using features:", feature_cols)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 3) Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n📊 Train/Test shapes:")
    print("X_train:", X_train.shape)
    print("X_test: ", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test: ", y_test.shape)

    # 4) Train Logistic Regression
    model = LogisticRegression(max_iter=1000)

    print("\n🚂 Training Logistic Regression on HARD dataset...")
    model.fit(X_train, y_train)
    print("✅ Model training complete")

    # 5) Predict on test set
    y_pred = model.predict(X_test)

    # 6) Evaluate
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n📈 Evaluation on TEST set (HARD dataset):")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")

    # 7) Confusion matrix + report
    cm = confusion_matrix(y_test, y_pred)
    print("\n🧩 Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, digits=3))

if __name__ == "__main__":
    main()
