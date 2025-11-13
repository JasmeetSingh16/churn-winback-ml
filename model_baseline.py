#performing logistic regression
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
    # 1) Load processed data
    df = pd.read_csv("churn_data_processed.csv")
    print("✅ Loaded processed data")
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
    ]

    X = df[feature_cols]
    y = df["churn"]

    print("\n📌 Using features:", feature_cols)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 3) Train-test split (same logic as before)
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

    # 4) Create and train Logistic Regression model
    #    We'll allow more iterations so it converges
    model = LogisticRegression(max_iter=1000)

    print("\n🚂 Training Logistic Regression model...")
    model.fit(X_train, y_train)
    print("✅ Model training complete")

    # 5) Make predictions on the test set
    y_pred = model.predict(X_test)

    # 6) Evaluate performance
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)   # for class 1 by default
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n📈 Evaluation on TEST set:")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")

    # 7) Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n🧩 Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    # 8) Detailed classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, digits=3))

if __name__ == "__main__":
    main()
