import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    """
    Fit a model and print metrics.
    """
    print(f"\n================= {name} =================")
    print("🚂 Training...")
    model.fit(X_train, y_train)
    print("✅ Training complete")

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n📈 Evaluation on TEST set:")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n🧩 Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, digits=3))

    return {
        "name": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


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
        # 'country' is categorical – we can handle it separately later
    ]

    X = df[feature_cols]
    y = df["churn"]

    print("\n📌 Using features:", feature_cols)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 3) Train-test split (same for both models)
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

    # 4) Define models

    # Logistic Regression (baseline)
    log_reg = LogisticRegression(max_iter=1000)

    # Random Forest (more powerful, non-linear)
    rf = RandomForestClassifier(
        n_estimators=200,      # number of trees
        max_depth=None,       # let trees grow fully
        random_state=42,
        class_weight=None     # could use 'balanced' if needed
    )

    # 5) Evaluate both
    results = []
    results.append(evaluate_model("Logistic Regression", log_reg, X_train, y_train, X_test, y_test))
    results.append(evaluate_model("Random Forest", rf, X_train, y_train, X_test, y_test))

    # 6) Compare metrics side by side
    print("\n================= SUMMARY (TEST SET) =================")
    for r in results:
        print(
            f"{r['name']}: "
            f"Acc={r['accuracy']:.3f}, "
            f"Prec={r['precision']:.3f}, "
            f"Rec={r['recall']:.3f}, "
            f"F1={r['f1']:.3f}"
        )

    # 7) Feature importance from Random Forest
    rf.fit(X_train, y_train)  # ensure it's trained
    importances = rf.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\n🌳 Random Forest feature importances:")
    print(importance_df)

if __name__ == "__main__":
    main()
