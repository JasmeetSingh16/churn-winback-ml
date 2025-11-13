import pandas as pd
from sklearn.linear_model import LogisticRegression

def main():
    # 1) Load the hard dataset
    df = pd.read_csv("churn_data_hard.csv")
    print("✅ Loaded churn_data_hard.csv")
    print("Shape:", df.shape)

    # 2) Select features and label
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

    # 3) Train Logistic Regression on ALL data (for scoring)
    model = LogisticRegression(max_iter=1000)
    print("\n🚂 Training Logistic Regression on full HARD dataset for scoring...")
    model.fit(X, y)
    print("✅ Model training complete")

    # 4) Get churn probabilities for every customer
    churn_probs = model.predict_proba(X)[:, 1]  # prob of class 1 (churn)
    df["churn_prob"] = churn_probs

    # 5) Bucket into risk levels
    def risk_bucket(p):
        if p >= 0.8:
            return "very_high"
        elif p >= 0.6:
            return "high"
        elif p >= 0.4:
            return "medium"
        else:
            return "low"

    df["risk_level"] = df["churn_prob"].apply(risk_bucket)

    # 6) Save to CSV
    output_path = "churn_scores_hard.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved churn scores to {output_path}")

    # 7) Show sample
    print("\nSample rows with churn, churn_prob, risk_level:")
    print(df[["customer_id", "churn", "churn_prob", "risk_level"]].head(15))

if __name__ == "__main__":
    main()

