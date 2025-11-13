import pandas as pd

def decide_winback_action(row):
    """
    Decide what win-back action to take based on
    risk_level and total_spent.
    """
    risk = row["risk_level"]
    total_spent = row["total_spent"]

    # You can tweak these thresholds later if you want
    high_value_threshold = 8000   # very high-value customer
    mid_value_threshold = 3000    # medium-value customer

    if risk == "very_high":
        if total_spent >= high_value_threshold:
            return "VIP: 25% discount + personal email from account manager"
        elif total_spent >= mid_value_threshold:
            return "20% discount + 'we miss you' email"
        else:
            return "15% discount + comeback reminder email"

    elif risk == "high":
        if total_spent >= mid_value_threshold:
            return "15% discount + personalized product recommendations"
        else:
            return "10% discount + reminder email"

    elif risk == "medium":
        return "Soft reminder + personalized recommendations (no discount or small coupon)"

    else:  # risk == "low"
        return "No special action (keep in regular newsletter/marketing flow)"


def main():
    # 1) Load churn_scores_hard.csv
    df = pd.read_csv("churn_scores_hard.csv")
    print("✅ Loaded churn_scores_hard.csv")
    print("Shape:", df.shape)

    # Check required columns
    required_cols = ["customer_id", "churn", "churn_prob", "risk_level", "total_spent"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print("❌ Missing required columns:", missing)
        return

    # 2) Apply win-back decision logic
    df["winback_action"] = df.apply(decide_winback_action, axis=1)

    # 3) Save to new CSV
    output_path = "winback_plan_hard.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved win-back plan to {output_path}")

    # 4) Show sample
    print("\nSample rows with churn_prob, risk_level, total_spent, and winback_action:")
    print(df[["customer_id", "churn", "churn_prob", "risk_level", "total_spent", "winback_action"]].head(15))

if __name__ == "__main__":
    main()
