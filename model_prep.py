import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    # 1) Load processed data (with days_since_last_order + churn)
    df = pd.read_csv("churn_data_processed.csv")
    print("✅ Loaded processed data")
    print("Shape:", df.shape)

    # 2) Choose feature columns (X) and label (y)
    feature_cols = [
        "total_orders",
        "total_spent",
        "days_since_last_order",
        "email_open_rate",
        "email_click_rate",
        "used_discount_before",
        "responded_to_last_campaign"
        # we will handle 'country' later (it's categorical)
    ]

    X = df[feature_cols]
    y = df["churn"]

    print("\n📌 Features used:", feature_cols)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 3) Train-test split (stratify to keep churn ratio similar)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,      # 80% train, 20% test
        random_state=42,
        stratify=y          # preserves churn 0/1 ratio
    )

    print("\n📊 Train/Test shapes:")
    print("X_train:", X_train.shape)
    print("X_test: ", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test: ", y_test.shape)

    # 4) Check churn distribution in train and test
    print("\nChurn distribution in TRAIN:")
    print(y_train.value_counts(normalize=True) * 100)

    print("\nChurn distribution in TEST:")
    print(y_test.value_counts(normalize=True) * 100)

if __name__ == "__main__":
    main()
