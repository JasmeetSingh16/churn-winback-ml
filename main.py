import pandas as pd

def main():
    # 1) Load the dataset
    df = pd.read_csv("churn_data.csv")
    print("✅ Data loaded")
    print("Shape (rows, columns):", df.shape)
    print("\nFirst 5 rows (original):")
    print(df.head())

    # 2) Convert date columns to proper datetime type
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["last_order_date"] = pd.to_datetime(df["last_order_date"])

    # 3) Choose a reference date = latest last_order_date
    reference_date = df["last_order_date"].max()
    print("\n📅 Reference date (max last_order_date):", reference_date.date())

    # 4) Calculate days_since_last_order
    df["days_since_last_order"] = (reference_date - df["last_order_date"]).dt.days

    print("\nFirst 5 rows with days_since_last_order:")
    print(df[["customer_id", "last_order_date", "days_since_last_order"]].head())

    # 5) Create churn label based on 90-day rule
    threshold_days = 90
    df["churn"] = (df["days_since_last_order"] > threshold_days).astype(int)

    print(f"\n🧮 Churn label created using threshold {threshold_days} days.")
    print("Churn value counts (0 = active, 1 = churned):")
    print(df["churn"].value_counts())

    # 6) Save processed data
    df.to_csv("churn_data_processed.csv", index=False)
    print("\n💾 Saved processed data to churn_data_processed.csv")

    print("\nSample rows with churn:")
    print(df[["customer_id", "days_since_last_order", "churn"]].head())

if __name__ == "__main__":
    main()
