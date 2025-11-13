import pandas as pd

def main():
    # 1) Load the processed dataset
    df = pd.read_csv("churn_data_processed.csv")
    print("✅ Loaded processed data")
    print("Shape (rows, columns):", df.shape)

    print("\nColumns:")
    print(list(df.columns))

    # 2) Look at first few rows
    print("\nFirst 5 rows:")
    print(df.head())

    # 3) Churn distribution (how many 0 vs 1)
    print("\n📊 Churn value counts:")
    print(df["churn"].value_counts())

    print("\n📊 Churn percentage (0 = active, 1 = churned):")
    print(df["churn"].value_counts(normalize=True) * 100)

    # 4) Compare some averages for churned vs active
    numeric_cols = ["total_orders", "total_spent", "days_since_last_order",
                    "email_open_rate", "email_click_rate"]

    print("\n📈 Averages by churn status:")
    print(df.groupby("churn")[numeric_cols].mean())

if __name__ == "__main__":
    main()
