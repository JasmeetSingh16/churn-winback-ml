import pandas as pd

def main():
    # 1) Load the new hard dataset
    df = pd.read_csv("churn_data_hard.csv")
    print("✅ Loaded churn_data_hard.csv")
    print("Shape (rows, columns):", df.shape)

    print("\nColumns:")
    print(list(df.columns))

    print("\nFirst 5 rows:")
    print(df.head())

    # 2) Check churn distribution
    if "churn" in df.columns:
        print("\n📊 Churn value counts:")
        print(df["churn"].value_counts())

        print("\n📊 Churn percentage (0 = active, 1 = churned):")
        print(df["churn"].value_counts(normalize=True) * 100)
    else:
        print("\n⚠️ No 'churn' column found. Check the columns above.")

if __name__ == "__main__":
    main()
