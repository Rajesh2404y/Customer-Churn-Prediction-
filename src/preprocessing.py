import matplotlib
matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

ROOT       = Path(__file__).resolve().parent.parent
DATA_PATH  = ROOT / "data" / "customer_churn.csv"
PLOTS_PATH = ROOT / "models" / "eda_plots.png"


def load_and_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.drop(columns=["customerID"], errors="ignore", inplace=True)
    return df


def print_summary(df: pd.DataFrame) -> None:
    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())
    print("\nChurn value counts:")
    print(df["Churn"].value_counts())
    churn_rate = df["Churn"].value_counts(normalize=True) * 100
    print("\nChurn Rate (%):")
    print(churn_rate.round(2))
    print("\nNumeric feature statistics:")
    print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))


def run_eda(df: pd.DataFrame, save_path: Path = PLOTS_PATH) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Customer Churn - Exploratory Data Analysis",
                 fontsize=15, fontweight="bold")

    churn_counts = df["Churn"].value_counts()
    axes[0, 0].pie(churn_counts, labels=churn_counts.index, autopct="%1.1f%%",
                   colors=["#2ecc71", "#e74c3c"], startangle=90)
    axes[0, 0].set_title("Churn Distribution")

    sns.countplot(x="Contract", hue="Churn", data=df, ax=axes[0, 1],
                  palette={"No": "#2ecc71", "Yes": "#e74c3c"})
    axes[0, 1].set_title("Churn vs Contract Type")
    axes[0, 1].tick_params(axis="x", rotation=10)

    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=axes[0, 2],
                hue="Churn", palette={"No": "#2ecc71", "Yes": "#e74c3c"}, legend=False)
    axes[0, 2].set_title("Churn vs Monthly Charges")

    sns.histplot(data=df, x="tenure", hue="Churn", bins=30, ax=axes[1, 0],
                 palette={"No": "#2ecc71", "Yes": "#e74c3c"}, kde=True)
    axes[1, 0].set_title("Churn vs Tenure Distribution")

    sns.countplot(x="InternetService", hue="Churn", data=df, ax=axes[1, 1],
                  palette={"No": "#2ecc71", "Yes": "#e74c3c"})
    axes[1, 1].set_title("Churn vs Internet Service")

    numeric_df = df.select_dtypes(include="number").copy()
    numeric_df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
    corr = numeric_df.corr()[["Churn_num"]].drop("Churn_num").sort_values("Churn_num")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                ax=axes[1, 2], linewidths=0.5, cbar=False)
    axes[1, 2].set_title("Feature Correlation with Churn")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print("EDA plots saved:", save_path)


def print_business_insights(df: pd.DataFrame) -> None:
    print("\n--- Business Insights ---")
    for contract_type in df["Contract"].unique():
        rate = df[df["Contract"] == contract_type]["Churn"].value_counts(
            normalize=True)["Yes"] * 100
        print("  {} churn rate: {:.1f}%".format(contract_type, rate))
    avg_churn    = df[df["Churn"] == "Yes"]["MonthlyCharges"].mean()
    avg_no_churn = df[df["Churn"] == "No"]["MonthlyCharges"].mean()
    print("\n  Avg Monthly Charges (Churned):     ${:.2f}".format(avg_churn))
    print("  Avg Monthly Charges (Not Churned): ${:.2f}".format(avg_no_churn))


if __name__ == "__main__":
    df = load_and_clean()
    print_summary(df)
    run_eda(df)
    print_business_insights(df)
