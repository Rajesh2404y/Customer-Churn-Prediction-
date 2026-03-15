import matplotlib
matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ── Step 2: Load Dataset ──────────────────────────────────────────────────────
df = pd.read_csv("customer_churn.csv")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())

# ── Step 4: Data Cleaning ─────────────────────────────────────────────────────
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["customerID"], errors="ignore", inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nDataset shape after cleaning:", df.shape)

# ── Step 3: Data Understanding ────────────────────────────────────────────────
print("\nChurn value counts:")
print(df["Churn"].value_counts())

churn_rate = df["Churn"].value_counts(normalize=True) * 100
print("\nChurn Rate (%):")
print(churn_rate.round(2))

print("\nNumeric feature statistics:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))

# ── Step 5: EDA Plots ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Customer Churn - Exploratory Data Analysis", fontsize=15, fontweight="bold")

# 1. Churn distribution pie chart
churn_counts = df["Churn"].value_counts()
axes[0, 0].pie(
    churn_counts,
    labels=churn_counts.index,
    autopct="%1.1f%%",
    colors=["#2ecc71", "#e74c3c"],
    startangle=90
)
axes[0, 0].set_title("Churn Distribution")

# 2. Churn vs Contract Type
sns.countplot(x="Contract", hue="Churn", data=df, ax=axes[0, 1],
              palette={"No": "#2ecc71", "Yes": "#e74c3c"})
axes[0, 1].set_title("Churn vs Contract Type")
axes[0, 1].tick_params(axis="x", rotation=10)
axes[0, 1].legend(title="Churn")

# 3. Churn vs Monthly Charges (fixed palette warning)
sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=axes[0, 2],
            hue="Churn", palette={"No": "#2ecc71", "Yes": "#e74c3c"}, legend=False)
axes[0, 2].set_title("Churn vs Monthly Charges")

# 4. Churn vs Tenure distribution
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, ax=axes[1, 0],
             palette={"No": "#2ecc71", "Yes": "#e74c3c"}, kde=True)
axes[1, 0].set_title("Churn vs Tenure Distribution")

# 5. Churn vs Internet Service
sns.countplot(x="InternetService", hue="Churn", data=df, ax=axes[1, 1],
              palette={"No": "#2ecc71", "Yes": "#e74c3c"})
axes[1, 1].set_title("Churn vs Internet Service")
axes[1, 1].legend(title="Churn")

# 6. Numeric feature correlation with Churn
numeric_df = df.select_dtypes(include="number").copy()
numeric_df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
corr = numeric_df.corr()[["Churn_num"]].drop("Churn_num").sort_values("Churn_num")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
            ax=axes[1, 2], linewidths=0.5, cbar=False)
axes[1, 2].set_title("Feature Correlation with Churn")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150)
plt.close()
print("\nEDA plots saved: eda_plots.png")

# ── Business Insights ─────────────────────────────────────────────────────────
print("\n--- Business Insights ---")
for contract_type in df["Contract"].unique():
    rate = df[df["Contract"] == contract_type]["Churn"].value_counts(normalize=True)["Yes"] * 100
    print(f"  {contract_type} churn rate: {rate:.1f}%")

avg_monthly_churn = df[df["Churn"] == "Yes"]["MonthlyCharges"].mean()
avg_monthly_no_churn = df[df["Churn"] == "No"]["MonthlyCharges"].mean()
print(f"\n  Avg Monthly Charges (Churned):     ${avg_monthly_churn:.2f}")
print(f"  Avg Monthly Charges (Not Churned): ${avg_monthly_no_churn:.2f}")
