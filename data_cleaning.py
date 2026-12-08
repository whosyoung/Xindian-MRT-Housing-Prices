from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "eda_output"

df = pd.read_excel(DATA / "Real estate valuation data set.xlsx")
print(df.head())
print(df.shape)
df.info()
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.drop(columns=["No"]).duplicated().sum())
print(df.describe())
df = df.drop(columns=["No"])
df.columns = ["date", "age", "distance", "stores",
              "latitude", "longitude", "price"]

print(df.head())
print(df.shape)
df.to_csv(DATA / "cleaned_data.csv", index=False)

summary = df.describe().T
summary = summary[["mean", "std", "25%", "50%", "75%"]]
print(summary.round(4))
distance_group = pd.cut(df["distance"],
                        bins=[0, 500, 1000, float("inf")],
                        labels=["<500m", "500-<1000m", ">=1000m"],
                        right=False)

group_stats = df.groupby(distance_group, observed=True)["price"].agg(["count", "median"])
group_stats["share"] = group_stats["count"] / len(df) * 100
print(group_stats.round(2))
import matplotlib.pyplot as plt

OUTPUT.mkdir(exist_ok=True)
plt.figure(figsize=(6, 4))
plt.hist(df["distance"], bins=15, edgecolor="black")
plt.xlabel("Distance to the nearest MRT station (m)")
plt.ylabel("Number of transactions")
plt.title("Distribution of MRT Distance")
plt.savefig(OUTPUT / "figure1.png", dpi=300, bbox_inches="tight")

plt.figure(figsize=(6, 4))
plt.boxplot([
    df.loc[distance_group == "<500m", "price"],
    df.loc[distance_group == "500-<1000m", "price"],
    df.loc[distance_group == ">=1000m", "price"]
])
plt.xticks([1, 2, 3], ["<500m", "500-<1000m", ">=1000m"])
plt.xlabel("MRT Distance")
plt.ylabel("Unit Price (NT$10,000 per ping)")
plt.title("Unit Prices by MRT Distance Group")
plt.savefig(OUTPUT / "figure2.png", dpi=300, bbox_inches="tight")

plt.figure(figsize=(6, 4))
plt.scatter(df["distance"], df["price"],
            c=df["age"], cmap="viridis")
plt.colorbar(label="House Age (years)")
plt.xlabel("MRT Distance (m)")
plt.ylabel("Unit Price (NT$10,000 per ping)")
plt.title("MRT Distance, Unit Price and House Age")
plt.savefig(OUTPUT / "figure3.png", dpi=300, bbox_inches="tight")

plt.figure(figsize=(6, 4))
plt.scatter(df["longitude"], df["latitude"],
            c=df["price"], cmap="Blues")
plt.colorbar(label="Unit Price (NT$10,000 per ping)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographic Distribution of Unit Prices")
plt.savefig(OUTPUT / "figure4.png", dpi=300, bbox_inches="tight")

train = df.sample(frac=0.8, random_state=42)

test = df.drop(train.index)

print("Training set:", train.shape)
print("Test set:", test.shape)

train.to_csv(DATA / "train_data.csv", index=False)
test.to_csv(DATA / "test_data.csv", index=False)

plt.show()