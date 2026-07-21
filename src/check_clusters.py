import pandas as pd

# Load clustered dataset
df = pd.read_csv("data/clustered_news.csv")

# Print first 20 article titles from each cluster
for i in sorted(df["cluster"].unique()):

    print("=" * 70)
    print(f"CLUSTER {i}")
    print("=" * 70)

    print(df[df["cluster"] == i]["Title"].head(20).to_string(index=False))

    print("\n")