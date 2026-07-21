import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/clustered_news.csv")

counts = df["cluster"].value_counts().sort_index()

plt.figure(figsize=(6,5))

counts.plot(kind="bar")

plt.title("Topic Distribution")

plt.xlabel("Cluster")

plt.ylabel("Articles")

plt.tight_layout()

plt.savefig("models/topic_distribution.png")

plt.show()