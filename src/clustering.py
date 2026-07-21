import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def cluster_articles():

    # Load cleaned dataset
    df = pd.read_csv("data/clean_news.csv")

    # Load embeddings
    embeddings = joblib.load("models/embeddings.pkl")

    print("Training K-Means...")

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    # Train model
    kmeans.fit(embeddings)

    clusters = kmeans.labels_

    distances = kmeans.transform(embeddings)

    # Add cluster column
    df["cluster"] = clusters

    # Save clustered dataset
    df.to_csv("data/clustered_news.csv", index=False)

    # Save trained model
    joblib.dump(kmeans, "models/kmeans.pkl")

    # Evaluate clustering
    score = silhouette_score(embeddings, clusters)

    print(f"\nSilhouette Score: {score:.4f}")

    print("\nCluster Distribution:")

    print(df["cluster"].value_counts().sort_index())

    print("\nSaved Successfully!")

    import numpy as np

    np.save("models/distances.npy", distances)

    return df


if __name__ == "__main__":
    cluster_articles()