import pandas as pd
import joblib
import umap.umap_ as umap
import matplotlib.pyplot as plt


def visualize_clusters():

    # Load embeddings
    embeddings = joblib.load("models/embeddings.pkl")

    # Load clustered dataset
    df = pd.read_csv("data/clustered_news.csv")

    print("Reducing dimensions...")

    reducer = umap.UMAP(
        n_components=2,
        random_state=42
    )

    embedding_2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        embedding_2d[:, 0],
        embedding_2d[:, 1],
        c=df["cluster"],
        cmap="tab10",
        s=8
    )

    plt.title("News Topic Clusters")

    plt.xlabel("UMAP Dimension 1")

    plt.ylabel("UMAP Dimension 2")

    plt.colorbar(scatter)

    plt.tight_layout()

    plt.savefig("models/cluster_visualization.png")

    plt.show()


if __name__ == "__main__":
    visualize_clusters()