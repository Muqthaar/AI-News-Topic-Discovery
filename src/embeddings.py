import pandas as pd
import joblib

from sentence_transformers import SentenceTransformer


def generate_embeddings():

    # Load cleaned dataset
    df = pd.read_csv("data/clean_news.csv")

    # Load pretrained Sentence Transformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")

    embeddings = model.encode(
        df["clean_text"].tolist(),
        show_progress_bar=True,
        batch_size=32
    )

    print("Embeddings generated successfully!")

    # Save embeddings
    joblib.dump(embeddings, "models/embeddings.pkl")

    # Save transformer model (optional)
    joblib.dump(model, "models/sbert_model.pkl")

    print(f"Embedding Shape: {embeddings.shape}")

    return embeddings


if __name__ == "__main__":
    generate_embeddings()   