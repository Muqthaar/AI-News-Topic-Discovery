import pandas as pd
import re


def clean_text(text):
    """
    Clean a news article.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(file_path):
    """
    Load and preprocess dataset.
    """

    df = pd.read_csv(file_path)

    # Combine title and description
    df["text"] = df["Title"] + " " + df["Description"]

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)

    df.to_csv("data/clean_news.csv", index=False)

    return df


if __name__ == "__main__":

    df = preprocess_dataset("data/news.csv")

    print(df[["clean_text"]].head())