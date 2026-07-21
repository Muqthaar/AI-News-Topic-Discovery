# AI-Powered News Topic Discovery System

I built this to dig into a question I found genuinely interesting: can you sort news articles into topics without ever telling a model what those topics mean? No labeled training data, no fine-tuning for classification. Just sentence embeddings and unsupervised clustering, left to figure out the grouping on their own.

Turns out, yes. Mostly.

This is the result: a Streamlit app that takes a news article (or a whole spreadsheet of them), figures out which of four topics it belongs to, and shows you the most similar articles it already knows about, along with a confidence score for the call it made.

## What it does

There are three ways to use it:

- Upload a CSV of articles (it needs `Title` and `Description` columns) and get every row classified in one pass, plus a breakdown of how many landed in each topic.
- Upload a single `.txt` file and get a prediction for just that one article.
- Or just type a title and description in by hand if you don't have a file ready.

Whichever way you go in, you get the same thing out: a predicted topic (World News, Business, Sports, or Science & Technology), a confidence score, and the five most similar articles already in the knowledge base. I wanted it to show its work rather than just hand back a label. If it says something is "Business," you can actually see the articles it thinks this one resembles and judge for yourself whether that makes sense.

One thing I was deliberate about: the dashboard stays empty on first load. No stats, no charts, nothing in the sidebar, until you've actually run a prediction. It felt dishonest to have numbers on screen before the app had done any work.

## How it works

Three pieces do all the work:

**Sentence-BERT** (`all-MiniLM-L6-v2`) turns the article text into a 384-number vector. The idea behind sentence embeddings is that articles with similar *meaning* end up close together in that space, even when they don't share much vocabulary. That's the whole reason this works better than something keyword-based.

**K-Means**, trained ahead of time on a knowledge base of articles, decides which of four clusters a new embedding falls closest to. It's worth saying plainly: K-Means has no idea what "Business" or "Sports" means. It just finds four groups of similar points. I looked at what actually ended up in each group afterward and labeled them by hand.

**Cosine similarity** between the new embedding and every embedding in the knowledge base finds the closest matches. Those matches do double duty: they're the "similar articles" list, and the similarity to the single closest one becomes the confidence score.

```mermaid
flowchart LR
    A[Title + Description] --> B[Sentence-BERT encoder]
    B --> C[384-dim embedding]
    C --> D[K-Means model]
    C --> E[Cosine similarity search]
    D --> F[Predicted topic]
    E --> G[Top 5 similar articles]
    E --> H[Confidence score]
```

## Running it locally

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows

pip install -r requirements.txt
streamlit run app.py
```

It opens at `localhost:8501`. You'll also need `data/clustered_news.csv` and the four files under `models/` (`embeddings.pkl`, `kmeans.pkl`, and two reference charts) sitting alongside `app.py`. Those aren't produced by anything in this repo yet, so they need to be trained and dropped in separately before the app will actually start.

## Project layout

```
.
├── app.py                     the Streamlit app
├── test.py                    a quick script for sanity-checking the raw dataset
├── requirements.txt
├── .gitignore
├── image.png                  category breakdown of the raw dataset
├── data/
│   └── clustered_news.csv     Title, Description, and a cluster label for each article
└── models/
    ├── embeddings.pkl         SBERT embeddings, matched row-for-row with clustered_news.csv
    ├── kmeans.pkl             the trained clustering model
    ├── cluster_visualization.png
    └── topic_distribution.png
```

## A few things worth knowing

- The confidence score isn't a real probability. K-Means doesn't produce one; it's the similarity to the nearest article on record, which is a decent proxy but not calibrated the way a classifier's output would be. I'd like to swap this out for something based on distance to the cluster center instead.
- The four topics are hardcoded to match a 4-cluster model. Retrain with a different number of clusters and the topic names in `app.py` need updating to match.
- CSV uploads need columns named exactly `Title` and `Description`, case-sensitive. No flexibility there yet.
- `embeddings.pkl` and `clustered_news.csv` have to stay in sync — the app matches them up row by row, so regenerating one without the other quietly breaks everything downstream.

## What I'd still like to add

- A training script that actually builds `embeddings.pkl`, `kmeans.pkl`, and the knowledge base from a raw dataset, so the whole thing is reproducible from scratch instead of assuming those files already exist
- A proper confidence metric, as mentioned above
- Case-insensitive column matching for CSV uploads
- An actual test suite: `test.py` right now is just something I run manually to eyeball the data, not real automated testing