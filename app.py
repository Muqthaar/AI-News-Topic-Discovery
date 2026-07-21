import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="AI-Powered News Topic Discovery",
    page_icon="📰",
    layout="wide"
)

# ==========================================================
# Load Dataset & Models
# ==========================================================

@st.cache_data
def load_dataset():
    return pd.read_csv("data/clustered_news.csv")


@st.cache_resource
def load_models():

    embeddings = joblib.load("models/embeddings.pkl")

    kmeans = joblib.load("models/kmeans.pkl")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    return embeddings, kmeans, model


df = load_dataset()

embeddings, kmeans, model = load_models()

# ==========================================================
# Cluster Names
# ==========================================================

cluster_names = {
    0: "World News",
    1: "Business",
    2: "Sports",
    3: "Science & Technology"
}

# ==========================================================
# Session State
# ==========================================================

if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None

if "uploaded_text" not in st.session_state:
    st.session_state.uploaded_text = ""

if "csv_predicted" not in st.session_state:
    st.session_state.csv_predicted = False

if "uploaded_file_id" not in st.session_state:
    st.session_state.uploaded_file_id = None

if "has_predicted" not in st.session_state:
    st.session_state.has_predicted = False

# ==========================================================
# Header
# ==========================================================

st.title("📰 AI-Powered News Topic Discovery System")

st.write(
    """
    Predict the topic of a news article using **Sentence-BERT embeddings**
    and **K-Means clustering**, while retrieving the most similar articles
    from the knowledge base.
    """
)

st.divider()

# ==========================================================
# Dashboard Metrics
# ==========================================================

if st.session_state.has_predicted:

    col1, col2, col3, col4 = st.columns(4)

    if st.session_state.uploaded_df is not None:

        article_count = len(st.session_state.uploaded_df)

    else:

        article_count = "-"

    col1.metric(
        "Articles",
        article_count
    )

    col2.metric(
        "Topics",
        len(cluster_names)
    )

    col3.metric(
        "Embedding",
        embeddings.shape[1]
    )

    col4.metric(
        "Model",
        "SBERT"
    )

    st.divider()

# ==========================================================
# Upload Section
# ==========================================================

st.subheader("📂 Upload News Dataset / News Article")

uploaded_file = st.file_uploader(
    "Upload a TXT or CSV file",
    type=["txt", "csv"]
)

# ==========================================================
# TXT Upload
# ==========================================================

if uploaded_file is not None and uploaded_file.name.endswith(".txt"):

    st.session_state.uploaded_text = (
        uploaded_file.read().decode("utf-8")
    )

    st.success("TXT file uploaded successfully.")

else:

    # Without this, uploaded_text stays set forever once a TXT file is
    # used even once, silently overriding the manual Title/Description
    # fields below on every future prediction — including after the
    # file is removed from the uploader.
    st.session_state.uploaded_text = ""

# ==========================================================
# CSV Upload
# ==========================================================

if uploaded_file is not None and uploaded_file.name.endswith(".csv"):

    # Only (re)parse the raw file when it's actually a NEW upload.
    # Streamlit reruns this whole script on every interaction anywhere
    # on the page, and the file stays attached to the uploader across
    # those reruns. Without this guard, unrelated actions (typing in
    # another field, clicking "Predict Topic" below, etc.) would
    # re-read the raw CSV every time and silently wipe out the
    # "Predicted Cluster" / "Predicted Topic" columns added further
    # down — which then crashes the app with a KeyError.
    if st.session_state.uploaded_file_id != uploaded_file.file_id:

        try:

            st.session_state.uploaded_df = pd.read_csv(
                uploaded_file
            )

            st.session_state.uploaded_file_id = uploaded_file.file_id

            st.session_state.csv_predicted = False

        except Exception as e:

            st.error(f"Could not read this CSV file: {e}")

            st.session_state.uploaded_df = None

    if st.session_state.uploaded_df is not None:

        st.success("CSV uploaded successfully.")

        st.subheader("Dataset Preview")

        st.dataframe(
            st.session_state.uploaded_df.head(),
            use_container_width=True
        )

        if st.button("Predict Uploaded CSV"):

            uploaded_df = st.session_state.uploaded_df.copy()

            if (
                "Title" in uploaded_df.columns
                and
                "Description" in uploaded_df.columns
            ):

                uploaded_df["Text"] = (

                    uploaded_df["Title"].fillna("")

                    + " "

                    + uploaded_df["Description"].fillna("")

                )

                with st.spinner("Encoding articles and predicting topics..."):

                    uploaded_embeddings = model.encode(
                        uploaded_df["Text"].tolist()
                    )

                    uploaded_df["Predicted Cluster"] = (
                        kmeans.predict(uploaded_embeddings)
                    )

                    uploaded_df["Predicted Topic"] = (
                        uploaded_df["Predicted Cluster"]
                        .map(cluster_names)
                    )

                st.session_state.uploaded_df = uploaded_df

                st.session_state.csv_predicted = True

                st.session_state.has_predicted = True

                st.success("Prediction completed successfully.")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )

            else:

                st.error(
                    f"CSV must contain 'Title' and 'Description' columns. "
                    f"Found: {', '.join(uploaded_df.columns)}"
                )

st.divider()

# ==========================================================
# Manual Prediction
# ==========================================================

st.subheader("✍ Predict a News Article")

if st.session_state.uploaded_text.strip():

    st.info(
        "Using the uploaded TXT file as input. Remove it above to "
        "type a title and description instead."
    )

title = st.text_input(
    "News Title",
    disabled=bool(st.session_state.uploaded_text.strip())
)

description = st.text_area(
    "News Description",
    height=180,
    disabled=bool(st.session_state.uploaded_text.strip())
)
# ==========================================================
# Predict Topic
# ==========================================================

if st.button("Predict Topic"):

    # ------------------------------------------------------
    # Get Input Text
    # ------------------------------------------------------

    if st.session_state.uploaded_text.strip():

        text = st.session_state.uploaded_text

    else:

        text = title.strip() + " " + description.strip()

    if text.strip() == "":

        st.warning(
            "Please enter a news article or upload a TXT file."
        )

    else:

        # --------------------------------------------------
        # Generate Embedding
        # --------------------------------------------------

        st.session_state.has_predicted = True

        embedding = model.encode([text])

        cluster = kmeans.predict(embedding)[0]

        topic = cluster_names.get(int(cluster), "Unknown")

        similarity = cosine_similarity(
            embedding,
            embeddings
        )[0]

        confidence = float(similarity.max() * 100)

        # --------------------------------------------------
        # Prediction Result
        # --------------------------------------------------

        st.success(
            f"Predicted Topic: **{topic}**"
        )

        metric1, metric2 = st.columns(2)

        metric1.metric(
            "Predicted Topic",
            topic
        )

        metric2.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        st.progress(confidence / 100)

        st.divider()

        # --------------------------------------------------
        # Top 5 Similar Articles
        # --------------------------------------------------

        top = np.argsort(similarity)[-5:][::-1]

        st.subheader("Most Similar Articles")

        for rank, index in enumerate(top, start=1):

            row = df.iloc[index]

            article_topic = cluster_names.get(
                int(row["cluster"]),
                "Unknown"
            )

            with st.expander(
                f"Similar Article {rank}"
            ):

                st.metric(
                    "Similarity",
                    f"{similarity[index]*100:.2f}%"
                )

                st.write("### Title")

                st.write(row["Title"])

                st.write("### Description")

                st.write(row["Description"])

                st.write("### Topic")

                st.write(article_topic)

        st.divider()

        # --------------------------------------------------
        # Similarity Graph
        # --------------------------------------------------

        def _truncate(text, length=45):

            text = str(text)

            return text[:length] + "..." if len(text) > length else text


        st.subheader("Similarity Scores")

        similarity_df = pd.DataFrame({

            "Article":[
                _truncate(df.iloc[i]["Title"])
                for i in top
            ],

            "Similarity":[
                similarity[i] * 100
                for i in top
            ]

        })

        fig_similarity = px.bar(

            similarity_df,

            x="Similarity",

            y="Article",

            orientation="h",

            text="Similarity",

            title="Top 5 Similar Articles"

        )

        fig_similarity.update_traces(

            texttemplate="%{text:.2f}%",

            textposition="outside"

        )

        fig_similarity.update_layout(

            xaxis_title="Similarity (%)",

            yaxis_title="Articles"

        )

        st.plotly_chart(
            fig_similarity,
            use_container_width=True
        )

        st.divider()

        # ==================================================
        # Topic Distribution
        # ==================================================

        st.subheader("Topic Distribution")

        cluster_counts = (
            df["cluster"]
            .value_counts()
            .sort_index()
        )

        topic_labels = [
            cluster_names[i]
            for i in cluster_counts.index
        ]

        fig_distribution = px.bar(

            x=topic_labels,

            y=cluster_counts.values,

            text=cluster_counts.values,

            labels={
                "x": "Topic",
                "y": "Number of Articles"
            },

            title="Distribution of News Topics"

        )

        fig_distribution.update_traces(
            textposition="outside"
        )

        fig_distribution.update_layout(

            xaxis_title="Topic",

            yaxis_title="Articles"

        )

        st.plotly_chart(
            fig_distribution,
            use_container_width=True
        )

        st.divider()

# ==========================================================
# Dataset Information (Only after CSV Prediction)
# ==========================================================

if st.session_state.csv_predicted:

    uploaded_df = st.session_state.uploaded_df

    st.subheader("Dataset Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Articles",
        len(uploaded_df)
    )

    col2.metric(
        "Columns",
        len(uploaded_df.columns)
    )

    col3.metric(
        "Predicted Topics",
        uploaded_df["Predicted Topic"].nunique()
    )

    st.divider()

    # ------------------------------------------------------

    st.subheader("Dataset Preview")

    st.dataframe(
        uploaded_df.head(10),
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------

    st.subheader("Topic Counts")

    topic_counts = (
        uploaded_df["Predicted Topic"]
        .value_counts()
        .reset_index()
    )

    topic_counts.columns = [
        "Topic",
        "Articles"
    ]

    st.dataframe(
        topic_counts,
        use_container_width=True
    )

    st.divider()

# ==========================================================
# Sidebar
# ==========================================================

if st.session_state.has_predicted:

    st.sidebar.title("Project Information")

    st.sidebar.info(
        """
AI-Powered News Topic Discovery System

• Sentence-BERT Embeddings

• K-Means Clustering

• Cosine Similarity Search

• Streamlit Dashboard

• Plotly Visualizations
"""
    )

# ==========================================================
# Sidebar Dataset Information
# ==========================================================

if st.session_state.csv_predicted:

    with st.sidebar.expander(
        "Dataset Statistics",
        expanded=False
    ):

        st.write(
            f"Articles : {len(st.session_state.uploaded_df)}"
        )

        st.write(
            f"Columns : {len(st.session_state.uploaded_df.columns)}"
        )

        st.write(
            f"Topics : {st.session_state.uploaded_df['Predicted Topic'].nunique()}"
        )

    with st.sidebar.expander(
        "Dataset Preview",
        expanded=False
    ):

        st.dataframe(
            st.session_state.uploaded_df.head(),
            use_container_width=True
        )

    with st.sidebar.expander(
        "Topic Counts",
        expanded=False
    ):

        st.dataframe(
            topic_counts,
            use_container_width=True
        )

# ==========================================================
# Sidebar Images
# ==========================================================

if st.session_state.has_predicted:

    st.sidebar.markdown("---")

    st.sidebar.subheader("Visualizations")

    st.sidebar.caption(
        "Reference charts for the underlying knowledge-base dataset — "
        "these are static and don't change based on what you upload."
    )

    st.sidebar.image(
        "models/cluster_visualization.png",
        caption="Cluster Visualization (knowledge base)",
        use_container_width=True
    )

    st.sidebar.image(
        "models/topic_distribution.png",
        caption="Topic Distribution (knowledge base)",
        use_container_width=True
    )

# ==========================================================
# Footer
# ==========================================================

if st.session_state.has_predicted:

    st.sidebar.markdown("---")

    st.sidebar.caption(
        "Developed using Streamlit • Sentence Transformers • Scikit-learn • Plotly"
    )