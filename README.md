# 📰 AI-Powered News Topic Discovery System

> Discover hidden topics in news articles using Transformer-based NLP and Unsupervised Machine Learning.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![Sentence Transformers](https://img.shields.io/badge/Sentence--BERT-NLP-green?style=for-the-badge)

---

## 📖 Project Overview

The **AI-Powered News Topic Discovery System** is an end-to-end Natural Language Processing (NLP) application that automatically organizes news articles into meaningful topics using **Sentence-BERT embeddings** and **K-Means clustering**.

Unlike traditional keyword-based categorization, this system understands the **semantic meaning** of news articles, allowing it to group related stories even when different words are used.

Users can:
- Predict the topic of a news article.
- Find semantically similar articles.
- Upload TXT or CSV files for batch predictions.
- Explore topic distributions through interactive dashboards.
- Visualize discovered clusters.

---

# 🚀 Features

- Transformer-based Sentence-BERT embeddings
- Automatic news topic discovery
- Real-time topic prediction
- Semantic similarity search
- Confidence score with progress indicator
- Interactive Plotly visualizations
- Batch prediction using CSV files
- TXT file support
- Cluster visualization
- Dataset preview
- Responsive Streamlit web application

---

# 🏗 Project Architecture

```
                News Dataset
                      │
                      ▼
             Text Preprocessing
                      │
                      ▼
         Sentence-BERT Embeddings
                      │
                      ▼
             K-Means Clustering
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
 Topic Prediction        Similar Articles
          │                       │
          └───────────┬───────────┘
                      ▼
            Streamlit Web Application
```

---

# 🛠 Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| NLP | Sentence Transformers (SBERT) |
| Machine Learning | Scikit-learn |
| Clustering | K-Means |
| Similarity Search | Cosine Similarity |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Web Framework | Streamlit |
| Model Storage | Joblib |

---

# 📂 Project Structure

```
AI-News-Topic-Discovery/
│
├── data/
│   ├── news.csv
│   └── clustered_news.csv
│
├── models/
│   ├── embeddings.pkl
│   ├── kmeans.pkl
│   ├── cluster_visualization.png
│   └── topic_distribution.png
│
├── src/
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── clustering.py
│   └── visualization.py
│
├── app.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 📊 Dataset

The project uses the **AG News Dataset**, one of the most widely used benchmark datasets for text classification.

### Dataset Size

- **7,600 Articles**
- **4 News Categories**

Topics include:

- World News
- Business
- Sports
- Science & Technology

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/AI-News-Topic-Discovery.git
```

Move into the project folder

```bash
cd AI-News-Topic-Discovery
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Project

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

# 💡 How It Works

### Step 1

Input a news article manually or upload a TXT/CSV file.

↓

### Step 2

Sentence-BERT converts the article into a **384-dimensional semantic embedding**.

↓

### Step 3

The trained K-Means model predicts the most appropriate topic.

↓

### Step 4

Cosine Similarity identifies the most relevant news articles.

↓

### Step 5

Results are displayed with:

- Predicted Topic
- Confidence Score
- Similar Articles
- Interactive Charts

---

# 📈 Model Pipeline

```
News Article
      │
      ▼
Sentence-BERT Embedding
      │
      ▼
384-Dimensional Vector
      │
      ▼
K-Means Clustering
      │
      ▼
Predicted Topic
      │
      ▼
Cosine Similarity
      │
      ▼
Top Similar Articles
```

---

# 📸 Screenshots

Add screenshots of:

- Home Page
- Topic Prediction
- Similar Articles
- Interactive Dashboard
- Topic Distribution
- Cluster Visualization

---

# 🎯 Future Improvements

- Deep Learning-based Topic Modeling
- BERTopic Integration
- Multi-language News Support
- Live News API Integration
- Dark Mode
- User Authentication
- Cloud Deployment
- Docker Support
- Explainable AI Dashboard
- REST API

---

# 📚 Learning Outcomes

This project demonstrates practical knowledge of:

- Natural Language Processing
- Sentence Transformers
- Text Embeddings
- K-Means Clustering
- Cosine Similarity
- Dimensionality Reduction
- Interactive Data Visualization
- Streamlit Deployment
- Python Project Structuring
- Machine Learning Model Integration

---

# 🤝 Contributing

Contributions, feature requests, and suggestions are welcome.

Feel free to fork this repository and submit a pull request.

---

# 📄 License

This project is licensed under the **MIT License**.

---

# 👨‍💻 Author

**Thor**

Computer Science Engineering (AI & ML | Data Science)

If you found this project useful, consider giving it a ⭐ on GitHub.
