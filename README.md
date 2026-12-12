# 📰 LimeoX — AI-Powered News Classification

An AI-powered news classification project that uses Natural Language Processing (NLP), Sentence Transformers, and Deep Learning to automatically categorize news articles into meaningful categories.

The project focuses on transforming scraped news data into structured, categorized information using text embeddings and an ensemble of neural network models.

## 🚀 Project Overview

LimeoX is designed to automatically classify news articles based on their titles and summaries.

The project follows a complete machine learning pipeline, starting from data collection and preprocessing to text summarization, embedding generation, and deep learning-based classification.

The final classification model achieves **94.39% accuracy** on the test dataset.

## ✨ Key Features

- News data collection through web scraping.
- Data preprocessing and cleaning.
- Duplicate and noisy data detection.
- Automatic news summarization.
- Text embedding generation using Sentence Transformers.
- Deep learning-based news classification.
- Ensemble learning using three neural network models.
- Classification into 10 different news categories.
- Model evaluation using accuracy, precision, recall, and F1-score.

## 🔄 Project Workflow

1. **Data Collection:** Collecting news articles from different websites using Python web scraping.
2. **Data Preprocessing:** Cleaning text, handling missing values, validating records, and preparing the dataset.
3. **Duplicate Detection:** Identifying duplicate and potentially noisy news articles.
4. **Text Summarization:** Generating concise summaries of news articles using Qwen3-4B-Instruct.
5. **Embedding Generation:** Converting article titles and summaries into numerical vectors using Sentence Transformers.
6. **Model Training:** Training an ensemble of three neural network models.
7. **Evaluation:** Evaluating the final ensemble on unseen test data.

## 🗂️ News Categories

The model classifies news articles into the following 10 categories:

| Category | Description |
|---|---|
| Crime | Crime, accidents, and incidents |
| Energy | Energy and power-related news |
| Entertainment | Movies, celebrities, and entertainment |
| Environment | Climate and environmental news |
| Health | Healthcare and medical research |
| Politics | Political news and government affairs |
| Science | Science, research, and discoveries |
| Sports | Sports and football-related news |
| Stocks | Stock markets and financial news |
| Technology | AI, software, gadgets, and technology |

## 🛠️ Technologies Used

- **Python** — Core programming language
- **Pandas & NumPy** — Data processing and numerical operations
- **Scikit-learn** — Data splitting and model evaluation
- **Sentence Transformers** — Text embedding generation
- **Qwen3-4B-Instruct** — News summarization
- **PyTorch** — Deep learning model development
- **Matplotlib & Seaborn** — Data visualization
- **Jupyter Notebook / Kaggle** — Development and experimentation

## 🧠 Embedding Generation

For text representation, the project uses:

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

- Input: Combined article title and summary.
- Embedding dimension: 384.
- Embeddings are normalized.
- Total embeddings generated: 48,160.

Each news article is represented as a 384-dimensional numerical vector.

## 🤖 Model Architecture

The classification system uses an ensemble of three neural network models trained with different random seeds:

- Model 1 — Seed 42
- Model 2 — Seed 43
- Model 3 — Seed 44

The ensemble combines predictions from all three models to improve classification performance and generalization.

## 📊 Model Performance

**Final Ensemble Test Results**

| Metric | Score |
|---|---:|
| Accuracy | 94.39% |
| Macro Precision | 94.27% |
| Macro Recall | 94.76% |
| Macro F1-Score | 94.47% |
| Weighted F1-Score | 94.38% |

### Category-wise Performance

| Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Crime | 93.54% | 95.89% | 94.70% |
| Energy | 95.31% | 93.85% | 94.57% |
| Entertainment | 94.41% | 93.59% | 93.99% |
| Environment | 91.26% | 92.64% | 91.95% |
| Health | 93.26% | 95.97% | 94.60% |
| Politics | 97.98% | 88.18% | 92.82% |
| Science | 93.76% | 96.67% | 95.20% |
| Sports | 91.78% | 98.89% | 95.20% |
| Stocks | 95.14% | 97.51% | 96.31% |
| Technology | 96.29% | 94.36% | 95.32% |

**Dataset used for evaluation:**
- Total labeled articles: 48,160
- Training set: 38,528
- Validation set: 4,816
- Test set: 4,816

## 📁 Project Structure

```text
LimeoX/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── summarized/
│
├── notebooks/
│   ├── data_collection.ipynb
│   ├── preprocessing.ipynb
│   ├── summarization.ipynb
│   ├── embeddings.ipynb
│   └── classification.ipynb
│
├── models/
│   └── model_output/
│
├── results/
│   ├── classification_report/
│   └── confusion_matrix/
│
├── README.md
└── requirements.txt
```

*Note: This is a suggested repository structure. Adjust folder and file names according to the actual files you upload.*

## 🎯 Future Improvements

- Improve classification performance for categories with lower recall.
- Explore advanced transformer-based classification models.
- Implement news article clustering.
- Develop an interactive news classification dashboard.
- Build an API for real-time news classification.
- Expand the dataset with additional news sources.

## 👨‍💻 Author

**Subhan Ahmed**

AI Engineer | Machine Learning | Deep Learning | NLP

- GitHub: [@subhan-amd01](https://github.com/subhan-amd01)

---

⭐ If you find this project interesting, consider giving it a star!

**LimeoX — Turning News Data into Structured Intelligence.**
