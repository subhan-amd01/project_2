# 📰 AI-Powered News Classification

An end-to-end NLP project that collects news articles from the web, cleans and validates them, summarizes them with an LLM, turns them into sentence embeddings, discovers topics with K-Means clustering, and finally trains an **ensemble of Multi-Layer Perceptron (MLP) neural networks** to classify articles into 10 categories.

> **Which model was trained?**
> The final classifier is an **MLP ensemble (3 models) trained on frozen `all-MiniLM-L6-v2` sentence embeddings**. The transformer encoder (MiniLM) is used only as a feature extractor and is **not fine-tuned**. A fine-tuned **RoBERTa-base** model and a **TF-IDF + Logistic Regression** baseline were also trained for comparison (see [Model Comparison](#-model-comparison)).

The final MLP ensemble reaches **94.39% accuracy** on a held-out test set of 4,816 articles.

---

## ✨ Key Features

- Web scraping of news articles from multiple websites with resumable progress (SQLite checkpoints).
- Data cleaning, schema checks, URL and timestamp validation, and rule-based quality issues.
- Duplicate detection inside a dataset and across scraping batches.
- LLM-based summarization (Qwen3-4B-Instruct) on Kaggle GPUs.
- Text embeddings with Sentence Transformers (384 dimensions, normalized).
- K-Means topic discovery, with cluster inspection through keywords and representative titles.
- Cluster-to-category mapping into 10 news categories.
- MLP ensemble with strong regularization (dropout, input noise, mixup, label smoothing, weight decay, early stopping).
- Full evaluation: accuracy, precision, recall, F1, loss ratio, confusion matrix.

---

## 🔄 Pipeline at a Glance

```
Web scraping  →  Cleaning & validation  →  Duplicate removal  →  LLM summarization
      →  MiniLM embeddings (title + summary)  →  K-Means clustering (K = 15)
      →  Cluster → category mapping (10 categories)  →  Final labeled dataset (48,160 articles)
      →  Re-embedding of the final dataset  →  MLP ensemble (3 seeds)  →  Evaluation
```

---

### Data Funnel

| Stage | Articles |
|---|---|
| Scraped | about 71,000 |
| After preprocessing | about 69,000 (69,762) |
| After validation | about 66,000 (66,706) |
| Final labeled dataset (after cluster mapping, sampling and deduplication) | 48,160 |

---

## 🧭 Step-by-Step Details

### 1. Data Collection (Web Scraping)

- Python scraper that collects news from multiple websites and section feeds (for example BBC, The Guardian, CNBC, ESPN, ScienceDaily, Space.com, Live Science, Medical News Today, STAT News, The Motley Fool, Sky Sports, and others).
- The collection is organized into **four phases**; URL lists and article data are saved as CSV files.
- Progress is **checkpointed in SQLite**, so an interrupted run can resume without re-scraping.
- Fields collected per article: `title`, `author`, `content`, `published time`, `news_url`, `website_name`, `domain`, `scraped_at`.
- About **71,000 articles** were scraped in total.

### 2. Preprocessing and Validation

About 71,000 scraped articles went in. Preprocessing left about **69,000** articles, and validation left about **66,000** articles (66,706).

- **Column standardization:** column names are normalized and common aliases are merged into canonical fields (for example `url → news_url`, `headline → title`, `publish_date → published_time`).
- **Raw values are preserved** in `*_raw` columns; cleaned versions are stored in `*_clean` columns (`title_clean`, `author_clean`, `content_clean`, `news_url_clean`).
- **URL validation** (`url_valid`) and **timestamp parsing to UTC** (`published_at_utc`) with support for mixed timestamp formats, plus derived date fields (year, month, weekday).
- **Quality flags:** possible block/paywall pages, title or content too short, missing URL/title/time/author/content, exact duplicates, duplicate URLs, duplicate text.
- **Rule-based validation** produces issues with severity levels (error, warning, info). Each row gets a disposition: `ACCEPT`, `WARNING`, or `QUARANTINE`.
- **Time-based checks** found two problems in one scraping batch, and those rows were removed:
  - Missing publication dates (mostly from ScienceDaily, BBC Health, and BBC Sport pages).
  - Publication time later than scrape time (155 BBC Sport rows).

### 3. Duplicate Detection Across Scraping Batches

A second scraped batch (14,261 articles) was checked against the main dataset using **normalized URLs** (lowercased, query string and fragment removed, trailing slash stripped):

| Check | Result |
|---|---|
| Rows in main dataset / second batch | 69,762 / 14,261 |
| Same URL in both | 109 |
| Same title + content in both | 81 |
| Duplicate URLs inside each dataset | 0 |

The 109 overlapping articles were removed from the second batch (14,152 unique rows remained).

### 4. Text Summarization

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`, served with **vLLM** (Hugging Face backend as a fallback).
- **Hardware:** Kaggle notebook with 2 GPUs. Rows are split across GPUs by `row_id % number_of_GPUs`.
- **Prompt rules:** 1 to 2 sentences, maximum 50 words, keep names, dates, places and numbers, no external information, no invented facts, output only the summary.
- **Settings:** greedy decoding (`temperature = 0`), up to 120 new tokens, article text truncated to its first 2,500 characters.
- **Robustness:** processing in chunks of 500 rows, results appended to CSV after every chunk, and automatic resume for rows already done.
- Per-GPU outputs are merged into one summaries file and checked for empty or very short summaries (< 20 characters).

### 5. Embeddings for Clustering and K-Means Topic Discovery

- Embeddings of **title + summary** for the **66,706 validated articles** with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalized), stored in parts of up to 5,000 rows.
- **K-Means** with k-means++ initialization on the normalized embeddings, producing **15 clusters (0 to 14)**.
- Each article gets a `cluster` id and a `dist_to_center` value (distance to its cluster centre). Large values mark articles near cluster borders, whose topic is less clear.
- A K-Means toolkit is included (custom K-Means implementation and scikit-learn K-Means) with elbow, silhouette, Davies-Bouldin and Calinski-Harabasz scores for choosing K, silhouette plots, and 2D cluster plots.
- Clusters were interpreted by their top **TF-IDF keywords** and the titles closest to each centroid.

### 6. Cluster → Category Mapping

Clusters were reviewed and mapped to news categories by hand. Several clusters were merged when they covered the same topic.

| Category | Source clusters | Rows used |
|---|---|---|
| Politics | 0, 4, 7, 11 | 5,500 (random sample, capped) |
| Technology | 1, 13 | 5,500 (random sample, capped) |
| Crime | 2 | all |
| Sports | 3 | all |
| Science | 5 | all |
| Energy | 6 | all |
| Entertainment | 8 | all |
| Environment | 9 | all |
| Health | 10 | all |
| Stocks | 14 | all |

Cluster 12 was not used. After the sampling and shuffling, the labeled dataset was saved as one CSV with a `category` column.

### 7. Final Dataset

| Category | Articles |
|---|---|
| Entertainment | 5,777 |
| Politics | 5,500 |
| Technology | 5,500 |
| Environment | 5,298 |
| Energy | 5,199 |
| Stocks | 4,822 |
| Science | 4,515 |
| Health | 4,465 |
| Crime | 4,377 |
| Sports | 2,711 |

After removing four duplicate texts, **48,160 labeled articles** remained.

### 8. Embeddings for Classification

To guarantee that every embedding row matches its CSV row exactly, embeddings were **regenerated directly from the final dataset**:

- Model: `sentence-transformers/all-MiniLM-L6-v2` (frozen).
- Input: `title_clean` + `summary`, whitespace-normalized (texts shorter than 20 characters and duplicate texts are dropped).
- Maximum sequence length: 128 tokens.
- Output: **48,160 normalized vectors of 384 dimensions**, cached on disk.

### 9. Data Split and Preparation

| Split | Articles |
|---|---|
| Train | 38,528 |
| Validation | 4,816 |
| Test | 4,816 |

- Stratified 80 / 10 / 10 split (`random_state = 42`), done **before** any other processing.
- **Noisy-row filtering (train only):** for every category, the 10% of training rows farthest from their cluster centre (`dist_to_center`) were removed (3,855 rows, leaving 34,673 training rows). Validation and test sets were not touched, so the test score is not inflated by this step.
- **Standardization:** `StandardScaler` fitted on the training rows only.
- **Class weights** (balanced, computed from training rows only):

| Crime | Energy | Entertainment | Environment | Health | Politics | Science | Sports | Stocks | Technology |
|---|---|---|---|---|---|---|---|---|---|
| 1.100 | 0.927 | 0.834 | 0.909 | 1.079 | 0.876 | 1.067 | 1.776 | 0.999 | 0.876 |

### 10. Model: MLP Ensemble

Each model is a Multi-Layer Perceptron (feed-forward neural network) that takes the 384-dimensional embedding and outputs 10 category probabilities:

```
Input (384)
  → Dropout(0.1)
  → Linear(384 → 256) → LayerNorm → GELU → Dropout(0.4)
  → Linear(256 → 128) → LayerNorm → GELU → Dropout(0.4)
  → Linear(128 → 10) → Softmax
```

- About **133,500 trainable parameters per model**.
- **Ensemble of three models** trained with seeds **42, 43 and 44**. Final probabilities are the average of the three softmax outputs.
- Each model uses the weights from its own best epoch (selected by validation macro F1).

### 11. Training Setup

| Setting | Value |
|---|---|
| Optimizer | AdamW (learning rate 1e-3, weight decay 0.05) |
| Learning rate schedule | ReduceLROnPlateau (factor 0.5, patience 3) on validation macro F1 |
| Batch size | 256 |
| Max epochs | 100 |
| Early stopping | patience 10 on validation macro F1 |
| Loss | Cross-entropy with class weights and label smoothing 0.1 |
| Gradient clipping | 1.0 |
| Regularization against memorization | dropout (0.1 input, 0.4 hidden), Gaussian input noise (σ = 0.15), mixup (α = 0.2), weight decay |
| Train/validation loss for monitoring | plain cross-entropy (so both are comparable) |

Early stopping ended the three runs after 32, 30 and 24 epochs:

| Seed | Epochs run | Best epoch | Best validation macro F1 |
|---|---|---|---|
| 42 | 32 | 22 | 0.9421 |
| 43 | 30 | 20 | 0.9430 |
| 44 | 24 | 14 | 0.9448 |

---

## 📊 Results

### Final Ensemble (Test Set, 4,816 articles)

| Metric | Score |
|---|---|
| Accuracy | **94.39%** |
| Macro Precision | 94.27% |
| Macro Recall | 94.76% |
| Macro F1-Score | 94.47% |
| Weighted F1-Score | 94.38% |

### Train / Validation / Test

| Split | Accuracy | Macro F1 | Loss |
|---|---|---|---|
| Train | 98.39% | 0.9842 | 0.2218 |
| Validation | 94.37% | 0.9443 | 0.3027 |
| Test | 94.39% | 0.9447 | 0.3028 |

- Train-test accuracy gap: **4.0%**
- Loss ratio (test loss ÷ train loss): **1.37**
- Validation and test scores are almost identical, which shows that the test result is stable.

### Category-wise Performance (Test Set)

| Category | Precision | Recall | F1-Score | Test articles |
|---|---|---|---|---|
| Crime | 93.54% | 95.89% | 94.70% | 438 |
| Energy | 95.31% | 93.85% | 94.57% | 520 |
| Entertainment | 94.41% | 93.59% | 93.99% | 577 |
| Environment | 91.26% | 92.64% | 91.95% | 530 |
| Health | 93.26% | 95.97% | 94.60% | 447 |
| Politics | 97.98% | 88.18% | 92.82% | 550 |
| Science | 93.76% | 96.67% | 95.20% | 451 |
| Sports | 91.78% | 98.89% | 95.20% | 271 |
| Stocks | 95.14% | 97.51% | 96.31% | 482 |
| Technology | 96.29% | 94.36% | 95.32% | 550 |

Politics has the lowest recall: some political articles are predicted as crime, environment or energy. Environment has the lowest F1.

---

## ⚖️ Model Comparison

All models classify the same 10 categories. The MLP and RoBERTa runs use the identical test set.

| Model | Input | Test accuracy | Macro F1 | Train-test gap |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) ¹ | title + content | 82.17% | 0.8274 | 16.7% |
| RoBERTa-base, fully fine-tuned | title + summary | 87.69% | 0.8801 | 11.2% |
| **MiniLM embeddings (frozen) + MLP ensemble** | title + summary | **94.39%** | **0.9447** | **4.0%** |

¹ The baseline was run on an earlier split of the dataset (4,817 test articles, content text instead of summaries), so it is only an approximate reference.

**RoBERTa-base setup:** trained on a Kaggle Tesla T4 GPU, maximum length 128 tokens, batch size 32, learning rate 2e-5, weight decay 0.01, dropout 0.1 and 0.2 on the classifier, label smoothing 0.1, class weights, early stopping with patience 2. Best epoch: 4 of 5 (validation F1 0.8853). Each epoch took about 4 minutes.

**Reading the comparison:** the category labels were created from clusters of MiniLM embeddings. A classifier that works in the same embedding space therefore matches the way the labels were produced. This is a likely reason the MLP scores higher than a fully fine-tuned RoBERTa, and it should be kept in mind when interpreting the 94.39% score.

---

## 🗂️ News Categories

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

---

## 🛠️ Technologies Used

- **Python**: core language
- **Requests / HTML parsing / SQLite**: web scraping and checkpoints
- **Pandas & NumPy**: data processing
- **Scikit-learn**: splitting, scaling, class weights, K-Means, TF-IDF, evaluation
- **Sentence Transformers**: text embeddings (`all-MiniLM-L6-v2`)
- **Qwen3-4B-Instruct-2507 with vLLM / Hugging Face Transformers**: summarization and RoBERTa comparison
- **PyTorch**: MLP and RoBERTa training
- **Matplotlib & Seaborn**: visualization
- **Jupyter Notebook / Kaggle (GPU)**: experimentation and training

---

## 📦 Output Files of the Training Run

| File | Content |
|---|---|
| `model_bundle.pt` | The 3 model weights, scaler mean and scale, class names, embedding model name |
| `config.json` | All training settings and the final results |
| `training_result.txt` | Full training log and final report |
| `training_history.csv` | Loss, accuracy, F1 and loss ratio of every epoch for every seed |
| `confusion_matrix.csv` | Test confusion matrix |
| `label_map.json` | Category names and ids |
| `test_predictions.csv` | Test predictions with confidence |
| `wrong_predictions.csv` | Misclassified test articles, sorted by confidence |
| `embeddings_aligned.npy` | Cached embeddings of the final dataset |

**Predicting a new article:** generate its summary with the LLM, embed `title + summary` with MiniLM, standardize with the saved scaler, then average the three models' probabilities.

---

## ⚙️ Installation

```bash
pip install pandas numpy scikit-learn torch sentence-transformers matplotlib seaborn
# For summarization and RoBERTa (GPU environment such as Kaggle):
pip install transformers vllm
# Optional (UMAP-based clustering experiments):
pip install umap-learn
```

---

## 📁 Project Structure

```
news-classification/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── summarized/
│   └── categorized/
│
├── notebooks/
│   ├── scraping/
│   ├── validation.ipynb
│   ├── summarization.ipynb
│   ├── clustering.ipynb
│   └── roberta_finetuning.ipynb
│
├── src/
│   ├── kmeans_umap_toolkit.py
│   ├── merge_clusters.py
│   └── train_mlp.py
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

*This is a suggested structure. Adjust folder and file names to match the files you upload.*

---

## ⚠️ Limitations

- **Labels come from clustering, not from human annotation.** Categories were produced by K-Means clusters that were mapped to category names by hand. The 94.39% score measures how well the model reproduces these cluster-based labels. It is not a guarantee of the same accuracy on human-labeled data.
- **Overlapping topics.** Articles near cluster borders (for example energy / stocks / environment, or politics / crime) are ambiguous, which explains most of the errors.
- **Summaries are generated by an LLM.** The classifier sees summaries instead of full articles, so summary mistakes can carry over.
- **Categories are limited to 10 topics** and depend on the websites that were scraped.

---

## 🎯 Future Improvements

- Build a small **hand-labeled test set** (for example 200 to 300 articles) to measure accuracy independently of the clustering.
- Improve recall for Politics and Environment.
- Fine-tune MiniLM itself and compare it with the frozen-embedding MLP.
- Try UMAP + K-Means / HDBSCAN for cleaner topic clusters.
- Build an API for real-time classification and an interactive dashboard.
- Expand the dataset with more news sources.

---

## 👨‍💻 Author

**Subhan Ahmed**

AI Engineer | Machine Learning | Deep Learning | NLP

GitHub: [@subhan-amd01](https://github.com/subhan-amd01)

⭐ If you find this project interesting, consider giving it a star!
