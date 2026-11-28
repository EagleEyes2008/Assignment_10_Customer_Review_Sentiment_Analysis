# Amazon Alexa Customer Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) pipeline that classifies Amazon Alexa customer reviews into **Positive (`1`)** or **Negative (`0`)** sentiment using the public Amazon Alexa dataset (`amazon_alexa.tsv`). This project benchmarks classical machine learning classifiers against a fine-tuned Transformer model (`bert-base-uncased`) and demonstrates a production-ready FastAPI microservice deployment with telemetry logging.

---

## Repository Structure

```text
├── Lesson_10_assignment.ipynb    # Complete Google Colab notebook (Tasks 1–6)
├── alexa_sentiment_report.pdf    # 2-page technical report with tables and visual aids
├── tfidf_vectorizer.joblib       # Serialized TF-IDF vectorizer artifact (generated in Task 6B)
├── sentiment_lr_model.joblib     # Serialized tuned Logistic Regression model (generated in Task 6B)
└── README.md                     # Project overview, methodology, and execution instructions
```

---

## Project Workflow & Methodology

1. **Task 1 — Dataset Selection & Preprocessing**
   * Loaded the Amazon Alexa Reviews dataset (`amazon_alexa.tsv`), which exhibits a strong positive-sentiment skew (~92% Positive vs. ~8% Negative).
   * Removed missing review entries, dropped `date` and `rating` to prevent target leakage, engineered `review_len`, one-hot encoded product `variation`, and standardized numeric features with `StandardScaler`.
2. **Task 2 — Feature Engineering & Embedding Visualization**
   * Transformed cleaned text into **Bag of Words** (`CountVectorizer`, 2,000 features) and **TF-IDF** (`TfidfVectorizer`, 3,000 features) matrices.
   * Trained a 50-dimensional **Word2Vec** model (`gensim`) and projected sample positive and negative vocabulary into 2D space using **PCA** and **t-SNE** to verify semantic clustering.
3. **Task 3 — Traditional Text Classification (`GridSearchCV`)**
   * Split data using an **80/20 stratified train-test split** to preserve class proportions.
   * Tuned **Logistic Regression** (best params: `{'C': 10, 'class_weight': None}`) and **Support Vector Machine** (best params: `{'C': 5, 'kernel': 'linear'}`) using 3-fold cross-validated `GridSearchCV` optimizing F1-score.
4. **Task 4 — Fine-Tuning BERT (`bert-base-uncased`)**
   * Tokenized raw review text (`max_length=128`) using Hugging Face's `AutoTokenizer` and fine-tuned `AutoModelForSequenceClassification` (`bert-base-uncased`) with `AdamW` (`lr=2e-5`) for binary sequence classification.
5. **Task 5 — Model Evaluation & Diagnostics**
   * Evaluated all models across **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
   * Generated confusion matrices, comparative ROC curves, directional TF-IDF feature-importance plots, and an interactive `predict_new_review()` inference helper.
6. **Task 6 — Report & FastAPI Deployment Prototype**
   * Serialized the fitted vectorizer and classifier with `joblib` and built a **FastAPI** `POST /predict` microservice prototype with automated UTC timestamp, character length, sentiment, and confidence logging for drift monitoring.

---

## How to Run in Google Colab

1. **Open the Notebook:** Upload `Lesson_10_assignment.ipynb` to [Google Colab](https://colab.research.google.com/) (or open directly via GitHub).
2. **Enable GPU Acceleration (Recommended for Task 4):**
   * Navigate to **Runtime > Change runtime type > Hardware accelerator > T4 GPU**.
3. **Run All Cells Sequentially:**
   * Click **Runtime > Run all**.
   * Task 1 automatically installs required dependencies (`gensim`, `transformers`, `scikit-learn`, `seaborn`, `matplotlib`) and fetches `amazon_alexa.tsv` (with an interactive file-upload fallback if needed).

---

## Quick API Usage Example (Task 6B)

Once Task 6B has been executed, the FastAPI service accepts JSON payloads at `/predict`:

```json
// Request: POST /predict
{
  "review_text": "Love my Echo Dot! Great sound and super easy to set up."
}

// Response: 200 OK
{
  "timestamp": "2026-11-28T20:55:00.123456",
  "char_length": 56,
  "predicted_sentiment": "Positive",
  "confidence": 0.9842
}
```