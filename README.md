# 🛡️ HateGuard — Hate Speech Detection System

A Machine Learning–based **Hate Speech Detection System** that classifies social media tweets into three categories: **Hate Speech**, **Offensive Language**, and **Clean/Neutral**. It uses NLP preprocessing, TF-IDF feature extraction, and a Naive Bayes classifier, wrapped in an interactive **Streamlit** web app that simulates a social media feed.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Pipeline](#-pipeline)
- [Model Details](#-model-details)
- [Classification Labels](#-classification-labels)
- [Results](#-results)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 📖 Overview

Online hate speech and offensive language are growing problems on social media platforms. **HateGuard** is an automated content moderation tool that detects and flags harmful tweets in real time. The system processes raw tweets through NLP cleaning, converts them into numerical features using TF-IDF, and classifies them using a trained Multinomial Naive Bayes model. A Streamlit-based GUI presents results in a user-friendly social media feed simulation with color-coded warnings.

---

## ✨ Features

- 🧹 **Text Preprocessing** — Lowercasing, URL/mention/RT removal, special character stripping, stopword removal, and lemmatization
- 📊 **TF-IDF Feature Extraction** — 5,000 features with unigrams + bigrams
- 🤖 **Naive Bayes Classification** — MultinomialNB trained on labeled tweet data
- 🖥️ **Interactive Web App** — Streamlit GUI simulating a social media feed
- 📱 **Post-by-Post Analysis** — Analyze individual posts with click of a button
- ✍️ **Custom Input** — Type your own text and get instant classification
- 🎨 **Color-Coded Warnings** — Red (hate), Orange (offensive), Green (safe)
- 📦 **Pre-trained Models** — Pickle-saved model & vectorizer for instant deployment

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.x |
| **NLP** | NLTK (stopwords, WordNet lemmatizer, tokenizer) |
| **ML Framework** | scikit-learn (TF-IDF, Multinomial Naive Bayes) |
| **Data Handling** | Pandas |
| **Web GUI** | Streamlit |
| **Model Storage** | Pickle (`.pkl`) |

---

## 📁 Project Structure

```
HateGuard/
│
├── text_preprocessing.py        # Step 1: Clean & preprocess raw tweets (NLP)
├── tfidf_feature_extraction.py  # Step 2: TF-IDF feature extraction (exploration)
├── train_model.py               # Step 3: Train Naive Bayes model & save .pkl files
├── app.py                       # Step 4: Streamlit web app (GUI)
│
├── raw_tweets_dataset.csv       # Original labeled tweet dataset (input)
├── cleaned_tweets.csv           # Preprocessed tweets (output of Step 1)
├── sample_social_feed.csv       # 300 sample tweets with usernames (for GUI)
│
├── hate_speech_nb_model.pkl     # Trained Multinomial Naive Bayes model
├── tfidf_vectorizer.pkl         # Fitted TF-IDF vectorizer
│
└── README.md                    # Project documentation
```

---

## 📥 Installation

### 1. Clone or Download the Project
```bash
# If using git
git clone <repository-url>
cd HateGuard
```

### 2. Install Required Libraries
```bash
pip install pandas scikit-learn nltk streamlit pickle-mixin
```

### 3. Download NLTK Resources (Automatic)
The scripts auto-download required NLTK resources on first run:
- `stopwords`
- `wordnet`
- `omw-1.4`
- `punkt`

---

## 🚀 Usage

### Option A: Run the Full Pipeline from Scratch

#### Step 1 — Preprocess Raw Tweets
```bash
python text_preprocessing.py
```
- 📥 Input: `raw_tweets_dataset.csv`
- 📤 Output: `cleaned_tweets.csv`

#### Step 2 — Train the Model
```bash
python train_model.py
```
- 📥 Input: `cleaned_tweets.csv`
- 📤 Output: `hate_speech_nb_model.pkl` + `tfidf_vectorizer.pkl`
- 📊 Prints accuracy, confusion matrix, and classification report

#### Step 3 — Launch the Web App
```bash
streamlit run app.py
```
- 🌐 Opens in your browser at `http://localhost:8501`

### Option B: Use Pre-trained Models Directly
If `hate_speech_nb_model.pkl` and `tfidf_vectorizer.pkl` already exist, skip Steps 1 & 2 and run:
```bash
streamlit run app.py
```

---

## 🔄 Pipeline

```
┌─────────────────────┐     ┌──────────────────────┐     ┌─────────────────────┐     ┌────────────────┐
│  raw_tweets_dataset │ ──▶ │ text_preprocessing.py │ ──▶ │   cleaned_tweets    │ ──▶ │ train_model.py │
│       .csv          │     │  (clean, lemmatize)   │     │       .csv          │     │  (TF-IDF + NB) │
└─────────────────────┘     └──────────────────────┘     └─────────────────────┘     └───────┬────────┘
                                                                                             │
                                                    ┌────────────────────────────────────────┘
                                                    ▼
                                          ┌─────────────────────┐
                                          │  hate_speech_nb_model│
                                          │       .pkl           │
                                          │  tfidf_vectorizer.pkl│
                                          └─────────┬───────────┘
                                                    │
                                                    ▼
                                          ┌─────────────────┐
                                          │     app.py      │
                                          │  (Streamlit GUI) │
                                          └─────────────────┘
```

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| **Algorithm** | Multinomial Naive Bayes |
| **Feature Extraction** | TF-IDF Vectorizer |
| **Max Features** | 5,000 |
| **N-gram Range** | Unigrams + Bigrams (1, 2) |
| **Train/Test Split** | 80% / 20% |
| **Random State** | 42 |
| **Preprocessing** | Lowercase, URL removal, @mention removal, RT removal, special char removal, stopword removal, lemmatization |

---

## 🏷️ Classification Labels

| Class ID | Label | Icon | Color | Description |
|----------|-------|------|-------|-------------|
| `0` | Hate Speech | 🚨 | Red | Content promotes hate, violence, or discrimination |
| `1` | Offensive Language | ⚠️ | Orange | Content contains profanity or inappropriate language |
| `2` | Clean / Neutral | ✅ | Green | Content is safe, respectful, and appropriate |

---

## 📊 Results

After training the model with `train_model.py`, the following metrics are displayed:

- **Accuracy Score** — Overall prediction accuracy
- **Confusion Matrix** — True vs predicted label breakdown
- **Classification Report** — Precision, recall, F1-score per class

> Run `python train_model.py` to view the latest evaluation metrics.

---

## 🔮 Future Improvements

- 🔄 Compare with other models (SVM, Logistic Regression, BERT)
- 🌍 Add multi-language support
- 📈 Real-time Twitter API integration
- 🖼️ Expand to detect hate speech in images/memes
- 📊 Add dashboard with analytics & visualizations
- ⚡ Deploy on cloud (AWS/GCP/Heroku)
- 🔍 Add explainability (show which words triggered classification)

---

## 📄 License

This project is created for educational and research purposes. Feel free to use and modify it.

---

## 👤 Author

**HateGuard** — Hate Speech Detection System  
Built with ❤️ using Python, NLTK, scikit-learn, and Streamlit.