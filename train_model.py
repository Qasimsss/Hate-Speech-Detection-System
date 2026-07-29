# ===============================
# IMPORT LIBRARIES
# ===============================
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# ===============================
# DOWNLOAD NLTK RESOURCES
# ===============================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ===============================
# 1️⃣ LOAD CLEANED DATA
# ===============================
df = pd.read_csv("cleaned_tweets.csv")   # <-- cleaned dataset file
df['clean_tweet'] = df['clean_tweet'].fillna('')

print("Dataset loaded. Shape:", df.shape)
print(df[['clean_tweet', 'class']].head())

# ===============================
# 2️⃣ FEATURE EXTRACTION: TF-IDF
# ===============================
vectorizer = TfidfVectorizer(
    max_features=5000,   # top 5000 words
    ngram_range=(1, 2)   # unigrams + bigrams
)

X = vectorizer.fit_transform(df['clean_tweet'])
y = df['class']

print("\nTF-IDF Feature Matrix Shape:", X.shape)
print("Labels Shape:", y.shape)
print("Sample TF-IDF Features:", vectorizer.get_feature_names_out()[:20])

# ===============================
# 3️⃣ TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ===============================
# 4️⃣ NAIVE BAYES MODEL TRAINING
# ===============================
model = MultinomialNB()
model.fit(X_train, y_train)

# ===============================
# 5️⃣ SAVE MODEL & VECTORIZER (Pickle)
# ===============================
with open("hate_speech_nb_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and Vectorizer saved successfully as 'hate_speech_nb_model.pkl' and 'tfidf_vectorizer.pkl'")

# ===============================
# 6️⃣ PREDICTION & EVALUATION
# ===============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nAccuracy:", accuracy)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

# ===============================
# 7️⃣ SAMPLE TWEET PREDICTION
# ===============================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

sample_tweet = "please sit here"
clean_sample = preprocess_text(sample_tweet)
sample_vector = vectorizer.transform([clean_sample])
prediction = model.predict(sample_vector)[0]

label_map = {0: "Hate Speech", 1: "Offensive Language", 2: "Clean / Neutral"}
print("\nSample Tweet Prediction:", label_map[prediction])
