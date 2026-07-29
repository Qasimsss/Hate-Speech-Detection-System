import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv("cleaned_tweets.csv")

# Remove missing clean_tweet rows (or fill NaN)
df['clean_tweet'] = df['clean_tweet'].fillna('')

# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Convert text to numbers
X = vectorizer.fit_transform(df['clean_tweet'])
y = df['class']

print("TF-IDF Feature Matrix Shape:", X.shape)
print("Labels Shape:", y.shape)
print("Sample Features:", vectorizer.get_feature_names_out()[:20])
