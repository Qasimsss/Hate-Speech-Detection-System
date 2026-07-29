# ================================
# Task 2: Text Preprocessing (NLP)
# ================================

import pandas as pd
import re
import nltk

# --------- Download NLTK resources (run once) ---------
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --------- Load CSV file ---------
df = pd.read_csv("raw_tweets_dataset.csv")   # <-- change file name

# --------- Setup stopwords & lemmatizer ---------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# --------- Text Cleaning Function ---------
def clean_text(text):
    # convert to string (safety)
    text = str(text)

    # 1. lowercase
    text = text.lower()

    # 2. remove urls
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # 3. remove usernames (@user)
    text = re.sub(r'@\w+', '', text)

    # 4. remove RT
    text = re.sub(r'\brt\b', '', text)

    # 5. remove special characters & numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # 6. tokenization
    tokens = text.split()

    # 7. remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # 8. lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# --------- Apply cleaning on tweet column ---------
df['clean_tweet'] = df['tweet'].apply(clean_text)

# --------- Check result ---------
print(df[['tweet', 'clean_tweet']].head())

# --------- Save cleaned dataset ---------
df.to_csv("cleaned_tweets.csv", index=False)

print("\n✅ Text preprocessing completed successfully!")
