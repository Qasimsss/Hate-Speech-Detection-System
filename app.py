import streamlit as st
import pandas as pd
import pickle
import re
import random
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Hate Speech Detection",
    page_icon="🛡️",
    layout="centered"
)

# ===============================
# NLTK SETUP
# ===============================
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ===============================
# LOAD MODEL & VECTORIZER
# ===============================
with open("hate_speech_nb_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ===============================
# PREPROCESS FUNCTION
# ===============================
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    # Simple lemmatization without NLTK WordNet to avoid corpus loading issues
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ===============================
# WARNING MESSAGES
# ===============================
def get_warning_message(prediction):
    if prediction == 0:
        return """
        <div style="
            background-color:#ffebee;
            padding:15px;
            border-radius:12px;
            margin-bottom:15px;
            border:2px solid #ff4b4b;
        ">
            <strong style="color:#c62828;font-size:16px;">⚠️ WARNING: Hate Speech Detected</strong>
            <p style="color:#b71c1c;margin-top:8px;">This content violates community guidelines and promotes harm.</p>
            <p style="color:#c62828;margin-top:5px;"><strong>Please promote responsible and respectful communication.</strong></p>
        </div>
        """
    elif prediction == 1:
        return """
        <div style="
            background-color:#fff3e0;
            padding:15px;
            border-radius:12px;
            margin-bottom:15px;
            border:2px solid #ffa500;
        ">
            <strong style="color:#e65100;font-size:16px;">⚠️ CAUTION: Offensive Language Detected</strong>
            <p style="color:#e65100;margin-top:8px;">This content may be inappropriate for some audiences.</p>
            <p style="color:#e65100;margin-top:5px;"><strong>Please consider using more respectful language.</strong></p>
        </div>
        """
    else:
        return """
        <div style="
            background-color:#e8f5e9;
            padding:15px;
            border-radius:12px;
            margin-bottom:15px;
            border:2px solid #2ecc71;
        ">
            <strong style="color:#2e7d32;font-size:16px;">✅ Safe Content</strong>
            <p style="color:#2e7d32;margin-top:8px;">This content appears to be respectful and appropriate.</p>
            <p style="color:#2e7d32;margin-top:5px;"><strong>Thank you for promoting positive communication!</strong></p>
        </div>
        """

# ===============================
# LABEL MAP
# ===============================
label_map = {
    0: ("Hate Speech 🚨", "#ff4b4b"),
    1: ("Offensive ⚠️", "#ffa500"),
    2: ("Clean ✅", "#2ecc71")
}

# ===============================
# LOAD DATASET
# ===============================
df = pd.read_csv("sample_social_feed.csv").reset_index(drop=True)

# ===============================
# TITLE
# ===============================
st.markdown("<h2 style='text-align:center;'>🛡️ Hate Speech Detection System</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Social Media Feed Simulation</p>", unsafe_allow_html=True)
st.write("---")

# ===============================
# SHOW MORE POSTS LOGIC
# ===============================
if 'num_posts' not in st.session_state:
    st.session_state.num_posts = 15  # initially 15 posts

if 'sampled_posts' not in st.session_state:
    st.session_state.sampled_posts = df.sample(50).reset_index(drop=True)

posts_to_show = st.session_state.num_posts
posts = st.session_state.sampled_posts.head(posts_to_show)  # limit to current number of posts

for i, row in posts.iterrows():
    st.markdown(f"""
    <div style="
        background-color:#f9f9f9;
        padding:15px;
        border-radius:12px;
        margin-bottom:15px;
        box-shadow:0 2px 6px rgba(0,0,0,0.1);
    ">
        <strong style="color:#1DA1F2;">{row['username']}</strong>
        <p style="margin-top:8px;color:black;">{row['tweet']}</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize show_result state for this post if not exists
    if f"show_result_{i}" not in st.session_state:
        st.session_state[f"show_result_{i}"] = False

    # BUTTON FOR THIS POST ONLY
    if st.button("Analyze this post", key=f"btn_{i}"):
        clean_text = preprocess_text(row['tweet'])
        vect = vectorizer.transform([clean_text])
        prediction = model.predict(vect)[0]
        label, color = label_map[prediction]
        st.session_state[f"prediction_{i}"] = (label, color)
        st.session_state[f"show_result_{i}"] = True
        st.rerun()

    # Show prediction result if enabled
    if st.session_state.get(f"show_result_{i}") and f"prediction_{i}" in st.session_state:
        label, color = st.session_state[f"prediction_{i}"]
        # Get prediction value from label_map
        prediction_val = None
        for k, v in label_map.items():
            if v[0] == label:
                prediction_val = k
                break
        
        # Show warning message
        st.markdown(get_warning_message(prediction_val), unsafe_allow_html=True)
        
        # Hide button
        if st.button("Hide", key=f"hide_{i}"):
            st.session_state[f"show_result_{i}"] = False
            st.rerun()

# ===============================
# SHOW MORE POSTS BUTTON
# ===============================
if st.session_state.num_posts < len(df):
    if st.button("Show more posts"):
        st.session_state.num_posts += 10
        st.rerun()  # rerun app to show more posts

# ===============================
# USER INPUT SECTION (UNCHANGED)
# ===============================
st.write("---")
st.subheader("✍️ Check Your Own Post")

user_text = st.text_area("Write something like a social media post:")

if st.button("Analyze"):
    if user_text.strip():
        clean_user = preprocess_text(user_text)
        vect = vectorizer.transform([clean_user])
        pred = model.predict(vect)[0]

        # Show warning message
        st.markdown(get_warning_message(pred), unsafe_allow_html=True)
    else:
        st.warning("Please enter some text.")
