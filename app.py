

import streamlit as st

import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

#nltk.download('punkt')
#nltk.download('punkt')
#nltk.download('stopwords')

#tokens = word_tokenize(user_input)
#tokens = text.split()
#stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    tokens = text.split()   # ✅ NO NLTK TOKENIZER
    tokens = [word for word in tokens if word not in stop_words]

    return " ".join(tokens)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))


def predict(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return pred

# UI
st.set_page_config(page_title="Sentiment Analysis App", layout="centered")

st.title("🎬 Movie Review Sentiment Analysis")

user_input = st.text_area("Enter your review:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        result = predict(user_input)
        if result == 1:
            st.success("Positive 😊")
        else:
            st.error("Negative 😡")
