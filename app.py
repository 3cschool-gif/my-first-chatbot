import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# 1) Load the sentences
data = pd.read_csv("chatbot_english.csv")

# 2) Turn words into numbers
counter = CountVectorizer()
numbers = counter.fit_transform(data["text"])

# 3) Train the brain
model = LogisticRegression()
model.fit(numbers, data["intent"])

# 4) Write your own replies
replies = {
    "greeting": "Hello, human!",
    "goodbye": "Bye! Come back soon!",
    "joke": "Why was the math book sad? Too many problems!",
    "homework": "Let's do it step by step!",
    "games": "How about hide and seek?",
}

# 5) Make the web page
st.title("Robo")
message = st.text_input("Say something:")

if message:
    numbers = counter.transform([message])
    intent = model.predict(numbers)[0]
    st.write(replies[intent])
