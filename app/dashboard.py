# import sys
# import os

# # Add project root directory to Python path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
from src.predict import predict
from src.cleaning import clean_text
from src.preprocessing import preprocess_text
# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).parent.parent))

# Load dataset
df = pd.read_csv("data/raw/social_media_raw.csv")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# Input
user_input = st.text_input("Enter text:")

if user_input:
    result = predict(user_input, clean_text, preprocess_text)
    st.write(f"Sentiment: {result}")

# Chart
sentiment_counts = df["sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]

fig = px.pie(sentiment_counts, names="Sentiment", values="Count", title="Sentiment Distribution")
st.plotly_chart(fig)

# Bar chart
fig2 = px.bar(sentiment_counts, x="Sentiment", y="Count", title="Sentiment Count")
st.plotly_chart(fig2)