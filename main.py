# main.py

import os
import pandas as pd

from src.cleaning import clean_text
from src.preprocessing import preprocess_text

# Path to dataset
DATA_PATH = "data/raw/social_media_raw.csv"


# --------------------------------------------------
# STEP 1: Generate dataset if not exists
# --------------------------------------------------
if not os.path.exists(DATA_PATH):
    print("Dataset not found. Generating synthetic dataset...")
    
    from data.generate_data import generate_data
    os.makedirs("data/raw", exist_ok=True)
    
    generate_data()
    print("Dataset generated successfully!\n")
else:
    print("Dataset found. Skipping generation.\n")


# --------------------------------------------------
# STEP 2: Load dataset
# --------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully!\n")


# --------------------------------------------------
# STEP 3: Text Cleaning
# --------------------------------------------------
print("Cleaning text...")
df["clean_text"] = df["text"].apply(clean_text)


# --------------------------------------------------
# STEP 4: Preprocessing
# --------------------------------------------------
print("Preprocessing text...")
df["processed_text"] = df["clean_text"].apply(preprocess_text)
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/social_media_processed.csv", index=False)

print(df.head())
