# main.py

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from src.cleaning import clean_text
from src.preprocessing import preprocess_text
from src.feature_engineering import create_vectorizer
from src.model import train_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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


# --------------------------------------------------
# STEP 5: Feature Extraction (TF-IDF)
# --------------------------------------------------
print("Applying TF-IDF vectorization...")
vectorizer = create_vectorizer()
X = vectorizer.fit_transform(df["processed_text"])
y = df["sentiment"]

# Save vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")


# --------------------------------------------------
# STEP 6: Model Training
# --------------------------------------------------
print("Training model...")
model, X_test, y_test = train_model(X, y)
print("Model trained successfully!\n")

# --------------------------------------------------
# STEP 7: Prediction & Evaluation
# --------------------------------------------------
print("\nEvaluating model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.2f}\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

# --------------------------------------------------
# STEP 8: Save Outputs
# --------------------------------------------------
os.makedirs("outputs", exist_ok=True)

# Save predictions
results_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})
results_df.to_csv("outputs/predictions.csv", index=False)

# Save metrics
with open("outputs/model_metrics.txt", "w") as f:
    f.write(f"Accuracy: {accuracy:.2f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred))
    f.write("\nConfusion Matrix:\n")
    f.write(str(confusion_matrix(y_test, y_pred)))
    
# Plot confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Negative", "Neutral", "Positive"],
            yticklabels=["Negative", "Neutral", "Positive"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

# Save image
plt.savefig("outputs/confusion_matrix.png")

plt.show()

print("\nAll outputs saved in 'outputs/' folder.")
print("\nPipeline execution completed successfully 🚀")
