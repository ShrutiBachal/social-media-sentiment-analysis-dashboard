# 📊 Social Media Sentiment Analysis Dashboard

---

## 🚀 Overview

This project is an **end-to-end Machine Learning application** that analyzes social media text (tweets, comments, reviews) and classifies them into **Positive, Negative, or Neutral sentiments**.

It includes a **complete NLP pipeline** along with an **interactive dashboard built using Streamlit** to visualize insights.

---

## 🎯 Problem Statement

With the rapid growth of social media platforms, companies receive **massive amounts of unstructured textual data** daily.

Manually analyzing this data is:

* Time-consuming ❌
* Inefficient ❌
* Not scalable ❌

👉 This project solves the problem by:

* Automatically analyzing sentiment
* Providing real-time insights
* Helping businesses make data-driven decisions

---

## 🏢 Industry Relevance

This system simulates how real companies like:

* Amazon
* Flipkart
* Zomato
* Swiggy
* Netflix

use sentiment analysis to:

* Monitor customer feedback
* Improve products/services
* Track brand reputation
* Analyze marketing campaigns

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Libraries:**

  * Pandas, NumPy
  * NLTK
  * Scikit-learn
  * TF-IDF Vectorizer
* **Model:** Logistic Regression
* **Visualization:** Plotly, Matplotlib
* **Dashboard:** Streamlit
* **Version Control:** GitHub

---

## 🧱 Project Architecture

```text
Raw Data → Cleaning → Preprocessing → TF-IDF → Model → Prediction → Dashboard → Insights
```

### Pipeline Steps:

1. Data Collection (Synthetic CSV dataset)
2. Text Cleaning (remove noise)
3. NLP Preprocessing (tokenization, stopwords)
4. Feature Extraction (TF-IDF)
5. Model Training (Logistic Regression)
6. Prediction
7. Visualization Dashboard

---

## 📁 Folder Structure

```bash
Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/
├── notebooks/
├── src/
├── models/
├── app/
├── outputs/
├── images/
├── docs/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/your-username/social-media-sentiment-analysis-dashboard.git

# Navigate to project folder
cd social-media-sentiment-analysis-dashboard

# Create virtual environment
python -m venv venv

# Activate environment
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
# Step 1: Generate dataset
python data/generate_data.py

# Step 2: Train model
python main.py

# Step 3: Launch dashboard
streamlit run app/dashboard.py
```

---

## 📊 Dashboard Screenshots

```md
![Dashboard](images/dashboard.png)
![Prediction](images/prediction_example.png)
![Sentiment Distribution](images/sentiment_distribution.png)
![Confusion Matrix](images/confusion_matrix.png)
```

---

## 📈 Results

* Achieved ~85–90% accuracy on synthetic dataset

* Successfully classified sentiments into:

  * Positive 😊
  * Negative 😡
  * Neutral 😐

* Generated:

  * Confusion Matrix
  * Classification Report
  * Interactive Charts

---

## 📊 Key Features

* ✅ End-to-end ML pipeline
* ✅ Real-time sentiment prediction
* ✅ Interactive dashboard
* ✅ Synthetic data simulation (no API required)
* ✅ Beginner-friendly and scalable

---

## 🧠 Learning Outcomes

Through this project, I learned:

* Natural Language Processing (NLP) fundamentals
* Text preprocessing techniques
* Feature extraction using TF-IDF
* Machine Learning model training
* Model evaluation metrics
* Building interactive dashboards
* GitHub project structuring

---

## 👩‍💻 Author

**Shruti Bachal**

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!

---
