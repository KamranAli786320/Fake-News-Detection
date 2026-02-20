import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import streamlit as st

# 1️⃣ Load Dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# 2️⃣ Add labels
fake["label"] = 0
true["label"] = 1

# 3️⃣ Combine and shuffle
data = pd.concat([fake, true], axis=0)
data = data.sample(frac=1).reset_index(drop=True)

# 4️⃣ Select features and labels
X = data["text"]
y = data["label"]

# 5️⃣ Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_tf = vectorizer.fit_transform(X_train)
X_test_tf = vectorizer.transform(X_test)

# 7️⃣ Train model
model = LogisticRegression()
model.fit(X_train_tf, y_train)

# 8️⃣ Streamlit App
st.title("Fake News Prediction 🚨")
st.write("Type any news headline or paragraph to check if it's **Fake** or **Real**.")

# Text input
user_input = st.text_area("Enter News Text:")

# Prediction button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        vectorized_input = vectorizer.transform([user_input])
        prediction = model.predict(vectorized_input)[0]
        if prediction == 0:
            st.error("❌ This news is likely **Fake**")
        else:
            st.success("✅ This news is likely **Real**")

# Optional: show accuracy
st.write(f"Model Accuracy: {accuracy_score(y_test, model.predict(X_test_tf)):.2f}")