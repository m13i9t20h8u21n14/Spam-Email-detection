import pandas as pd
import pickle
import tempfile
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# Load dataset
data = pd.read_csv(r"C:\Users\Mithun T P\Documents\languages\python\email_detection\spam_assassin.csv")
X = data["text"]
y = data["target"]

# Vectorize
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = MultinomialNB()
model.fit(X_train, y_train)

# Save to temp (SAFE)
temp_dir = tempfile.gettempdir()
model_path = os.path.join(temp_dir, "spam_model.pkl")

with open(model_path, "wb") as f:
    pickle.dump((model, vectorizer), f)

print("✅ Model saved successfully at:")
print(model_path)
