import pandas as pd
import numpy as np
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

# ================= NEGATION HANDLING =================
# Words that negate the sentiment of the following word
NEGATION_WORDS = {"not", "no", "never", "neither", "nobody", "nothing", "nowhere", "dont", "doesn't", "didn't", "won't", "can't", "couldn't", "shouldn't", "wouldn't"}

def handle_negations(text):
    """
    Prepend 'NEG_' to words that follow negation words to capture negation patterns.
    Example: "I'm not depressed" -> "I'm NEG_depressed"
    This helps TF-IDF learn that 'NEG_depressed' is different from 'depressed'
    """
    words = text.lower().split()
    processed = []
    
    for i, word in enumerate(words):
        # Remove punctuation for negation check but preserve it for next word
        clean_word = re.sub(r'[^a-z0-9\s]', '', word)
        
        # Check if previous word was a negation
        if i > 0:
            prev_clean = re.sub(r'[^a-z0-9\s]', '', words[i-1])
            if prev_clean in NEGATION_WORDS:
                # Prepend NEG_ to indicate negated sentiment
                processed.append(f"NEG_{word}")
            else:
                processed.append(word)
        else:
            processed.append(word)
    
    return " ".join(processed)

# ================= LOAD DATA =================
CSV_PATH = "../dataset/mental_health_sentiment.csv"

df = pd.read_csv(CSV_PATH)

texts = df["statement"].astype(str).tolist()
labels = df["status"].astype(str).tolist()

# Apply negation handling to all texts
texts = [handle_negations(text) for text in texts]

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ================= TF-IDF =================
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 3),   # Increased to trigrams to capture "not very depressed" patterns
    max_features=5000,
    min_df=2,             # Ignore terms appearing in less than 2 documents
    max_df=0.8            # Ignore terms appearing in >80% of documents
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ================= MODEL =================
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"  # prevents domination
)

model.fit(X_train_vec, y_train)

# ================= TEST =================
y_pred = model.predict(X_test_vec)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ================= SAVE =================
joblib.dump(model, "../model/text_stress_model.pkl")
joblib.dump(vectorizer, "../model/tfidf_vectorizer.pkl")

print("\nModel & vectorizer saved successfully.")
