import pandas as pd
import json
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("../dataset/Training.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Save symptom columns
symptom_columns = X.columns.tolist()

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# ML Pipeline
# -----------------------------
pipeline = Pipeline([
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ))
])

pipeline.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
preds = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, preds)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# Save artifacts
# -----------------------------
with open("../model/model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

with open("../model/cols.json", "w") as f:
    json.dump(symptom_columns, f)

print("Model pipeline and metadata saved successfully.")
