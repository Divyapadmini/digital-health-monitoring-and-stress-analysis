"""
VOICE STRESS DETECTION (BINARY)
DATASET : CREMA-D
LABELS  : stress / calm
MODEL   : SVM (RBF)
"""

import os
import librosa
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ======================
# CONFIG
# ======================
DATASET_PATH = "../dataset/AudioWAV"
SAMPLE_RATE = 16000

EMOTION_MAP = {
    "ANG": "stress",
    "FEA": "stress",
    "SAD": "stress",
    "DIS": "stress",
    "HAP": "calm",
    "NEU": "calm"
}

MODEL_OUT = "../model/voice_stress_model.pkl"
SCALER_OUT = "../model/voice_stress_scaler.pkl"

# ======================
# FEATURE EXTRACTION
# ======================
def extract_features(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    zcr = librosa.feature.zero_crossing_rate(y)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

    features = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.mean(delta2, axis=1),
        np.mean(zcr, axis=1),
        np.mean(spec_centroid, axis=1)
    ])

    return features

# ======================
# LOAD DATA
# ======================
print("📥 Loading CREMA-D...")

X, y = [], []

for file in os.listdir(DATASET_PATH):
    if not file.endswith(".wav"):
        continue

    parts = file.split("_")
    if len(parts) < 3:
        continue

    emo_code = parts[2]
    if emo_code not in EMOTION_MAP:
        continue

    label = EMOTION_MAP[emo_code]
    path = os.path.join(DATASET_PATH, file)

    try:
        feats = extract_features(path)
        X.append(feats)
        y.append(label)
    except:
        continue

X = np.array(X)
y = np.array(y)

print("✅ Total samples:", len(X))

# ======================
# SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ======================
# SCALE
# ======================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ======================
# TRAIN
# ======================
print("🧠 Training stress classifier...")

model = SVC(
    kernel="rbf",
    C=15,
    gamma="scale",
    probability=True
)

model.fit(X_train, y_train)

# ======================
# EVAL
# ======================
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {acc*100:.2f}%\n")

print("📄 Classification Report:\n")
print(classification_report(y_test, y_pred))

print("📊 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ======================
# SAVE
# ======================
joblib.dump(model, MODEL_OUT)
joblib.dump(scaler, SCALER_OUT)

print("\n💾 Saved:", MODEL_OUT)
