import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from scipy.fft import fft

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from catboost import CatBoostClassifier


# ==============================
# 1. LOAD & PREPROCESS DATA
# ==============================

print("Loading and Preprocessing Data...")
df = pd.read_csv("raw.csv")

# Forward fill missing values
df = df.ffill().dropna()

print(f"Data Loaded Successfully! Shape: {df.shape}")


# ==============================
# 2. WINDOWING
# ==============================

def create_windows(data, window_size=100, step_size=50):
    windows, labels = [], []
    numeric_cols = ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']

    for i in range(0, len(data) - window_size, step_size):
        window = data.iloc[i:i + window_size]
        label = window['Label'].mode()[0]

        windows.append(window[numeric_cols].values)
        labels.append(label)

    return np.array(windows), np.array(labels)


# ==============================
# 3. FEATURE EXTRACTION
# ==============================

def extract_features(windows):
    features = []

    for window in windows:
        win_features = []

        for axis in range(window.shape[1]):
            signal = window[:, axis]

            # Statistical Features
            mean_val = np.mean(signal)
            std_val = np.std(signal)
            min_val = np.min(signal)
            max_val = np.max(signal)

            # Fix precision warning for near-constant signals
            if std_val < 1e-6:
                skew_val = 0
                kurt_val = 0
            else:
                skew_val = skew(signal)
                kurt_val = kurtosis(signal)

            win_features.extend([
                mean_val, std_val, min_val, max_val,
                skew_val, kurt_val
            ])

            # Frequency Domain Features
            fft_vals = np.abs(fft(signal))
            half_len = len(fft_vals) // 2

            win_features.extend([
                np.mean(fft_vals[1:half_len]),
                np.max(fft_vals[1:half_len])
            ])

        features.append(win_features)

    return np.array(features)


print("Segmenting data and extracting features...")
windows, labels = create_windows(df)
X_raw = extract_features(windows)

# Replace any remaining NaNs safely
X_raw = np.nan_to_num(X_raw)


# ==============================
# 4. ENCODING & SCALING
# ==============================

le = LabelEncoder()
y_encoded = le.fit_transform(labels)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)


# ==============================
# 5. FEATURE SELECTION
# ==============================

print("Performing Feature Selection...")
selector = SelectKBest(score_func=mutual_info_classif, k=40)
X_selected = selector.fit_transform(X_scaled, y_encoded)


# ==============================
# 6. TRAIN-TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y_encoded,
    test_size=0.20,
    stratify=y_encoded,
    random_state=42
)


# ==============================
# 7. MODEL TRAINING (CatBoost)
# ==============================

print("Training CatBoost Model...")

model = CatBoostClassifier(
    iterations=150,
    depth=6,
    learning_rate=0.1,
    l2_leaf_reg=3,
    random_seed=42,
    verbose=0
)

model.fit(X_train, y_train)


# ==============================
# 8. CROSS VALIDATION
# ==============================

cv_scores = cross_val_score(model, X_selected, y_encoded, cv=5)
print(f"\nCross-Validation Accuracy: {cv_scores.mean():.4f}")


# ==============================
# 9. EVALUATION
# ==============================

y_pred = model.predict(X_test)

print("\nFinal Test Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))


# ==============================
# 10. CONFUSION MATRIX
# ==============================

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.title("Confusion Matrix - HAR (CatBoost)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
