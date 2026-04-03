import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Masking
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

# -----------------------------
# 1️⃣ Paths and parameters
# -----------------------------

BASE_DIR = os.getcwd()

AU_FOLDER = os.path.join(BASE_DIR, "anxiety_facial_data_training")  # folder containing video CSVs

# ✅ CHANGE THIS LINE - Use a file that exists
LABELS_CSV = 'summary_with_label.csv'  # or 'summary_3.csv'

MAX_SEQ_LEN = 100
BATCH_SIZE = 4
EPOCHS = 50
NUM_CLASSES = 3
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

# -----------------------------
# 2️⃣ Load labels
# -----------------------------
labels_df = pd.read_csv(LABELS_CSV)
video_ids = labels_df['video_id'].tolist()
labels = labels_df['anxiety_level'].tolist()

le = LabelEncoder()
y_encoded = le.fit_transform(labels)
y_categorical = to_categorical(y_encoded, num_classes=NUM_CLASSES)

# -----------------------------
# 3️⃣ Load AU sequences + ΔAU
# -----------------------------
def load_video_sequence_delta(video_id):
    path = os.path.join(AU_FOLDER, f"{video_id}.csv")
    df = pd.read_csv(path)
    au_features = df.values  # shape: (num_frames, num_features)

    # Compute ΔAU (difference along frames)
    delta_au = np.zeros_like(au_features)
    delta_au[1:] = au_features[1:] - au_features[:-1]

    # Concatenate original AU + ΔAU
    combined_features = np.concatenate([au_features, delta_au], axis=1)
    return combined_features  # shape: (num_frames, num_features*2)

X_sequences = [load_video_sequence_delta(vid) for vid in video_ids]

# Pad sequences
X_padded = pad_sequences(X_sequences, maxlen=MAX_SEQ_LEN, dtype='float32', padding='post', truncating='post')

# -----------------------------
# 4️⃣ K-Fold CV
# -----------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

macro_f1_scores = []
acc_scores = []

print("\n==============================")
print("BiLSTM + ΔAU ANXIETY RESULTS")
print("==============================")

for fold, (train_idx, test_idx) in enumerate(skf.split(X_padded, y_encoded), 1):
    X_train, X_test = X_padded[train_idx], X_padded[test_idx]
    y_train, y_test = y_categorical[train_idx], y_categorical[test_idx]

    # -----------------------------
    # 5️⃣ Build BiLSTM model
    # -----------------------------
    model = Sequential()
    model.add(Masking(mask_value=0., input_shape=(MAX_SEQ_LEN, X_padded.shape[2])))
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(32)))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(NUM_CLASSES, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # -----------------------------
    # 6️⃣ Train
    # -----------------------------
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

    # -----------------------------
    # 7️⃣ Evaluate
    # -----------------------------
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    f1 = f1_score(y_true, y_pred, average='macro')
    acc = accuracy_score(y_true, y_pred)
    macro_f1_scores.append(f1)
    acc_scores.append(acc)

    print(f"Fold {fold} | Macro-F1 = {f1:.3f} | Accuracy = {acc:.3f}")
    print(confusion_matrix(y_true, y_pred))
    print("-" * 40)

print("Average Macro-F1 :", np.mean(macro_f1_scores))
print("Average Accuracy:", np.mean(acc_scores))