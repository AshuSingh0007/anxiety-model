import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

labels_df = pd.read_csv("training_labels.csv")

labels_df["video_id"] = labels_df["video_id"].astype(str)



BASE_DIR = os.getcwd()

AU_FOLDER = os.path.join(BASE_DIR,"anxiety_facial_data_training")


LABELS_FILE = "training_labels.csv"
N_SPLITS = 5
RANDOM_STATE = 42

# -----------------------------
# LOAD LABELS
# -----------------------------
labels_df = pd.read_csv(LABELS_FILE)

# Keep only what we need
labels_df = labels_df[["video_id", "anxiety_level"]]

# Encode labels: Mild=0, Moderate=1, Severe=2
le = LabelEncoder()
labels_df["y"] = le.fit_transform(labels_df["anxiety_level"])

label_map = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label mapping:", label_map)

# -----------------------------
# FEATURE AGGREGATION FUNCTION
# -----------------------------
def aggregate_au_features(csv_path):
    """
    Takes a frame-level AU CSV
    Returns a single aggregated feature vector
    """
    df = pd.read_csv(csv_path)

    # Drop non-numeric columns if any sneak in
    df = df.select_dtypes(include=[np.number])

    features = {}

    for col in df.columns:
        features[f"{col}_mean"] = df[col].mean()
        features[f"{col}_std"]  = df[col].std()
        features[f"{col}_min"]  = df[col].min()
        features[f"{col}_max"]  = df[col].max()

    return features

# -----------------------------
# BUILD DATASET (X, y)
# -----------------------------
X = []
y = []
video_ids_used = []

for _, row in labels_df.iterrows():
    vid = row["video_id"]
    label = row["y"]

    csv_path = os.path.join(AU_FOLDER, f"{vid}.csv")

    if not os.path.exists(csv_path):
        print(f"Missing AU file for video {vid}, skipping.")
        continue

    feats = aggregate_au_features(csv_path)

    X.append(feats)
    y.append(label)
    video_ids_used.append(vid)

X = pd.DataFrame(X)
y = np.array(y)

print("Final dataset shape:", X.shape)
print("Class distribution:", np.bincount(y))


from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import numpy as np

xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    eval_metric="mlogloss"
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

f1_scores = []
acc_scores = []

print("\n==============================")
print("XGBOOST ANXIETY RESULTS")
print("==============================")

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    xgb_model.fit(X_train, y_train)
    y_pred = xgb_model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average="macro")
    acc = accuracy_score(y_test, y_pred)

    f1_scores.append(f1)
    acc_scores.append(acc)

    print(f"Fold {fold} | Macro-F1 = {f1:.3f} | Accuracy = {acc:.3f}")
    print(confusion_matrix(y_test, y_pred))
    print("-" * 40)

print("Average Macro-F1 :", np.mean(f1_scores))
print("Average Accuracy:", np.mean(acc_scores))

# # -----------------------------
# # MODEL
# # -----------------------------
# model = RandomForestClassifier(
#     n_estimators=300,
#     max_depth=None,
#     min_samples_leaf=2,
#     class_weight="balanced",
#     random_state=RANDOM_STATE,
#     n_jobs=-1
# )

# # -----------------------------
# # CROSS-VALIDATION
# # -----------------------------
# skf = StratifiedKFold(
#     n_splits=N_SPLITS,
#     shuffle=True,
#     random_state=RANDOM_STATE
# )

# f1_scores = []
# acc_scores = []

# print("\n==============================")
# print("ANXIETY DETECTION RESULTS")
# print("==============================")

# for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
#     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#     y_train, y_test = y[train_idx], y[test_idx]

#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)

#     f1 = f1_score(y_test, y_pred, average="macro")
#     acc = accuracy_score(y_test, y_pred)

#     f1_scores.append(f1)
#     acc_scores.append(acc)

#     print(f"Fold {fold} | Macro-F1 = {f1:.3f} | Accuracy = {acc:.3f}")
#     print("Confusion Matrix:")
#     print(confusion_matrix(y_test, y_pred))
#     print("-" * 40)

# print("Average Macro-F1 :", np.mean(f1_scores))
# print("Average Accuracy:", np.mean(acc_scores))
