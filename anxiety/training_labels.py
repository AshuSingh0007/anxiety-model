import os
import pandas as pd
import numpy as np

# AU_FOLDER = r"Main_ML_Model_ver0\Main_ML_Model_ver0\anxiety\anxiety_facial_data_training"

# OUTPUT_FILE = r"Main_ML_Model_ver0\Main_ML_Model_ver0\anxiety\training_labels.csv"

def gaze_anxiety_raw(df):
    gaze_x = df["gaze_x"]
    gaze_y = df["gaze_y"]

    instability = gaze_x.std() + gaze_y.std()
    restlessness = (
        np.abs(gaze_x.diff()).mean() +
        np.abs(gaze_y.diff()).mean()
    )

    return 0.6 * instability + 0.4 * restlessness


def normalize_minmax(
    series: pd.Series,
    eps: float = 1e-8
) -> pd.Series:
    """
    Min-max normalize a pandas Series to [0, 1].

    Args:
        series (pd.Series): Input numeric data
        eps (float): Small constant to avoid division by zero

    Returns:
        pd.Series: Normalized values in [0, 1]
    """
    series = pd.to_numeric(series, errors="coerce").astype(float)

    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        raise ValueError("Series contains no valid numeric values")

    normalized = (series - min_val) / max(max_val - min_val, eps)

    return normalized.clip(0.0, 1.0)


ANXIETY_AUS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU28_r", "AU45_r"
]


BASE_DIR = os.getcwd()


AU_FOLDER = r"Z:\face_landmark_server\data\filtered_Anxiety_csvs"

OUTPUT_FILE = r"Z:\face_landmark_server\data\filtered_Anxiety_csvs\training_labels.csv"


rows = []

for file in os.listdir(AU_FOLDER):
    if not file.endswith(".csv"):
        continue

    video_id = file.replace(".csv", "")
    path = os.path.join(AU_FOLDER, file)

    # print("Reading CSV:", path)


    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"⚠️ EmptyDataError skipped: {path}")
        continue
    except Exception as e:
        print(f"⚠️ Failed to read {path}: {e}")
        continue

    # print("Columns in file:", file)
    # print(df.columns.tolist())

    # gaze_x = pd.to_numeric(df['gaze_x'], errors="coerce").fillna(0)
    # gaze_y = pd.to_numeric(df['gaze_y'], errors="coerce").fillna(0)

    # df["timestamp_sec"] = pd.to_numeric(df["timestamp"], errors="coerce")

    # df["gaze_speed"] = ( (df["gaze_x"].diff()**2 + df["gaze_y"].diff()**2) ** 0.5) / df["timestamp_sec"].diff().replace(0, 1e-6)

    # df["gaze_speed"] = df["gaze_speed"].fillna(0)
    df.columns = df.columns.str.strip()

    existing_cols = [col for col in ANXIETY_AUS if col in df.columns]




    # Keep only required AUs
    df = df[existing_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # --- Anxiety components ---
    mean_intensity = df.mean().mean()
    variability = df.std().mean()
    activation_freq = (df > 1.0).mean().mean()

  

#     # Gaze instability
#     gaze_variability = gaze_x.std() + gaze_y.std()

#     # Gaze restlessness (frame-to-frame movement)
#     gaze_movement = (
#     gaze_x.diff().abs().mean() +
#     gaze_y.diff().abs().mean()
# )


    # Weighted anxiety score
    anxiety_raw = (
        0.45 * mean_intensity +
        0.35 * activation_freq +
        0.20 * variability
    )

#     anxiety_raw = (

#     0.40 * mean_intensity +     # facial tension
#     0.30 * activation_freq +    # persistence
#     0.15 * variability +        # restlessness (face)
#     0.10 * gaze_variability +   # eye instability
#     0.05 * gaze_movement        # scanning behavior
# )


    rows.append([video_id, anxiety_raw])

labels_df = pd.DataFrame(rows, columns=["video_id", "anxiety_raw"])

print("Anxiety labels before normalization:")
print(labels_df.head()) 

# # Normalize anxiety scores to [0, 1]
# labels_df["anxiety_level"] = normalize_minmax(labels_df["anxiety_raw"])

labels_df["anxiety_level"] = pd.qcut(
    labels_df["anxiety_raw"],
    q=3,
    labels=["Mild", "Moderate", "Severe"]
)

# # Suppose the target column is 'label'
# min_label = labels_df['label'].min()
# max_label = labels_df['label'].max()

# print("Min label:", min_label)
# print("Max label:", max_label)

# # Compute range
# label_range = max_label - min_label
# print("Label range:", label_range)

# Save the final labels
labels_df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Final anxiety labels saved to: {OUTPUT_FILE}")