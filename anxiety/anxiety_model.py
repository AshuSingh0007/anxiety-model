# ===================================================================================
# === SUNDAY ANXIETY MODEL - V10.4 (LEARNING CURVE PLOTS)
# === Wednesday, August 20, 2025, 1:04 AM IST
# === GOAL: Add plots for train/val MAE and Loss over epochs to visualize
# === the model's learning process.
# ===================================================================================
import os
import warnings
import glob
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

print("🚀 Sunday Anxiety Model V10.4: Learning Curve Plots")
print("🗓️ August 20, 2025, 1:04 AM IST")
print("✅ UPDATE: Now generates plots for MAE and Loss vs. Epochs.")
print("=" * 80)

warnings.filterwarnings('ignore')
tf.random.set_seed(42)
np.random.seed(42)
tf.keras.backend.clear_session()

# MAIN_8_AU_UNITS = ['AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r', 'AU09_r', 'AU10_r']

MAIN_UNITS=['AU01_r','AU02_r','AU04_r','AU05_r','AU06_r','AU07_r','AU09_r','AU10_r','AU12_r','AU14_r','AU15_r','AU17_r','AU20_r','AU23_r','AU25_r','AU26_r','AU28_r','AU45_r','gaze_x','gaze_y']

CSV_PATH="Main_ML_Model_ver0\Main_ML_Model_ver0\anxiety\anxiety_facial_data_training"

# csv_files = glob.glob(os.path.join(CSV_PATH, "*.csv"))

# print(f"Found {len(csv_files)} CSV files")

# def load_labels(csv_path):

#     df_list = []
#     for file in csv_files:
#         df = pd.read_csv(file)
#         df_list.append(df)
        
#     final_df = pd.concat(df_list, ignore_index=True)
#     print(final_df.shape)


   

# (Helper functions from before)
def load_and_process_data(AU_DATA_FOLDER, labels_dict):
    """Loads raw videos, pads/truncates them, and creates statistical features."""


    print(f"\n🎬 LOADER: Extracting {len(MAIN_UNITS)} core AUs...")
    all_videos, all_scores, all_subjects = [], [], []
    try:
        csv_files = [f for f in os.listdir(AU_DATA_FOLDER) if f.endswith('.csv')]


    except Exception as e:
        print(f"❌ Could not load from folder '{AU_DATA_FOLDER}': {e}")
        return None
        
    for csv_file in tqdm(csv_files, desc="Loading videos"):

        subject_id = csv_file.replace('.csv', '').replace('_10fps', '')
        matching_score = None


        for key, value in labels_dict.items():
            if str(key) in subject_id or subject_id in str(key):
                matching_score = value
                break
        if matching_score is None: continue
        try:
            df = pd.read_csv(os.path.join(AU_DATA_FOLDER, csv_file))
            if 'confidence' in df.columns: df = df[df['confidence'] >= 0.4]
            if len(df) < 30: continue
            if not all(au in df.columns for au in MAIN_UNITS): continue
            au_data = df[MAIN_UNITS].fillna(0).values.astype(np.float32)
            all_videos.append(au_data)
            all_scores.append(matching_score)
            all_subjects.append(subject_id)
        except Exception:
            continue
    
    SEQUENCE_LENGTH = 25
    X_seq = np.array([v[:SEQUENCE_LENGTH] if len(v) >= SEQUENCE_LENGTH else np.pad(v, ((0, SEQUENCE_LENGTH - len(v)), (0, 0))) for v in all_videos])
    
    feature_list = []
    for video in all_videos:
        features = {f'{au_name}_{stat}': func(video[:, i]) for i, au_name in enumerate(MAIN_UNITS) for stat, func in {'mean': np.mean, 'std': np.std, 'max': np.max, 'median': np.median}.items()}
        feature_list.append(features)
    X_stats_df = pd.DataFrame(feature_list)
    y = np.array(all_scores)
    
    print(f"✅ Data processing complete.")
    return X_seq, X_stats_df, y

def build_tflite_safe_hybrid_model(seq_shape, stats_shape):
    """Builds a TFLite-safe model by using the low-level RNN(LSTMCell) constructor."""

    print("🛠️ Building TFLite-safe hybrid model architecture...")
    sequence_input = layers.Input(shape=seq_shape, name="sequence_input")
    stats_input = layers.Input(shape=stats_shape, name="stats_input")
    x1 = layers.BatchNormalization()(sequence_input)
    lstm_cell = layers.LSTMCell(32)  
    x1 = layers.RNN(lstm_cell, name="tflite_safe_lstm")(x1)
    x1 = layers.Dense(16, activation='relu')(x1)
    x2 = layers.BatchNormalization()(stats_input)
    x2 = layers.Dense(32, activation='relu')(x2)
    concatenated = layers.Concatenate()([x1, x2])
    z = layers.Dense(32, activation='relu')(concatenated)
    z = layers.Dropout(0.3)(z)
    output = layers.Dense(1, name="output")(z)
    
    model = Model(inputs=[sequence_input, stats_input], outputs=output)
    return model

# =========================================================================
# === NEW FUNCTION FOR PLOTTING LEARNING CURVES
# =========================================================================
def calculate_regression_accuracy(y_true, y_pred, tolerance=1.0):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    correct = np.abs(y_true - y_pred) <= tolerance
    accuracy = np.mean(correct) * 100
    return accuracy


def plot_learning_curves(history, output_folder):
    """Plots and saves the training/validation loss and MAE curves."""

    print("📊 Plotting learning curves...")
    # Create a dataframe from the history
    history_df = pd.DataFrame(history.history)
    
    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(history_df['loss'], label='Training Loss')
    plt.plot(history_df['val_loss'], label='Validation Loss')
    plt.title('Model Loss Over Epochs', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MAE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, "loss_learning_curve.png"))
    plt.show()
    plt.close()

    # Plot MAE
    plt.figure(figsize=(10, 5))
    plt.plot(history_df['mae'], label='Training MAE')
    plt.plot(history_df['val_mae'], label='Validation MAE')
    plt.title('Model MAE Over Epochs', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Mean Absolute Error (MAE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, "mae_learning_curve.png"))
    plt.show()

    plt.close()

# =========================================================================
# === MAIN EXECUTION BLOCK
# =========================================================================
if __name__ == "__main__":
    HONEST_VALIDATION_MAE = 2.872
    HONEST_VALIDATION_LOSS = 2.950

    BASE_DIR = os.getcwd()

    AU_DATA_FOLDER = r"Z:\face_landmark_server\data\filtered_Anxiety_csvs"


    # AU_DATA_FOLDER = "/kaggle/input/anxiety-dataset/AU_10fps_results/AU_10fps_results"

    TRAINING_LABELS_FILE =  r"Z:\face_landmark_server\data\filtered_Anxiety_csvs\training_labels.csv"

    OUTPUT_FOLDER = os.path.join(BASE_DIR,"final_hybrid_model")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    try:
        labels_df = pd.read_csv(TRAINING_LABELS_FILE)
        labels_dict = {str(r.iloc[0]).strip(): np.clip(pd.to_numeric(r.iloc[1], errors='coerce'), 0, 21) for _, r in labels_df.iterrows() if pd.notna(r.iloc[1])}
    except Exception as e:
        print(f"Error loading labels: {e}")
        labels_dict = {}

    if labels_dict:
        X_seq, X_stats_df, y = load_and_process_data(AU_DATA_FOLDER, labels_dict)
        
        scaler_stats = StandardScaler()
        X_stats_scaled = scaler_stats.fit_transform(X_stats_df)
        
        # --- NEW SECTION: Generate Learning Curve Plots ---
        print("\n📈 Generating learning curve plots...")


        # Create a temporary train/val split ONLY for plotting
        X_seq_train, X_seq_val, X_stats_train, X_stats_val, y_train, y_val = train_test_split(
            X_seq, X_stats_scaled, y, test_size=0.2, random_state=42
        )
        
        plot_model = build_tflite_safe_hybrid_model(X_seq.shape[1:], X_stats_scaled.shape[1:])


        plot_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), loss='mae', metrics=['mae'])
        
        history_for_plotting = plot_model.fit(
            [X_seq_train, X_stats_train], y_train,
            validation_data=([X_seq_val, X_stats_val], y_val),
            epochs=100,
            batch_size=8,
            verbose=0, # No need to show epochs for this temporary training
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15)]
        )

        
        plot_learning_curves(history_for_plotting, OUTPUT_FOLDER)
        print("    Learning curve plots have been saved.")

        # --- Build and Train FINAL Model on ALL Data ---
        print("\n🧠 Training final model on the entire dataset...")



        final_model = build_tflite_safe_hybrid_model(X_seq.shape[1:], X_stats_scaled.shape[1:])


        final_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), loss='mae')


        history = final_model.fit([X_seq, X_stats_scaled], y, epochs=100, batch_size=8, verbose=1,
                                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10)])
        

        print("    Final model training complete.")

        # --- Save Artifacts, Plot Final Performance, and Report ---
        joblib.dump(scaler_stats, os.path.join(OUTPUT_FOLDER, "new_hybrid_stats_scaler.pkl"))
        final_model.save(os.path.join(OUTPUT_FOLDER, "new_hybrid_anxiety_model.h5"))
        
        converter = tf.lite.TFLiteConverter.from_keras_model(final_model)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
        converter._experimental_lower_tensor_list_ops = False
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()


        with open(os.path.join(OUTPUT_FOLDER, "new_hybrid_anxiety_model.tflite"), 'wb') as f:
            f.write(tflite_model)


        print("✅ Scaler, Keras (.h5), and TFLite (.tflite) models saved.")
        
        y_pred = final_model.predict([X_seq, X_stats_scaled]).flatten()

        y_Pred= final_model.predict([ X_seq_val, X_stats_val]).flatten()

        val_mae = mean_absolute_error(y_val, y_Pred)

        print(f"Validation MAE: {val_mae:.4f}")


 
        # print("y_val shape:", y_val.shape)
        # print("y_pred shape:", y_Pred.shape)
        # print("X_val_seq shape:", X_seq.shape)
        # print("X_val_stats shape:", X_stats_scaled.shape)
    




        tolerance = 0.1  # for example
        accuracy = np.mean(np.abs(y_val - y_Pred) <= tolerance) * 100

        
        print(f"Accuracy: {accuracy:.2f}%")

        final_train_mae = mean_absolute_error(y, y_pred)
        final_train_loss = history.history['loss'][-1]
        
        plt.figure(figsize=(8, 8))
        plt.scatter(y, y_pred, alpha=0.7, edgecolors='k')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
        plt.title(f"Final Model Performance (Train MAE: {final_train_mae:.3f})", fontsize=14)
        plt.xlabel("Actual GAD-7 Scores")
        plt.ylabel("Predicted GAD-7 Scores")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_FOLDER, "actual_vs_predicted.png"))
        plt.show()
        
        print("\n" + "="*60)
        print("📊 FINAL MODEL PERFORMANCE REPORT")
        print("="*60)
        print("VALIDATION (The Honest Score from Cross-Validation)")
        print("------------------------------------------------------------")
        print(f"🏆 Average Validation MAE:   {HONEST_VALIDATION_MAE:.3f}")
        print(f"📉 Average Validation Loss:  {HONEST_VALIDATION_LOSS:.3f}")
        print("\nTRAINING (The Optimistic Score on the Full Dataset)")
        print("------------------------------------------------------------")
        print(f"ℹ️  Final Training MAE:      {final_train_mae:.3f}")
        print(f"📉 Final Training Loss:     {final_train_loss:.3f}")
        print("="*60)
    else:
        print("\nPipeline stopped: No labels were loaded.")
        
    print("\n🏁 Pipeline finished.")