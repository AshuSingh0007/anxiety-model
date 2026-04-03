import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
MAIN_FOLDER = Path(os.getcwd())
AU_DATA_FOLDER = MAIN_FOLDER / "collected_csvs"
LABELS_FILE = MAIN_FOLDER / "summary_3.csv"

# Expanded AU list for better feature representation
ANXIETY_AUS = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r',
    'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r',
    'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU28_r', 'AU45_r'
]

# Hyperparameters
CHUNK_LENGTH = 30  # frames per sequence
STRIDE = 5  # stride for sliding window
BATCH_SIZE = 32
INITIAL_LR = 0.0003
EPOCHS = 100  # Maximum epochs, but early stopping will stop earlier
PATIENCE = 20  # Stop if no improvement for 20 epochs
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================
# DATA LOADING
# ============================================
def load_and_preprocess_data():
    """Load all CSV files and preprocess AU data"""
    print("=" * 60)
    print("📊 STEP 1: Loading and Preprocessing Data")
    print("=" * 60)
    
    # Load labels
    labels_df = pd.read_csv(LABELS_FILE)
    labels_df = labels_df.dropna()
    labels_df["video_id"] = labels_df["video_id"].str.replace(".csv", "", regex=False)
    
    print(f"✅ Loaded {len(labels_df)} label entries")
    print(labels_df["anxiety_level"].value_counts())
    
    label_map = dict(zip(labels_df["video_id"], labels_df["anxiety_level"]))
    
    # Load AU data
    all_data = {}
    missing_aus = []
    
    for csv_file in AU_DATA_FOLDER.glob("*.csv"):
        vid = csv_file.stem
        
        if vid not in label_map:
            continue
            
        try:
            df = pd.read_csv(csv_file)
            
            # Check available AUs
            available_aus = [au for au in ANXIETY_AUS if au in df.columns]
            
            if len(available_aus) < 10:
                missing_aus.append((vid, len(available_aus)))
                continue
            
            # Extract AU data
            au_data = df[available_aus].fillna(0).values
            
            all_data[vid] = {
                "data": au_data,
                "label": label_map[vid],
                "aus": available_aus
            }
            
        except Exception as e:
            print(f"⚠️ Error loading {vid}: {e}")
            continue
    
    print(f"✅ Loaded {len(all_data)} valid videos")
    if missing_aus:
        print(f"⚠️ Skipped {len(missing_aus)} videos with insufficient AUs")
    
    # Normalize data
    print("\n🔄 Normalizing AU data...")
    all_values = np.vstack([v["data"] for v in all_data.values()])
    scaler = StandardScaler()
    scaler.fit(all_values)
    
    for vid in all_data:
        all_data[vid]["data"] = scaler.transform(all_data[vid]["data"])
    
    # Get common AUs across all files
    common_aus = list(set.intersection(*[set(v["aus"]) for v in all_data.values()]))
    print(f"📈 Using {len(common_aus)} common AUs: {common_aus[:5]}...")
    
    return all_data, common_aus, scaler

# ============================================
# SEQUENCE CREATION
# ============================================
def create_sequences(data, chunk_length=CHUNK_LENGTH, stride=STRIDE):
    """Create overlapping sequences from videos"""
    print("\n" + "=" * 60)
    print("🔄 STEP 2: Creating Sequences")
    print("=" * 60)
    
    X, y, video_ids = [], [], []
    label_map = {'mild': 0, 'moderate': 1, 'severe': 2}
    
    for vid, item in data.items():
        seq = item["data"]
        label = label_map[item["label"]]
        
        # Create overlapping windows
        for start in range(0, len(seq) - chunk_length + 1, stride):
            window = seq[start:start + chunk_length]
            X.append(window)
            y.append(label)
            video_ids.append(vid)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    
    print(f"✅ Created {len(X)} sequences")
    print(f"   Shape: {X.shape}")
    print(f"   Original distribution: {Counter(y)}")
    
    return X, y, video_ids

# ============================================
# ENHANCED AUGMENTATION
# ============================================
def augment_data(X, y, target_ratio=0.8):
    """Enhanced augmentation with multiple noise levels"""
    print("\n" + "=" * 60)
    print("⚕️ STEP 3: Medical Noise Augmentation")
    print("=" * 60)
    
    X_aug, y_aug = list(X), list(y)
    
    # Count current distribution
    counts = Counter(y)
    max_count = max(counts.values())
    target = int(max_count * target_ratio)  # Don't fully balance to avoid overfitting
    
    print(f"Current distribution: {counts}")
    print(f"Target per class: {target}")
    
    # Augment minority classes
    for cls in [1, 2]:  # moderate and severe
        cls_mask = y == cls
        cls_data = X[cls_mask]
        current = len(cls_data)
        
        if current == 0 or current >= target:
            continue
        
        needed = target - current
        multiplier = int(np.ceil(needed / current))
        
        print(f"\nClass {cls}: {current} → {target} (+{needed})")
        
        for seq in cls_data:
            for aug_idx in range(multiplier):
                # Multiple noise levels for diversity
                noise_level = np.random.uniform(0.003, 0.012)
                noise = np.random.normal(0, noise_level, seq.shape)
                
                # Small scaling (within 5%)
                scale = np.random.uniform(0.96, 1.04)
                
                augmented = (seq + noise) * scale
                X_aug.append(augmented)
                y_aug.append(cls)
    
    X_aug = np.array(X_aug)
    y_aug = np.array(y_aug)
    
    print(f"\n✅ After augmentation: {Counter(y_aug)}")
    
    return X_aug, y_aug

# ============================================
# ADVANCED MODEL ARCHITECTURE
# ============================================
class AttentionLayer(layers.Layer):
    """Self-attention mechanism for better sequence understanding"""
    def __init__(self):
        super(AttentionLayer, self).__init__()
        
    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, inputs):
        # inputs shape: (batch, time, features)
        e = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(e, axis=1)
        output = tf.reduce_sum(inputs * a, axis=1)
        return output

def build_enhanced_model(input_shape, num_classes=3):
    """Build enhanced BiLSTM model with attention"""
    inputs = tf.keras.Input(shape=input_shape, name='au_input')
    
    # Masking layer for padded values
    x = layers.Masking(mask_value=0.0)(inputs)
    
    # Feature extraction with multiple kernel sizes
    conv1 = layers.Conv1D(64, kernel_size=7, activation='relu', padding='same')(x)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Dropout(0.25)(conv1)
    
    conv2 = layers.Conv1D(64, kernel_size=5, activation='relu', padding='same')(x)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.Dropout(0.25)(conv2)
    
    conv3 = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.Dropout(0.25)(conv3)
    
    # Concatenate multi-scale features
    x = layers.Concatenate()([conv1, conv2, conv3])
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # First BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3,
                   kernel_regularizer=l2(0.001))
    )(x)
    x = layers.Dropout(0.3)(x)
    
    # Second BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=True, dropout=0.3, recurrent_dropout=0.3,
                   kernel_regularizer=l2(0.001))
    )(x)
    x = layers.Dropout(0.3)(x)
    
    # Attention mechanism
    attention = AttentionLayer()(x)
    
    # Dense layers with regularization
    x = layers.Dense(64, activation='relu', kernel_regularizer=l2(0.005))(attention)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(32, activation='relu', kernel_regularizer=l2(0.005))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name='enhanced_bilstm_attention')
    
    return model

# ============================================
# ADVANCED CALLBACKS WITH PROPER EARLY STOPPING
# ============================================
def get_callbacks():
    """Create advanced callbacks for better training with early stopping"""
    
    # Early stopping with patience - STOPS TRAINING when no improvement
    early_stopping = callbacks.EarlyStopping(
        monitor='val_accuracy',  # Monitor validation accuracy
        patience=PATIENCE,        # Stop if no improvement for 20 epochs
        restore_best_weights=True, # Restore weights from best epoch
        verbose=1,                # Print when stopping
        mode='max'                # We want to maximize accuracy
    )
    
    # Reduce learning rate on plateau
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-7,
        verbose=1,
        mode='min'
    )
    
    # Model checkpoint
    model_checkpoint = callbacks.ModelCheckpoint(
        'best_anxiety_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    )
    
    # Custom callback to print progress
    class ProgressCallback(callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if epoch % 5 == 0:
                print(f"\n📈 Epoch {epoch+1}: Train Acc = {logs.get('accuracy'):.4f}, "
                      f"Val Acc = {logs.get('val_accuracy'):.4f}, "
                      f"LR = {tf.keras.backend.get_value(self.model.optimizer.learning_rate):.6f}")
            
            # Show warning when approaching patience limit
            if hasattr(self, 'best_weights'):
                current_best = self.best
            else:
                self.best = logs.get('val_accuracy')
                
            if logs.get('val_accuracy') <= self.best:
                if not hasattr(self, 'no_improve_count'):
                    self.no_improve_count = 0
                self.no_improve_count += 1
                
                if self.no_improve_count >= PATIENCE - 5:
                    print(f"⚠️  Warning: No improvement for {self.no_improve_count} epochs. "
                          f"Will stop after {PATIENCE} epochs.")
            else:
                self.best = logs.get('val_accuracy')
                self.no_improve_count = 0
    
    callbacks_list = [early_stopping, reduce_lr, model_checkpoint, ProgressCallback()]
    
    return callbacks_list

# ============================================
# VISUALIZATION FUNCTIONS
# ============================================
def plot_training_history(history, save_path=None):
    """Plot and save training history"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Best accuracy highlight
    best_val_acc = max(history.history['val_accuracy'])
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    
    axes[1, 0].plot(history.history['val_accuracy'], color='green', linewidth=2)
    axes[1, 0].axhline(y=best_val_acc, color='red', linestyle='--', 
                       label=f'Best: {best_val_acc:.4f} (Epoch {best_epoch})')
    axes[1, 0].set_title(f'Validation Accuracy Progress\n(Stopped after {len(history.history["val_accuracy"])} epochs)', 
                         fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Summary text
    axes[1, 1].axis('off')
    axes[1, 1].text(0.5, 0.5, 
                   f'Training Summary\n\n'
                   f'Total Epochs Trained: {len(history.history["val_accuracy"])}\n'
                   f'Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)\n'
                   f'Best Epoch: {best_epoch}\n'
                   f'Final Train Accuracy: {history.history["accuracy"][-1]:.4f}\n'
                   f'Final Val Accuracy: {history.history["val_accuracy"][-1]:.4f}\n\n'
                   f'Early Stopping Patience: {PATIENCE}\n'
                   f'Training stopped when no improvement for {PATIENCE} epochs',
                   ha='center', va='center', fontsize=12, transform=axes[1, 1].transAxes)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training history saved to: {save_path}")
    
    plt.show()
    
    return best_val_acc, best_epoch

def plot_confusion_matrix(y_true, y_pred, classes=['mild', 'moderate', 'severe'], save_path=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Confusion matrix saved to: {save_path}")
    
    plt.show()
    
    return cm

# ============================================
# MAIN TRAINING PIPELINE
# ============================================
def main():
    print("=" * 80)
    print("🚀 ENHANCED ANXIETY DETECTION MODEL")
    print("=" * 80)
    print(f"📁 Data folder: {AU_DATA_FOLDER}")
    print(f"📄 Labels file: {LABELS_FILE}")
    print(f"⚙️  Early stopping patience: {PATIENCE} epochs")
    print(f"⚙️  Maximum epochs: {EPOCHS} (will stop early if no improvement)")
    print("=" * 80)
    
    # Create output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = MAIN_FOLDER / f"anxiety_model_results_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    
    # Step 1: Load data
    data, common_aus, scaler = load_and_preprocess_data()
    
    if len(data) == 0:
        print("❌ No data loaded. Exiting.")
        return
    
    # Step 2: Create sequences
    X, y, video_ids = create_sequences(data, chunk_length=CHUNK_LENGTH, stride=STRIDE)
    
    # Step 3: Split data by video ID to prevent leakage
    print("\n" + "=" * 60)
    print("📊 STEP 3: Train/Validation Split")
    print("=" * 60)
    
    unique_videos = list(set(video_ids))
    video_labels = [data[vid]["label"] for vid in unique_videos]
    label_map_inv = {'mild': 0, 'moderate': 1, 'severe': 2}
    video_labels_encoded = [label_map_inv[lbl] for lbl in video_labels]
    
    train_vids, val_vids = train_test_split(
        unique_videos, 
        test_size=TEST_SIZE, 
        stratify=video_labels_encoded,
        random_state=RANDOM_STATE
    )
    
    train_mask = np.array([vid in train_vids for vid in video_ids])
    val_mask = np.array([vid in val_vids for vid in video_ids])
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    X_val = X[val_mask]
    y_val = y[val_mask]
    
    print(f"Train videos: {len(train_vids)}")
    print(f"Val videos: {len(val_vids)}")
    print(f"Train sequences: {len(X_train)}")
    print(f"Val sequences: {len(X_val)}")
    print(f"Train distribution: {Counter(y_train)}")
    print(f"Val distribution: {Counter(y_val)}")
    
    # Step 4: Augment training data
    X_train, y_train = augment_data(X_train, y_train, target_ratio=0.75)
    
    # Step 5: Build model
    print("\n" + "=" * 60)
    print("🏗️ STEP 4: Building Enhanced Model")
    print("=" * 60)
    
    input_shape = X_train.shape[1:]
    model = build_enhanced_model(input_shape, num_classes=3)
    model.summary()
    
    # Step 6: Compile with learning rate schedule
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=INITIAL_LR,
        decay_steps=500,
        decay_rate=0.9,
        staircase=True
    )
    
    optimizer = Adam(learning_rate=lr_schedule)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Step 7: Calculate class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: min(w, 3.0) for i, w in enumerate(class_weights)}
    print(f"Class weights: {class_weight_dict}")
    
    # Step 8: Train model with early stopping
    print("\n" + "=" * 60)
    print("🚀 STEP 5: Training Model with Early Stopping")
    print("=" * 60)
    print(f"📌 Training will stop automatically when validation accuracy")
    print(f"   doesn't improve for {PATIENCE} consecutive epochs.")
    print(f"📌 Maximum {EPOCHS} epochs (but will likely stop earlier).")
    print("=" * 60)
    
    callbacks_list = get_callbacks()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,  # Maximum epochs, but early stopping will stop earlier
        batch_size=BATCH_SIZE,
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Print training summary
    actual_epochs = len(history.history['val_accuracy'])
    print("\n" + "=" * 60)
    print(f"✅ Training completed after {actual_epochs} epochs")
    print(f"   (Early stopping patience: {PATIENCE})")
    print("=" * 60)
    
    # Step 9: Evaluate
    print("\n" + "=" * 60)
    print("📊 STEP 6: Model Evaluation")
    print("=" * 60)
    
    # Final evaluation
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Final Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"📉 Final Validation Loss: {val_loss:.4f}")
    
    # Predictions
    y_pred_probs = model.predict(X_val)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    print("\n📊 Classification Report:")
    print(classification_report(y_val, y_pred, target_names=['mild', 'moderate', 'severe']))
    
    # Confusion matrix
    cm = plot_confusion_matrix(y_val, y_pred, save_path=output_folder / 'confusion_matrix.png')
    
    # Training history
    best_val_acc, best_epoch = plot_training_history(history, save_path=output_folder / 'training_history.png')
    
    # Calculate baseline
    majority_class = Counter(y_val).most_common(1)[0][1]
    baseline_acc = majority_class / len(y_val)
    
    # Final results
    print("\n" + "=" * 80)
    print("📈 FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"Baseline (predict majority class): {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
    print(f"Model Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"Improvement over baseline: {(val_acc - baseline_acc)*100:.2f}%")
    print(f"Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%) at epoch {best_epoch}")
    print(f"Total Epochs Trained: {actual_epochs} / {EPOCHS} (stopped early due to no improvement)")
    
    # Per-class performance
    print("\n🎯 Per-Class Performance:")
    report = classification_report(y_val, y_pred, target_names=['mild', 'moderate', 'severe'], output_dict=True)
    for cls in ['mild', 'moderate', 'severe']:
        if cls in report:
            print(f"   {cls.capitalize()}: Precision={report[cls]['precision']:.3f}, "
                  f"Recall={report[cls]['recall']:.3f}, F1={report[cls]['f1-score']:.3f}")
    
    # Save model
    model.save(output_folder / 'anxiety_model_final.keras')
    print(f"\n💾 Model saved to: {output_folder / 'anxiety_model_final.keras'}")
    
    # Save scaler
    import pickle
    with open(output_folder / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"💾 Scaler saved to: {output_folder / 'scaler.pkl'}")
    
    # Save training summary
    with open(output_folder / 'training_summary.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TRAINING SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total Epochs Trained: {actual_epochs} / {EPOCHS}\n")
        f.write(f"Early Stopping Patience: {PATIENCE}\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.4f} at epoch {best_epoch}\n")
        f.write(f"Final Validation Accuracy: {val_acc:.4f}\n")
        f.write(f"Final Validation Loss: {val_loss:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_val, y_pred, target_names=['mild', 'moderate', 'severe']))
    
    print(f"💾 Training summary saved to: {output_folder / 'training_summary.txt'}")
    
    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print(f"📁 All results saved in: {output_folder}")
    print("=" * 80)
    
    return model, history, best_val_acc

if __name__ == "__main__":
    model, history, best_acc = main()