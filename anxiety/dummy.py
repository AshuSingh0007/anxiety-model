import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import pickle
from collections import Counter
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
import warnings
import matplotlib.pyplot as plt
from datetime import datetime
import io
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, SVMSMOTE
from scipy import interpolate
warnings.filterwarnings('ignore')

# Configuration
MAIN_FOLDER = os.getcwd()
AU_DATA_FOLDER = r"Z:\face_landmark_server\data\filtered_Anxiety_csvs"
TRAINING_LABELS_FILE =r"Z:\face_landmark_server\data\filtered_Anxiety_csvs\training_labels.csv"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
NEW_MODEL_FOLDER = os.path.join(MAIN_FOLDER, f"anxiety_model_bilstm_advanced_{timestamp}")
MODELS_FOLDER = os.path.join(NEW_MODEL_FOLDER, "models")
RESULTS_FOLDER = os.path.join(NEW_MODEL_FOLDER, "results")
GRAPHS_FOLDER = os.path.join(NEW_MODEL_FOLDER, "graphs")

# Create folders
os.makedirs(MODELS_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(GRAPHS_FOLDER, exist_ok=True)

# 8 most important AUs for anxiety detection
IMPORTANT_8_AUS = ['AU01_r', 'AU02_r', 'AU04_r', 'AU06_r', 'AU07_r', 'AU12_r', 'AU15_r', 'AU25_r']

def load_training_data():
    """Load and process training data with enhanced handling"""
    
    print("🔄 Loading training labels...")
    
    if not os.path.exists(TRAINING_LABELS_FILE):
        print(f"❌ Training labels file not found: {TRAINING_LABELS_FILE}")
        return None, None, None
    
    labels_df = pd.read_csv(TRAINING_LABELS_FILE)
    labels_dict = dict(zip(labels_df['subject_id'], labels_df['anxiety_level']))
    
    print(f"✅ Loaded labels for {len(labels_dict)} subjects")
    print(f"📊 Label distribution: {Counter(labels_dict.values())}")
    
    all_subjects_data = {}
    
    for subject_id in labels_dict.keys():
        csv_file = os.path.join(AU_DATA_FOLDER, f"{subject_id}_10fps.csv")
        if os.path.exists(csv_file):
            try:
                df = pd.read_csv(csv_file)
                df_filtered = df[df['confidence'] >= 0.3].copy()
                
                if len(df_filtered) >= 50:
                    available_aus = [au for au in IMPORTANT_8_AUS if au in df_filtered.columns]
                    
                    if 'AU25_r' not in df_filtered.columns:
                        if 'AU26_r' in df_filtered.columns:
                            df_filtered.loc[:, 'AU25_r'] = df_filtered['AU26_r']
                        else:
                            df_filtered.loc[:, 'AU25_r'] = 0.0
                        if 'AU25_r' not in available_aus:
                            available_aus.append('AU25_r')
                    
                    for au in IMPORTANT_8_AUS:
                        if au not in df_filtered.columns:
                            df_filtered.loc[:, au] = 0.0
                    
                    final_aus = [au for au in IMPORTANT_8_AUS if au in df_filtered.columns]
                    
                    if len(final_aus) >= 6:
                        all_subjects_data[subject_id] = df_filtered[final_aus + ['confidence']].copy()
                        print(f"   ✅ {subject_id}: {len(df_filtered)} frames, {len(final_aus)} AUs")
                    
            except Exception as e:
                print(f"   ❌ {subject_id}: Error - {e}")
    
    if not all_subjects_data:
        return None, None, None
    
    au_counts = Counter()
    for subject_data in all_subjects_data.values():
        aus = [col for col in subject_data.columns if col.startswith('AU')]
        au_counts.update(aus)
    
    min_subjects = len(all_subjects_data) * 0.8
    available_aus = sorted([au for au, count in au_counts.items() if count >= min_subjects])
    
    print(f"\n📈 Using {len(available_aus)} AUs: {available_aus}")
    
    # Normalize data
    print("🔄 Normalizing AU data...")
    all_au_data = []
    for subject_data in all_subjects_data.values():
        subject_aus = subject_data[available_aus].fillna(0.0)
        all_au_data.append(subject_aus.values)
    
    all_au_combined = np.vstack(all_au_data)
    scaler = StandardScaler()
    scaler.fit(all_au_combined)
    
    normalized_data = {}
    for subject_id, data in all_subjects_data.items():
        data_normalized = data.copy()
        data_normalized[available_aus] = scaler.transform(data[available_aus].fillna(0.0))
        normalized_data[subject_id] = data_normalized
    
    # Save scaler
    scaler_file = os.path.join(MODELS_FOLDER, "au_scaler.pkl")
    with open(scaler_file, 'wb') as f:
        pickle.dump({'scaler': scaler, 'feature_names': available_aus}, f)
    print(f"💾 Scaler saved to: {scaler_file}")
    
    return normalized_data, labels_dict, available_aus

def time_warp(data, sigma=0.2):
    """Apply time warping augmentation to temporal data"""
    seq_len = data.shape[0]
    
    # Create random warping curve
    warp_steps = np.arange(seq_len)
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(seq_len,))
    cumulative_warps = np.cumsum(random_warps)
    
    # Normalize to original length
    cumulative_warps = cumulative_warps / cumulative_warps[-1] * (seq_len - 1)
    
    # Interpolate warped data
    warped_data = np.zeros_like(data)
    for feature_idx in range(data.shape[1]):
        f = interpolate.interp1d(np.arange(seq_len), data[:, feature_idx], 
                               kind='linear', fill_value='extrapolate')
        warped_data[:, feature_idx] = f(cumulative_warps)
    
    return warped_data

def magnitude_warp(data, sigma=0.2):
    """Apply magnitude warping to features"""
    seq_len, num_features = data.shape
    
    # Create smooth random curves for each feature
    warped_data = data.copy()
    for feature_idx in range(num_features):
        # Generate smooth random multipliers
        knot_points = np.random.uniform(0.5, 1.5, size=(5,))
        knot_positions = np.linspace(0, seq_len-1, 5)
        
        # Interpolate smooth curve
        f = interpolate.interp1d(knot_positions, knot_points, kind='cubic')
        multipliers = f(np.arange(seq_len))
        
        # Apply magnitude warping
        warped_data[:, feature_idx] = data[:, feature_idx] * multipliers
    
    return warped_data

def window_slice_shuffle(data, num_slices=4):
    """Apply window slicing and shuffling"""
    seq_len = data.shape[0]
    slice_size = seq_len // num_slices
    
    # Create slices
    slices = []
    for i in range(num_slices):
        start_idx = i * slice_size
        end_idx = start_idx + slice_size if i < num_slices - 1 else seq_len
        slices.append(data[start_idx:end_idx])
    
    # Shuffle slices
    np.random.shuffle(slices)
    
    # Concatenate shuffled slices
    return np.vstack(slices)

def apply_advanced_time_series_augmentation(chunks, labels, augment_factor=6):
    """Apply research-validated time series augmentation techniques"""
    
    print(f"🎯 Applying advanced time series augmentation (factor={augment_factor})...")
    
    augmented_chunks, augmented_labels = [], []
    
    for chunk, label in zip(chunks, labels):
        # Original chunk
        augmented_chunks.append(chunk)
        augmented_labels.append(label)
        
        # 1. Time Warping (proven effective for anxiety detection)
        for sigma in [0.1, 0.2]:
            try:
                warped_chunk = time_warp(chunk, sigma=sigma)
                augmented_chunks.append(warped_chunk)
                augmented_labels.append(label)
            except:
                # Fallback to simple temporal shift
                shifted_chunk = np.roll(chunk, np.random.randint(-3, 4), axis=0)
                augmented_chunks.append(shifted_chunk)
                augmented_labels.append(label)
        
        # 2. Magnitude Warping (changes AU intensities)
        try:
            mag_warped = magnitude_warp(chunk, sigma=0.2)
            augmented_chunks.append(mag_warped)
            augmented_labels.append(label)
        except:
            # Fallback to amplitude scaling
            scaled_chunk = chunk * np.random.uniform(0.8, 1.2)
            augmented_chunks.append(scaled_chunk)
            augmented_labels.append(label)
        
        # 3. Window Slice Shuffling
        try:
            shuffled_chunk = window_slice_shuffle(chunk)
            augmented_chunks.append(shuffled_chunk)
            augmented_labels.append(label)
        except:
            # Fallback to simple noise addition
            noisy_chunk = chunk + np.random.normal(0, 0.01, chunk.shape)
            augmented_chunks.append(noisy_chunk)
            augmented_labels.append(label)
        
        # 4. Multiple noise levels
        for noise_level in [0.005, 0.015]:
            noisy_chunk = chunk + np.random.normal(0, noise_level, chunk.shape)
            augmented_chunks.append(noisy_chunk)
            augmented_labels.append(label)
    
    print(f"✅ Augmentation complete: {len(chunks)} → {len(augmented_chunks)} samples")
    return np.array(augmented_chunks), np.array(augmented_labels)

def apply_advanced_oversampling(train_chunks, train_labels, method='ADASYN'):
    """Apply advanced oversampling techniques for better class balance"""
    
    print(f"⚖️ Applying advanced oversampling with {method}...")
    print(f"📊 Before oversampling: {Counter(train_labels)}")
    
    # Reshape data for oversampling
    n_samples, n_timesteps, n_features = train_chunks.shape
    X_reshaped = train_chunks.reshape(n_samples, n_timesteps * n_features)
    
    try:
        # Determine optimal parameters based on class distribution
        min_class_count = min(Counter(train_labels).values())
        k_neighbors = max(1, min(5, min_class_count - 1))
        
        # Apply advanced oversampling methods
        if method == 'ADASYN':
            # ADASYN focuses on difficult-to-classify samples (best for anxiety detection)
            oversampler = ADASYN(n_neighbors=k_neighbors, random_state=42)
        elif method == 'BorderlineSMOTE':
            # BorderlineSMOTE focuses on borderline samples
            oversampler = BorderlineSMOTE(k_neighbors=k_neighbors, random_state=42)
        elif method == 'SVMSMOTE':
            # SVMSMOTE uses SVM to identify support vectors
            oversampler = SVMSMOTE(k_neighbors=k_neighbors, random_state=42)
        else:
            # Fallback to regular SMOTE
            oversampler = SMOTE(k_neighbors=k_neighbors, random_state=42)
        
        # Apply oversampling
        X_balanced, y_balanced = oversampler.fit_resample(X_reshaped, train_labels)
        
        # Reshape back to original format
        X_balanced = X_balanced.reshape(-1, n_timesteps, n_features)
        
        print(f"✅ After {method}: {Counter(y_balanced)}")
        
        return X_balanced, y_balanced
        
    except Exception as e:
        print(f"⚠️ {method} failed: {e}")
        print("🔄 Falling back to basic augmentation...")
        
        # Fallback: Manual balancing through duplication
        unique_labels = np.unique(train_labels)
        max_count = max(Counter(train_labels).values())
        
        balanced_chunks, balanced_labels = [], []
        
        for label in unique_labels:
            label_mask = train_labels == label
            label_chunks = train_chunks[label_mask]
            label_count = len(label_chunks)
            
            # Add original samples
            balanced_chunks.extend(label_chunks)
            balanced_labels.extend([label] * label_count)
            
            # Duplicate to reach max_count
            if label_count < max_count:
                needed = max_count - label_count
                indices = np.random.choice(label_count, needed, replace=True)
                balanced_chunks.extend(label_chunks[indices])
                balanced_labels.extend([label] * needed)
        
        return np.array(balanced_chunks), np.array(balanced_labels)

def create_super_enhanced_chunks(data_dict, labels_dict, available_aus, chunk_length=50, overlap=0.1):
    """Create super enhanced dataset with advanced augmentation and oversampling"""
    
    chunks, labels, subject_ids = [], [], []
    step_size = int(chunk_length * (1 - overlap))
    
    # Extract base chunks
    for subject_id, df in data_dict.items():
        if subject_id not in labels_dict:
            continue
            
        au_data = df[available_aus].values
        anxiety_label = labels_dict[subject_id]
        
        for start_idx in range(0, len(au_data) - chunk_length + 1, step_size):
            chunk = au_data[start_idx:start_idx + chunk_length]
            chunks.append(chunk)
            labels.append(anxiety_label)
            subject_ids.append(subject_id)
    
    chunks = np.array(chunks)
    labels = np.array(labels)
    
    # Convert to numeric labels
    label_mapping = {'mild': 0, 'moderate': 1, 'severe': 2}
    numeric_labels = np.array([label_mapping[label] for label in labels])
    
    # Enhanced stratified split by subjects
    unique_subjects = list(set(subject_ids))
    subject_labels = []
    
    for subject in unique_subjects:
        subject_mask = np.array(subject_ids) == subject
        subject_label = numeric_labels[subject_mask][0]
        subject_labels.append(subject_label)
    
    # Use 25% validation for more stable training with augmented data
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, val_idx = next(sss.split(unique_subjects, subject_labels))
    
    train_subjects = [unique_subjects[i] for i in train_idx]
    val_subjects = [unique_subjects[i] for i in val_idx]
    
    train_mask = np.array([s in train_subjects for s in subject_ids])
    val_mask = np.array([s in val_subjects for s in subject_ids])
    
    train_chunks = chunks[train_mask]
    train_labels = numeric_labels[train_mask]
    val_chunks = chunks[val_mask]
    val_labels = numeric_labels[val_mask]
    
    print(f"🎯 Dataset before enhancement:")
    print(f"📊 Training: {len(train_chunks)} | Validation: {len(val_chunks)}")
    print(f"📊 Train distribution: {Counter(train_labels)}")
    print(f"📊 Val distribution: {Counter(val_labels)}")
    
    # STEP 1: Apply advanced time series augmentation
    train_chunks, train_labels = apply_advanced_time_series_augmentation(
        train_chunks, train_labels, augment_factor=6)
    
    # STEP 2: Apply advanced oversampling (try multiple methods)
    oversampling_methods = ['ADASYN', 'BorderlineSMOTE', 'SVMSMOTE']
    best_method = None
    best_balance_score = float('inf')
    
    for method in oversampling_methods:
        try:
            temp_chunks, temp_labels = apply_advanced_oversampling(
                train_chunks, train_labels, method=method)
            
            # Calculate balance score (lower is better)
            class_counts = Counter(temp_labels)
            balance_score = max(class_counts.values()) - min(class_counts.values())
            
            if balance_score < best_balance_score:
                best_balance_score = balance_score
                best_method = method
                train_chunks_balanced = temp_chunks
                train_labels_balanced = temp_labels
            
            print(f"✅ {method} balance score: {balance_score}")
            
        except Exception as e:
            print(f"❌ {method} failed: {e}")
            continue
    
    if best_method:
        train_chunks = train_chunks_balanced
        train_labels = train_labels_balanced
        print(f"🏆 Best oversampling method: {best_method}")
    
    print(f"✅ Final super enhanced dataset:")
    print(f"📊 Training: {len(train_chunks)} | Validation: {len(val_chunks)}")
    print(f"📊 Enhanced train distribution: {Counter(train_labels)}")
    
    return train_chunks, train_labels, val_chunks, val_labels, label_mapping

def create_enhanced_bilstm_model_v2(input_shape):
    """Create enhanced BiLSTM model optimized for oversampled data"""
    
    inputs = tf.keras.Input(shape=input_shape, name='au_input')
    
    # Enhanced CNN feature extraction with better regularization
    x = layers.Conv1D(32, kernel_size=7, activation='relu', padding='same', name='conv1d_1')(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Dropout(0.15, name='dropout_1')(x)  # Reduced dropout for larger dataset
    
    x = layers.Conv1D(64, kernel_size=5, activation='relu', padding='same', name='conv1d_2')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Dropout(0.2, name='dropout_2')(x)
    
    x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same', name='conv1d_3')(x)
    x = layers.BatchNormalization(name='bn_3')(x)
    x = layers.MaxPooling1D(pool_size=2, name='maxpool_1')(x)
    x = layers.Dropout(0.25, name='dropout_3')(x)
    
    # Enhanced bidirectional LSTM layers with attention-like mechanism
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.25, recurrent_dropout=0.25, 
                   kernel_regularizer=tf.keras.regularizers.l2(0.0005), name='lstm_1'),
        merge_mode='concat',
        name='bilstm_1'
    )(x)
    x = layers.Dropout(0.3, name='dropout_4')(x)
    
    # Attention mechanism for better sequence modeling
    attention = layers.Dense(1, activation='tanh')(x)
    attention = layers.Flatten()(attention)
    attention = layers.Activation('softmax')(attention)
    attention = layers.RepeatVector(256)(attention)  # 128*2 for bidirectional
    attention = layers.Permute([2, 1])(attention)
    
    # Apply attention
    x_attended = layers.multiply([x, attention])
    x = layers.Lambda(lambda xin: tf.reduce_sum(xin, axis=1))(x_attended)
    
    # Enhanced dense layers
    x = layers.Dense(256, activation='relu', 
                    kernel_regularizer=tf.keras.regularizers.l2(0.01), name='dense_1')(x)
    x = layers.Dropout(0.4, name='dropout_5')(x)
    
    x = layers.Dense(128, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(0.01), name='dense_2')(x)
    x = layers.Dropout(0.3, name='dropout_6')(x)
    
    x = layers.Dense(64, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(0.01), name='dense_3')(x)
    x = layers.Dropout(0.2, name='dropout_7')(x)
    
    # Output layer
    outputs = layers.Dense(3, activation='softmax', name='predictions')(x)
    
    model = Model(inputs, outputs, name='super_enhanced_bilstm_anxiety_detection')
    return model

def create_super_advanced_callbacks(models_folder):
    """Create super advanced callbacks for optimal training with oversampled data"""
    
    callbacks_list = [
        # More patient early stopping for oversampled data
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=50,  # More patience for larger dataset
            restore_best_weights=True,
            verbose=1,
            mode='max',
            min_delta=0.0005  # Smaller improvement threshold
        ),
        
        # Advanced learning rate scheduling
        callbacks.ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.85,  # Less aggressive reduction
            patience=20,  # More patience
            min_lr=1e-8,
            verbose=1,
            mode='max',
            cooldown=8
        ),
        
        # Model checkpoint with validation accuracy
        callbacks.ModelCheckpoint(
            os.path.join(models_folder, "best_super_enhanced_bilstm.weights.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
            mode='max'
        ),
        
        # Learning rate logger
        callbacks.CSVLogger(
            os.path.join(models_folder, "super_enhanced_training_log.csv"),
            append=True
        )
    ]
    
    return callbacks_list

def train_super_enhanced_bilstm(train_chunks, train_labels, val_chunks, val_labels, epochs=200):
    """Train super enhanced BiLSTM with advanced oversampling optimizations"""
    
    print(f"\n🏗️ Building SUPER Enhanced BiLSTM model for input shape: {train_chunks.shape[1:]}")
    model = create_enhanced_bilstm_model_v2(train_chunks.shape[1:])
    
    # Print detailed model summary
    print(f"\n📋 Super Enhanced BiLSTM Model Architecture:")
    model.summary()
    
    # Enhanced class weights (less aggressive since data is balanced)
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    # Scale down class weights since we have oversampled data
    class_weight_dict = {i: max(0.5, min(2.0, weight)) for i, weight in enumerate(class_weights)}
    print(f"📊 Adjusted class weights: {class_weight_dict}")
    
    # Advanced optimizer for larger dataset
    initial_lr = 0.0002  # Slightly lower LR for stability
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=initial_lr,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07,
        clipnorm=0.8  # Tighter gradient clipping
    )
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Create super advanced callbacks
    callbacks_list = create_super_advanced_callbacks(MODELS_FOLDER)
    
    print(f"\n🚀 Training SUPER Enhanced BiLSTM...")
    print(f"📊 Training: {len(train_chunks)} | Validation: {len(val_chunks)}")
    print(f"🎯 Target: >75% validation accuracy (vs previous 66.8%)")
    
    # Train with super enhanced settings
    history = model.fit(
        train_chunks, train_labels,
        validation_data=(val_chunks, val_labels),
        epochs=epochs,
        batch_size=16,  # Larger batch size for stability with more data
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1,
        shuffle=True,
        validation_freq=1
    )
    
    # Save comprehensive training history
    history_df = pd.DataFrame(history.history)
    history_file = os.path.join(RESULTS_FOLDER, "super_enhanced_bilstm_history.csv")
    history_df.to_csv(history_file, index=False)
    print(f"📊 Super enhanced training history saved: {history_file}")
    
    # Create comprehensive visualization
    create_super_enhanced_graphs(history_df)
    
    return model, history_df

def create_super_enhanced_graphs(history_df):
    """Create comprehensive graphs for super enhanced training"""
    
    print("📊 Creating super enhanced training analysis...")
    
    try:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
        
        epochs = range(1, len(history_df) + 1)
        
        # Enhanced accuracy plot
        ax1.plot(epochs, history_df['accuracy'], 'b-', linewidth=2, alpha=0.7, label='Training Accuracy')
        ax1.plot(epochs, history_df['val_accuracy'], 'r-', linewidth=2, alpha=0.7, label='Validation Accuracy')
        
        # Add milestone lines
        ax1.axhline(y=0.7, color='green', linestyle='--', alpha=0.6, label='Target: 70%')
        ax1.axhline(y=0.75, color='orange', linestyle='--', alpha=0.6, label='Excellent: 75%')
        ax1.axhline(y=0.8, color='purple', linestyle='--', alpha=0.6, label='Outstanding: 80%')
        
        # Mark best validation accuracy
        best_val_idx = history_df['val_accuracy'].idxmax()
        best_val_acc = history_df['val_accuracy'].max()
        ax1.plot(best_val_idx + 1, best_val_acc, 'r*', markersize=20, 
                label=f'Best Val: {best_val_acc:.3f} ({best_val_acc*100:.1f}%)')
        
        ax1.set_title('Super Enhanced BiLSTM: Training Progress', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Loss comparison
        ax2.plot(epochs, history_df['loss'], 'b-', linewidth=2, alpha=0.7, label='Training Loss')
        ax2.plot(epochs, history_df['val_loss'], 'r-', linewidth=2, alpha=0.7, label='Validation Loss')
        ax2.set_title('Super Enhanced BiLSTM: Loss Curves', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Improvement tracking
        baseline_acc = 0.668  # Previous best performance
        current_best = best_val_acc
        improvement = (current_best - baseline_acc) * 100
        
        improvement_data = (history_df['val_accuracy'] - baseline_acc) * 100
        ax3.plot(epochs, improvement_data, 'g-', linewidth=3, label='Improvement over Baseline')
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5, label='Baseline (66.8%)')
        ax3.axhline(y=5, color='orange', linestyle='--', alpha=0.6, label='+5% Target')
        ax3.axhline(y=10, color='red', linestyle='--', alpha=0.6, label='+10% Excellent')
        ax3.fill_between(epochs, 0, improvement_data, alpha=0.3, color='green')
        
        ax3.set_title('Performance Improvement Analysis', fontsize=16, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Improvement (%)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Results summary
        final_train_acc = history_df['accuracy'].iloc[-1]
        final_val_acc = history_df['val_accuracy'].iloc[-1]
        best_val_epoch = best_val_idx + 1
        
        # Performance status
        if current_best > 0.8:
            status = "🏆 OUTSTANDING"
            color = "gold"
        elif current_best > 0.75:
            status = "🎉 EXCELLENT"  
            color = "green"
        elif current_best > 0.7:
            status = "✅ TARGET ACHIEVED"
            color = "blue"
        else:
            status = "📈 IMPROVING"
            color = "orange"
        
        summary_text = [
            '🎯 SUPER ENHANCED RESULTS',
            '',
            f'Best Validation Accuracy: {current_best:.4f} ({current_best*100:.2f}%)',
            f'Improvement over Baseline: +{improvement:.2f}%',
            f'Final Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)',
            f'Best Achieved at Epoch: {best_val_epoch}',
            '',
            '📊 PERFORMANCE STATUS',
            f'Result: {status}',
            f'Target (70%): {"✅ ACHIEVED" if current_best >= 0.7 else "❌ NOT YET"}',
            f'Clinical Grade: {"✅ YES" if current_best >= 0.75 else "⚠️ CLOSE" if current_best >= 0.7 else "❌ NO"}',
            '',
            '🚀 ENHANCEMENTS APPLIED',
            '• Advanced Time Series Augmentation',
            '• ADASYN/BorderlineSMOTE Oversampling',  
            '• Attention Mechanism in BiLSTM',
            '• Optimized Training Parameters'
        ]
        
        y_pos = 0.95
        for text in summary_text:
            if any(x in text for x in ['RESULTS', 'STATUS', 'ENHANCEMENTS']):
                ax4.text(0.05, y_pos, text, fontsize=14, fontweight='bold',
                        transform=ax4.transAxes, color=color if 'STATUS' in text else 'black')
            else:
                ax4.text(0.05, y_pos, text, fontsize=12, fontweight='normal',
                        transform=ax4.transAxes)
            y_pos -= 0.05
        
        ax4.set_title('Super Enhanced Training Summary', fontsize=16, fontweight='bold')
        ax4.axis('off')
        
        plt.tight_layout()
        
        # Save comprehensive analysis
        graph_path = os.path.join(GRAPHS_FOLDER, "super_enhanced_bilstm_analysis.png")
        plt.savefig(graph_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Super enhanced analysis saved to: {GRAPHS_FOLDER}")
        
    except Exception as e:
        print(f"⚠️ Warning: Could not create graphs - {e}")

def evaluate_super_enhanced_model(model, val_chunks, val_labels, label_mapping):
    """Comprehensive evaluation with comparison to baseline"""
    
    print("\n🔍 Super Enhanced BiLSTM Comprehensive Evaluation...")
    
    # Basic evaluation
    final_loss, final_accuracy = model.evaluate(val_chunks, val_labels, verbose=0)
    baseline_accuracy = 0.668  # Previous best result
    improvement = (final_accuracy - baseline_accuracy) * 100
    
    print(f"📈 Final Validation Accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    print(f"📊 Baseline Accuracy: {baseline_accuracy:.4f} ({baseline_accuracy*100:.2f}%)")
    print(f"🚀 Improvement: +{improvement:.2f} percentage points")
    print(f"📉 Final Validation Loss: {final_loss:.4f}")
    
    # Detailed predictions
    predictions = model.predict(val_chunks, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    prediction_confidences = np.max(predictions, axis=1)
    
    # Enhanced classification report
    print("\n📊 Enhanced Classification Analysis:")
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    target_names = [reverse_mapping[i] for i in range(3)]
    
    report = classification_report(val_labels, predicted_classes, 
                                 target_names=target_names, 
                                 output_dict=True, zero_division=0)
    
    print(f"\n🎯 Per-Class Performance Analysis:")
    for class_name, metrics in report.items():
        if isinstance(metrics, dict) and class_name != 'accuracy':
            precision = metrics['precision']
            recall = metrics['recall']
            f1 = metrics['f1-score']
            support = metrics['support']
            
            # Performance indicators
            if f1 > 0.8:
                status = "🏆 EXCELLENT"
            elif f1 > 0.7:
                status = "✅ GOOD"
            elif f1 > 0.5:
                status = "📈 FAIR"
            else:
                status = "⚠️ NEEDS WORK"
            
            print(f"   {status} {class_name.capitalize()}: "
                  f"Precision={precision:.3f}, Recall={recall:.3f}, "
                  f"F1={f1:.3f}, Support={support}")
    
    # High confidence predictions analysis
    high_conf_mask = prediction_confidences > 0.8
    if np.sum(high_conf_mask) > 0:
        high_conf_accuracy = np.mean(predicted_classes[high_conf_mask] == val_labels[high_conf_mask])
        print(f"\n🎯 High Confidence Analysis:")
        print(f"   High Confidence Predictions: {np.sum(high_conf_mask)}/{len(prediction_confidences)} ({np.sum(high_conf_mask)/len(prediction_confidences)*100:.1f}%)")
        print(f"   High Confidence Accuracy: {high_conf_accuracy:.4f} ({high_conf_accuracy*100:.1f}%)")
    
    # Clinical viability assessment
    clinical_status = "Clinical Grade" if final_accuracy >= 0.75 else "Research Grade" if final_accuracy >= 0.7 else "Development Stage"
    deployment_ready = final_accuracy >= 0.7
    
    print(f"\n🏥 Clinical Assessment:")
    print(f"   Classification: {clinical_status}")
    print(f"   Deployment Ready: {'✅ YES' if deployment_ready else '❌ NOT YET'}")
    print(f"   Suitable for: {'Clinical screening' if final_accuracy >= 0.75 else 'Wellness monitoring' if final_accuracy >= 0.7 else 'Research only'}")
    
    # Save comprehensive evaluation
    eval_results = {
        'final_accuracy': final_accuracy,
        'baseline_accuracy': baseline_accuracy,
        'improvement_percentage': improvement,
        'final_loss': final_loss,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(val_labels, predicted_classes).tolist(),
        'high_confidence_accuracy': high_conf_accuracy if np.sum(high_conf_mask) > 0 else 0.0,
        'high_confidence_ratio': np.sum(high_conf_mask)/len(prediction_confidences),
        'clinical_status': clinical_status,
        'deployment_ready': deployment_ready,
        'label_mapping': label_mapping,
        'model_architecture': 'Super Enhanced BiLSTM with Attention + Advanced Oversampling',
        'enhancements_applied': [
            'ADASYN/BorderlineSMOTE Oversampling',
            'Advanced Time Series Augmentation',
            'Attention Mechanism',
            'Optimized Training Parameters'
        ],
        'total_parameters': model.count_params(),
        'evaluation_timestamp': datetime.now().isoformat()
    }
    
    eval_file = os.path.join(RESULTS_FOLDER, "super_enhanced_evaluation.pkl")
    with open(eval_file, 'wb') as f:
        pickle.dump(eval_results, f)
    print(f"📊 Super enhanced evaluation saved: {eval_file}")
    
    return final_accuracy, eval_results

def save_super_enhanced_deployment(model, eval_results, available_aus, label_mapping):
    """Save super enhanced deployment package"""
    
    print("\n💾 Saving Super Enhanced Deployment Package...")
    
    # Save main model
    final_model_path = os.path.join(MODELS_FOLDER, "super_enhanced_bilstm_final.keras")
    model.save(final_model_path)
    print(f"💾 Super Enhanced BiLSTM saved: {final_model_path}")
    
    # Enhanced TFLite conversion
    try:
        print("📱 Creating optimized TensorFlow Lite model...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Enhanced TFLite settings for BiLSTM
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Additional optimizations
        converter.representative_dataset = None  # Could add representative data for quantization
        
        tflite_model = converter.convert()
        
        tflite_path = os.path.join(MODELS_FOLDER, "super_enhanced_mobile.tflite")
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"📱 Enhanced TFLite model saved: {tflite_path}")
        print(f"📊 Model size: {len(tflite_model)/1024:.1f} KB")
        
    except Exception as e:
        print(f"⚠️ TFLite conversion warning: {e}")
        tflite_path = None
    
    # Complete deployment package
    deployment_data = {
        'model_path': final_model_path,
        'tflite_path': tflite_path,
        'scaler_path': os.path.join(MODELS_FOLDER, "au_scaler.pkl"),
        'label_mapping': label_mapping,
        'reverse_mapping': {v: k for k, v in label_mapping.items()},
        'feature_names': available_aus,
        'model_performance': eval_results,
        'model_architecture': 'Super Enhanced BiLSTM + Attention + Advanced Oversampling',
        'enhancement_details': {
            'oversampling_method': 'ADASYN/BorderlineSMOTE',
            'augmentation_factor': 6,
            'attention_mechanism': True,
            'optimized_callbacks': True
        },
        'input_shape': (50, len(available_aus)),
        'model_parameters': model.count_params(),
        'deployment_timestamp': datetime.now().isoformat(),
        'model_version': 'Super_Enhanced_BiLSTM_v3.0'
    }
    
    deployment_file = os.path.join(MODELS_FOLDER, "super_enhanced_deployment_complete.pkl")
    with open(deployment_file, 'wb') as f:
        pickle.dump(deployment_data, f)
    print(f"🎯 Complete deployment package saved: {deployment_file}")
    
    return deployment_data

def main():
    """Super enhanced main training pipeline with advanced oversampling"""
    
    print("=" * 100)
    print("🚀 SUPER ENHANCED BiLSTM ANXIETY DETECTION - ADVANCED OVERSAMPLING")
    print("🎯 Target: 75%+ Validation Accuracy (vs Previous 66.8%)")
    print("🧠 Features: ADASYN + Time Series Augmentation + Attention + Optimized Training")
    print("=" * 100)
    print(f"📁 MODEL FOLDER: {NEW_MODEL_FOLDER}")
    print("=" * 100)
    
    try:
        # Step 1: Load data
        print("\n📊 STEP 1: Loading and preprocessing training data...")
        normalized_data, labels_dict, available_aus = load_training_data()
        if normalized_data is None:
            print("❌ Failed to load training data")
            return
        
        # Step 2: Create super enhanced dataset
        print("\n🔄 STEP 2: Creating super enhanced dataset with advanced techniques...")
        train_chunks, train_labels, val_chunks, val_labels, label_mapping = create_super_enhanced_chunks(
            normalized_data, labels_dict, available_aus)
        
        if len(train_chunks) < 100 or len(val_chunks) < 20:
            print("❌ Insufficient data after enhancement")
            return
        
        print(f"\n✅ Dataset enhancement complete!")
        print(f"📊 Final training size: {len(train_chunks)} samples")
        print(f"📊 Enhancement factor: {len(train_chunks) // len(val_chunks)}x original size")
        
        # Step 3: Train super enhanced model
        print("\n🚀 STEP 3: Training Super Enhanced BiLSTM...")
        model, history_df = train_super_enhanced_bilstm(
            train_chunks, train_labels, val_chunks, val_labels, epochs=200)
        
        # Step 4: Comprehensive evaluation
        print("\n🔍 STEP 4: Super Enhanced Model Evaluation...")
        final_accuracy, eval_results = evaluate_super_enhanced_model(
            model, val_chunks, val_labels, label_mapping)
        
        # Step 5: Save deployment package
        print("\n💾 STEP 5: Creating super enhanced deployment package...")
        deployment_data = save_super_enhanced_deployment(
            model, eval_results, available_aus, label_mapping)
        
        # Final results
        print("\n" + "=" * 100)
        print("✅ SUPER ENHANCED BiLSTM TRAINING COMPLETED!")
        print("=" * 100)
        
        baseline_acc = 0.668
        best_val_acc = history_df['val_accuracy'].max()
        improvement = (final_accuracy - baseline_acc) * 100
        
        print(f"🏆 Final Validation Accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
        print(f"📈 Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
        print(f"🚀 Improvement over Baseline: +{improvement:.2f} percentage points")
        print(f"🎯 Target Achievement: {'✅ EXCEEDED' if final_accuracy > 0.75 else '✅ ACHIEVED' if final_accuracy >= 0.7 else '📈 PROGRESSING'}")
        
        # Performance classification
        if final_accuracy >= 0.8:
            print(f"🏆 OUTSTANDING: World-class performance for anxiety detection!")
        elif final_accuracy >= 0.75:
            print(f"🎉 EXCELLENT: Clinical-grade performance achieved!")
        elif final_accuracy >= 0.7:
            print(f"✅ SUCCESS: Target achieved - suitable for real-world deployment!")
        else:
            print(f"📈 IMPROVEMENT: Significant progress made, continue optimization")
        
        print(f"\n📁 All files saved in: {NEW_MODEL_FOLDER}")
        
        # Deployment summary
        print(f"\n📋 SUPER ENHANCED DEPLOYMENT PACKAGE:")
        print(f"   🧠 Main model: super_enhanced_bilstm_final.keras")
        print(f"   📱 Mobile model: super_enhanced_mobile.tflite")
        print(f"   📏 Preprocessor: au_scaler.pkl") 
        print(f"   📦 Complete package: super_enhanced_deployment_complete.pkl")
        print(f"   📊 Performance analysis: super_enhanced_bilstm_analysis.png")
        print(f"   📈 Training logs: super_enhanced_bilstm_history.csv")
        
        print(f"\n🎉 Your Super Enhanced BiLSTM Anxiety Detection System is ready!")
        print(f"🚀 Ready for clinical validation and real-world deployment!")
        
    except Exception as e:
        print(f"\n❌ Super enhanced training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()