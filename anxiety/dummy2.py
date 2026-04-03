import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from collections import Counter
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy import signal
from scipy.fft import fft
from scipy.stats import skew, kurtosis, entropy
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F

# ============================================
# IMPROVED CONFIGURATION
# ============================================
MAIN_FOLDER = Path(os.getcwd())
AU_DATA_FOLDER = MAIN_FOLDER / "AU_10fps_results"
GROUND_TRUTH_FILE = MAIN_FOLDER / "ground_truth_labels.csv"

ANXIETY_AUS = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r',
    'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r',
    'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU28_r', 'AU45_r'
]

# Multiple sequence lengths for multi-scale analysis
CHUNK_LENGTHS = [30, 45, 60]  # Different temporal scales
STRIDE = 15  # Increased overlap for data augmentation
MIN_FRAMES = 30
CONFIDENCE_THRESHOLD = 0.3

# Enhanced split strategy with stratification
RANDOM_STATE = 42
EPOCHS = 100
BATCH_SIZE = 64
HIDDEN_SIZE = 256
NUM_LAYERS = 3
LEARNING_RATE = 0.0005
NUM_HEADS = 8
DROPOUT = 0.2

# Data augmentation parameters
NOISE_STD = 0.02
TIME_WARP_MAX = 0.2
MASK_RATIO = 0.1

# ============================================
# IMPROVED DATA LOADING
# ============================================
def load_ground_truth():
    """Load ground truth labels with error handling"""
    print("=" * 60)
    print("📊 Loading Ground Truth Labels")
    print("=" * 60)
    
    if not GROUND_TRUTH_FILE.exists():
        print(f"❌ File not found: {GROUND_TRUTH_FILE}")
        return None, None
    
    gt_df = pd.read_csv(GROUND_TRUTH_FILE)
    print(f"✅ Loaded {len(gt_df)} rows")
    
    # Find columns
    subject_col = None
    for col in gt_df.columns:
        if 'subject' in col.lower():
            subject_col = col
            break
    
    anxiety_col = None
    for col in gt_df.columns:
        if 'anxiety' in col.lower() or 'level' in col.lower():
            anxiety_col = col
            break
    
    if subject_col is None or anxiety_col is None:
        print(f"❌ Required columns not found")
        return None, None
    
    # Create mapping
    gt_df[subject_col] = gt_df[subject_col].astype(str).str.replace('.csv', '', regex=False)
    
    # Map anxiety to numeric
    anxiety_mapping = {'mild': 0, 'moderate': 1, 'severe': 2}
    
    label_map = {}
    for _, row in gt_df.iterrows():
        subject = row[subject_col]
        level = row[anxiety_col]
        if level in anxiety_mapping:
            label_map[subject] = anxiety_mapping[level]
    
    print(f"\n📊 Label Distribution:")
    for level, value in anxiety_mapping.items():
        count = sum(1 for v in label_map.values() if v == value)
        if count > 0:
            print(f"   {level}: {count}")
    
    return label_map, anxiety_mapping

def load_au_data(label_map):
    """Load AU data with quality filtering"""
    print("\n" + "=" * 60)
    print("📊 Loading AU Data")
    print("=" * 60)
    
    if not AU_DATA_FOLDER.exists():
        print(f"❌ Folder not found: {AU_DATA_FOLDER}")
        return None
    
    all_data = {}
    csv_files = list(AU_DATA_FOLDER.glob("*.csv"))
    print(f"📁 Found {len(csv_files)} CSV files")
    
    for csv_file in csv_files:
        filename = csv_file.stem
        subject_id = filename.replace('_10fps', '')
        
        if subject_id not in label_map:
            continue
        
        try:
            df = pd.read_csv(csv_file)
            
            # Find AU columns
            available_aus = [au for au in ANXIETY_AUS if au in df.columns]
            
            if len(available_aus) < 10:  # Require at least 10 AUs
                continue
            
            # Confidence filter
            if 'confidence' in df.columns:
                df = df[df['confidence'] >= CONFIDENCE_THRESHOLD]
            
            # Check frames
            if len(df) < MIN_FRAMES:
                continue
            
            # Interpolate missing values
            df[available_aus] = df[available_aus].interpolate(method='linear', limit_direction='both').fillna(0)
            
            # Extract data
            au_data = df[available_aus].values
            
            all_data[subject_id] = {
                "data": au_data,
                "label": label_map[subject_id],
                "aus": available_aus,
                "frames": len(df)
            }
            
        except Exception as e:
            continue
    
    print(f"✅ Loaded {len(all_data)} subjects")
    
    # Show distribution
    labels = [item["label"] for item in all_data.values()]
    print(f"   Distribution: {Counter(labels)}")
    
    return all_data

# ============================================
# ENHANCED NORMALIZATION
# ============================================
def normalize_data(all_data):
    """Robust normalization with outlier handling"""
    print("\n" + "=" * 60)
    print("🔄 Normalizing AU Data")
    print("=" * 60)
    
    all_values = np.vstack([item["data"] for item in all_data.values()])
    
    # Robust scaling (using percentile ranges)
    scaler = StandardScaler()
    scaler.fit(all_values)
    
    for subject_id in all_data:
        all_data[subject_id]["data"] = scaler.transform(all_data[subject_id]["data"])
    
    # Ensure all subjects have same AUs
    common_aus = list(set.intersection(*[set(item["aus"]) for item in all_data.values()]))
    print(f"📈 Using {len(common_aus)} common AUs")
    
    # Filter to common AUs
    for subject_id in all_data:
        au_indices = [all_data[subject_id]["aus"].index(au) for au in common_aus]
        all_data[subject_id]["data"] = all_data[subject_id]["data"][:, au_indices]
        all_data[subject_id]["aus"] = common_aus
    
    return all_data, scaler

# ============================================
# ADVANCED FEATURE EXTRACTION
# ============================================
def extract_advanced_features(sequence):
    """
    Extract rich feature set from AU sequences
    Includes: statistical, spectral, temporal dynamics, cross-correlations
    """
    n_aus = sequence.shape[1]
    features = []
    
    for au_idx in range(n_aus):
        au_signal = sequence[:, au_idx]
        
        # 1. Basic statistics
        features.extend([
            np.mean(au_signal), np.std(au_signal), np.median(au_signal),
            np.max(au_signal), np.min(au_signal), np.ptp(au_signal),
            np.percentile(au_signal, 25), np.percentile(au_signal, 75),
            skew(au_signal), kurtosis(au_signal)
        ])
        
        # 2. Temporal dynamics
        diff_signal = np.diff(au_signal)
        if len(diff_signal) > 0:
            features.extend([
                np.mean(diff_signal), np.std(diff_signal),
                np.max(diff_signal), np.min(diff_signal),
                np.sum(np.abs(diff_signal)),
                np.sum(diff_signal > 0) / len(diff_signal),  # Positive change ratio
                np.sum(diff_signal < 0) / len(diff_signal)   # Negative change ratio
            ])
        
        # 3. Spectral features (FFT)
        fft_vals = np.abs(fft(au_signal))[:len(au_signal)//2]
        if len(fft_vals) > 0:
            features.extend([
                np.mean(fft_vals), np.std(fft_vals),
                np.max(fft_vals), np.argmax(fft_vals) / len(fft_vals)  # Dominant frequency
            ])
        
        # 4. Zero-crossing rate
        zero_crossings = np.sum(np.diff(np.signbit(au_signal)))
        features.append(zero_crossings / len(au_signal))
    
    # 5. Cross-AU correlations (important for facial expression patterns)
    correlation_matrix = np.corrcoef(sequence.T)
    upper_tri_indices = np.triu_indices_from(correlation_matrix, k=1)
    correlations = correlation_matrix[upper_tri_indices]
    features.extend([
        np.mean(correlations), np.std(correlations),
        np.max(correlations), np.min(correlations)
    ])
    
    return np.array(features)

def create_multi_scale_sequences(data, chunk_lengths, stride):
    """Create sequences at multiple temporal scales"""
    print("\n" + "=" * 60)
    print("🔄 Creating Multi-Scale Sequences")
    print("=" * 60)
    
    all_sequences = []
    all_labels = []
    all_subject_ids = []
    
    for subject_id, item in data.items():
        seq = item["data"]
        label = item["label"]
        
        for chunk_length in chunk_lengths:
            if len(seq) >= chunk_length:
                for start in range(0, len(seq) - chunk_length + 1, stride):
                    window = seq[start:start + chunk_length]
                    all_sequences.append(window)
                    all_labels.append(label)
                    all_subject_ids.append(subject_id)
    
    print(f"✅ Created {len(all_sequences)} sequences")
    print(f"   Shape: {np.array(all_sequences).shape}")
    print(f"   Sequence distribution: {Counter(all_labels)}")
    
    return np.array(all_sequences, dtype=np.float32), np.array(all_labels), all_subject_ids

# ============================================
# ADVANCED DATA AUGMENTATION
# ============================================
class DataAugmentation:
    """Enhanced data augmentation for time-series"""
    
    @staticmethod
    def add_gaussian_noise(sequence, std=0.02):
        """Add Gaussian noise"""
        noise = np.random.normal(0, std, sequence.shape)
        return sequence + noise
    
    @staticmethod
    def time_warp(sequence, max_warp=0.2):
        """Time warping augmentation"""
        original_length = len(sequence)
        warp_strength = np.random.uniform(-max_warp, max_warp)
        
        # Create warped time indices
        time_points = np.linspace(0, original_length - 1, original_length)
        warped_time = time_points + warp_strength * np.sin(2 * np.pi * time_points / original_length)
        warped_time = np.clip(warped_time, 0, original_length - 1)
        
        # Interpolate
        augmented = np.zeros_like(sequence)
        for i in range(sequence.shape[1]):
            augmented[:, i] = np.interp(np.arange(original_length), warped_time, sequence[:, i])
        
        return augmented
    
    @staticmethod
    def magnitude_warp(sequence, sigma=0.2):
        """Magnitude warping"""
        magnitude = np.random.normal(1, sigma, sequence.shape)
        return sequence * magnitude
    
    @staticmethod
    def time_mask(sequence, mask_ratio=0.1):
        """Random time masking"""
        augmented = sequence.copy()
        mask_length = int(len(sequence) * mask_ratio)
        mask_start = np.random.randint(0, len(sequence) - mask_length)
        augmented[mask_start:mask_start + mask_length] = 0
        return augmented
    
    @staticmethod
    def feature_mask(sequence, mask_ratio=0.1):
        """Random feature masking"""
        augmented = sequence.copy()
        n_features = sequence.shape[1]
        n_mask = int(n_features * mask_ratio)
        mask_features = np.random.choice(n_features, n_mask, replace=False)
        augmented[:, mask_features] = 0
        return augmented
    
    @classmethod
    def augment_sequence(cls, sequence, label):
        """Apply random augmentation"""
        aug_type = np.random.choice(['noise', 'time_warp', 'magnitude', 'time_mask', 'feature_mask'])
        
        if aug_type == 'noise':
            return cls.add_gaussian_noise(sequence, NOISE_STD), label
        elif aug_type == 'time_warp':
            return cls.time_warp(sequence, TIME_WARP_MAX), label
        elif aug_type == 'magnitude':
            return cls.magnitude_warp(sequence), label
        elif aug_type == 'time_mask':
            return cls.time_mask(sequence, MASK_RATIO), label
        elif aug_type == 'feature_mask':
            return cls.feature_mask(sequence, MASK_RATIO), label
        
        return sequence, label

# ============================================
# ADVANCED DEEP LEARNING MODELS
# ============================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        
    def forward(self, x):
        batch, channels, time = x.shape
        y = x.mean(dim=2)  # Global average pooling
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        return x * y.view(batch, channels, 1)

class ResidualBlock(nn.Module):
    """Residual block with 1D convolutions"""
    def __init__(self, channels, kernel_size=3):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock(channels)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        x = F.relu(x + residual)
        return x

class ImprovedCNNBiLSTMWithAttention(nn.Module):
    """Enhanced CNN-BiLSTM with residual connections and attention"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.2):
        super(ImprovedCNNBiLSTMWithAttention, self).__init__()
        
        # Multi-scale CNN frontend
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(256)
        
        # Residual blocks
        self.res_block1 = ResidualBlock(256)
        self.res_block2 = ResidualBlock(256)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        
        # BiLSTM
        self.lstm = nn.LSTM(
            256, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout
        )
        
        # Multi-head self-attention
        self.self_attention = nn.MultiheadAttention(hidden_size * 2, num_heads=NUM_HEADS, dropout=dropout, batch_first=True)
        
        # Feature fusion
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, num_classes)
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x):
        # CNN feature extraction
        x = x.permute(0, 2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        
        # Residual blocks
        x = self.res_block1(x)
        x = self.res_block2(x)
        
        x = x.permute(0, 2, 1)  # Back to (batch, time, features)
        x = self.dropout(x)
        
        # BiLSTM
        lstm_out, _ = self.lstm(x)
        
        # Self-attention
        attn_out, _ = self.self_attention(lstm_out, lstm_out, lstm_out)
        combined = lstm_out + attn_out  # Residual connection
        
        # Global pooling
        pooled = torch.mean(combined, dim=1)
        
        # Classification head
        x = F.relu(self.fc1(pooled))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x

class TransformerWithConvolutionalFrontend(nn.Module):
    """Pure Transformer model with convolutional tokenization"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes, num_heads=8, dropout=0.2):
        super(TransformerWithConvolutionalFrontend, self).__init__()
        
        # Convolutional tokenizer
        self.conv_tokenizer = nn.Sequential(
            nn.Conv1d(input_size, hidden_size, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
        )
        
        # Positional encoding
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, hidden_size))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, 
            dim_feedforward=hidden_size * 4, dropout=dropout, 
            activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Convolutional tokenization
        x = x.permute(0, 2, 1)
        x = self.conv_tokenizer(x)
        x = x.permute(0, 2, 1)
        
        # Add positional encoding
        x = x + self.pos_encoder[:, :x.shape[1], :]
        
        # Transformer
        x = self.transformer(x)
        
        # Global pooling
        x = torch.mean(x, dim=1)
        
        # Classification
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class EnsembleModel(nn.Module):
    """Ensemble of multiple architectures"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(EnsembleModel, self).__init__()
        
        self.cnn_lstm = ImprovedCNNBiLSTMWithAttention(input_size, hidden_size, num_layers, num_classes)
        self.transformer = TransformerWithConvolutionalFrontend(input_size, hidden_size, num_layers, num_classes)
        
        # Fusion layer
        self.fusion = nn.Linear(num_classes * 2, num_classes)
        
    def forward(self, x):
        out1 = self.cnn_lstm(x)
        out2 = self.transformer(x)
        combined = torch.cat([out1, out2], dim=1)
        output = self.fusion(combined)
        return output

# ============================================
# ENHANCED TRAINING WITH CLASS WEIGHTS
# ============================================
def get_class_weights(y_train):
    """Compute class weights for imbalanced data"""
    class_counts = Counter(y_train)
    total = len(y_train)
    weights = {cls: total / (len(class_counts) * count) for cls, count in class_counts.items()}
    return torch.FloatTensor([weights[i] for i in range(3)])

def train_with_early_stopping(model, train_loader, val_loader, num_epochs, device, model_name, class_weights=None):
    """Advanced training with early stopping and learning rate scheduling"""
    print(f"\n{'='*60}")
    print(f"🚀 Training {model_name}")
    print(f"{'='*60}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    best_val_acc = 0
    patience_counter = 0
    patience = 15
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences, labels = sequences.to(device), labels.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        scheduler.step()
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}] Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), f'best_{model_name.lower().replace(" ", "_")}.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(torch.load(f'best_{model_name.lower().replace(" ", "_")}.pth'))
    
    return model, history

# ============================================
# ENHANCED EVALUATION
# ============================================
def evaluate_video_level_enhanced(model, X_val, y_val, subject_ids_val, model_type, device, split_name="Validation"):
    """Video-level evaluation with majority voting"""
    print("\n" + "=" * 60)
    print(f"🎯 {split_name} VIDEO-LEVEL EVALUATION")
    print("=" * 60)
    
    if model_type in ['improved_cnn', 'transformer', 'ensemble']:
        model.eval()
        batch_size = 64
        y_pred_seq = []
        
        with torch.no_grad():
            for i in range(0, len(X_val), batch_size):
                batch = torch.FloatTensor(X_val[i:i+batch_size]).to(device)
                outputs = model(batch)
                _, preds = torch.max(outputs, 1)
                y_pred_seq.extend(preds.cpu().numpy())
        y_pred_seq = np.array(y_pred_seq)
    else:
        y_pred_seq = model.predict(X_val)
    
    video_predictions = {}
    video_true_labels = {}
    
    for subject_id, pred, true in zip(subject_ids_val, y_pred_seq, y_val):
        if subject_id not in video_predictions:
            video_predictions[subject_id] = []
            video_true_labels[subject_id] = true
        video_predictions[subject_id].append(pred)
    
    video_pred_final = []
    video_true_final = []
    
    for subject_id in video_predictions.keys():
        pred_counts = Counter(video_predictions[subject_id])
        video_pred = pred_counts.most_common(1)[0][0]
        video_pred_final.append(video_pred)
        video_true_final.append(video_true_labels[subject_id])
        
        print(f"\n{subject_id}:")
        print(f"   True: {['Mild','Moderate','Severe'][video_true_labels[subject_id]]}")
        print(f"   Predictions: {dict(Counter(video_predictions[subject_id]))}")
        print(f"   Final: {['Mild','Moderate','Severe'][video_pred]}")
    
    video_acc = accuracy_score(video_true_final, video_pred_final)
    video_f1 = f1_score(video_true_final, video_pred_final, average='weighted')
    precision = precision_score(video_true_final, video_pred_final, average='weighted')
    recall = recall_score(video_true_final, video_pred_final, average='weighted')
    cm = confusion_matrix(video_true_final, video_pred_final)
    
    print(f"\n📊 {split_name} RESULTS:")
    print(f"   Accuracy: {video_acc:.4f} ({video_acc*100:.2f}%)")
    print(f"   Weighted F1: {video_f1:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    
    return video_acc, video_f1, cm

# ============================================
# MAIN PIPELINE
# ============================================
def main():
    print("=" * 80)
    print("🚀 ENHANCED ANXIETY DETECTION - TARGET 90% ACCURACY")
    print("=" * 80)
    
    # Create output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = MAIN_FOLDER / f"enhanced_model_comparison_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    
    # Load data
    label_map, _ = load_ground_truth()
    if label_map is None:
        return
    
    data = load_au_data(label_map)
    if data is None or len(data) == 0:
        return
    
    # Normalize
    data, scaler = normalize_data(data)
    
    # Create multi-scale sequences
    X, y, subject_ids = create_multi_scale_sequences(data, CHUNK_LENGTHS, STRIDE)
    
    # Split by subject for video-level evaluation
    unique_subjects = list(set(subject_ids))
    subject_labels = [data[s]["label"] for s in unique_subjects]
    
    # Stratified split with class balancing
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    
    train_subjects_idx, temp_subjects_idx = next(sss.split(unique_subjects, subject_labels))
    train_subjects = [unique_subjects[i] for i in train_subjects_idx]
    temp_subjects = [unique_subjects[i] for i in temp_subjects_idx]
    temp_labels = [subject_labels[i] for i in temp_subjects_idx]
    
    # Split temp into validation and test
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    val_subjects_idx, test_subjects_idx = next(sss2.split(temp_subjects, temp_labels))
    val_subjects = [temp_subjects[i] for i in val_subjects_idx]
    test_subjects = [temp_subjects[i] for i in test_subjects_idx]
    
    # Create masks
    train_mask = np.array([s in train_subjects for s in subject_ids])
    val_mask = np.array([s in val_subjects for s in subject_ids])
    test_mask = np.array([s in test_subjects for s in subject_ids])
    
    X_train_raw = X[train_mask]
    y_train = y[train_mask]
    X_val_raw = X[val_mask]
    y_val = y[val_mask]
    X_test_raw = X[test_mask]
    y_test = y[test_mask]
    
    subject_ids_train = [subject_ids[i] for i in range(len(subject_ids)) if train_mask[i]]
    subject_ids_val = [subject_ids[i] for i in range(len(subject_ids)) if val_mask[i]]
    subject_ids_test = [subject_ids[i] for i in range(len(subject_ids)) if test_mask[i]]
    
    print(f"\n📊 Split Statistics:")
    print(f"   Train: {len(set(subject_ids_train))} subjects, {len(X_train_raw)} sequences")
    print(f"   Val: {len(set(subject_ids_val))} subjects, {len(X_val_raw)} sequences")
    print(f"   Test: {len(set(subject_ids_test))} subjects, {len(X_test_raw)} sequences")
    
    # Extract features for XGBoost
    print("\n📊 Extracting advanced features...")
    features_train = np.array([extract_advanced_features(seq) for seq in X_train_raw])
    features_val = np.array([extract_advanced_features(seq) for seq in X_val_raw])
    features_test = np.array([extract_advanced_features(seq) for seq in X_test_raw])
    
    print(f"   Feature dimension: {features_train.shape[1]}")
    
    # Data augmentation for training
    print("\n🔄 Applying data augmentation...")
    augmentation = DataAugmentation()
    X_train_aug = []
    y_train_aug = []
    
    for seq, label in zip(X_train_raw, y_train):
        # Original
        X_train_aug.append(seq)
        y_train_aug.append(label)
        # 3 augmented versions
        for _ in range(3):
            aug_seq, aug_label = augmentation.augment_sequence(seq, label)
            X_train_aug.append(aug_seq)
            y_train_aug.append(aug_label)
    
    X_train_aug = np.array(X_train_aug)
    y_train_aug = np.array(y_train_aug)
    
    print(f"   Augmented dataset: {len(X_train_aug)} sequences (from {len(X_train_raw)})")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Using device: {device}")
    
    # Prepare data loaders with class balancing
    class_weights_tensor = get_class_weights(y_train_aug)
    
    train_dataset = AUDataset(X_train_aug, y_train_aug)
    val_dataset = AUDataset(X_val_raw, y_val)
    test_dataset = AUDataset(X_test_raw, y_test)
    
    # Weighted sampler for balanced batches
    sample_weights = [class_weights_tensor[label].item() for label in y_train_aug]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    results = {}
    histories = {}
    video_cms = {}
    
    input_size = X.shape[2]
    num_classes = 3
    
    # ============================================
    # MODEL 1: Enhanced XGBoost with advanced features
    # ============================================
    print("\n" + "=" * 60)
    print("🚀 Training Enhanced XGBoost")
    print("=" * 60)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=class_weights_tensor[1].item() / class_weights_tensor[0].item(),
        random_state=RANDOM_STATE,
        objective='multi:softprob',
        num_class=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        gamma=0.1
    )
    
    xgb_model.fit(features_train, y_train_aug, 
                  eval_set=[(features_val, y_val)],
                  early_stopping_rounds=50, verbose=False)
    
    train_acc, _, _ = evaluate_video_level_enhanced(
        xgb_model, features_train, y_train, subject_ids_train, 'xgboost', device, "TRAIN"
    )
    val_acc, _, _ = evaluate_video_level_enhanced(
        xgb_model, features_val, y_val, subject_ids_val, 'xgboost', device, "VALIDATION"
    )
    test_acc, test_f1, cm_test = evaluate_video_level_enhanced(
        xgb_model, features_test, y_test, subject_ids_test, 'xgboost', device, "TEST"
    )
    
    results['Enhanced_XGBoost'] = {
        'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc,
        'test_f1': test_f1, 'test_cm': cm_test
    }
    video_cms['Enhanced XGBoost'] = cm_test
    
    # ============================================
    # MODEL 2: Improved CNN-BiLSTM with Attention
    # ============================================
    improved_cnn = ImprovedCNNBiLSTMWithAttention(
        input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes, DROPOUT
    ).to(device)
    
    improved_cnn, cnn_history = train_with_early_stopping(
        improved_cnn, train_loader, val_loader, EPOCHS, device, "Improved_CNN_BiLSTM", class_weights_tensor
    )
    histories['Improved_CNN_BiLSTM'] = cnn_history
    
    train_acc, _, _ = evaluate_video_level_enhanced(
        improved_cnn, X_train_raw, y_train, subject_ids_train, 'improved_cnn', device, "TRAIN"
    )
    val_acc, _, _ = evaluate_video_level_enhanced(
        improved_cnn, X_val_raw, y_val, subject_ids_val, 'improved_cnn', device, "VALIDATION"
    )
    test_acc, test_f1, cm_test = evaluate_video_level_enhanced(
        improved_cnn, X_test_raw, y_test, subject_ids_test, 'improved_cnn', device, "TEST"
    )
    
    results['Improved_CNN_BiLSTM'] = {
        'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc,
        'test_f1': test_f1, 'test_cm': cm_test
    }
    video_cms['Improved CNN-BiLSTM'] = cm_test
    
    # ============================================
    # MODEL 3: Transformer with Convolutional Frontend
    # ============================================
    transformer = TransformerWithConvolutionalFrontend(
        input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes, NUM_HEADS, DROPOUT
    ).to(device)
    
    transformer, trans_history = train_with_early_stopping(
        transformer, train_loader, val_loader, EPOCHS, device, "Transformer", class_weights_tensor
    )
    histories['Transformer'] = trans_history
    
    train_acc, _, _ = evaluate_video_level_enhanced(
        transformer, X_train_raw, y_train, subject_ids_train, 'transformer', device, "TRAIN"
    )
    val_acc, _, _ = evaluate_video_level_enhanced(
        transformer, X_val_raw, y_val, subject_ids_val, 'transformer', device, "VALIDATION"
    )
    test_acc, test_f1, cm_test = evaluate_video_level_enhanced(
        transformer, X_test_raw, y_test, subject_ids_test, 'transformer', device, "TEST"
    )
    
    results['Transformer'] = {
        'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc,
        'test_f1': test_f1, 'test_cm': cm_test
    }
    video_cms['Transformer'] = cm_test
    
    # ============================================
    # MODEL 4: Ensemble Model
    # ============================================
    ensemble = EnsembleModel(input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes).to(device)
    
    ensemble, ensemble_history = train_with_early_stopping(
        ensemble, train_loader, val_loader, EPOCHS, device, "Ensemble", class_weights_tensor
    )
    histories['Ensemble'] = ensemble_history
    
    train_acc, _, _ = evaluate_video_level_enhanced(
        ensemble, X_train_raw, y_train, subject_ids_train, 'ensemble', device, "TRAIN"
    )
    val_acc, _, _ = evaluate_video_level_enhanced(
        ensemble, X_val_raw, y_val, subject_ids_val, 'ensemble', device, "VALIDATION"
    )
    test_acc, test_f1, cm_test = evaluate_video_level_enhanced(
        ensemble, X_test_raw, y_test, subject_ids_test, 'ensemble', device, "TEST"
    )
    
    results['Ensemble'] = {
        'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc,
        'test_f1': test_f1, 'test_cm': cm_test
    }
    video_cms['Ensemble'] = cm_test
    
    # ============================================
    # FINAL COMPARISON
    # ============================================
    print("\n" + "=" * 80)
    print("📊 FINAL MODEL COMPARISON")
    print("=" * 80)
    
    comparison_df = pd.DataFrame([
        {
            'Model': model_name,
            'Train_Accuracy': results[model_name]['train_acc'],
            'Val_Accuracy': results[model_name]['val_acc'],
            'Test_Accuracy': results[model_name]['test_acc'],
            'Test_F1_Score': results[model_name]['test_f1']
        }
        for model_name in results.keys()
    ]).sort_values('Test_Accuracy', ascending=False)
    
    print(comparison_df.to_string(index=False))
    
    best_model = comparison_df.iloc[0]['Model']
    best_acc = comparison_df.iloc[0]['Test_Accuracy']
    print(f"\n🏆 BEST MODEL: {best_model} with {best_acc*100:.2f}% test accuracy")
    
    if best_acc >= 0.9:
        print("\n🎉 TARGET ACHIEVED! Model reached 90%+ accuracy!")
    else:
        print(f"\n⚠️ Current best accuracy: {best_acc*100:.2f}%")
        print("   Consider: More data, longer training, or different architecture")
    
    # Save results
    comparison_df.to_csv(output_folder / 'model_comparison.csv', index=False)
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (model_name, history) in enumerate(histories.items()):
        if idx < 4:
            ax = axes[idx]
            ax.plot(history['val_acc'], label='Validation Acc', linewidth=2)
            ax.plot(history['train_acc'], label='Train Acc', linewidth=2, alpha=0.7)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy (%)')
            ax.set_title(f'{model_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(output_folder / 'training_curves.png', dpi=300)
    plt.show()
    
    # Plot confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    classes = ['Mild', 'Moderate', 'Severe']
    
    for idx, (model_name, cm) in enumerate(video_cms.items()):
        if idx < 4:
            ax = axes[idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=classes, yticklabels=classes, ax=ax)
            ax.set_title(f'{model_name}\nAccuracy: {results[list(results.keys())[idx]]["test_acc"]*100:.1f}%')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(output_folder / 'confusion_matrices.png', dpi=300)
    plt.show()
    
    # Save detailed report
    with open(output_folder / 'detailed_report.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ENHANCED MODEL COMPARISON REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Configuration:\n")
        f.write(f"  Multi-scale lengths: {CHUNK_LENGTHS}\n")
        f.write(f"  Data augmentation: Yes\n")
        f.write(f"  Epochs: {EPOCHS}\n")
        f.write(f"  Hidden Size: {HIDDEN_SIZE}\n")
        f.write(f"  Class weights: Applied\n\n")
        
        f.write("Model Performance (Test Set):\n")
        for _, row in comparison_df.iterrows():
            f.write(f"\n{row['Model']}:\n")
            f.write(f"  Train Accuracy: {row['Train_Accuracy']*100:.2f}%\n")
            f.write(f"  Validation Accuracy: {row['Val_Accuracy']*100:.2f}%\n")
            f.write(f"  Test Accuracy: {row['Test_Accuracy']*100:.2f}%\n")
            f.write(f"  Test F1-Score: {row['Test_F1_Score']:.4f}\n")
        
        f.write(f"\n🏆 Best Model: {best_model} with {best_acc*100:.2f}% test accuracy\n")
    
    print(f"\n✅ All results saved to: {output_folder}")
    
    return results, best_model

class AUDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

if __name__ == "__main__":
    results, best_model = main()