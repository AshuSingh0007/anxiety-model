import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from collections import Counter
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ============================================
# CONFIGURATION
# ============================================
MAIN_FOLDER = Path(os.getcwd())
AU_DATA_FOLDER = MAIN_FOLDER / "AU_10fps_results"
GROUND_TRUTH_FILE = MAIN_FOLDER / "ground_truth_labels.csv"

ANXIETY_AUS = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r',
    'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r',
    'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU28_r', 'AU45_r'
]

CHUNK_LENGTH = 45
STRIDE = 25
MIN_FRAMES = 30
CONFIDENCE_THRESHOLD = 0.3
TEST_SIZE = 0.2
RANDOM_STATE = 42
EPOCHS = 30
BATCH_SIZE = 32
HIDDEN_SIZE = 128
NUM_LAYERS = 2
LEARNING_RATE = 0.001
NUM_HEADS = 4  # For multi-head attention

# ============================================
# LOAD GROUND TRUTH
# ============================================
def load_ground_truth():
    """Load ground truth labels"""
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

# ============================================
# LOAD AU DATA
# ============================================
def load_au_data(label_map):
    """Load AU data"""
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
            
            if len(available_aus) < 8:
                continue
            
            # Confidence filter
            if 'confidence' in df.columns:
                df = df[df['confidence'] >= CONFIDENCE_THRESHOLD]
            
            # Check frames
            if len(df) < MIN_FRAMES:
                continue
            
            # Extract data
            au_data = df[available_aus].fillna(0).values
            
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
# NORMALIZE DATA
# ============================================
def normalize_data(all_data):
    """Normalize AU data"""
    print("\n" + "=" * 60)
    print("🔄 Normalizing AU Data")
    print("=" * 60)
    
    all_values = np.vstack([item["data"] for item in all_data.values()])
    scaler = StandardScaler()
    scaler.fit(all_values)
    
    for subject_id in all_data:
        all_data[subject_id]["data"] = scaler.transform(all_data[subject_id]["data"])
    
    common_aus = list(set.intersection(*[set(item["aus"]) for item in all_data.values()]))
    print(f"📈 Using {len(common_aus)} common AUs")
    
    return all_data, scaler

# ============================================
# CREATE SEQUENCES
# ============================================
def create_sequences(data, chunk_length=CHUNK_LENGTH, stride=STRIDE):
    """Create overlapping sequences"""
    print("\n" + "=" * 60)
    print("🔄 Creating Sequences")
    print("=" * 60)
    print(f"   Sequence length: {chunk_length} frames")
    print(f"   Stride: {stride} frames")
    print(f"   Overlap: {chunk_length - stride} frames ({((chunk_length - stride)/chunk_length)*100:.1f}% overlap)")
    
    X, y, subject_ids = [], [], []
    
    for subject_id, item in data.items():
        seq = item["data"]
        label = item["label"]
        
        for start in range(0, len(seq) - chunk_length + 1, stride):
            window = seq[start:start + chunk_length]
            X.append(window)
            y.append(label)
            subject_ids.append(subject_id)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    
    print(f"\n✅ Created {len(X)} sequences")
    print(f"   Shape: {X.shape}")
    print(f"   Sequence distribution: {Counter(y)}")
    
    # Show how many sequences per video
    seq_per_video = Counter(subject_ids)
    print(f"\n   Sequences per video (avg): {np.mean(list(seq_per_video.values())):.1f}")
    print(f"   Videos with >1 sequences: {sum(1 for v in seq_per_video.values() if v > 1)}")
    
    return X, y, subject_ids

# ============================================
# EXTRACT STATISTICAL FEATURES FOR XGBOOST
# ============================================
def extract_statistical_features(X):
    """Extract statistical features"""
    print("\n" + "=" * 60)
    print("📊 Extracting Statistical Features")
    print("=" * 60)
    
    n_samples = X.shape[0]
    n_aus = X.shape[2]
    features = []
    
    for sample_idx in range(n_samples):
        sample_features = []
        seq = X[sample_idx]
        
        for au_idx in range(n_aus):
            au_values = seq[:, au_idx]
            
            # Basic statistics
            sample_features.extend([
                np.mean(au_values),
                np.std(au_values),
                np.max(au_values),
                np.min(au_values),
                np.median(au_values),
                np.percentile(au_values, 25),
                np.percentile(au_values, 75),
                np.percentile(au_values, 90),
            ])
            
            # Temporal features
            diff_au = np.diff(au_values)
            if len(diff_au) > 0:
                sample_features.extend([
                    np.mean(diff_au),
                    np.std(diff_au),
                    np.max(np.abs(diff_au)),
                    np.sum(np.abs(diff_au)),
                ])
        
        features.append(sample_features)
    
    features = np.array(features)
    print(f"✅ Extracted {features.shape[1]} features per sequence")
    
    return features

# ============================================
# ATTENTION MECHANISMS
# ============================================
class Attention(nn.Module):
    """Basic Attention mechanism"""
    def __init__(self, hidden_size, bidirectional=True):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        
        if bidirectional:
            self.attention_weights = nn.Linear(hidden_size * 2, 1)
        else:
            self.attention_weights = nn.Linear(hidden_size, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_size * 2)
        attention_scores = self.attention_weights(lstm_output)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        return context_vector, attention_weights

class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention mechanism"""
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, x):
        batch_size, seq_len, hidden_size = x.shape
        
        # Linear projections
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        
        # Output projection
        output = self.out_proj(context)
        
        return output, attention_weights

# ============================================
# MODEL 1: BiLSTM with Attention
# ============================================
class BiLSTMWithAttention(nn.Module):
    """Bidirectional LSTM with Attention Layer"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super(BiLSTMWithAttention, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # ✅ Attention Layer
        self.attention = Attention(hidden_size, bidirectional=True)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Apply attention
        context_vector, attention_weights = self.attention(lstm_out)
        context_vector = self.dropout(context_vector)
        output = self.fc(context_vector)
        return output

# ============================================
# MODEL 2: CNN + BiLSTM + Attention
# ============================================
class CNNBiLSTMWithAttention(nn.Module):
    """Complete model: Conv1D + BiLSTM + Attention"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super(CNNBiLSTMWithAttention, self).__init__()
        
        # ✅ Conv1D layers
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.dropout_cnn = nn.Dropout(dropout)
        
        # ✅ Bidirectional LSTM
        self.lstm = nn.LSTM(
            128,  # After CNN layers
            hidden_size, 
            num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # ✅ Attention Layer
        self.attention = Attention(hidden_size, bidirectional=True)
        
        # Final classifier
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        # Input: (batch, seq_len, features)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)
        
        # CNN layers
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout_cnn(x)
        
        # Prepare for LSTM: (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        
        # BiLSTM
        lstm_out, _ = self.lstm(x)
        
        # Attention
        context_vector, _ = self.attention(lstm_out)
        
        # Classification
        context_vector = self.dropout(context_vector)
        output = self.fc(context_vector)
        
        return output

# ============================================
# MODEL 3: Multi-Head Self-Attention + BiLSTM
# ============================================
class MultiHeadAttentionBiLSTM(nn.Module):
    """Multi-Head Self-Attention + BiLSTM"""
    def __init__(self, input_size, hidden_size, num_layers, num_classes, num_heads=4, dropout=0.3):
        super(MultiHeadAttentionBiLSTM, self).__init__()
        
        # ✅ BiLSTM
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # ✅ Multi-Head Self-Attention
        self.self_attention = MultiHeadSelfAttention(hidden_size * 2, num_heads, dropout)
        
        # Layer normalization and feed-forward
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size * 2)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        # BiLSTM
        lstm_out, _ = self.lstm(x)
        
        # Residual connection + Self-Attention
        attention_out, _ = self.self_attention(lstm_out)
        attended = self.layer_norm(lstm_out + attention_out)
        
        # Feed-forward network with residual
        ffn_out = self.ffn(attended)
        output = self.layer_norm(attended + ffn_out)
        
        # Global pooling and classification
        pooled = torch.mean(output, dim=1)
        pooled = self.dropout(pooled)
        final_output = self.fc(pooled)
        
        return final_output

# ============================================
# PYTORCH DATASET
# ============================================
class AUDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# ============================================
# TRAIN DEEP LEARNING MODEL
# ============================================
def train_dl_model(model, train_loader, val_loader, num_epochs, device, model_name):
    """Train deep learning model and return training history"""
    print(f"\n{'='*60}")
    print(f"🚀 Training {model_name}")
    print(f"{'='*60}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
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
        
        # Update scheduler
        scheduler.step(avg_val_loss)
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}] '
                  f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
    
    return model, history

# ============================================
# VIDEO-LEVEL EVALUATION
# ============================================
def evaluate_video_level(model, X_val, y_val, subject_ids_val, model_type='xgboost', device='cpu'):
    """Evaluate model at VIDEO level (not sequence level)"""
    print("\n" + "=" * 60)
    print(f"🎯 VIDEO-LEVEL EVALUATION FOR {model_type.upper()}")
    print("=" * 60)
    
    if model_type in ['bilstm_attention', 'cnn_bilstm_attention', 'multihead_attention']:
        # Deep learning model
        model.eval()
        val_tensor = torch.FloatTensor(X_val).to(device)
        with torch.no_grad():
            outputs = model(val_tensor)
            _, y_pred_seq = torch.max(outputs, 1)
            y_pred_seq = y_pred_seq.cpu().numpy()
    else:
        # XGBoost
        y_pred_seq = model.predict(X_val)
    
    # Group predictions by video
    video_predictions = {}
    video_true_labels = {}
    
    for subject_id, pred, true in zip(subject_ids_val, y_pred_seq, y_val):
        if subject_id not in video_predictions:
            video_predictions[subject_id] = []
            video_true_labels[subject_id] = true
        video_predictions[subject_id].append(pred)
    
    # Apply majority voting
    video_pred_final = []
    video_true_final = []
    video_names = []
    
    for subject_id in video_predictions.keys():
        pred_counts = Counter(video_predictions[subject_id])
        video_pred = pred_counts.most_common(1)[0][0]
        video_pred_final.append(video_pred)
        video_true_final.append(video_true_labels[subject_id])
        video_names.append(subject_id)
        
        # Print details
        print(f"\n{subject_id}:")
        print(f"   True: {video_true_labels[subject_id]} ({['mild','moderate','severe'][video_true_labels[subject_id]]})")
        print(f"   Sequence predictions: {dict(Counter(video_predictions[subject_id]))}")
        print(f"   Final vote: {video_pred} ({['mild','moderate','severe'][video_pred]})")
    
    # Calculate video-level metrics
    video_acc = accuracy_score(video_true_final, video_pred_final)
    video_f1 = f1_score(video_true_final, video_pred_final, average='macro')
    
    print(f"\n📊 VIDEO-LEVEL RESULTS:")
    print(f"   Total videos: {len(video_true_final)}")
    print(f"   Accuracy: {video_acc:.4f} ({video_acc*100:.2f}%)")
    print(f"   Macro F1: {video_f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(video_true_final, video_pred_final)
    
    return video_acc, video_f1, cm, video_true_final, video_pred_final, video_names

# ============================================
# AUGMENT FEATURES FOR XGBOOST
# ============================================
def augment_features(features, labels, target_ratio=0.7):
    """Augment minority classes"""
    print("\n" + "=" * 60)
    print("⚕️ Medical Noise Augmentation")
    print("=" * 60)
    
    X_aug, y_aug = list(features), list(labels)
    
    counts = Counter(labels)
    max_count = max(counts.values())
    target = int(max_count * target_ratio)
    
    print(f"Current: {counts}")
    print(f"Target per class: {target}")
    
    for cls in [1, 2]:
        cls_mask = np.array(labels) == cls
        cls_features = features[cls_mask]
        current = len(cls_features)
        
        if current == 0 or current >= target:
            continue
        
        needed = target - current
        multiplier = int(np.ceil(needed / current))
        
        print(f"\nClass {cls}: {current} → {target} (+{needed})")
        
        for feat in cls_features:
            for _ in range(multiplier):
                noise = np.random.normal(0, 0.005, feat.shape)
                X_aug.append(feat + noise)
                y_aug.append(cls)
    
    X_aug = np.array(X_aug)
    y_aug = np.array(y_aug)
    
    print(f"\n✅ After: {Counter(y_aug)}")
    
    return X_aug, y_aug

# ============================================
# TRAIN XGBOOST
# ============================================
def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost"""
    print("\n" + "=" * 60)
    print("🚀 Training XGBoost")
    print("=" * 60)
    
    counts = Counter(y_train)
    total = len(y_train)
    scale = total / (3 * counts.get(1, 1))
    
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        reg_alpha=0.5,
        scale_pos_weight=scale,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss'
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=30,
        verbose=False
    )
    
    return model

# ============================================
# PLOTTING FUNCTIONS
# ============================================
def plot_training_history(histories, output_folder):
    """Plot training history for all models"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot losses
    ax = axes[0, 0]
    for model_name, history in histories.items():
        if 'train_loss' in history:
            ax.plot(history['train_loss'], label=f'{model_name} Train')
            ax.plot(history['val_loss'], label=f'{model_name} Val', linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot accuracies
    ax = axes[0, 1]
    for model_name, history in histories.items():
        if 'train_acc' in history:
            ax.plot(history['train_acc'], label=f'{model_name} Train')
            ax.plot(history['val_acc'], label=f'{model_name} Val', linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Training and Validation Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / 'training_history.png', dpi=300)
    plt.show()

def plot_confusion_matrices(cm_dict, output_folder):
    """Plot confusion matrices for all models"""
    num_models = len(cm_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(5*num_models, 5))
    
    if num_models == 1:
        axes = [axes]
    
    classes = ['mild', 'moderate', 'severe']
    
    for idx, (model_name, cm) in enumerate(cm_dict.items()):
        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_title(f'{model_name}\nVideo-Level Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(output_folder / 'confusion_matrices.png', dpi=300)
    plt.show()

def plot_final_comparison(results_df, output_folder):
    """Plot final comparison of all models"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = results_df['Model']
    video_acc = results_df['Video_Accuracy'] * 100
    
    # Color gradient based on accuracy
    colors = plt.cm.viridis(video_acc / 100)
    
    bars = ax.bar(models, video_acc, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Video-Level Accuracy (%)', fontsize=12)
    ax.set_title('Model Performance Comparison (30 Epochs)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, video_acc):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
               f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(output_folder / 'final_comparison.png', dpi=300)
    plt.show()

# ============================================
# MAIN PIPELINE
# ============================================
def main():
    print("=" * 80)
    print("🚀 ANXIETY DETECTION - 4 MODEL COMPARISON (WITH ATTENTION)")
    print("=" * 80)
    print(f"📁 AU Data: {AU_DATA_FOLDER}")
    print(f"📄 Ground Truth: {GROUND_TRUTH_FILE}")
    print(f"\n📊 Configuration:")
    print(f"   Sequence length: {CHUNK_LENGTH} frames")
    print(f"   Overlap: {CHUNK_LENGTH - STRIDE} frames ({((CHUNK_LENGTH - STRIDE)/CHUNK_LENGTH)*100:.1f}%)")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Models: XGBoost, BiLSTM+Attention, CNN+BiLSTM+Attention, MultiHead+BiLSTM")
    print("=" * 80)
    
    # Create output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = MAIN_FOLDER / f"model_comparison_attention_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    
    # Load data
    label_map, anxiety_mapping = load_ground_truth()
    if label_map is None:
        return
    
    data = load_au_data(label_map)
    if data is None or len(data) == 0:
        return
    
    # Normalize
    data, scaler = normalize_data(data)
    
    # Create sequences
    X, y, subject_ids = create_sequences(data)
    
    # Split by subject (no leakage)
    print("\n" + "=" * 60)
    print("📊 Train/Validation Split (by subject)")
    print("=" * 60)
    
    unique_subjects = list(set(subject_ids))
    subject_labels = [data[s]["label"] for s in unique_subjects]
    
    train_subjects, val_subjects = train_test_split(
        unique_subjects, test_size=TEST_SIZE, stratify=subject_labels, random_state=RANDOM_STATE
    )
    
    train_mask = np.array([s in train_subjects for s in subject_ids])
    val_mask = np.array([s in val_subjects for s in subject_ids])
    
    X_train_raw = X[train_mask]
    y_train = y[train_mask]
    X_val_raw = X[val_mask]
    y_val = y[val_mask]
    subject_ids_val = [subject_ids[i] for i in range(len(subject_ids)) if val_mask[i]]
    
    print(f"Train subjects: {len(train_subjects)}")
    print(f"Val subjects: {len(val_subjects)}")
    print(f"Train sequences: {len(X_train_raw)}")
    print(f"Val sequences: {len(X_val_raw)}")
    
    # Extract statistical features for XGBoost
    features_train = extract_statistical_features(X_train_raw)
    features_val = extract_statistical_features(X_val_raw)
    
    # Augment features for XGBoost
    X_train_xgb, y_train_xgb = augment_features(features_train, y_train, target_ratio=0.7)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Using device: {device}")
    
    # Prepare data loaders for deep learning models
    train_dataset = AUDataset(X_train_raw, y_train)
    val_dataset = AUDataset(X_val_raw, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Store results
    results = {}
    histories = {}
    video_cms = {}
    
    input_size = X.shape[2]
    num_classes = 3
    
    # ============================================
    # MODEL 1: XGBoost (Baseline)
    # ============================================
    xgb_model = train_xgboost(X_train_xgb, y_train_xgb, features_val, y_val)
    
    video_acc, video_f1, cm, _, _, _ = evaluate_video_level(
        xgb_model, features_val, y_val, subject_ids_val, model_type='xgboost'
    )
    
    results['XGBoost'] = {'video_acc': video_acc, 'video_f1': video_f1}
    video_cms['XGBoost'] = cm
    
    # ============================================
    # MODEL 2: BiLSTM + Attention
    # ============================================
    bilstm_attn = BiLSTMWithAttention(input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes, dropout=0.3).to(device)
    bilstm_attn, bilstm_history = train_dl_model(bilstm_attn, train_loader, val_loader, EPOCHS, device, "BiLSTM + Attention")
    
    histories['BiLSTM+Attention'] = bilstm_history
    
    video_acc, video_f1, cm, _, _, _ = evaluate_video_level(
        bilstm_attn, X_val_raw, y_val, subject_ids_val, model_type='bilstm_attention', device=device
    )
    
    results['BiLSTM+Attention'] = {'video_acc': video_acc, 'video_f1': video_f1}
    video_cms['BiLSTM+Attention'] = cm
    
    # ============================================
    # MODEL 3: CNN + BiLSTM + Attention
    # ============================================
    cnn_bilstm_attn = CNNBiLSTMWithAttention(input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes, dropout=0.3).to(device)
    cnn_bilstm_attn, cnn_history = train_dl_model(cnn_bilstm_attn, train_loader, val_loader, EPOCHS, device, "CNN + BiLSTM + Attention")
    
    histories['CNN+BiLSTM+Attention'] = cnn_history
    
    video_acc, video_f1, cm, _, _, _ = evaluate_video_level(
        cnn_bilstm_attn, X_val_raw, y_val, subject_ids_val, model_type='cnn_bilstm_attention', device=device
    )
    
    results['CNN+BiLSTM+Attention'] = {'video_acc': video_acc, 'video_f1': video_f1}
    video_cms['CNN+BiLSTM+Attention'] = cm
    
    # ============================================
    # MODEL 4: Multi-Head Self-Attention + BiLSTM
    # ============================================
    multihead_attn = MultiHeadAttentionBiLSTM(input_size, HIDDEN_SIZE, NUM_LAYERS, num_classes, NUM_HEADS, dropout=0.3).to(device)
    multihead_attn, multihead_history = train_dl_model(multihead_attn, train_loader, val_loader, EPOCHS, device, "MultiHead Attention + BiLSTM")
    
    histories['MultiHead+BiLSTM'] = multihead_history
    
    video_acc, video_f1, cm, _, _, _ = evaluate_video_level(
        multihead_attn, X_val_raw, y_val, subject_ids_val, model_type='multihead_attention', device=device
    )
    
    results['MultiHead+BiLSTM'] = {'video_acc': video_acc, 'video_f1': video_f1}
    video_cms['MultiHead+BiLSTM'] = cm
    
    # ============================================
    # COMPARISON SUMMARY
    # ============================================
    print("\n" + "=" * 80)
    print("📊 FINAL MODEL COMPARISON - VIDEO-LEVEL ACCURACY")
    print("=" * 80)
    
    comparison_df = pd.DataFrame([
        {
            'Model': model_name,
            'Video_Accuracy': results[model_name]['video_acc'],
            'Video_F1_Score': results[model_name]['video_f1']
        }
        for model_name in results.keys()
    ]).sort_values('Video_Accuracy', ascending=False)
    
    print(comparison_df.to_string(index=False))
    
    # Find best model
    best_model = comparison_df.iloc[0]['Model']
    best_acc = comparison_df.iloc[0]['Video_Accuracy']
    print(f"\n🏆 BEST MODEL: {best_model} with {best_acc*100:.2f}% video-level accuracy")
    
    # Plot all graphs
    plot_training_history(histories, output_folder)
    plot_confusion_matrices(video_cms, output_folder)
    plot_final_comparison(comparison_df, output_folder)
    
    # Save results
    comparison_df.to_csv(output_folder / 'model_comparison.csv', index=False)
    
    # Save detailed report
    with open(output_folder / 'detailed_report.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MODEL COMPARISON REPORT (WITH ATTENTION MECHANISMS)\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Configuration:\n")
        f.write(f"  Sequence length: {CHUNK_LENGTH} frames\n")
        f.write(f"  Stride: {STRIDE} frames\n")
        f.write(f"  Epochs: {EPOCHS}\n")
        f.write(f"  Hidden Size: {HIDDEN_SIZE}\n")
        f.write(f"  Num Layers: {NUM_LAYERS}\n")
        f.write(f"  Num Heads (MultiHead): {NUM_HEADS}\n")
        f.write(f"  Train subjects: {len(train_subjects)}\n")
        f.write(f"  Validation subjects: {len(val_subjects)}\n\n")
        
        f.write("Model Performance (Video-Level):\n")
        for model_name in results.keys():
            f.write(f"\n{model_name}:\n")
            f.write(f"  Accuracy: {results[model_name]['video_acc']:.4f} ({results[model_name]['video_acc']*100:.2f}%)\n")
            f.write(f"  F1-Score: {results[model_name]['video_f1']:.4f}\n")
        
        f.write(f"\n🏆 Best Model: {best_model} with {best_acc*100:.2f}% accuracy\n")
        
        # Add model architecture details
        f.write(f"\n{'='*60}\n")
        f.write("MODEL ARCHITECTURES:\n")
        f.write(f"{'='*60}\n")
        f.write("\n1. XGBoost: Traditional ML with statistical features\n")
        f.write("2. BiLSTM+Attention: Bidirectional LSTM + Basic Attention\n")
        f.write("3. CNN+BiLSTM+Attention: Conv1D + BiLSTM + Basic Attention\n")
        f.write("4. MultiHead+BiLSTM: BiLSTM + Multi-Head Self-Attention\n")
    
    # Save models
    print("\n💾 Saving models...")
    xgb_model.save_model(str(output_folder / 'xgboost_model.json'))
    torch.save(bilstm_attn.state_dict(), output_folder / 'bilstm_attention.pth')
    torch.save(cnn_bilstm_attn.state_dict(), output_folder / 'cnn_bilstm_attention.pth')
    torch.save(multihead_attn.state_dict(), output_folder / 'multihead_attention.pth')
    
    print(f"\n✅ All results saved to: {output_folder}")
    print(f"   - Model comparison: model_comparison.csv")
    print(f"   - Training plots: training_history.png")
    print(f"   - Confusion matrices: confusion_matrices.png")
    print(f"   - Final comparison: final_comparison.png")
    print(f"   - Detailed report: detailed_report.txt")
    
    return results, best_model

if __name__ == "__main__":
    results, best_model = main()