import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils import compute_class_weight
import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, BatchNormalization, Dropout
from tensorflow.keras.layers import SimpleRNN, LSTM, Bidirectional, Dense, GlobalAveragePooling1D
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, accuracy_score

from tensorflow.keras.layers import Conv1D, BatchNormalization, Dropout, SimpleRNN, Bidirectional, LSTM, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime
import io
import os
import matplotlib.pyplot as plt
import seaborn as sns


from tensorflow.keras.layers import Input, Masking, Dense, Bidirectional, LSTM, Dropout, Attention
from tensorflow.keras.models import Model
import tensorflow as tf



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

def build_model(max_seq_len, num_features, num_classes):
    inputs = tf.keras.layers.Input(shape=(max_seq_len, num_features))

    # Mask padded values
    x = Masking(mask_value=0.0)(inputs)
    
    # Optional Dense projection
    x = Dense(128, activation="relu")(x)
    
    # BiLSTM with recurrent dropout
    x = Bidirectional(LSTM(128, return_sequences=True, recurrent_dropout=0.2))(x)
    
    # Self-attention
    x = SelfAttention()(x)
    
    # Dense layers
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model


class Attention(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.score_dense = tf.keras.layers.Dense(1)

    def call(self, inputs, mask=None):
        scores = self.score_dense(inputs)
        scores = tf.squeeze(scores, axis=-1)

        if mask is not None:
            mask = tf.cast(mask, tf.float32)
            scores += (1.0 - mask) * -1e9

        weights = tf.nn.softmax(scores, axis=1)
        context = tf.reduce_sum(
            inputs * tf.expand_dims(weights, -1),
            axis=1
        )
        return context

from tensorflow.keras.layers import Layer
import tensorflow as tf

class SelfAttention(Layer):
    def __init__(self, **kwargs):
        super(SelfAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight",
                                 shape=(input_shape[-1], 1),
                                 initializer="random_normal",
                                 trainable=True)
        self.b = self.add_weight(name="att_bias",
                                 shape=(input_shape[1], 1),
                                 initializer="zeros",
                                 trainable=True)
        super(SelfAttention, self).build(input_shape)

    def call(self, inputs):
        # inputs: (batch_size, time_steps, hidden_dim)
        e = tf.keras.backend.tanh(tf.keras.backend.dot(inputs, self.W) + self.b)
        a = tf.keras.backend.softmax(e, axis=1)
        output = tf.keras.backend.sum(inputs * a, axis=1)
        return output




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

MAIN_FOLDER = os.getcwd()   # current working directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

NEW_MODEL_FOLDER = os.path.join(
    MAIN_FOLDER,
    "anxiety",
    f"anxiety_model_{timestamp}"
)


MODELS_FOLDER = os.path.join(NEW_MODEL_FOLDER, "models")
RESULTS_FOLDER = os.path.join(NEW_MODEL_FOLDER, "results")


os.makedirs(MODELS_FOLDER, exist_ok=True)
os.makedirs(NEW_MODEL_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)





# ===== CONFIG =====
labels_csv = r"C:\Users\rkchi\Downloads\Omni-Repo\summary_3.csv"
au_folder = Path(r"Z:\face_landmark_server\data\collected_csvs")
au_suffix = "_r"
max_seq_len = 1200
random_state = 42

# ===== 1. Load labels =====
labels_df = pd.read_csv(labels_csv)

labels_df  = labels_df.dropna()
labels_df["video_id"] = labels_df["video_id"].str.replace(".csv", "", regex=False)
print(f"Total labels loaded: {len(labels_df)}")
print(labels_df["anxiety_level"].value_counts())


video_id_to_label = dict(zip(labels_df["video_id"], labels_df["anxiety_level"]))


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))
ax = sns.countplot(x=labels_df["anxiety_level"])

plt.title("Label Distribution")
plt.xlabel("Label")
plt.ylabel("Count")
plt.xticks(rotation=45)

# Add counts on top of bars
for container in ax.containers:
    ax.bar_label(container)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER,"distribution_graph.png"), dpi=300, bbox_inches="tight")
plt.show()



# ===== 2. Load AU sequences =====
X_sequences = []
y_labels = []
video_ids = []

for au_file in au_folder.glob("*.csv"):
    video_id = au_file.stem

    if video_id not in video_id_to_label:
        continue

    label = video_id_to_label[video_id]

    au_df = pd.read_csv(au_file)

    au_cols = [c for c in au_df.columns if c.endswith(au_suffix)]

    if len(au_cols) == 0:
        continue

    seq = au_df[au_cols].values
    X_sequences.append(seq)
    y_labels.append(label)
    video_ids.append(video_id)

print(f"Total videos loaded: {len(video_ids)}")

# ===== 3. Encode labels =====
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)
num_classes = len(le.classes_)
y_onehot = to_categorical(y_encoded, num_classes=num_classes)

# ===== 4. Video-level train/validation split =====
video_train_ids, video_val_ids = train_test_split(
    video_ids, test_size=0.2, random_state=random_state, stratify=y_labels
)

# video_train_ids = [i for i in video_ids if i.startswith("STU")]
# video_val_ids = [i for i in video_ids if not i.startswith("STU")]


X_train = [seq for seq, vid in zip(X_sequences, video_ids) if vid in video_train_ids and not vid.startswith("STU")]
y_train = [label for label, vid in zip(y_labels, video_ids) if vid in video_train_ids and not vid.startswith("STU")]

X_val = [seq for seq, vid in zip(X_sequences, video_ids) if vid in video_val_ids and not vid.startswith("STU")]
y_val = [label for label, vid in zip(y_labels, video_ids) if vid in video_val_ids and not vid.startswith("STU")]

print(f"Number of training videos: {len(X_train)}")
print(f"Number of validation videos: {len(X_val)}")

# Pad sequences
X_train_padded = pad_sequences(X_train, maxlen=max_seq_len, dtype='float32', padding='post', truncating='post')
X_val_padded = pad_sequences(X_val, maxlen=max_seq_len, dtype='float32', padding='post', truncating='post')

y_train_encoded = le.transform(y_train)
y_val_encoded = le.transform(y_val)

y_train_onehot = to_categorical(y_train_encoded, num_classes=num_classes)
y_val_onehot = to_categorical(y_val_encoded, num_classes=num_classes)

# ===== 5. Build Conv1D + RNN + BiLSTM model =====
num_features = X_train_padded.shape[2]
input_shape=(max_seq_len, num_features)# Number of frames per video, Number of features per frame (AUs)


#     Conv1D(64, kernel_size=5, activation='relu', padding='same', input_shape=(max_seq_len, num_features)),
#     BatchNormalization(),
#     Dropout(0.3),
#     SimpleRNN(32, return_sequences=True),
#     Bidirectional(LSTM(64, return_sequences=False)),
#     Dense(64, activation='relu'),
#     Dropout(0.3),
#     Dense(num_classes, activation='softmax')


# val accuracy reduced after increase in label

# Conv1D(256, kernel_size=5, activation='relu', padding='same')
# BatchNormalization()
# Dropout(0.5)
# Bidirectional(LSTM(256, return_sequences=True))
# GlobalAveragePooling1D()   # Instead of SimpleRNN, reduces overfitting
# Dense(256, activation='relu')
# Dropout(0.5)
# Dense(num_classes, activation='softmax')


model = Sequential([
    # Convolutional feature extractorConv1D(64, kernel_size=5, activation='relu', padding='same', input_shape=(max_seq_len, num_features)),
    Conv1D(64, kernel_size=5, activation='relu', padding='same', input_shape=(max_seq_len, num_features)),
    BatchNormalization(),
    Dropout(0.3),
    SimpleRNN(32, return_sequences=True),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])


# model = build_model(
#     max_seq_len,
#     num_features,
#     num_classes
# )

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()



# # Advanced optimizer for larger dataset
# initial_lr = 0.0002  # Slightly lower LR for stability
# optimizer = tensorflow.keras.optimizers.Adam(
#         learning_rate=initial_lr,
#         beta_1=0.9,
#         beta_2=0.999,
#         epsilon=1e-07,
#         clipnorm=0.8  # Tighter gradient clipping
#     )
    
# model.compile(
#         optimizer=optimizer,
#         loss='categorical_crossentropy',
#         metrics=['accuracy']
#     )
model.summary()

# ===== 6. Train =====
history = model.fit(
    X_train_padded, y_train_onehot,
    validation_data=(X_val_padded, y_val_onehot),
    epochs=30,
    batch_size=16
)
# Predictions
y_probs = model.predict(X_val_padded)
y_pred = np.argmax(y_probs, axis=1)

y_true = np.argmax(y_val_onehot, axis=1)

# Accuracy %
accuracy = accuracy_score(y_true, y_pred) * 100
print(f"\nAccuracy: {accuracy:.2f}%\n")


# ===== 7. Print final metrics =====
train_acc = history.history['accuracy'][-1]
train_loss = history.history['loss'][-1]
val_acc = history.history['val_accuracy'][-1]
val_loss = history.history['val_loss'][-1]




print("\n=== Final Metrics ===")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Training Loss: {train_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Validation Loss: {val_loss:.4f}")



regression_model = Sequential([
    Conv1D(64, kernel_size=5, activation='relu', padding='same',
           input_shape=(max_seq_len, num_features)),
    BatchNormalization(),
    Dropout(0.3),

    SimpleRNN(32, return_sequences=True),
    Bidirectional(LSTM(64, return_sequences=False)),


    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(1)
 # linear activation by default
])


regression_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

past=regression_model.fit(   
    X_train_padded, y_train_onehot,
    validation_data=(X_val_padded, y_val_onehot),
    epochs=30,
    batch_size=16
)
plot_learning_curves(past,RESULTS_FOLDER )

y_pred = regression_model.predict(X_val_padded)
y_pred = y_pred.squeeze()

test_loss, test_mae = regression_model.evaluate(X_val_padded, y_val_onehot, verbose=0)
print("Validation MAE:", test_mae)



# ===== 8. Video-level confusion matrices =====
def compute_and_plot_cm(X_data, y_true_onehot, dataset_name):
    y_pred_probs = model.predict(X_data)

    y_pred_indices = np.argmax(y_pred_probs, axis=1)
    y_true_indices = np.argmax(y_true_onehot, axis=1)
    
    y_true_labels = [le.classes_[i] for i in y_true_indices]
    y_pred_labels = [le.classes_[i] for i in y_pred_indices]

    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_)
    print(f"\nConfusion Matrix ({dataset_name}):")
    print(cm)

    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    plt.figure(figsize=(6,6))
    disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
    plt.title(f"{dataset_name} Confusion Matrix")
    plt.savefig(os.path.join(RESULTS_FOLDER,f"{dataset_name}_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.show()

# Training CM
compute_and_plot_cm(X_train_padded, y_train_onehot, dataset_name="Training")

# Validation CM
compute_and_plot_cm(X_val_padded, y_val_onehot, dataset_name="Validation")

