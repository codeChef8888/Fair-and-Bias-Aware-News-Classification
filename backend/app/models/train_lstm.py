# backend/app/models/train_lstm.py

import os
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import RandomOverSampler
from app.models.lstm_model import build_custom_lstm_model

# ==== CONFIG ====
CSV_PATH = "data/news_dataset_merged.csv"
MAX_LENGTH = 60
VOCAB_SIZE = 50000
BATCH_SIZE = 32
EPOCHS = 10
MODEL_DIR = "models/saved_lstm_model.keras"
USE_OVERSAMPLING = False  # Set True to oversample minority classes
EMBEDDING_DIM = 128
DROPOUT_RATE = 0.5
EARLY_STOP_PATIENCE = 3

# ==== LOAD DATA ====
print("📂 Loading dataset...")
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=['headline'])
df = df[df['headline'].str.strip() != '']
assert 'headline' in df.columns and 'category' in df.columns, "CSV must have 'headline' and 'category' columns."

# Encode labels
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['category'])
num_classes = len(label_encoder.classes_)

# Train/test split
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label']
)

# ==== Optional: Oversample minority classes ====
if USE_OVERSAMPLING:
    ros = RandomOverSampler(random_state=42)
    X_train_resampled, y_train_resampled = ros.fit_resample(
        train_df['headline'].values.reshape(-1, 1),
        train_df['label'].values
    )
    X_train_resampled = X_train_resampled.ravel()
    train_df = pd.DataFrame({'headline': X_train_resampled, 'label': y_train_resampled})
    print("✅ Oversampled minority classes")

# ==== Compute class weights ====
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_df['label']),
    y=train_df['label']
)
class_weight_dict = dict(zip(np.unique(train_df['label']), class_weights))
print("📊 Class weights:", class_weight_dict)

# ==== TF Dataset Conversion ====
def preprocess_text(text, label):
    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r'http\S+|www.\S+|https\S+', '')
    text = tf.strings.regex_replace(text, r'\(reuters\)| \(ap\)| \(afp\)', '')
    text = tf.strings.regex_replace(text, r'([a-z])([A-Z])', r'\1 \2')
    text = tf.strings.regex_replace(text, r"'s\b", "")
    text = tf.strings.regex_replace(text, r'\\', ' ')
    text = tf.strings.regex_replace(text, r'[^a-zA-Z0-9\s-]', '')
    text = tf.strings.regex_replace(text, r'\s+', ' ')
    text = tf.strings.strip(text)
    return text, label

def filter_empty(text, label):
    return tf.strings.length(text) > 0

train_ds = tf.data.Dataset.from_tensor_slices((train_df['headline'].values, train_df['label'].values))
train_ds = train_ds.map(preprocess_text).filter(filter_empty)

test_ds = tf.data.Dataset.from_tensor_slices((test_df['headline'].values, test_df['label'].values))
test_ds = test_ds.map(preprocess_text).filter(filter_empty)

# ==== TEXT VECTORIZATION ====
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_sequence_length=MAX_LENGTH
)
vectorizer.adapt(train_ds.map(lambda text, label: text))

train_ds = train_ds.map(lambda text, label: (vectorizer(text), label)) \
                   .batch(BATCH_SIZE, drop_remainder=True) \
                   .prefetch(tf.data.AUTOTUNE) \
                   .repeat()

test_ds = test_ds.map(lambda text, label: (vectorizer(text), label)) \
                 .batch(BATCH_SIZE, drop_remainder=True) \
                 .prefetch(tf.data.AUTOTUNE)

# ==== BUILD MODEL ====
print("🧱 Building improved LSTM model...")
model = build_custom_lstm_model(
    vocab_size=VOCAB_SIZE,
    max_length=MAX_LENGTH,
    num_classes=num_classes,
    embedding_dim=EMBEDDING_DIM,
    dropout_rate=DROPOUT_RATE
)
model.summary()

# ==== TRAIN ====
from tensorflow.keras.callbacks import EarlyStopping

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=EARLY_STOP_PATIENCE,
    restore_best_weights=True
)

steps_per_epoch = len(train_df) // BATCH_SIZE
validation_steps = len(test_df) // BATCH_SIZE

print("🚀 Training started...")
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    class_weight=class_weight_dict,
    callbacks=[early_stopping]
)

# ==== SAVE MODEL & VECTORIZER ====
os.makedirs(os.path.dirname(MODEL_DIR), exist_ok=True)
model.save(MODEL_DIR)

# Save vocab and classes
vocab = vectorizer.get_vocabulary()
np.save(os.path.join(os.path.dirname(MODEL_DIR), "vocab.npy"), vocab)
np.save(os.path.join(os.path.dirname(MODEL_DIR), "classes.npy"), label_encoder.classes_)

print(f"✅ Model and assets saved to {MODEL_DIR}")
