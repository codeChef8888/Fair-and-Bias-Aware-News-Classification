# backend/app/models/train_svm.py

import os
import pickle
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import classification_report, f1_score, top_k_accuracy_score
from imblearn.over_sampling import RandomOverSampler
from tqdm import tqdm

from app.preprocessing.text_preprocessor import TextPreprocessors
from app.models.svm_linear import LinearSvmOvr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_svm_all_news(
    max_features=200000,
    C=1.0,
    n_iters=5000,
    batch_size=128,
    early_stop_patience=500,
    svd_components=800,
    top_k=3,
    verbose=True
):
    logger.info("🚀 Starting LinearSVM OvR training...")

    # --- Load dataset ---
    data_path = os.path.join(os.path.dirname(__file__), '../../data/news_dataset_merged.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found.")

    df = pd.read_csv(data_path)
    df['category'] = df['category'].astype(str).str.upper().str.strip()
    df = df[df['category'].notna() & (df['category'] != '')]
    df['text'] = ((df['headline'].fillna('') * 2) + ' ' + df['short_description'].fillna('')).str.strip()
    df = df[['text', 'category']].rename(columns={'category': 'label'}).reset_index(drop=True)

    X = df['text'].values
    y = df['label'].values

    # --- Train/Val split ---
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logger.info(f"🧠 Train: {len(X_train)} samples, Val: {len(X_val)} samples")

    # --- Oversample minority classes ---
    ros = RandomOverSampler(random_state=42)
    X_train, y_train = ros.fit_resample(X_train.reshape(-1,1), y_train)
    X_train = X_train.ravel()
    logger.info("✅ Oversampled minority classes.")

    # --- Compute aggressive class weights ---
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    logger.info("📊 Aggressive class weights computed.")

    # --- TF-IDF preprocessing ---
    preprocessor = TextPreprocessors(
        vectorization='tfidf',
        max_features=max_features,
        ngram_range=(1,4),
        min_df=3,
        max_df=0.85,
        lemmatize=True,
        n_process=2
    )
    logger.info("📦 Fitting TF-IDF on training data...")
    X_train_vec = preprocessor.fit_transform(tqdm(X_train, desc="TF-IDF fitting"))
    X_val_vec = preprocessor.transform(tqdm(X_val, desc="TF-IDF transforming"))
    logger.info(f"✅ TF-IDF shapes: train={X_train_vec.shape}, val={X_val_vec.shape}")

    # --- Optional SVD ---
    if svd_components and svd_components < X_train_vec.shape[1]:
        svd = TruncatedSVD(n_components=svd_components, random_state=42)
        X_train_vec = svd.fit_transform(X_train_vec)
        X_val_vec = svd.transform(X_val_vec)
        logger.info(f"🌀 Applied TruncatedSVD: {svd_components} components")
    else:
        svd = None

    # --- Train Linear SVM OvR ---
    model = LinearSvmOvr(
        C=C,
        n_iters=n_iters,
        batch_size=batch_size,
        class_weights=class_weight_dict,
        verbose=verbose,
        patience=early_stop_patience
    )
    model.fit(X_train_vec, y_train, X_val_vec, y_val)
    logger.info("✅ Training completed")

    # --- Evaluation ---
    y_pred = model.predict(X_val_vec)
    accuracy = np.mean(y_pred == y_val)
    macro_f1 = f1_score(y_val, y_pred, average='macro')
    micro_f1 = f1_score(y_val, y_pred, average='micro')
    try:
        topk_acc = top_k_accuracy_score(y_val, model.predict_proba(X_val_vec), k=top_k, labels=classes)
    except Exception:
        topk_acc = None

    logger.info(f"🎯 Validation Accuracy: {accuracy:.4f}")
    logger.info(f"📊 Macro F1: {macro_f1:.4f}, Micro F1: {micro_f1:.4f}")
    if topk_acc:
        logger.info(f"🎯 Top-{top_k} Accuracy: {topk_acc:.4f}")

    # --- Save model ---
    os.makedirs('models', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_file = f'models/linear_svm_all_news_{timestamp}.pkl'
    with open(model_file, 'wb') as f:
        pickle.dump({
            'model': model,
            'preprocessor': preprocessor,
            'svd': svd,
            'classes': classes.tolist()
        }, f)
    logger.info(f"💾 Model saved to '{model_file}'")

    return model, preprocessor

if __name__ == "__main__":
    train_svm_all_news(
        max_features=200000,
    C=1.0,
    n_iters=5000,
    batch_size=128,
    early_stop_patience=500,
    svd_components=800,
    top_k=3,
    verbose=True
    )
