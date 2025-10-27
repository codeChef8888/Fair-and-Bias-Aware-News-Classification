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
from scipy.sparse import vstack

from tqdm import tqdm

from app.preprocessing.text_preprocessor import TextPreprocessors
from app.models.logistic_regression import LogisticRegressionMultiClass
# from app.utils.text_processing import TextPreprocessor


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def train_logistic_all_news(
    max_features: int = 100000,
    learning_rate: float = 0.01,
    n_iters: int = 1000,
    l2_lambda: float = 0.001,
    batch_size: int = 128,
    early_stop_patience: int = 500,
    svd_components: int = 500,
    top_k: int = 3,
    verbose: bool = True
):
    logger.info("🚀 Starting Logistic OvR training on Combined News dataset (ALL categories)...")
    start_time = pd.Timestamp.now()

    # --- Load dataset ---
    data_path = os.path.join(os.path.dirname(__file__), '../../data/news_dataset_merged.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found.")

    df = pd.read_csv(data_path)
    logger.info(f"📦 Loaded dataset with {len(df)} samples and columns: {list(df.columns)}")

    # --- Prepare text and labels ---
    df['category'] = df['category'].astype(str).str.upper().str.strip()
    df = df[df['category'].notna() & (df['category'] != '')]

    # Combine headline + short_description for better clarity
    df['text'] = ((df['headline'].fillna('').astype(str) * 2) + ' ' + df['short_description'].fillna('').astype(str)).str.strip()
    df = df[['text', 'category']].rename(columns={'category': 'label'}).reset_index(drop=True)
    logger.info(f"✅ Using ALL categories. Total unique labels: {df['label'].nunique()}")

    X = df['text'].astype(str).values
    y = df['label'].values

    # --- Train/Validation split ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"🧠 Training on {len(X_train)} samples, Validation on {len(X_val)} samples")

    # --- Compute class weights ---
    classes, class_counts = np.unique(y_train, return_counts=True)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    logger.info("📊 Class weights computed.")

    # --- TF-IDF preprocessing ---
    preprocessor = TextPreprocessors(
        vectorization='tfidf',
        max_features=max_features,
        ngram_range=(1, 4),
        min_df=3,
        max_df=0.85,
        remove_stopwords=True,
        lemmatize=True,
        n_process=2
    )

    logger.info("📦 Fitting TF-IDF on training data...")
    X_train_vec = preprocessor.fit_transform(tqdm(X_train, desc="TF-IDF fitting"))
    X_val_vec = preprocessor.transform(tqdm(X_val, desc="TF-IDF transforming"))
    logger.info(f"✅ TF-IDF shapes: train={X_train_vec.shape}, val={X_val_vec.shape}")

    # --- Apply TruncatedSVD (sparse-friendly) ---
    if svd_components and svd_components < X_train_vec.shape[1]:
        svd = TruncatedSVD(n_components=svd_components, random_state=42)
        X_train_vec = svd.fit_transform(X_train_vec)
        X_val_vec = svd.transform(X_val_vec)
        logger.info(f"🌀 Applied TruncatedSVD: {svd_components} components")
    else:
        svd = None

    # --- Train Logistic OvR model ---
    model = LogisticRegressionMultiClass(
        learning_rate=learning_rate,
        n_iters=n_iters,
        batch_size=batch_size,
        l2_lambda=l2_lambda, 
        class_weight=class_weight_dict,
        early_stop_patience=early_stop_patience,
        verbose=verbose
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

    # --- Save evaluation report ---
    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    report_file = f'reports/evaluation_report_{timestamp}.txt'
    with open(report_file, 'w') as f:
        f.write("📌 Training Hyperparameters:\n")
        f.write(f"Max Features: {max_features}\n")
        f.write(f"Learning Rate: {learning_rate}\n")
        f.write(f"Number of Iterations: {n_iters}\n")
        f.write(f"L2 Lambda: {l2_lambda}\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Early Stop Patience: {early_stop_patience}\n")
        f.write(f"SVD Components: {svd_components}\n")
        f.write(f"Top-K Accuracy: {top_k}\n\n")

        f.write(f"Validation Accuracy: {accuracy:.4f}\n")
        f.write(f"Macro F1: {macro_f1:.4f}\n")
        f.write(f"Micro F1: {micro_f1:.4f}\n")
        if topk_acc:
            f.write(f"Top-{top_k} Accuracy: {topk_acc:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_val, y_pred, digits=3))
    logger.info(f"💾 Evaluation report saved to '{report_file}'")

    # --- Save model ---
    os.makedirs('models', exist_ok=True)
    model_file = f'models/logistic_all_news_{timestamp}.pkl'
    with open(model_file, 'wb') as f:
        pickle.dump({
            'model': model,
            'preprocessor': preprocessor,
            'svd': svd,
            'classes': classes.tolist()
        }, f)
    logger.info(f"💾 Model saved to '{model_file}'")
    logger.info(f"⏱️ Total time: {pd.Timestamp.now() - start_time}")

    return model, preprocessor


if __name__ == "__main__":
    train_logistic_all_news(
        max_features=200000,
        learning_rate=0.001,
        n_iters=10000,
        l2_lambda=0.0005,
        batch_size=128,
        early_stop_patience=700,
        svd_components=800,
        top_k=3,
        verbose=True
    )
