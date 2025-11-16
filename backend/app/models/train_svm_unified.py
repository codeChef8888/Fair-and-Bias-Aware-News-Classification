# backend/app/models/train_svm.py

import os
import pickle
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, LinearSVC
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
    verbose=True,
    sample_for_debug=False,
    sample_size=10000,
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

    # optionally sample for faster iteration
    if sample_for_debug and len(X) > sample_size:
        idx = np.random.RandomState(42).choice(len(X), size=sample_size, replace=False)
        X = X[idx]
        y = y[idx]
        logger.info(f"⚡ Sampled {sample_size} rows for faster iteration")

    # --- Train/Val split ---
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logger.info(f"🧠 Train: {len(X_train)} samples, Val: {len(X_val)} samples")

    # --- Oversample minority classes ---
    ros = RandomOverSampler(random_state=42)
    X_train, y_train = ros.fit_resample(X_train.reshape(-1, 1), y_train)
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
        ngram_range=(1, 4),
        min_df=3,
        max_df=0.85,
        lemmatize=True,
        n_process=2,
    )

    logger.info("📦 Fitting TF-IDF on training data...")
    X_train_vec = preprocessor.fit_transform(tqdm(X_train, desc="TF-IDF fitting"))
    X_val_vec = preprocessor.transform(tqdm(X_val, desc="TF-IDF transforming"))
    logger.info(f"✅ TF-IDF shapes: train={X_train_vec.shape}, val={X_val_vec.shape}")

    # --- Optional SVD ---
    svd = None
    if svd_components and svd_components < X_train_vec.shape[1]:
        svd = TruncatedSVD(n_components=svd_components, random_state=42)
        X_train_vec = svd.fit_transform(X_train_vec)
        X_val_vec = svd.transform(X_val_vec)
        logger.info(f"🌀 Applied TruncatedSVD: {svd_components} components")

    # Make output dirs
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    vectorizer_file = f"models/tfidf_vectorizer_svm_{timestamp}.pkl"
    try:
        # assumes your TextPreprocessors exposes the underlying sklearn vectorizer as `.vectorizer`
        with open(vectorizer_file, "wb") as f:
            pickle.dump(preprocessor.vectorizer, f)
        logger.info(f"Saved TF-IDF vectorizer -> {vectorizer_file}")
    except Exception as e:
        logger.warning("Could not save preprocessor.vectorizer: %s", e)

    # --- Save SVD transformer if used ---
    svd_file = None
    if svd is not None:
        svd_file = f"models/svd_transformer_svm_{timestamp}.pkl"
        with open(svd_file, "wb") as f:
            pickle.dump(svd, f)
        logger.info(f"Saved SVD transformer -> {svd_file}")

    # --- Train Linear SVM OvR (custom) ---
    modelSVM = LinearSvmOvr(
        C=C,
        n_iters=n_iters,
        batch_size=batch_size,
        class_weights=class_weight_dict,
        verbose=verbose,
        patience=early_stop_patience,
    )
    modelSVM.fit(X_train_vec, y_train, X_val_vec, y_val)
    logger.info("✅ Custom SVM training completed")

    # --- Evaluation (custom) ---
    y_pred_custom = modelSVM.predict(X_val_vec)
    accuracy_custom = np.mean(y_pred_custom == y_val)
    macro_f1_custom = f1_score(y_val, y_pred_custom, average='macro')
    micro_f1_custom = f1_score(y_val, y_pred_custom, average='micro')
    try:
        topk_acc_custom = top_k_accuracy_score(y_val, modelSVM.predict_proba(X_val_vec), k=top_k, labels=classes)
    except Exception:
        topk_acc_custom = None

    # Save custom model using its save() method (if available) or pickle
    custom_model_file = f"models/svm_custom_{timestamp}.pkl"
    try:
        modelSVM.save(custom_model_file)
        logger.info(f"💾 Custom SVM model saved -> {custom_model_file}")
    except Exception as e:
        logger.warning("Could not save custom SVM model via .save(): %s", e)
        try:
            with open(custom_model_file, "wb") as f:
                pickle.dump(modelSVM, f)
            logger.info(f"💾 Custom SVM model pickled -> {custom_model_file}")
        except Exception as e2:
            logger.error("Could not pickle custom SVM model: %s", e2)

    # save custom evaluation report
    custom_report = f"reports/svm_custom_evaluation_report_{timestamp}.txt"
    with open(custom_report, "w") as f:
        f.write("📌 Custom SVM Model Evaluation Report\n\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Validation Accuracy: {accuracy_custom:.4f}\n")
        f.write(f"Macro F1: {macro_f1_custom:.4f}\n")
        f.write(f"Micro F1: {micro_f1_custom:.4f}\n")
        if topk_acc_custom:
            f.write(f"Top-{top_k} Accuracy: {topk_acc_custom:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_val, y_pred_custom, digits=4))
    logger.info(f"💾 Custom SVM evaluation report saved -> {custom_report}")

    # ------------------------------
    # 2) Train scikit-learn SVM
    # ------------------------------
    logger.info("📦 Training scikit-learn Linear SVM classifier...")

    sklearn_svm = LinearSVC(max_iter=5000, class_weight=class_weight_dict, random_state=42)
    clf = CalibratedClassifierCV(sklearn_svm)  # Enables probability prediction
    clf.fit(X_train_vec, y_train)
    logger.info("✅ sklearn SVM training completed")

    # --- Evaluation sklearn model---
    y_pred_sklearn = clf.predict(X_val_vec)
    accuracy_sklearn = np.mean(y_pred_sklearn == y_val)
    macro_f1_sklearn = f1_score(y_val, y_pred_sklearn, average='macro')
    micro_f1_sklearn = f1_score(y_val, y_pred_sklearn, average='micro')
    try:
        topk_acc_sklearn = top_k_accuracy_score(y_val, clf.predict_proba(X_val_vec), k=top_k, labels=classes)
    except Exception:
        topk_acc_sklearn = None
    logger.info(f"🎯 Validation Accuracy (sklearn): {accuracy_sklearn:.4f}")

    # Save sklearn model (pickled)
    sklearn_model_file = f"models/svm_sklearn_{timestamp}.pkl"
    try:
        with open(sklearn_model_file, "wb") as f:
            pickle.dump(clf, f)
        logger.info(f"💾 scikit-learn SVM model saved -> {sklearn_model_file}")
    except Exception as e:
        logger.warning("Could not save scikit-learn SVM model: %s", e)

    # save sklearn evaluation report
    sklearn_report = f"reports/svm_sklearn_evaluation_report_{timestamp}.txt"
    with open(sklearn_report, "w") as f:
        f.write("📌 scikit-learn SVM Model Evaluation Report\n\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Validation Accuracy: {accuracy_sklearn:.4f}\n")
        f.write(f"Macro F1: {macro_f1_sklearn:.4f}\n")
        f.write(f"Micro F1: {micro_f1_sklearn:.4f}\n")
        if topk_acc_sklearn:
            f.write(f"Top-{top_k} Accuracy: {topk_acc_sklearn:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_val, y_pred_sklearn, digits=4))
    logger.info(f"Saved sklearn evaluation report -> {sklearn_report}")

    logger.info("✅ Training & saving finished — all artifacts are in `models/` and `reports/`")

    # return the objects in case caller wants to inspect them
    return {
        "custom_model": modelSVM,
        "sklearn_model": clf,
        "preprocessor": preprocessor,
        "svd": svd,
        "files": {
            "vectorizer": vectorizer_file,
            "svd": svd_file,
            "custom_model": custom_model_file,
            "sklearn_model": sklearn_model_file,
            "custom_report": custom_report,
            "sklearn_report": sklearn_report,
        }
    }



if __name__ == "__main__":
    train_svm_all_news(
        max_features=200000,
        C=1.0,
        n_iters=5000,
        batch_size=128,
        early_stop_patience=500,
        svd_components=800,
        top_k=3,
        verbose=True,
        sample_for_debug=False,
        sample_size=10000,
    )
