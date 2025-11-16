
import os
import pickle
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SklearnLogistic
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import classification_report, f1_score, top_k_accuracy_score

from tqdm import tqdm

# adjust imports to match your project layout:
from ..preprocessing.text_preprocessor import TextPreprocessors
from .logistic_regression import LogisticRegressionMultiClass

# -------------------- Logging --------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def train_both_logistic(
    data_relpath="../../data/news_dataset_merged.csv",
    max_features: int = 200000,
    svd_components: int | None = 800,
    top_k: int = 3,
    random_state: int = 42,
):
    logger.info("▶ Starting combined training (custom logistic + sklearn logistic)")

    # Paths
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, data_relpath)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    df["category"] = df["category"].astype(str).str.upper().str.strip()
    df = df[df["category"].notna() & (df["category"] != "")]
    df["text"] = (
        (df["headline"].fillna("").astype(str) * 2) + " " + df["short_description"].fillna("").astype(str)
    )
    df = df[["text", "category"]].rename(columns={"category": "label"})
    logger.info(f"Loaded dataset: {len(df)} rows, {df['label'].nunique()} unique labels")

    X = df["text"].astype(str).values
    y = df["label"].values

    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    logger.info(f"Split: train={len(X_train)}, val={len(X_val)}")

    # Class weights
    classes = np.unique(y_train)
    class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    logger.info("Computed class weights")

    # TF-IDF
    preprocessor = TextPreprocessors(
        vectorization="tfidf",
        max_features=max_features,
        ngram_range=(1, 4),
        min_df=3,
        max_df=0.85,
        remove_stopwords=True,
        lemmatize=True,
        n_process=2
    )
    logger.info("Fitting TF-IDF vectorizer...")
    X_train_vec = preprocessor.fit_transform(tqdm(X_train, desc="TF-IDF fit"))
    X_val_vec = preprocessor.transform(tqdm(X_val, desc="TF-IDF transform"))
    logger.info(f"TF-IDF shapes -> train: {X_train_vec.shape}, val: {X_val_vec.shape}")

    # Optionally SVD
    svd = None
    if svd_components and svd_components < X_train_vec.shape[1]:
        logger.info(f"Applying TruncatedSVD (n_components={svd_components})")
        svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
        X_train_vec = svd.fit_transform(X_train_vec)
        X_val_vec = svd.transform(X_val_vec)
        logger.info(f"SVD output shape -> train: {X_train_vec.shape}, val: {X_val_vec.shape}")

    # Make output dirs
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # --- Save only the sklearn TF-IDF vectorizer (safe cross-system) ---
    vectorizer_file = "models/tfidf_vectorizer_logistic.pkl"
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
        svd_file = f"models/svd_transformer_{timestamp}.pkl"
        with open(svd_file, "wb") as f:
            pickle.dump(svd, f)
        logger.info(f"Saved SVD transformer -> {svd_file}")

    # ------------------------------
    # 1) Train custom LogisticRegressionMultiClass
    # ------------------------------
    logger.info("Training custom LogisticRegressionMultiClass (your implementation)")
    custom_lr = LogisticRegressionMultiClass(
        learning_rate=0.001,
        n_iters=15000,
        batch_size=128,
        l2_lambda=0.0005,
        class_weight=class_weight_dict,
        early_stop_patience=700,
        verbose=False
    )

    # Fit using validation data for early stopping (your class supports it)
    custom_lr.fit(X_train_vec, y_train, X_val_vec, y_val)
    logger.info("Custom logistic training finished")

    # Evaluate custom model
    y_pred_custom = custom_lr.predict(X_val_vec)
    acc_custom = np.mean(y_pred_custom == y_val)
    macro_f1_custom = f1_score(y_val, y_pred_custom, average="macro")
    micro_f1_custom = f1_score(y_val, y_pred_custom, average="micro")
    try:
        topk_custom = top_k_accuracy_score(y_val, custom_lr.predict_proba(X_val_vec), k=top_k, labels=classes)
    except Exception:
        topk_custom = None

    logger.info(f"[Custom] Acc: {acc_custom:.4f}, MacroF1: {macro_f1_custom:.4f}, MicroF1: {micro_f1_custom:.4f}")

    # Save custom model using its save() method (you confirmed it exists)
    custom_model_file = f"models/logistic_custom_{timestamp}.pkl"
    try:
        custom_lr.save(custom_model_file)
        logger.info(f"Saved custom logistic model -> {custom_model_file}")
    except Exception as e:
        logger.exception("Failed to save custom logistic model using save(): %s", e)
        # fallback: pickle whole object (only if absolutely needed)
        try:
            with open(custom_model_file, "wb") as f:
                pickle.dump(custom_lr, f)
            logger.info("Saved custom model via pickle fallback (not recommended).")
        except Exception as e2:
            logger.exception("Failed pickle fallback for custom model: %s", e2)

    # Save custom evaluation report
    custom_report = f"reports/custom_logistic_report_{timestamp}.txt"
    with open(custom_report, "w") as f:
        f.write("Custom LogisticRegressionMultiClass Evaluation\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Accuracy: {acc_custom:.4f}\n")
        f.write(f"Macro F1: {macro_f1_custom:.4f}\n")
        f.write(f"Micro F1: {micro_f1_custom:.4f}\n")
        if topk_custom:
            f.write(f"Top-{top_k} Accuracy: {topk_custom:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_val, y_pred_custom, digits=4))
    logger.info(f"Saved custom evaluation report -> {custom_report}")

    # ------------------------------
    # 2) Train scikit-learn LogisticRegression (ovr)
    # ------------------------------
    logger.info("Training scikit-learn LogisticRegression (OVR, saga)")
    sklearn_lr = SklearnLogistic(
        multi_class="ovr",
        solver="saga",
        max_iter=5000,
        class_weight=class_weight_dict,
        n_jobs=-1,
        random_state=random_state
    )
    sklearn_lr.fit(X_train_vec, y_train)
    logger.info("Sklearn logistic training finished")

    # Evaluate sklearn model
    y_pred_sklearn = sklearn_lr.predict(X_val_vec)
    acc_sklearn = np.mean(y_pred_sklearn == y_val)
    macro_f1_sklearn = f1_score(y_val, y_pred_sklearn, average="macro")
    micro_f1_sklearn = f1_score(y_val, y_pred_sklearn, average="micro")
    try:
        topk_sklearn = top_k_accuracy_score(y_val, sklearn_lr.predict_proba(X_val_vec), k=top_k, labels=classes)
    except Exception:
        topk_sklearn = None

    logger.info(f"[Sklearn] Acc: {acc_sklearn:.4f}, MacroF1: {macro_f1_sklearn:.4f}, MicroF1: {micro_f1_sklearn:.4f}")

    # Save sklearn model (pickle). Note: unpickling across sklearn versions triggers warnings.
    sklearn_model_file = f"models/logistic_sklearn_{timestamp}.pkl"
    with open(sklearn_model_file, "wb") as f:
        pickle.dump(sklearn_lr, f)
    logger.info(f"Saved sklearn logistic model -> {sklearn_model_file}")

    # Save sklearn evaluation report
    sklearn_report = f"reports/sklearn_logistic_report_{timestamp}.txt"
    with open(sklearn_report, "w") as f:
        f.write("Scikit-learn LogisticRegression (OVR) Evaluation\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Accuracy: {acc_sklearn:.4f}\n")
        f.write(f"Macro F1: {macro_f1_sklearn:.4f}\n")
        f.write(f"Micro F1: {micro_f1_sklearn:.4f}\n")
        if topk_sklearn:
            f.write(f"Top-{top_k} Accuracy: {topk_sklearn:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_val, y_pred_sklearn, digits=4))
    logger.info(f"Saved sklearn evaluation report -> {sklearn_report}")

    logger.info("✅ Training & saving finished — all artifacts are in `models/` and `reports/`")

    # return the objects in case caller wants to inspect them
    return {
        "custom_model": custom_lr,
        "sklearn_model": sklearn_lr,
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
    train_both_logistic()

