import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import logging
from pathlib import Path

# Import handling for direct execution
try:
    from .sk_learn_naive_bayes import SklearnNaiveBayes
    from ..utils.text_processing import TextPreprocessor
except ImportError:
    import sys
    from pathlib import Path
    # Add backend directory to path
    backend_dir = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(backend_dir))
    from app.models.sk_learn_naive_bayes import SklearnNaiveBayes
    from app.utils.text_processing import TextPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_save_model():
    logger.info("Starting model training process...")
            # Get absolute paths
    current_file = Path(__file__).resolve()  # Get the absolute path of current file
    backend_dir = current_file.parent.parent.parent  # Go up to backend directory
    
    # Construct paths
    dataset_path = backend_dir / 'datasets' / 'news_dataset_merged.csv'
    models_dir = backend_dir / 'models'

    # Load dataset
    # dataset_path = 'backend/datasets/combined_news_dataset_V2.csv'
    # df = pd.read_csv(dataset_path, encoding='utf-8')
       # Check if dataset exists
    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
        
    # Load dataset
    try:
        logger.info("Loading dataset...")
        df = pd.read_csv(str(dataset_path), encoding='utf-8')
        logger.info(f"Dataset loaded successfully with {len(df)} rows")
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        raise
    
    # Remove WORLD category if needed
    # df = df[df['category'] != 'WORLD']
    
    # Initialize text preprocessor
    preprocessor = TextPreprocessor()
    
    # Preprocess the text
    print("Preprocessing text data...")
    df['combined_text'] = ((df['headline'].fillna('').astype(str) * 2) + ' ' + df['short_description'].fillna('').astype(str)).str.strip()
    df['processed_text'] = df['combined_text'].apply(preprocessor.preprocess_text)
    
    # Prepare the data
    X = df['processed_text']
    y = df['category']
    
    # Check class distribution
    print(f"\n=== Class Distribution ===")
    class_counts = y.value_counts()
    print(class_counts)
    print(f"Class imbalance ratio: {class_counts.max() / class_counts.min():.2f}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print(f"Classes: {sorted(y.unique())}")
    
    # Initialize and train the model with class balancing
    print(f"\nTraining Sklearn Naive Bayes model with TF-IDF vectorization...")
    model = SklearnNaiveBayes(max_features=50000, alpha=1.0, class_weight='balanced')
    model.fit(X_train, y_train)
    print("Training completed!")
    
    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Print metrics
    print(f"\n=== Model Performance ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    classes = sorted(y.unique())
    
    print(f"\n=== Confusion Matrix ===")
    for i, true_class in enumerate(classes):
        row_dict = {classes[j]: cm[i][j] for j in range(len(classes))}
        print(f"{true_class}: {row_dict}")
    
    # Create visualization of confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Sklearn Naive Bayes (TF-IDF)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save confusion matrix
    models_dir.mkdir(exist_ok=True)
    plt.savefig(models_dir / 'confusion_matrix_sklearn_nb.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Classification report
    print(f"\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    
    # Save model and vectorizer
    logger.info("Saving model and vectorizer...")
    model.save(
        str(models_dir / 'sklearn_naive_bayes_model.pkl'),
        str(models_dir / 'tfidf_vectorizer.pkl')
    )
    
    logger.info("Training process completed successfully")
    return model

if __name__ == "__main__":
    train_and_save_model()