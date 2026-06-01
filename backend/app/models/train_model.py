# backend/app/models/train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
# Import handling for direct execution
try:
    from .naive_bayes import MultinomialNaiveBayes
    from ..utils.text_processing import TextPreprocessor
except ImportError:
    import sys
    from pathlib import Path
    # Add backend directory to path
    backend_dir = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(backend_dir))
    from app.models.naive_bayes import MultinomialNaiveBayes
    from app.utils.text_processing import TextPreprocessor
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_save_model():
    logger.info("Starting model training process...")
    
    # Get absolute paths
    current_file = Path(__file__).resolve()
    backend_dir = current_file.parent.parent.parent
    
    # Construct paths
    dataset_path = backend_dir / 'datasets' / 'news_dataset_merged.csv'
    models_dir = backend_dir / 'models'
    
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
    
    # Handle class imbalance with class weighting
    print(f"\n=== Handling Class Imbalance ===")
    print("Training distribution:")
    print(y_train.value_counts())
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print(f"Classes: {sorted(y.unique())}")
    print("\nUsing balanced class weighting for imbalance handling")
    
    # Train with balanced class weights for better imbalance handling
    print(f"\nTraining Naive Bayes model on {len(X_train)} samples with balanced class weights...")
    model = MultinomialNaiveBayes(class_weight='balanced')
    model.fit(X_train, y_train)
    print("Training completed!")
    
    # Print class weights used
    print("\nClass weights applied:")
    for class_name, weight in model.class_weights.items():
        print(f"{class_name}: {weight:.3f}")
    
    # Evaluate model using custom method
    print("Evaluating model...")
    accuracy, confusion_matrix_dict, y_pred = model.evaluate(X_test.tolist(), y_test.tolist())
    
    # Print metrics
    print(f"\n=== Model Performance ===")
    print(f"Accuracy: {accuracy:.4f}")
    
    # Print confusion matrix
    print(f"\n=== Confusion Matrix ===")
    classes = sorted(confusion_matrix_dict.keys())
    for true_class in classes:
        print(f"{true_class}: {confusion_matrix_dict[true_class]}")
    
    # Create visualization of confusion matrix
    cm_array = np.array([[confusion_matrix_dict[true_class][pred_class] 
                         for pred_class in classes] for true_class in classes])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_array, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Scratch Naive Bayes')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save confusion matrix
    models_dir.mkdir(exist_ok=True)
    plt.savefig(models_dir / 'confusion_matrix_scratch_nb.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate additional metrics using sklearn for comparison
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Classification report
    print(f"\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    
    # Save the trained model
    model_path = models_dir / 'scratch_naive_bayes_model.pkl'
    model.save(str(model_path))
    
    logger.info("Training process completed successfully")
    return model

if __name__ == "__main__":
    train_and_save_model()