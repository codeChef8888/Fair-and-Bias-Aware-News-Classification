import pandas as pd
from sklearn.model_selection import train_test_split
import os
from .sk_learn_naive_bayes import SklearnNaiveBayes
from ..utils.text_processing import TextPreprocessor

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_save_model():
    logger.info("Starting model training process...")
            # Get absolute paths
    current_file = Path(__file__).resolve()  # Get the absolute path of current file
    backend_dir = current_file.parent.parent.parent  # Go up to backend directory
    
    # Construct paths
    dataset_path = backend_dir / 'data' / 'news_dataset_merged.csv'
    # dataset_path = backend_dir / 'datasets' / 'combined_news_dataset_V2.csv'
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
    
    print(f"Number of samples: {df.info()}")
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Initialize and train the model
    model = SklearnNaiveBayes(max_features=50000, alpha=1.0, fit_prior=False)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    accuracy = model.evaluate(X_test, y_test)
    print(f"Model accuracy: {accuracy:.4f}")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    logger.info("Saving model and vectorizer...")
    # Save both model and vectorizer
    model.save(
        'models/sklearn_naive_bayes_model.pkl',
        'models/tfidf_vectorizer.pkl'
    )
    
    logger.info("Training process completed successfully")
    return model

if __name__ == "__main__":
    train_and_save_model()