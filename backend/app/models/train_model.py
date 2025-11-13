# backend/app/models/train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from .naive_bayes import MultinomialNaiveBayes
from ..utils.text_processing import TextPreprocessor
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
    dataset_path = backend_dir / 'data' / 'news_dataset_merged.csv'
    # dataset_path = backend_dir / 'datasets' / 'combined_news_dataset_V2.csv'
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
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Train the model
    model = MultinomialNaiveBayes()
    model.fit(X_train, y_train)
    
    # Create models directory if it doesn't exist
    models_dir.mkdir(exist_ok=True)
    
    # Save the trained model
    model_path = models_dir / 'scratch_naive_bayes_model.pkl'
    model.save(str(model_path))
    
    logger.info("Training process completed successfully")
    return model

if __name__ == "__main__":
    train_and_save_model()