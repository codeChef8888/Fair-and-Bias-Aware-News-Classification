import pandas as pd
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_and_save_tokenizer():
    """Create and save tokenizer for BiLSTM model"""
    logger.info("Creating tokenizer for BiLSTM model...")
    
    # Get paths
    current_file = Path(__file__).resolve()
    backend_dir = current_file.parent.parent.parent
    dataset_path = backend_dir / 'datasets' / 'combined_news_dataset_V2.csv'
    models_dir = backend_dir / 'models'
    
    # Load dataset
    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    
    df = pd.read_csv(str(dataset_path), encoding='utf-8')
    df = df[df['category'] != 'WORLD']
    
    # Create tokenizer
    tokenizer = Tokenizer(num_words=10000, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['combined_text'].values)
    
    # Save tokenizer
    models_dir.mkdir(exist_ok=True)
    tokenizer_path = models_dir / 'bilstm_tokenizer.pkl'
    
    with open(tokenizer_path, 'wb') as f:
        pickle.dump(tokenizer, f)
    
    logger.info(f"Tokenizer saved to {tokenizer_path}")
    return tokenizer

if __name__ == "__main__":
    create_and_save_tokenizer()