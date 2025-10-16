# backend/app/models/train_model.py

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from app.models.naive_bayes import MultinomialNaiveBayes
import pandas as pd
import numpy as np
import os
from typing import Tuple, List

def train_and_save_model():
    # Get the data
    categories = ['alt.atheism', 'talk.religion.misc', 'comp.graphics', 'sci.space']
    twenty_train = fetch_20newsgroups(
        subset='all', 
        categories=categories, 
        shuffle=True,
        random_state=42,
        #remove=('headers', 'footers', 'quotes')  # Remove metadata to focus on content
    )

    df = pd.DataFrame({
        'text': twenty_train.data,
        'label': twenty_train.target
    })
    
    df['label'] = df['label'].apply(lambda x: twenty_train.target_names[x])

    X = df['text']
    Y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)   

    print(f"Shape of X_train: {X_train.shape}")
    print(f"Shape of X_test: {X_test.shape}")
    print(f"Shape of y_train: {y_train.shape}")
    print(f"Shape of y_test: {y_test.shape}")
    # Train the model
    model = MultinomialNaiveBayes()
    # Use target directly instead of trying to index target_names
    model.fit(X_train, y_train)
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save the trained model
    model.save('models/scratch_naive_bayes_model.pkl')
    
    return model

if __name__ == "__main__":
    train_and_save_model()