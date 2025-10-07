# backend/app/services/classifier_service.py

from ..models.naive_bayes import MultinomialNaiveBayes
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
import os

class ClassifierService:
    def __init__(self):
        categories = ['alt.atheism', 'talk.religion.misc', 'comp.graphics', 'sci.space']
        self.category_names = categories

        self.models = {}
        self._load_models()
        
    def _load_models(self):
        """Load all trained models"""
        model_path = 'models/naive_bayes_model.pkl'
        if os.path.exists(model_path):
            self.models['naive_bayes'] = MultinomialNaiveBayes.load(model_path)
        else:
            raise RuntimeError("Trained model not found. Please run train_model.py first.")
            
    def classify_text(self, text: str, model_type: str = "naive_bayes"):
        if model_type not in self.models:
            raise ValueError(f"Unknown model type: {model_type}")
            
        model = self.models[model_type]
        probs = model.predict_proba(text)
        label = model.predict(text)
        confidence = max(probs.values())
        print("Prob & Label", probs, label, confidence)
        

            
        return {
            "category": label,
            "probabilities": probs,
            "confidence": confidence
        }

    
    