# backend/app/services/classifier_service.py

from ..models.naive_bayes import MultinomialNaiveBayes
from ..models.sk_learn_naive_bayes import SklearnNaiveBayes
from ..utils.text_processing import TextPreprocessor
import os
from pathlib import Path

try:
    from ..models.bilstm_model import BiLSTMClassifier
    BILSTM_AVAILABLE = True
except ImportError:
    BILSTM_AVAILABLE = False
    print("Warning: TensorFlow not available. BiLSTM model will be disabled.")

class ClassifierService:
    def __init__(self):
        categories = ['alt.atheism', 'talk.religion.misc', 'comp.graphics', 'sci.space']
        self.category_names = categories

        self.models = {}
        self.preprocessor = TextPreprocessor()
        self._load_models()
        
    # def _load_models(self):
    #     """Load all trained models"""
    #     model_path = 'models/naive_bayes_model.pkl'
    #     if os.path.exists(model_path):
    #         self.models['naive_bayes'] = MultinomialNaiveBayes.load(model_path)
    #     else:
    #         raise RuntimeError("Trained model not found. Please run train_model.py first.")

    def _load_models(self):
        """Load all trained models"""
        # Get the absolute path to the models directory
        base_dir = Path(__file__).parent.parent.parent
        models_dir = base_dir / 'models'
        
        # Load scratch implementation
        scratch_model_path = models_dir / 'scratch_naive_bayes_model.pkl'
        if scratch_model_path.exists():
            self.models['scratch_naive_bayes'] = MultinomialNaiveBayes.load(str(scratch_model_path))
        
        # Load scikit-learn implementation
        sklearn_model_path = models_dir / 'sklearn_naive_bayes_model.pkl'
        sklearn_vectorizer_path = models_dir / 'tfidf_vectorizer.pkl'
        if sklearn_model_path.exists() and sklearn_vectorizer_path.exists():
            self.models['sklearn_naive_bayes'] = SklearnNaiveBayes.load(
                str(sklearn_model_path),
                str(sklearn_vectorizer_path)
            )
        
        # Load BiLSTM implementation
        if BILSTM_AVAILABLE:
            bilstm_model_path = models_dir / 'bilstm_classification01'
            if bilstm_model_path.exists():
                try:
                    self.models['bilstm'] = BiLSTMClassifier(str(bilstm_model_path))
                except Exception as e:
                    print(f"Warning: Failed to load BiLSTM model: {e}")
            
        if not self.models:
            raise RuntimeError(
                "No trained models found. Please run training scripts first:\n"
                "1. For scratch implementation: python -m app.models.train_model\n"
                "2. For scikit-learn implementation: python -m app.models.train_sk_learn_naive_bayes"
            )
                    
    # def classify_text(self, text: str, model_type: str = "scratch_naive_bayes"):
    #     if model_type not in self.models:
    #         raise ValueError(f"Unknown model type: {model_type}")
    #     print("Text", model_type)    
    #     model = self.models[model_type]
    #     probs = model.predict_proba(text)
    #     label = model.predict(text)
    #     confidence = max(probs.values())
    #     #print("Prob & Label", [label, confidence])
        

            
    #     return {
    #         "category": label,
    #         # "probabilities": probs,
    #         "confidence": confidence
    #     }
    def classify_text(self, text: str, model_type: str = "sklearn_naive_bayes"):
        """too
        Classify text using the specified model.
        
        Args:
            text (str): The text to classify
            model_type (str): The type of model to use ('scratch_naive_bayes' or 'sklearn_naive_bayes')
            
        Returns:
            dict: Classification results including category, confidence, and probabilities
        """
        if model_type not in self.models:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available models: {list(self.models.keys())}"
            )
            
        # Preprocess the text
        processed_text = self.preprocessor.preprocess_text(text)
        
        model = self.models[model_type]
        
        try:
            if model_type == 'scratch_naive_bayes':
                probs = model.predict_proba(processed_text)
                label = model.predict(processed_text)
                confidence = max(probs.values())
                
                return {
                    "category": label,
                    "confidence": confidence,
                    "probabilities": probs,
                    "model_type": model_type
                }
                
            elif model_type == 'sklearn_naive_bayes':
                prediction = model.predict([processed_text])
                probabilities = model.predict_proba([processed_text])
                print("Probabilities:", prediction[0])
                return {
                    "category": prediction[0],
                    "confidence": float(max(probabilities[0])),
                    "probabilities": dict(zip(model.model.classes_, probabilities[0])),
                    "model_type": model_type
                }
                
            elif model_type == 'bilstm':
                prediction = model.predict([text])[0]
                probabilities = model.predict_proba([text])
                confidence = max(probabilities.values())
                
                return {
                    "category": prediction,
                    "confidence": float(confidence),
                    "probabilities": probabilities,
                    "model_type": model_type
                }
                
        except Exception as e:
            raise RuntimeError(f"Error during classification with {model_type}: {str(e)}")


    
    