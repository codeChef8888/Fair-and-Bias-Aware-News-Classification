import tensorflow as tf
import numpy as np

class BiLSTMClassifier:
    def __init__(self, model_path=None):
        self.model = None
        if model_path:
            self.load(model_path)
    
    def load(self, model_path):
        """Load the trained BiLSTM model"""
        try:
            # Force CPU usage to avoid GPU-specific operations
            with tf.device('/CPU:0'):
                # Try loading as Keras model first
                self.model = tf.keras.models.load_model(model_path)
        except Exception:
            try:
                # If that fails, load as TFSMLayer for Keras 3 compatibility
                with tf.device('/CPU:0'):
                    self.model = tf.keras.layers.TFSMLayer(model_path, call_endpoint='serving_default')
            except Exception as e:
                raise RuntimeError(f"Error loading BiLSTM model: {str(e)}")
    
    def predict(self, texts):
        """Predict categories for given texts"""
        if isinstance(texts, str):
            texts = [texts]
        
        with tf.device('/CPU:0'):
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(texts)
            else:
                # For TFSMLayer, call directly
                predictions = self.model(tf.constant(texts))
                if isinstance(predictions, dict):
                    predictions = list(predictions.values())[0]
        
        predicted_classes = np.argmax(predictions, axis=1)
        
        category_mapping = {
            0: 'BUSINESS',
            1: 'ENTERTAINMENT', 
            2: 'POLITICS',
            3: 'SPORT',
            4: 'TECH'
        }
        
        return [category_mapping[pred] for pred in predicted_classes]
    
    def predict_proba(self, texts):
        """Predict probabilities for given texts"""
        if isinstance(texts, str):
            texts = [texts]
        
        with tf.device('/CPU:0'):
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(texts)
            else:
                # For TFSMLayer, call directly
                predictions = self.model(tf.constant(texts))
                if isinstance(predictions, dict):
                    predictions = list(predictions.values())[0]
        
        category_mapping = {
            0: 'BUSINESS',
            1: 'ENTERTAINMENT',
            2: 'POLITICS', 
            3: 'SPORT',
            4: 'TECH'
        }
        
        result = []
        for pred in predictions:
            prob_dict = {category_mapping[i]: float(prob) for i, prob in enumerate(pred)}
            result.append(prob_dict)
        
        return result if len(result) > 1 else result[0]