# backend/app/models/bias_detector.py

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os
from pathlib import Path

class BiasDetector:
    def __init__(self, model_path=None):
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_map = {'Neutral': 0, 'Slightly Biased': 1, 'Highly Biased': 2}
        
        if model_path:
            if os.path.exists(model_path):
                self.load_model(model_path)
            else:
                raise ValueError(f"Model path {model_path} does not exist.")    
    

    def tokenize_new_articles(self, texts):
        print("Tokenizing new articles for bias detection...", texts)
        texts_and_aspects = [
            f"{article['text']} {self.tokenizer.sep_token} {article['aspect']}" if article['aspect'] is not None else article['text']
            for article in texts
        ]
        tokenized_inputs = self.tokenizer(texts_and_aspects, truncation=True, padding="max_length", return_tensors="pt")
        return tokenized_inputs

    def load_model(self, model_path):
        """Load the fine-tuned DistilBERT model for bias detection"""
        try:
            # Check if tokenizer files exist, if not use the base model tokenizer
            tokenizer_config = Path(model_path) / 'tokenizer_config.json'
            if tokenizer_config.exists():
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            else:
                print("Tokenizer config not found, using distilbert-base-uncased tokenizer")
                self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
            
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            print(f"✅ Bias detection model loaded from {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load bias detection model: {str(e)}")
    
    def predict_bias(self, text):
        """
        Predict bias in the given text
        
        Args:
            text (str): Text to analyze for bias
            
        Returns:
            dict: Bias prediction results
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Please load a model first.")
        
        # Tokenize input
        tokenized_new_articles = self.tokenize_new_articles(texts=[{'text': text, 'aspect': None}])
 
        
        # Move to device
        tokenized_new_articles = {k: v.to(self.device) for k, v in tokenized_new_articles.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**tokenized_new_articles)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Convert to probabilities and get the index of the highest probability
        probs = predictions.cpu().numpy()[0]
        predicted_class_index = probs.argmax()

        reverse_label_map = {v: k for k, v in self.label_map.items()}
        predicted_label = reverse_label_map[predicted_class_index]
        print("Bias prediction:", predicted_label, probs)
        
        result = {
            'prediction': predicted_label,
            'confidence': float(probs.max()),
            # 'probabilities': {
            #     'No Bias': float(probs[0]),
            #     'Bias': float(probs[1])
            # }
            'probabilities': probs.tolist() # Optional: if you want to return the probabilities as well

        }
        
        return result