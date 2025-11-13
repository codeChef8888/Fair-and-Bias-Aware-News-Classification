# backend/app/models/bias_detector.py

import torch
import torch.nn as nn
from transformers import AutoTokenizer, DistilBertModel, DistilBertConfig
import os
from pathlib import Path

class DistilBertForMultiTaskExtraction(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        
        # Two classification heads with sequential layers to match saved model
        self.classifier_head_a = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, config.num_labels_head_a)
        )
        self.classifier_head_b = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, config.num_labels_head_b)
        )
        
    def forward(self, input_ids, attention_mask=None):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]  # [CLS] token
        pooled_output = self.dropout(pooled_output)
        
        logits_head_a = self.classifier_head_a(pooled_output)
        logits_head_b = self.classifier_head_b(pooled_output)
        
        return {
            'logits_head_a': logits_head_a,
            'logits_head_b': logits_head_b
        }

class BiasDetector:
    def __init__(self, model_path=None):
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_map = {'Neutral': 0, 'Slightly Biased': 1, 'Highly Biased': 2}
        
        # Aspect labels for head B (34 classes)
        self.aspect_labels = [
            'body_shaming', 'nation_stereotype', 'political', 'confirmation', 'hobby',
            'criminal_record_discrimination', 'professional', 'religious',
            'socioeconomic_discrimination', 'ableism', 'other', 'islamophobia',
            'news_media', 'none', 'xenophobia', 'family_structure', 'music_preference',
            'hate_speech', 'health_related', 'geographical', 'climate_change',
            'gender_identity', 'racial', 'personality', 'homophobia', 'lifestyle',
            'transphobia', 'selection', 'framing', 'gender_discrimination', 'ageism',
            'sexual_orientation', 'stereotype', 'lookism'
        ]
        
        if model_path:
            if os.path.exists(model_path):
                self.load_model(model_path)
            else:
                raise ValueError(f"Model path {model_path} does not exist.")    
    

    def tokenize_text(self, text):
        """Tokenize input text for the model"""
        tokenized_inputs = self.tokenizer(
            text, 
            truncation=True, 
            padding="max_length", 
            max_length=512,
            return_tensors="pt"
        )
        return tokenized_inputs

    def load_model(self, model_path):
        """Load the multi-head DistilBERT model for bias detection"""
        try:
            # Load tokenizer with fallback
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                print("✅ Tokenizer loaded from model path")
            except:
                print("Tokenizer not found in model path, using distilbert-base-uncased")
                self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
            
            # Load config and create model
            config = DistilBertConfig.from_pretrained(model_path)
            self.model = DistilBertForMultiTaskExtraction(config)
            
            # Load model weights
            model_file = Path(model_path) / 'model.safetensors'
            if model_file.exists():
                from safetensors.torch import load_file
                state_dict = load_file(model_file)
                self.model.load_state_dict(state_dict)
            else:
                # Fallback to pytorch_model.bin if safetensors not available
                model_file = Path(model_path) / 'pytorch_model.bin'
                state_dict = torch.load(model_file, map_location=self.device)
                self.model.load_state_dict(state_dict)
            
            self.model.to(self.device)
            self.model.eval()
            print(f"✅ Multi-head bias detection model loaded from {model_path}")
            print(f"✅ Tokenizer loaded: {self.tokenizer is not None}")
        except Exception as e:
            raise RuntimeError(f"Failed to load bias detection model: {str(e)}")
    
    def predict_bias(self, text):
        """
        Predict bias in the given text using multi-head model
        
        Args:
            text (str): Text to analyze for bias
            
        Returns:
            dict: Bias prediction results from both heads
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Please load a model first.")
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not loaded. Please load a model first.")
        
        # Tokenize input
        tokenized_inputs = self.tokenize_text(text)
        tokenized_inputs = {k: v.to(self.device) for k, v in tokenized_inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**tokenized_inputs)
            
            # Get predictions from head_a (bias classification - 3 classes)
            probs_head_a = torch.nn.functional.softmax(outputs['logits_head_a'], dim=-1)
            probs_head_a = probs_head_a.cpu().numpy()[0]
            predicted_class_a = probs_head_a.argmax()
            
            # Get predictions from head_b (34 classes)
            probs_head_b = torch.nn.functional.softmax(outputs['logits_head_b'], dim=-1)
            probs_head_b = probs_head_b.cpu().numpy()[0]
            predicted_class_b = probs_head_b.argmax()
        
        # Map head_a prediction to bias labels
        reverse_label_map = {v: k for k, v in self.label_map.items()}
        predicted_bias_label = reverse_label_map[predicted_class_a]
        
        # Map head_b prediction to aspect label
        predicted_aspect_label = self.aspect_labels[predicted_class_b]
        
        combined_aspects = list(zip(self.aspect_labels, probs_head_b))
    
    #  Sort the list by probability (item[1]) in descending order
        sorted_aspects = sorted(combined_aspects, key=lambda item: item[1], reverse=True)
    
    # Get the top 10
        top_10_aspects = sorted_aspects[:10]
    
    # Create the final dictionary from the top 10
        top_10_probs_dict = {label: float(prob) for label, prob in top_10_aspects}

        result = {
            'bias_prediction': predicted_bias_label,
            'bias_confidence': float(probs_head_a.max()),
            'bias_probabilities': probs_head_a.tolist(),
            'aspect_prediction': predicted_aspect_label,
            'aspect_confidence': float(probs_head_b.max()),
            #'aspect_probabilities': {label: float(prob) for label, prob in zip(self.aspect_labels, probs_head_b)}
            'aspect_probabilities' : top_10_probs_dict
        }
        
        return result