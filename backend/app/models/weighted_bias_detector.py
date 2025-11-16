import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertPreTrainedModel, DistilBertTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput
import numpy as np
from typing import Dict, List, Tuple, Optional

class DistilBertForMultiTaskExtractionWeighted(DistilBertPreTrainedModel):
    """
    A custom DistilBERT model with two extraction heads and weighted class loss:
    - Head A: For Bias Level (Multi-Class, 3 labels)
    - Head B: For Aspect Type (Multi-Class, ~12 labels)
    
    This version accepts class weights for Head B to handle imbalance.
    """
    
    def __init__(self, config, aspect_weights=None):
        super().__init__(config)
        
        self.num_labels_head_a = config.num_labels_head_a
        self.num_labels_head_b = config.num_labels_head_b
        
        # Store the weights tensor (e.g., [0.5, 0.8, 1.2, ...])
        self.aspect_weights = aspect_weights
        
        self.distilbert = DistilBertModel(config)
        
        self.classifier_head_a = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, self.num_labels_head_a)
        )
        
        self.classifier_head_b = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, self.num_labels_head_b)
        )
        
        self.post_init()
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        head_mask=None,
        inputs_embeds=None,
        labels_head_a=None,
        labels_head_b=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        distilbert_output = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        hidden_state = distilbert_output[0][:, 0]
        
        logits_head_a = self.classifier_head_a(hidden_state)
        logits_head_b = self.classifier_head_b(hidden_state)
        
        total_loss = 0
        
        # Loss for Head A (No changes)
        loss_fct_a = nn.CrossEntropyLoss()
        if labels_head_a is not None:
            loss_a = loss_fct_a(logits_head_a.view(-1, self.num_labels_head_a), labels_head_a.view(-1))
            total_loss += loss_a
        
        # Loss for Head B (Now uses weights)
        loss_fct_b = nn.CrossEntropyLoss(weight=self.aspect_weights)
        if labels_head_b is not None:
            loss_b = loss_fct_b(logits_head_b.view(-1, self.num_labels_head_b), labels_head_b.view(-1))
            total_loss += loss_b
        
        if not return_dict:
            output = (logits_head_a, logits_head_b) + distilbert_output[1:]
            return ((total_loss,) + output) if total_loss is not None else output
        
        return SequenceClassifierOutput(
            loss=total_loss,
            logits=(logits_head_a, logits_head_b),
            hidden_states=distilbert_output.hidden_states,
            attentions=distilbert_output.attentions,
        )


class WeightedBiasDetector:
    """Weighted bias detector using multi-head DistilBERT model"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Bias labels mapping
        self.bias_labels = {
            0: 'Neutral',
            1: 'Slightly Biased', 
            2: 'Highly Biased'
        }
        
        # Aspect labels mapping (12 super-categories, indices 0-11)
        self.aspect_labels = {
            0: 'appearance_health_bias',
            1: 'climate_change_bias',
            2: 'confirmation_bias',
            3: 'gender_sexuality_bias',
            4: 'group_identity_bias',
            5: 'hate_speech',
            6: 'linguistic_bias',
            7: 'media_framing_bias',
            8: 'none',
            9: 'other',
            10: 'personal_lifestyle_bias',
            11: 'political_bias'
        }
        
        # Human-readable aspect descriptions
        self.aspect_descriptions = {
            'appearance_health_bias': 'Physical appearance, body image, or health-related bias',
            'climate_change_bias': 'Environmental or climate change related bias',
            'confirmation_bias': 'Selective information processing to confirm existing beliefs',
            'gender_sexuality_bias': 'Gender identity or sexual orientation bias',
            'group_identity_bias': 'Racial, ethnic, religious, or cultural group bias',
            'hate_speech': 'Hateful or discriminatory language',
            'linguistic_bias': 'Language or communication style bias',
            'media_framing_bias': 'News presentation or framing bias',
            'none': 'No specific bias aspect detected',
            'other': 'Other or unclassified bias aspect',
            'personal_lifestyle_bias': 'Personal choices, hobbies, or lifestyle bias',
            'political_bias': 'Political ideology or party bias'
        }
        
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load the weighted multi-head model and tokenizer"""
        try:
            from transformers import AutoConfig
            
            # Load tokenizer
            self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_path)
            
            # Load config
            config = AutoConfig.from_pretrained(self.model_path)
            
            # Load model
            self.model = DistilBertForMultiTaskExtractionWeighted.from_pretrained(
                self.model_path, 
                config=config
            )
            self.model.to(self.device)
            self.model.eval()
            
            print(f"Weighted bias detector model loaded from {self.model_path}")
            
        except Exception as e:
            print(f"Error loading weighted bias detector model: {e}")
            raise
    
    def predict(self, text: str) -> Dict:
        """
        Predict bias level and aspect for given text
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with bias and aspect predictions
        """
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded properly")
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_bias, logits_aspect = outputs.logits
            
            # Get probabilities
            bias_probs = torch.softmax(logits_bias, dim=-1)
            aspect_probs = torch.softmax(logits_aspect, dim=-1)
            
            # Get predictions
            bias_pred = torch.argmax(logits_bias, dim=-1).item()
            aspect_pred = torch.argmax(logits_aspect, dim=-1).item()
            
            # Ensure aspect prediction is within valid range
            aspect_pred = min(aspect_pred, len(self.aspect_labels) - 1)
            
            # Get confidence scores
            bias_confidence = bias_probs[0][bias_pred].item()
            aspect_confidence = aspect_probs[0][aspect_pred].item()
        
        # Format results
        bias_label = self.bias_labels[bias_pred]
        aspect_label = self.aspect_labels[aspect_pred]
        aspect_description = self.aspect_descriptions.get(aspect_label, "Unknown aspect")
        
        return {
            'bias_prediction': bias_label,
            'bias_confidence': float(bias_confidence),
            'bias_probabilities': {
                self.bias_labels[i]: float(bias_probs[0][i]) 
                for i in range(len(self.bias_labels))
            },
            'aspect_prediction': aspect_label,
            'aspect_description': aspect_description,
            'aspect_confidence': float(aspect_confidence),
            'aspect_probabilities': {
                self.aspect_labels[i]: float(aspect_probs[0][i]) 
                for i in range(len(self.aspect_labels))
            }
        }