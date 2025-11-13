# backend/app/models/train_bias_detector.py

import pandas as pd
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, 
    DistilBertModel,
    DistilBertConfig,
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DistilBertForMultiTaskExtraction(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        
        # Two classification heads with sequential layers
        self.classifier_head_a = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, config.num_labels_head_a)
        )
        self.classifier_head_b = nn.Sequential(
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, config.num_labels_head_b)
        )
        
    def forward(self, input_ids, attention_mask=None, labels_head_a=None, labels_head_b=None):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]  # [CLS] token
        pooled_output = self.dropout(pooled_output)
        
        logits_head_a = self.classifier_head_a(pooled_output)
        logits_head_b = self.classifier_head_b(pooled_output)
        
        loss = None
        if labels_head_a is not None and labels_head_b is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss_a = loss_fct(logits_head_a, labels_head_a)
            loss_b = loss_fct(logits_head_b, labels_head_b)
            loss = loss_a + loss_b
        
        return {
            'loss': loss,
            'logits_head_a': logits_head_a,
            'logits_head_b': logits_head_b
        }

class BiasDataset:
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    accuracy = accuracy_score(labels, predictions)
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_bias_detector():
    logger.info("Starting multi-head bias detection model training...")
    
    # Get paths
    current_file = Path(__file__).resolve()
    backend_dir = current_file.parent.parent.parent
    dataset_path = backend_dir / 'datasets' / 'bias_dataset.csv'  # Multi-label dataset
    models_dir = backend_dir / 'models'
    
    # Load dataset
    if not dataset_path.exists():
        logger.error(f"Bias dataset not found at {dataset_path}")
        logger.info("Please create a bias dataset with 'text', 'bias_label' (0-2), and 'aspect_label' (0-33) columns")
        return None
    
    df = pd.read_csv(str(dataset_path))
    
    # Prepare data for multi-task learning
    texts = df['text'].tolist()
    bias_labels = df['bias_label'].tolist()  # 0: Neutral, 1: Slightly Biased, 2: Highly Biased
    aspect_labels = df['aspect_label'].tolist()  # 0-33 for 34 aspect categories
    
    # Split data
    train_texts, val_texts, train_bias, val_bias, train_aspects, val_aspects = train_test_split(
        texts, bias_labels, aspect_labels, test_size=0.2, random_state=42
    )
    
    # Initialize tokenizer and config
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create custom config for multi-head model
    config = DistilBertConfig.from_pretrained(model_name)
    config.num_labels_head_a = 3  # Bias classification
    config.num_labels_head_b = 34  # Aspect classification
    
    # Initialize multi-head model
    model = DistilBertForMultiTaskExtraction(config)
    
    # Create datasets with both labels
    def tokenize_function(examples):
        tokenized = tokenizer(examples['text'], truncation=True, padding=True, max_length=512)
        tokenized['labels_head_a'] = examples['bias_labels']
        tokenized['labels_head_b'] = examples['aspect_labels']
        return tokenized
    
    train_dataset = Dataset.from_dict({
        'text': train_texts,
        'bias_labels': train_bias,
        'aspect_labels': train_aspects
    })
    
    val_dataset = Dataset.from_dict({
        'text': val_texts,
        'bias_labels': val_bias,
        'aspect_labels': val_aspects
    })
    
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    
    # Custom trainer for multi-head model
    class MultiHeadTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            labels_a = inputs.pop("labels_head_a")
            labels_b = inputs.pop("labels_head_b")
            outputs = model(**inputs, labels_head_a=labels_a, labels_head_b=labels_b)
            loss = outputs['loss']
            return (loss, outputs) if return_outputs else loss
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(models_dir / 'final_phase3_extraction_training'),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=str(models_dir / 'final_phase3_extraction_logs'),
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    # Trainer
    trainer = MultiHeadTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    model_save_path = models_dir / 'final_phase3_extraction_model'
    model_save_path.mkdir(exist_ok=True)
    
    # Save model and config
    model.save_pretrained(str(model_save_path))
    tokenizer.save_pretrained(str(model_save_path))
    config.save_pretrained(str(model_save_path))
    
    logger.info(f"Multi-head model saved to {model_save_path}")
    
    return str(model_save_path)

if __name__ == "__main__":
    train_bias_detector()