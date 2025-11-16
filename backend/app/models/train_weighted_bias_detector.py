import pandas as pd
import numpy as np
import torch
from datasets import load_from_disk, Dataset
from transformers import AutoConfig, DistilBertTokenizer, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from .weighted_bias_detector import DistilBertForMultiTaskExtractionWeighted
import os

class MultiTaskTrainerWeighted(Trainer):
    """
    A custom Trainer to handle multi-task loss with weighted classes.
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Overrides the default compute_loss to pass our custom labels to the model.
        """
        # Pop custom labels from inputs
        labels_head_a = inputs.pop("labels_head_a", None)
        labels_head_b = inputs.pop("labels_head_b", None)
        
        # Get model outputs
        outputs = model(**inputs, labels_head_a=labels_head_a, labels_head_b=labels_head_b)
        
        # The model's forward method returns the total loss
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss

def train_weighted_model(
    dataset_path: str = "smart_sample_dataset_phase3",
    output_dir: str = "./final_phase3_extraction_model_weighted",
    num_epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 2e-5
):
    """
    Train the weighted multi-head bias detection model
    
    Args:
        dataset_path: Path to the prepared dataset
        output_dir: Directory to save the trained model
        num_epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for training
    """
    
    print("Loading dataset...")
    try:
        final_dataset = load_from_disk(dataset_path)
        train_dataset = final_dataset['train']
        val_dataset = final_dataset['validation']
    except FileNotFoundError:
        print(f"Error: '{dataset_path}' not found.")
        print("Please ensure the data preparation script was run and saved the dataset.")
        return
    
    print(f"Training data: {len(train_dataset)} rows")
    print(f"Validation data: {len(val_dataset)} rows")
    
    # Initialize tokenizer
    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    
    # Define label mappings
    label_map_a = {'Neutral': 0, 'Slightly Biased': 1, 'Highly Biased': 2}
    reverse_map_a = {v: k for k, v in label_map_a.items()}
    
    # Aspect labels (auto-generated from data prep)
    aspect_labels = sorted([aspect for aspect in train_dataset.unique('cleaned_aspect') if aspect is not None])
    label_map_b = {label: i for i, label in enumerate(aspect_labels)}
    reverse_map_b = {v: k for k, v in label_map_b.items()}
    
    print(f"\nHead A (Bias) has {len(label_map_a)} labels.")
    print(f"Head B (Aspect) has {len(label_map_b)} labels: {aspect_labels}")
    
    # Calculate class weights for Head B
    print("\nCalculating class weights for Head B...")
    train_labels_b = train_dataset['cleaned_aspect']
    
    weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.array(aspect_labels),
        y=train_labels_b
    )
    
    # Convert to PyTorch tensor
    weights_tensor = torch.tensor(weights_array, dtype=torch.float)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_tensor = weights_tensor.to(device)
    
    print(f"Calculated weights for {len(aspect_labels)} classes.")
    print(f"Weights tensor: {weights_tensor}")
    
    # Tokenization function
    def tokenize_function(examples):
        tokenized_inputs = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=512
        )
        
        # Encode labels
        tokenized_inputs['labels_head_a'] = [label_map_a[label] for label in examples['label']]
        tokenized_inputs['labels_head_b'] = [label_map_b[label] for label in examples['cleaned_aspect']]
        
        return tokenized_inputs
    
    print("\nTokenizing datasets...")
    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_validation_dataset = val_dataset.map(tokenize_function, batched=True)
    
    # Keep only necessary columns
    columns_to_keep = ['input_ids', 'attention_mask', 'labels_head_a', 'labels_head_b']
    tokenized_train_dataset = tokenized_train_dataset.remove_columns(
        [col for col in tokenized_train_dataset.column_names if col not in columns_to_keep]
    )
    tokenized_validation_dataset = tokenized_validation_dataset.remove_columns(
        [col for col in tokenized_validation_dataset.column_names if col not in columns_to_keep]
    )
    
    tokenized_train_dataset.set_format("torch")
    tokenized_validation_dataset.set_format("torch")
    
    # Metrics function
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits_a, logits_b = logits
        labels_a = labels[0]
        labels_b = labels[1]
        
        preds_a = np.argmax(logits_a, axis=1)
        preds_b = np.argmax(logits_b, axis=1)
        
        # Metrics for Head A (Bias)
        acc_a = accuracy_score(labels_a, preds_a)
        f1_a = f1_score(labels_a, preds_a, average='weighted')
        
        # Metrics for Head B (Aspect)
        acc_b = accuracy_score(labels_b, preds_b)
        f1_b = f1_score(labels_b, preds_b, average='weighted')
        
        return {
            'accuracy_bias': acc_a,
            'f1_bias': f1_a,
            'accuracy_aspect': acc_b,
            'f1_aspect': f1_b,
        }
    
    # Load model and config
    print("\nLoading custom multi-task WEIGHTED model...")
    config = AutoConfig.from_pretrained(model_name)
    
    # Add custom config values
    config.num_labels_head_a = len(label_map_a)
    config.num_labels_head_b = len(label_map_b)
    
    # Add dropout to fight overfitting
    config.attention_dropout = 0.3
    config.dropout = 0.3
    
    # Load custom model class with weights
    model = DistilBertForMultiTaskExtractionWeighted.from_pretrained(
        model_name,
        config=config,
        aspect_weights=weights_tensor
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        fp16=True,
        warmup_steps=500,
        weight_decay=0.05,
        logging_dir=f"{output_dir}/logs",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to="tensorboard",
        remove_unused_columns=False,
        label_names=["labels_head_a", "labels_head_b"],
    )
    
    # Initialize trainer
    trainer = MultiTaskTrainerWeighted(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_validation_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("Starting training for weighted Phase 3 model...")
    trainer.train()
    
    # Save model
    print("Training complete. Saving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save label mappings
    import json
    mappings = {
        'bias_labels': reverse_map_a,
        'aspect_labels': reverse_map_b,
        'aspect_descriptions': {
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
            'political_bias': 'Political ideology or party bias',
            'socioeconomic_age_bias': 'Economic status, profession, or age-related bias'
        }
    }
    
    with open(os.path.join(output_dir, 'label_mappings.json'), 'w') as f:
        json.dump(mappings, f, indent=2)
    
    print("Weighted model training completed successfully!")
    print(f"Model saved to: {output_dir}")

if __name__ == "__main__":
    train_weighted_model()