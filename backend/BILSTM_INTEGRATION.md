# BiLSTM Model Integration

This document explains how to integrate and use the BiLSTM model for news classification.

## Setup Steps

1. **Install TensorFlow**:
   ```bash
   pip install tensorflow
   ```

2. **Verify Integration**:
   ```bash
   python test_bilstm_integration.py
   ```

## Model Structure

- **Model Path**: `models/bilstm_classification01/` (TensorFlow SavedModel format)


## Usage

### API Endpoint
```bash
curl -X POST "http://localhost:8000/api/classify" \
     -H "Content-Type: application/json" \
     -d '{
       "text": "Apple Inc. reported strong quarterly earnings",
       "model_type": "bilstm"
     }'
```

### Python Code
```python
from app.services.classifier_service import ClassifierService

classifier = ClassifierService()
result = classifier.classify_text(
    text="Your news text here",
    model_type="bilstm"
)
print(result)
```

## Available Model Types

- `scratch_naive_bayes`: Custom Naive Bayes implementation
- `sklearn_naive_bayes`: Scikit-learn Naive Bayes
- `bilstm`: BiLSTM neural network model

## Categories

The BiLSTM model classifies news into these categories:
- BUSINESS
- ENTERTAINMENT
- POLITICS
- SPORT
- TECH

## Troubleshooting

1. **TensorFlow not found**: Install with `pip install tensorflow`
2. **Model not found**: Ensure BiLSTM model exists at `models/bilstm_classification01/`