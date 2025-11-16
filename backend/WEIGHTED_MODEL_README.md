# Weighted Class Bias Detection Model

This directory contains the implementation of a weighted class approach for bias and aspect detection using a multi-head DistilBERT model. The weighted approach addresses class imbalance issues in the training data.

## Key Features

- **Multi-head Architecture**: Two classification heads for bias level and aspect type prediction
- **Weighted Loss Function**: Uses class weights to handle imbalanced training data
- **12 Super-Categories**: Consolidated aspect categories for better classification
- **Confidence Scores**: Provides probability distributions for both predictions

## Model Architecture

The `DistilBertForMultiTaskExtractionWeighted` model includes:

- **Head A**: Bias Level Classification (3 classes)
  - Neutral
  - Slightly Biased  
  - Highly Biased

- **Head B**: Aspect Type Classification (12 super-categories)
  - appearance_health_bias
  - climate_change_bias
  - confirmation_bias
  - gender_sexuality_bias
  - group_identity_bias
  - hate_speech
  - linguistic_bias
  - media_framing_bias
  - personal_lifestyle_bias
  - political_bias
  - socioeconomic_age_bias
  - none/other

## Files Structure

```
backend/app/models/
├── weighted_bias_detector.py          # Main model class
├── train_weighted_bias_detector.py    # Training script
└── demo_weighted_model.py             # Demo script

backend/app/services/
└── weighted_classifier_service.py     # Service layer
```

## Training the Model

1. **Prepare Data**: Ensure you have the `smart_sample_dataset_phase3` dataset
2. **Run Training**:
   ```python
   from app.models.train_weighted_bias_detector import train_weighted_model
   train_weighted_model()
   ```

3. **Training Parameters**:
   - Dataset: 50k training samples, 10k validation
   - Epochs: 10 (with early stopping)
   - Batch Size: 16
   - Learning Rate: 2e-5
   - Class Weights: Automatically calculated using sklearn's 'balanced' approach

## Using the Model

### Direct Usage
```python
from app.models.weighted_bias_detector import WeightedBiasDetector

detector = WeightedBiasDetector("./final_phase3_extraction_model_weighted")
result = detector.predict("Your text here")

print(f"Bias: {result['bias_prediction']} ({result['bias_confidence']:.3f})")
print(f"Aspect: {result['aspect_prediction']} ({result['aspect_confidence']:.3f})")
```

### API Endpoints

#### 1. Weighted Bias Detection
```bash
POST /api/detect-bias-weighted
{
  "text": "Your text to analyze"
}
```

Response:
```json
{
  "bias_prediction": "Slightly Biased",
  "bias_confidence": 0.85,
  "bias_probabilities": {...},
  "aspect_prediction": "political_bias",
  "aspect_description": "Political ideology or party bias",
  "aspect_confidence": 0.72,
  "aspect_probabilities": {...},
  "model_type": "weighted_multi_head",
  "model_version": "phase3_weighted"
}
```

#### 2. Model Comparison
```bash
POST /api/compare-models
{
  "text": "Your text to analyze"
}
```

Response:
```json
{
  "comparison_available": true,
  "regular_model": {
    "bias": "Neutral",
    "aspect": "confirmation_bias",
    "bias_confidence": 0.65,
    "aspect_confidence": 0.58
  },
  "weighted_model": {
    "bias": "Slightly Biased", 
    "aspect": "political_bias",
    "bias_confidence": 0.78,
    "aspect_confidence": 0.72
  },
  "differences": {
    "bias_changed": true,
    "aspect_changed": true,
    "confidence_improvement": {
      "bias": 0.13,
      "aspect": 0.14
    }
  }
}
```

#### 3. Model Information
```bash
GET /api/model-info
```

## Key Improvements

### 1. Class Weighting
- Automatically calculates inverse frequency weights
- Addresses imbalanced training data
- Improves minority class detection

### 2. Super-Categories
- Reduces 37 original aspects to 12 meaningful categories
- Better generalization and reduced overfitting
- More interpretable results

### 3. Enhanced Confidence
- Provides probability distributions
- Better uncertainty quantification
- Enables threshold-based filtering

## Performance Expectations

The weighted model typically shows:
- **Improved minority class recall**: Better detection of underrepresented bias types
- **Balanced precision**: More consistent performance across all classes
- **Higher confidence scores**: More reliable probability estimates
- **Better generalization**: Reduced overfitting on majority classes

## Demo Script

Run the demo to test the model:
```bash
cd backend/app/models
python demo_weighted_model.py
```

## Integration Notes

The weighted model is designed to work alongside the regular model, allowing for:
- A/B testing between approaches
- Ensemble predictions
- Performance comparison
- Gradual migration strategies

## Troubleshooting

1. **Model not found**: Ensure the weighted model is trained and saved to the correct path
2. **CUDA errors**: Check GPU availability and memory
3. **Import errors**: Verify all dependencies are installed
4. **Performance issues**: Consider reducing batch size or using CPU inference

## Future Enhancements

- Dynamic weight adjustment based on validation performance
- Multi-task loss balancing
- Focal loss implementation for extreme imbalance
- Active learning for difficult examples