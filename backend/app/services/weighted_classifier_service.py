import os
import logging
from typing import Dict, List, Optional
from ..models.weighted_bias_detector import WeightedBiasDetector

logger = logging.getLogger(__name__)

class WeightedClassifierService:
    """Service for weighted bias and aspect classification"""
    
    def __init__(self):
        self.weighted_bias_detector = None
        self._load_models()
    
    def _load_models(self):
        """Load the weighted bias detection model"""
        try:
            # Get the absolute path to the models directory (same pattern as classifier_service.py)
            from pathlib import Path
            base_dir = Path(__file__).parent.parent.parent
            models_dir = base_dir / 'models'
            
            # Path to the weighted model
            weighted_model_path = models_dir / "final_phase3_extraction_model_weighted"
            
            if weighted_model_path.exists() and weighted_model_path.is_dir():
                config_file = weighted_model_path / 'config.json'
                if config_file.exists():
                    self.weighted_bias_detector = WeightedBiasDetector(str(weighted_model_path))
                    logger.info("✅ Weighted bias detector loaded successfully")
                else:
                    logger.warning(f"ℹ️ Weighted model directory exists but no config.json found at {weighted_model_path}")
            else:
                logger.warning(f"ℹ️ Weighted model not found at {weighted_model_path}")
                
        except Exception as e:
            logger.error(f"⚠️ Error loading weighted models: {e}")
            import traceback
            traceback.print_exc()
    
    def classify_bias_weighted(self, text: str) -> Dict:
        """
        Classify bias using weighted model approach
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary with bias and aspect predictions in UI-compatible format
        """
        if not self.weighted_bias_detector:
            return {
                'error': 'Weighted bias detector not available',
                'prediction': 'Unknown',
                'aspect_prediction': 'Unknown'
            }
        
        try:
            result = self.weighted_bias_detector.predict(text)
            
            # Convert bias probabilities from dict to list format for UI compatibility
            bias_probs_list = [
                result['bias_probabilities']['Neutral'],
                result['bias_probabilities']['Slightly Biased'], 
                result['bias_probabilities']['Highly Biased']
            ]
            
            # Return in UI-compatible format
            return {
                'prediction': result['bias_prediction'],
                'confidence': result['bias_confidence'],
                'probabilities': bias_probs_list,
                'aspect_prediction': result['aspect_prediction'],
                'aspect_confidence': result['aspect_confidence'],
                'aspect_probabilities': result['aspect_probabilities'],
                'model_type': 'weighted_multi_head',
                'model_version': 'phase3_weighted'
            }
            
        except Exception as e:
            logger.error(f"Error in weighted bias classification: {e}")
            return {
                'error': f'Classification failed: {str(e)}',
                'prediction': 'Unknown',
                'aspect_prediction': 'Unknown'
            }
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        return {
            'weighted_bias_detector': {
                'loaded': self.weighted_bias_detector is not None,
                'model_type': 'DistilBERT Multi-Head with Class Weights',
                'bias_classes': 3,
                'aspect_classes': 13,
                'features': [
                    'Weighted loss for imbalanced classes',
                    'Multi-task learning',
                    'Bias level prediction',
                    'Aspect type prediction',
                    'Confidence scores',
                    'Probability distributions'
                ]
            }
        }
    
    def compare_predictions(self, text: str, regular_result: Dict) -> Dict:
        """
        Compare weighted model predictions with regular model
        
        Args:
            text: Input text
            regular_result: Results from regular model
            
        Returns:
            Comparison results
        """
        weighted_result = self.classify_bias_weighted(text)
        
        if 'error' in weighted_result:
            return {
                'comparison_available': False,
                'error': weighted_result['error']
            }
        
        return {
            'comparison_available': True,
            'regular_model': {
                'bias': regular_result.get('bias_prediction', 'Unknown'),
                'aspect': regular_result.get('aspect_prediction', 'Unknown'),
                'bias_confidence': regular_result.get('confidence', 0.0),
                'aspect_confidence': regular_result.get('aspect_confidence', 0.0)
            },
            'weighted_model': {
                'bias': weighted_result.get('bias_prediction', 'Unknown'),
                'aspect': weighted_result.get('aspect_prediction', 'Unknown'),
                'bias_confidence': weighted_result.get('bias_confidence', 0.0),
                'aspect_confidence': weighted_result.get('aspect_confidence', 0.0)
            },
            'differences': {
                'bias_changed': regular_result.get('bias_prediction') != weighted_result.get('bias_prediction'),
                'aspect_changed': regular_result.get('aspect_prediction') != weighted_result.get('aspect_prediction'),
                'confidence_improvement': {
                    'bias': weighted_result.get('bias_confidence', 0.0) - regular_result.get('confidence', 0.0),
                    'aspect': weighted_result.get('aspect_confidence', 0.0) - regular_result.get('aspect_confidence', 0.0)
                }
            }
        }