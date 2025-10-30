#!/usr/bin/env python3
import sys
import os
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_bilstm_integration():
    """Test BiLSTM model integration"""
    try:
        from app.services.classifier_service import ClassifierService
        
        # Initialize classifier service
        print("Initializing classifier service...")
        classifier_service = ClassifierService()
        
        # Check available models
        print(f"Available models: {list(classifier_service.models.keys())}")
        
        # Test text
        test_text = "Apple Inc. reported strong quarterly earnings with revenue growth of 15%"
        
        # Test BiLSTM if available
        if 'bilstm' in classifier_service.models:
            print("\nTesting BiLSTM model...")
            result = classifier_service.classify_text(test_text, model_type='bilstm')
            print(f"BiLSTM Result: {result}")
        else:
            print("BiLSTM model not available. Make sure to:")
            print("1. Install TensorFlow: pip install tensorflow")
            print("2. Ensure BiLSTM model exists at: models/bilstm_classification01/")
        
        return True
        
    except Exception as e:
        print(f"Error testing integration: {e}")
        return False

if __name__ == "__main__":
    success = test_bilstm_integration()
    if success:
        print("\nIntegration test completed!")
    else:
        print("\nIntegration test failed!")
        sys.exit(1)