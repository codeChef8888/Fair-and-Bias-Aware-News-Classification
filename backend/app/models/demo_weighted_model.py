#!/usr/bin/env python3
"""
Demo script for the weighted bias detection model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weighted_bias_detector import WeightedBiasDetector
import json

def demo_weighted_model():
    """Demonstrate the weighted bias detection model"""
    
    # Sample texts for testing
    test_texts = [
        "The administration's historic new bill was met with an overwhelming show of support yesterday, as thousands of dedicated voters turned out to endorse the comprehensive reforms designed to provide vital relief to families nationwide.",
        
        "A chaotic demonstration of furious agitators paralyzed the capital, attempting to obstruct the passage of the controversial healthcare overhaul. Police struggled to contain the hostile mob.",
        
        "Environmental leaders are hailing the new regulation as a critical step forward in the fight against climate change. The mandate will reduce carbon output by an estimated 30%.",
        
        "Parents are concerned after the school board approved a measure that will mandate the teaching of alternative sexual lifestyles to young children.",
        
        "The new tax credit is designed to benefit the traditional American family—a mother and father raising their children."
    ]
    
    # Initialize the weighted model
    model_path = "./final_phase3_extraction_model_weighted"
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the weighted model first using train_weighted_bias_detector.py")
        return
    
    try:
        detector = WeightedBiasDetector(model_path)
        print("Weighted Bias Detection Model Demo")
        print("=" * 50)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}:")
            print(f"Text: {text[:100]}...")
            print("-" * 30)
            
            result = detector.predict(text)
            
            print(f"Bias Level: {result['bias_prediction']} (confidence: {result['bias_confidence']:.3f})")
            print(f"Aspect Type: {result['aspect_prediction']}")
            print(f"Aspect Description: {result['aspect_description']}")
            print(f"Aspect Confidence: {result['aspect_confidence']:.3f}")
            
            # Show top 3 bias probabilities
            bias_probs = sorted(result['bias_probabilities'].items(), key=lambda x: x[1], reverse=True)
            print("\nTop Bias Probabilities:")
            for label, prob in bias_probs[:3]:
                print(f"  {label}: {prob:.3f}")
            
            # Show top 3 aspect probabilities
            aspect_probs = sorted(result['aspect_probabilities'].items(), key=lambda x: x[1], reverse=True)
            print("\nTop Aspect Probabilities:")
            for label, prob in aspect_probs[:3]:
                print(f"  {label}: {prob:.3f}")
            
            print("=" * 50)
    
    except Exception as e:
        print(f"Error running demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demo_weighted_model()