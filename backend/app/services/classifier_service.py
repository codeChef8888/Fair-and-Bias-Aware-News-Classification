# backend/app/services/classifier_service.py

import pickle
from ..models.naive_bayes import MultinomialNaiveBayes
from ..models.sk_learn_naive_bayes import SklearnNaiveBayes
from ..models.bias_detector import BiasDetector
from ..utils.text_processing import TextPreprocessor
import os
from pathlib import Path
import os
import tensorflow as tf
from app.models.lstm_model import VectorizedLSTMCell

class ClassifierService:
    def __init__(self):
        categories = ['alt.atheism', 'talk.religion.misc', 'comp.graphics', 'sci.space']
        self.category_names = categories

        self.models = {}
        self.preprocessor = TextPreprocessor()
        self._load_models()
        
    # def _load_models(self):
    #     """Load all trained models"""
    #     model_path = 'models/naive_bayes_model.pkl'
    #     if os.path.exists(model_path):
    #         self.models['naive_bayes'] = MultinomialNaiveBayes.load(model_path)
    #     else:
    #         raise RuntimeError("Trained model not found. Please run train_model.py first.")

    def _load_models(self):
        """Load all trained models"""
        # Get the absolute path to the models directory
        base_dir = Path(__file__).parent.parent.parent
        models_dir = base_dir / 'models'
        
        # Load scratch implementation
        scratch_model_path = models_dir / 'scratch_naive_bayes_model.pkl'
        if scratch_model_path.exists():
            self.models['scratch_naive_bayes'] = MultinomialNaiveBayes.load(str(scratch_model_path))
        
        # Load scikit-learn implementation
        sklearn_model_path = models_dir / 'sklearn_naive_bayes_model.pkl'
        sklearn_vectorizer_path = models_dir / 'tfidf_vectorizer.pkl'
        if sklearn_model_path.exists() and sklearn_vectorizer_path.exists():
            self.models['sklearn_naive_bayes'] = SklearnNaiveBayes.load(
                str(sklearn_model_path),
                str(sklearn_vectorizer_path)
            )
        
        # Load Logistic Regression model
        logistic_regression_model_path = models_dir / 'logistic_regression.pkl'
        # Load Logistic Regression
        if os.path.exists(logistic_regression_model_path):
            with open(logistic_regression_model_path, 'rb') as f:
                logistic_data = pickle.load(f)
                self.models['logistic_regression'] = logistic_data
                print("✅ Logistic Regression model loaded with classes:", logistic_data['model'].classes_)
        
        # Load Logistic Regression (Sk Learn) model
        logistic_regression_sklearn_model_path = models_dir / 'logistic_regression_sklearn.pkl'
        if os.path.exists(logistic_regression_sklearn_model_path):
            with open(logistic_regression_sklearn_model_path, 'rb') as f:
                logistic_sklearn_data = pickle.load(f)
                self.models['logistic_regression_sklearn'] = logistic_sklearn_data
                print("✅ Logistic Regression (Sk_Learn) model loaded with classes:", logistic_sklearn_data['model'].classes_)
        
        # Load SVM Linear model
        svm_linear_model_path = models_dir / 'svm_linear.pkl'
        if os.path.exists(svm_linear_model_path):
            with open(svm_linear_model_path, 'rb') as f:
                svm_data = pickle.load(f)
                self.models['svm_linear'] = svm_data
                print("✅ SVM Linear model loaded with classes:", svm_data['model'].classes_)
        
        # Load SVM Linear (Sk_Learn) model
        svm_linear_sklearn_model_path = models_dir / 'svm_linear_sklearn.pkl'
        if os.path.exists(svm_linear_sklearn_model_path):
            with open(svm_linear_sklearn_model_path, 'rb') as f:
                svm_sklearn_data = pickle.load(f)
                self.models['svm_linear_sklearn'] = svm_sklearn_data
                print("✅ SVM Linear (Sk_Learn) model loaded with classes:", svm_sklearn_data['model'].classes_)
        
        # Load Bias Detection model (optional)
        self.bias_detector = None
        try:
            bias_model_path = models_dir / 'bias_detector_model'
            print("Checking Bias Model Path",bias_model_path)
            if bias_model_path.exists() and bias_model_path.is_dir():
                # Check if the directory contains model files
                config_file = bias_model_path / 'config.json'
                if config_file.exists():
                    self.bias_detector = BiasDetector(str(bias_model_path))
                    self.models['bias_detector'] = self.bias_detector
                    print("✅ Bias Detection model loaded")
                else:
                    print("ℹ️ Bias detection model directory exists but no config.json found")
            else:
                print("ℹ️ Bias detection model not found - bias detection will be unavailable")
        except ImportError as e:
            print(f"⚠️ Bias detection dependencies missing: {str(e)}")
            print("Install with: pip install protobuf torch transformers")
        except Exception as e:
            print(f"⚠️ Failed to load bias detection model: {str(e)}")

        
   
        # LSTM Custom model
        lstm_custom_model_path = models_dir / 'saved_lstm_model.keras'
        if lstm_custom_model_path.exists():
                self.models['lstm_custom'] = tf.keras.models.load_model(str(lstm_custom_model_path))
                vocab_path = models_dir / "vocab.npy"
                classes_path = models_dir / "classes.npy"
                if vocab_path.exists() and classes_path.exists():
                    import numpy as np
                    self.models['lstm_vocab'] = np.load(vocab_path, allow_pickle=True)
                    self.models['lstm_classes'] = np.load(classes_path, allow_pickle=True)
                    print("✅ LSTM Custom model loaded")

        # Check if at least one classification model is loaded
        classification_models = {k: v for k, v in self.models.items() if k != 'bias_detector'}
        if not classification_models:
            raise RuntimeError(
                "No trained classification models found. Please run training scripts first:\n"
                "1. For scratch implementation: python -m app.models.train_model\n"
                "2. For scikit-learn implementation: python -m app.models.train_sk_learn_naive_bayes"
            )
                    
    # def classify_text(self, text: str, model_type: str = "scratch_naive_bayes"):
    #     if model_type not in self.models:
    #         raise ValueError(f"Unknown model type: {model_type}")
    #     print("Text", model_type)    
    #     model = self.models[model_type]
    #     probs = model.predict_proba(text)
    #     label = model.predict(text)
    #     confidence = max(probs.values())
    #     #print("Prob & Label", [label, confidence])
        

            
    #     return {
    #         "category": label,
    #         # "probabilities": probs,
    #         "confidence": confidence
    #     }
    def classify_text(self, text: str, model_type: str = "sklearn_naive_bayes"):
        """
        Classify text using the specified model.
        
        Args:
            text (str): The text to classify
            model_type (str): The type of model to use ('scratch_naive_bayes' or 'sklearn_naive_bayes')
            
        Returns:
            dict: Classification results including category, confidence, and probabilities
        """
        if model_type not in self.models:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available models: {list(self.models.keys())}"
            )
            
        # Preprocess the text
        processed_text = self.preprocessor.preprocess_text(text)
        
        model = self.models[model_type]
        
        try:
            if model_type == 'scratch_naive_bayes':
                probs = model.predict_proba(processed_text)
                label = model.predict(processed_text)
                confidence = max(probs.values())
                
                return {
                    "category": label,
                    "confidence": confidence,
                    "probabilities": probs,
                    "model_type": model_type
                }
            
            elif model_type == 'svm_linear':
                model_data = self.models['svm_linear']  # dict with 'model', 'preprocessor', optional 'svd'

                # Transform text
                x_vec = model_data['preprocessor'].transform([text])

                # Apply SVD if exists
                if 'svd' in model_data:
                    x_vec = model_data['svd'].transform(x_vec)

                # Predict
                label = model_data['model'].predict(x_vec)
                prob_array = model_data['model'].predict_proba(x_vec)[0]

                # Map classes to probabilities
                classes = model_data['model'].classes_
                prob_dict = {str(cls): float(p) for cls, p in zip(classes, prob_array)}

                # Top category and confidence
                category = str(label[0])
                confidence = prob_dict.get(category, 0.0)
                print('prob dict', prob_dict)
                return {
                    "category": category,
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "model_type": model_type
                }
            
            elif model_type == 'svm_linear_sklearn':
                model_data = self.models['svm_linear_sklearn']  # dict with 'model', 'preprocessor', optional 'svd'

                # Transform text
                x_vec = model_data['preprocessor'].transform([text])

                # Apply SVD if exists
                if 'svd' in model_data:
                    x_vec = model_data['svd'].transform(x_vec)

                # Predict
                label = model_data['model'].predict(x_vec)
                prob_array = model_data['model'].predict_proba(x_vec)[0]

                # Map classes to probabilities
                classes = model_data['model'].classes_
                prob_dict = {str(cls): float(p) for cls, p in zip(classes, prob_array)}

                # Top category and confidence
                category = str(label[0])
                confidence = prob_dict.get(category, 0.0)
                print('prob dict', prob_dict)
                return {
                    "category": category,
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "model_type": model_type
                }

            elif model_type == 'logistic_regression':
                model_data = self.models['logistic_regression']  # dict with 'model' and 'preprocessor'
                x_vec = model_data['preprocessor'].transform([text])
                if model_data.get('svd') is not None:
                    x_vec = model_data['svd'].transform(x_vec)
    
                label = model_data['model'].predict(x_vec)
                prob_array = model_data['model'].predict_proba(x_vec)[0]
                classes = model_data['model'].classes_

                prob_dict = {str(cls): float(p) for cls, p in zip(classes, prob_array)}
                category = str(label[0])
                confidence = prob_dict.get(category, 0.0)
                print(prob_dict)

                return {
                    "category": category,
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "model_type": model_type
                }   
            
            elif model_type == 'logistic_regression_sklearn':
                model_data = self.models['logistic_regression_sklearn']  # dict with 'model' and 'preprocessor'
                x_vec = model_data['preprocessor'].transform([text])
                if model_data.get('svd') is not None:
                    x_vec = model_data['svd'].transform(x_vec)
    
                label = model_data['model'].predict(x_vec)
                prob_array = model_data['model'].predict_proba(x_vec)[0]
                classes = model_data['model'].classes_

                prob_dict = {str(cls): float(p) for cls, p in zip(classes, prob_array)}
                category = str(label[0])
                confidence = prob_dict.get(category, 0.0)
                print(prob_dict)

                return {
                    "category": category,
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "model_type": model_type
                }
            
            elif model_type == 'lstm_custom':
                from tensorflow.keras.layers import TextVectorization
                import numpy as np

                vectorizer = TextVectorization(max_tokens=len(self.models['lstm_vocab']),
                                               output_sequence_length=60)
                vectorizer.set_vocabulary(list(self.models['lstm_vocab']))
                text = tf.strings.lower(text)
                text = tf.strings.regex_replace(text, r'[^a-zA-Z0-9\s-]', '')
                text = tf.strings.regex_replace(text, r'\s+', ' ')
                text = tf.strings.strip(text)
                x_vec = vectorizer([text])
                pred_probs = model.predict(x_vec)[0]
                classes = self.models['lstm_classes']
                prob_dict = {str(cls): float(p) for cls, p in zip(classes, pred_probs)}
                category = str(classes[np.argmax(pred_probs)])
                confidence = float(max(pred_probs))
                print('LSTM prob dict', prob_dict)
                return {"category": category, "confidence": confidence, "probabilities": prob_dict, "model_type": model_type}

                
        
            # --- Scikit-learn Naive Bayes ---
            else:
                print("Scikit-learn Naive Bayes classification")
                prediction = model.predict([processed_text])
                probabilities = model.predict_proba([processed_text])[0]
                return {
                    "category": prediction[0],
                    "confidence": float(max(probabilities)),
                    "probabilities": dict(zip(model.model.classes_, probabilities)),
                    "model_type": model_type
                }
        
        except Exception as e:
            raise RuntimeError(f"Error during classification with {model_type}: {str(e)}")
    
    def detect_bias(self, text: str):
        """
        Detect bias in the given text using the bias detection model.
        
        Args:
            text (str): The text to analyze for bias
            
        Returns:
            dict: Bias detection results including prediction, confidence, and probabilities
        """
        if not self.bias_detector:
            raise ValueError(
                "Bias detection model not available. "
                "Please ensure the model is trained and dependencies are installed."
            )
        
        try:
            #First predict the categories using scratch naive bayes
            model = self.models['scratch_naive_bayes']

            processed_text = self.preprocessor.preprocess_text(text)

            probs = model.predict_proba(processed_text)
            label = model.predict(processed_text)
            confidence = max(probs.values())

            print("Prob & Label", [label, confidence])

            result = self.bias_detector.predict_bias(text)
            print("Bias Detection Result:", result['prediction'], result['confidence'], result['probabilities'])
            return {
                "prediction": result['prediction'],
                # "confidence": result['confidence'],
                # "probabilities": result['probabilities']
            }
        except Exception as e:
            raise RuntimeError(f"Error during bias detection: {str(e)}")
