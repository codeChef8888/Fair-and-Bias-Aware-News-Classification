# backend/app/services/classifier_service.py

import pickle

from sklearn.decomposition import TruncatedSVD

from ..models.svm_linear import LinearSvmOvr

from ..models.logistic_regression import LogisticRegressionMultiClass

from ..preprocessing.text_preprocessor import TextPreprocessors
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
        self.svd = TruncatedSVD()
        self.svm_svd = TruncatedSVD()
        # Preprocessor for Naive Bayes
        self.preprocessor = TextPreprocessor()

        # Preprocessor for Logistic/SVM/Sklearn models (TF-IDF based)
        self.textPreprocessor_logistic = TextPreprocessors()
        self.textPreprocessor_svm = TextPreprocessors()
        self.lstm_vectorizer = None

        self.category_aspect_mapping = self._load_aspect_mapping()
        self._load_models()


    def _load_aspect_mapping(self):
        """
        Loads the mapping of news categories to their associated bias aspects.
        """
        # Your provided mapping
        mapping_data = """
        WORLD NEWS,"Nation stereotype, Political, Religious, Perspective, Xenophobia, Geographical, Racial, Selection, Framing, News Media"
        ENTERTAINMENT,"Body-shaming, Music preference, Personality, Gender identity, Homophobia, Transphobia, Gender discrimination, Lookism, Stereotype, Relationship status"
        PARENTING,"Family structure, Gender roles, Socioeconomic discrimination, Lifestyle"
        ARTS & CULTURE,"Hobby, Perspective, Music preference, Stereotype"
        SCIENCE & TECH,"Confirmation, Health-related, Climate change"
        SPORTS,"Hobby, Gender discrimination, National stereotype, Ageism"
        POLITICS,"Political, Socioeconomic discrimination, Racial, Religious, Islamophobia, Xenophobia, Homophobia, Gender discrimination, Transphobia, Framing, Selection, Hate speech, News Media"
        WEIRD NEWS,"Hate speech, Stereotype, Framing"
        ENVIRONMENT,"Climate change, Geographical, Socioeconomic discrimination"
        EDUCATION,"Ableism, Socioeconomic discrimination, Linguistic"
        CRIME,"Criminal record discrimination, Racial, Socioeconomic discrimination"
        HEALTH & WELLNESS,"Body-shaming, Ableism, Health-related, Ageism, Lookism"
        BUSINESS,"Professional, Socioeconomic discrimination, Political, Gender discrimination, Ageism"
        STYLE & BEAUTY,"Body-shaming, Gender identity, Transphobia, Lookism, Lifestyle"
        FOOD,"Lifestyle, Socioeconomic discrimination"
        MEDIA,"News Media, Political, Framing, Selection, Perspective, Hate speech"
        DIVERSITY,"Racial, Gender identity, Sexual orientation, Transphobia, Homophobia, Socioeconomic discrimination"
        LIFESTYLE,"Lifestyle, Body-shaming, Family structure, Relationship status, Socioeconomic discrimination"
        TRAVEL,"Nation stereotype, Xenophobia, Geographical, Perspective"
        RELIGION,"Religious, Islamophobia, Homophobia, Sexual orientation"
        RELATIONSHIPS,"Relationship status, Family structure, Gender discrimination, Sexual orientation"
        """
        
        mapping = {}
        lines = [line.strip() for line in mapping_data.strip().split('\n')]
        
        for line in lines:
            try:
                # Split only on the first comma
                category, aspects_str = line.split(',', 1)
                
                # Clean up category and aspects
                category = category.strip().upper()
                aspects_str = aspects_str.strip().strip('"') # Remove surrounding quotes
                
                # Split aspects and store them in a set for easy comparison
                aspects_set = {aspect.strip() for aspect in aspects_str.split(',')}
                
                mapping[category] = aspects_set
            except ValueError as e:
                print(f"Warning: Could not parse aspect mapping line: {line} - {e}")
                
        return mapping    
    # def _load_models(self):
    #     """Load all trained models"""
    #     model_path = 'models/naive_bayes_model.pkl'
    #     if os.path.exists(model_path):
    #         self.models['naive_bayes'] = MultinomialNaiveBayes.load(model_path)
    #     else:
    #         raise RuntimeError("Trained model not found. Please run train_model.py first.")


    def _load_models(self):

        vectorizer_path_logistic = "models/tfidf_vectorizer_logistic.pkl"
        vectorizer_path_svm = "models/tfidf_vectorizer_svm.pkl"
        svd_path_logistic = "models/svd_transformer_logistic.pkl"
        svd_path_svm = "models/svd_transformer_svm.pkl"

        try:
            if os.path.exists(vectorizer_path_logistic):
                with open(vectorizer_path_logistic, "rb") as f:
                    vectorizer = pickle.load(f)
                self.textPreprocessor_logistic = vectorizer
                print("✅ Loaded TF-IDF vectorizer from file")
            if os.path.exists(vectorizer_path_svm):
                with open(vectorizer_path_svm, "rb") as f:
                    svm_vectorizer = pickle.load(f)
                self.textPreprocessor_svm = svm_vectorizer
                print("✅ Loaded SVM TF-IDF vectorizer from file")
            if os.path.exists(svd_path_logistic):
                with open(svd_path_logistic, "rb") as f:
                    self.svd = pickle.load(f)
                print("✅ Loaded Logistic SVD transformer from file",self.svd)
            if( os.path.exists(svd_path_svm)):
                with open(svd_path_svm, "rb") as f:
                    self.svm_svd = pickle.load(f)
                print("✅ Loaded SVM SVD transformer from file")
            else:
                print("⚠️ svd_transforme.pkl not found")
        except Exception as e:
            print("⚠️ Failed to load TF-IDF preprocessor, using fallback:", e)
            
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
        logistic_regression_model_path = models_dir / 'logistic_custom.pkl'
        # Load Logistic Regression
        if logistic_regression_model_path.exists():
            logistic_model = LogisticRegressionMultiClass.load(str(logistic_regression_model_path))
            self.models['logistic_regression'] = logistic_model
            print("✅ Custom Logistic Regression model loaded with classes:", logistic_model.classes_)
        
        # Load Logistic Regression (Sk Learn) model
        logistic_regression_sklearn_model_path = models_dir / 'logistic_sklearn.pkl'
        if os.path.exists(logistic_regression_sklearn_model_path):
            with open(logistic_regression_sklearn_model_path, 'rb') as f:
                logistic_sklearn_data = pickle.load(f)
                self.models['logistic_regression_sklearn'] = logistic_sklearn_data
                print("✅ Logistic Regression (Sk_Learn) model loaded with classes:", logistic_sklearn_data.classes_)
        
       # Load Custom Linear SVM
        svm_custom_path = models_dir / "svm_custom.pkl"
        if svm_custom_path.exists():
            svm_custom_model = LinearSvmOvr.load(str(svm_custom_path))
            self.models["svm_linear"] = svm_custom_model
            print("✅ Custom SVM model loaded with classes:", svm_custom_model.classes_)


        # Load sklearn SVM
        svm_sklearn_path = models_dir / "svm_sklearn.pkl"
        if svm_sklearn_path.exists():
            with open(svm_sklearn_path, "rb") as f:
                svm_sklearn_model = pickle.load(f)
            self.models["svm_linear_sklearn"] = svm_sklearn_model
            print("✅ sklearn SVM model loaded with classes:", svm_sklearn_model.classes_)

        
        # Load Bias Detection model (optional)
        self.bias_detector = None
        try:
            bias_model_path = models_dir / 'final_phase3_extraction_model'
            print(f"Checking Bias Model Path: {bias_model_path}")
            print(f"Path exists: {bias_model_path.exists()}")
            print(f"Is directory: {bias_model_path.is_dir()}")
            
            if bias_model_path.exists() and bias_model_path.is_dir():
                config_file = bias_model_path / 'config.json'
                print(f"Config file exists: {config_file.exists()}")
                if config_file.exists():
                    print("Loading BiasDetector...")
                    self.bias_detector = BiasDetector(str(bias_model_path))
                    self.models['bias_detector'] = self.bias_detector
                    print("✅ Bias Detection model loaded")
                else:
                    print("ℹ️ Bias detection model directory exists but no config.json found")
            else:
                print("ℹ️ Bias detection model not found - bias detection will be unavailable")
        except Exception as e:
            print(f"⚠️ Failed to load bias detection model: {str(e)}")
            import traceback
            traceback.print_exc()

        
   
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
        textpreprocced = self.textPreprocessor_logistic.transform([text])
        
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
                x_vec = self.textPreprocessor_svm.transform([text])
                # Apply SVD if exists
                if self.svm_svd:
                      x_vec = self.svm_svd.transform(x_vec)
                # Convert to dense if necessary
                if hasattr(x_vec, "toarray"):
                    x_vec = x_vec.toarray()
                
                # Predict
                label = model_data.predict(x_vec)
                prob_array = model_data.predict_proba(x_vec)[0]

                # Map classes to probabilities
                classes = model_data.classes_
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
                x_vec = self.textPreprocessor_svm.transform([text])
                # Apply SVD if exists
                if self.svm_svd:
                      x_vec = self.svm_svd.transform(x_vec)
                # Convert to dense if necessary
                if hasattr(x_vec, "toarray"):
                    x_vec = x_vec.toarray()
                
                

                # Predict
                label = model_data.predict(x_vec)
                prob_array = model_data.predict_proba(x_vec)[0]

                # Map classes to probabilities
                classes = model_data.classes_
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
                x_vec = self.textPreprocessor_logistic.transform([text])

                if self.svd:
                    x_vec = self.svd.transform(x_vec)
                
                # Convert to dense if necessary
                if hasattr(x_vec, "toarray"):
                    x_vec = x_vec.toarray()

                # 2️⃣ Predict
                model = self.models['logistic_regression']
                label = model.predict(x_vec)[0]
                proba_array = model.predict_proba(x_vec)[0]

                # 3️⃣ Map probabilities to class labels
                classes = model.classes_
                prob_dict = {str(cls): float(p) for cls, p in zip(classes, proba_array)}
                confidence = prob_dict.get(str(label), 0.0)

                return {
                    "category": str(label),
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "model_type": "logistic_regression"
                }
            
            elif model_type == 'logistic_regression_sklearn':
                model_data = self.models['logistic_regression_sklearn']  # dict with 'model' and 'preprocessor'
                x_vec = self.textPreprocessor_logistic.transform([text])

                if self.svd:
                    x_vec = self.svd.transform(x_vec)
                
                # Convert to dense if necessary
                if hasattr(x_vec, "toarray"):
                    x_vec = x_vec.toarray()

    
                label = model_data.predict(x_vec)
                prob_array = model_data.predict_proba(x_vec)[0]

                classes = model.classes_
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
    
    def detect_bias(self, text: str, with_aspects: bool = False, top_n: int = 3):
        """
        Detect bias in the given text using the bias detection model.
        
        Args:
            text (str): The text to analyze for bias
            with_aspects (bool): Whether to use the aspect-guided detection mode.
            top_n (int): The number of top categories to use for finding common aspects.

        Returns:
            dict: Bias detection results including prediction, confidence, and probabilities
        """
        print(f"Bias detector status: {self.bias_detector is not None}")
        if not self.bias_detector:
            raise ValueError(
                "Bias detection model not available. "
                "Please ensure the model is trained and dependencies are installed."
            )
        
        try:
            #First predict the categories using scratch naive bayes
            # model = self.models['scratch_naive_bayes']

            # processed_text = self.preprocessor.preprocess_text(text)

            # probs = model.predict_proba(processed_text)
            # label = model.predict(processed_text)
            # confidence = max(probs.values())

            # print("Prob & Label", [label, confidence])

            # result = self.bias_detector.predict_bias(text)
            # print("Bias Detection Result:", result['prediction'], result['confidence'], result['probabilities'])
            # return {
            #     "prediction": result['prediction'],
            #     # "confidence": result['confidence'],
            #     # "probabilities": result['probabilities']
            # }
            target_aspects = None
            
            if with_aspects:
                print("With aspects")
                # --- Aspect-Guided Mode ---
                
                # 1. Classify text to get category probabilities
                # (Using the 'scratch_naive_bayes' model as in your original function)
                model = self.models.get('scratch_naive_bayes')
                if not model:
                    raise ValueError("Scratch Naive Bayes model not found for aspect detection.")
                
                processed_text = self.preprocessor.preprocess_text(text)
                probs = model.predict_proba(processed_text) # This is your {'POLITICS': 0.64, ...} dict
                #print(f"✅ Classified categories with probabilities: {probs}")
                # 2. Get Top N categories
                # Sort probabilities and get the category names of the top N
                sorted_probs = sorted(probs.items(), key=lambda item: item[1], reverse=True)
                top_categories = [category.upper() for category, prob in sorted_probs[:top_n]]
                #print(f"✅ Top {top_n} categories: {top_categories}")
                # 3. Find common (intersecting) aspects
                common_aspects = None
                for category in top_categories:
                    aspect_set = self.category_aspect_mapping.get(category, set())
                    if common_aspects is None:
                        # Initialize with the first category's aspects
                        common_aspects = aspect_set
                    else:
                        # Find the intersection with the next category's aspects
                        common_aspects = common_aspects.intersection(aspect_set)
                #print(f"✅ Common aspects among top categories: {common_aspects}")
                target_aspects = list(common_aspects)
                
                # 4. Fallback: If no common aspects, use aspects from the single best category
                if not target_aspects and top_categories:
                    top_1_category = top_categories[0]
                    target_aspects = list(self.category_aspect_mapping.get(top_1_category, set()))
                print(f"✅ Aspect-guided mode: Using aspects {target_aspects}")
                
                # 5. Call bias detector with aspects
                result = self.bias_detector.predict_bias(text)

            else:
                # --- Standard Mode (No Aspects) ---
                print("ℹ️ Standard mode: No aspects used.")
                result = self.bias_detector.predict_bias(text)
            
            # 6. Return results
            return {
                "prediction": result.get('bias_prediction'),
                "confidence": result.get('bias_confidence'),
                "probabilities": result.get('bias_probabilities'),
                "aspect_prediction": result.get('aspect_prediction'),
                "aspect_confidence": result.get('aspect_confidence'),
                "aspect_probabilities": result.get('aspect_probabilities'),
                "aspects_used": target_aspects if with_aspects else None
            }
        except Exception as e:
            raise RuntimeError(f"Error during bias detection: {str(e)}")
