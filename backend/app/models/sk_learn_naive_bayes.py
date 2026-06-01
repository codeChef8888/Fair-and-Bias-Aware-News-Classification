from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

import pickle

class SklearnNaiveBayes:
    def __init__(self, max_features=50000, alpha=1.0, fit_prior=True, class_weight=None):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.model = MultinomialNB(alpha=alpha, fit_prior=fit_prior, class_prior=None)
        self.class_weight = class_weight
        
    def fit(self, X, y):
        # Transform the text data to TF-IDF features
        X_tfidf = self.vectorizer.fit_transform(X)
        
        # Handle class weighting by setting custom priors
        if self.class_weight == 'balanced':
            from collections import Counter
            import numpy as np
            
            # Calculate balanced class priors
            class_counts = Counter(y)
            total_samples = len(y)
            n_classes = len(class_counts)
            
            # Calculate balanced weights: n_samples / (n_classes * class_count)
            class_weights = {cls: total_samples / (n_classes * count) 
                           for cls, count in class_counts.items()}
            
            # Convert to prior probabilities
            classes = sorted(class_counts.keys())
            weighted_priors = np.array([class_weights[cls] * (class_counts[cls] / total_samples) 
                                      for cls in classes])
            # Normalize to sum to 1
            weighted_priors = weighted_priors / weighted_priors.sum()
            
            # Set custom priors and disable fit_prior
            self.model.set_params(class_prior=weighted_priors, fit_prior=False)
            print(f"Applied balanced class priors: {dict(zip(classes, weighted_priors))}")
        
        # Train the model
        self.model.fit(X_tfidf, y)
        
    def predict(self, X):
        # Transform the text data using the fitted vectorizer
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict(X_tfidf)
    
    def predict_proba(self, X):
        # Transform the text data using the fitted vectorizer
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict_proba(X_tfidf)
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model and print classification report"""
        X_test_tfidf = self.vectorizer.transform(X_test)
        y_pred = self.model.predict(X_test_tfidf)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return accuracy_score(y_test, y_pred)
    
    def save(self, model_path, vectorizer_path):
        # Save both the model and vectorizer
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
    
    @classmethod
    def load(cls, model_path, vectorizer_path):
        instance = cls()
        with open(model_path, 'rb') as f:
            instance.model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            instance.vectorizer = pickle.load(f)
        return instance