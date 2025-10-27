# backend/app/models/svm_linear.py

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from typing import Optional, Dict
import pickle
from collections import defaultdict

class LinearSvmOvr:
    """
    One-vs-Rest Linear SVM with optional class weighting, probability prediction via calibration,
    and support for sparse matrices.
    """
    def __init__(self, C: float = 1.0, n_iters: int = 1000, batch_size: int = 128,
                 verbose: bool = True, early_stopping: bool = True, patience: int = 100,
                 class_weights: Optional[Dict[str, float]] = None):
        self.C = C
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.verbose = verbose
        self.early_stopping = early_stopping
        self.patience = patience
        self.class_weights = class_weights
        self.models = {}          # class_name -> (LinearSVC + CalibratedClassifierCV)
        self.classes_ = None

    def fit(self, X, y, X_val=None, y_val=None):
        self.classes_ = np.unique(y)
        for cls in self.classes_:
            if self.verbose:
                print(f"🧩 Training classifier for class '{cls}'")

            sample_weight = None
            if self.class_weights and cls in self.class_weights:
                # Weight +1 for this class
                sample_weight = np.where(y == cls, self.class_weights[cls], 1.0)

            # Train LinearSVC
            svc = LinearSVC(C=self.C, max_iter=self.n_iters, class_weight='balanced')
            svc.fit(X, np.where(y == cls, 1, 0), sample_weight=sample_weight)

            # Probability calibration using validation set if provided
            if X_val is not None and y_val is not None:
                calibrated = CalibratedClassifierCV(svc)
                calibrated.fit(X_val, np.where(y_val == cls, 1, 0))
                self.models[cls] = calibrated
            else:
                self.models[cls] = svc

    def predict_proba(self, X):
        # Returns a probability matrix (n_samples, n_classes)
        prob_matrix = np.zeros((X.shape[0], len(self.classes_)))
        for i, cls in enumerate(self.classes_):
            model = self.models[cls]
            if hasattr(model, 'predict_proba'):
                prob_matrix[:, i] = model.predict_proba(X)[:, 1]
            else:
                scores = model.decision_function(X)
                prob_matrix[:, i] = 1 / (1 + np.exp(-scores))  # Sigmoid approx
        # Normalize
        prob_matrix /= prob_matrix.sum(axis=1, keepdims=True)
        return prob_matrix

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.array([self.classes_[i] for i in np.argmax(probs, axis=1)])

    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'classes_': self.classes_,
                'C': self.C,
                'n_iters': self.n_iters,
                'batch_size': self.batch_size
            }, f)

    @classmethod
    def load(cls, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        model = cls(C=data['C'], n_iters=data['n_iters'], batch_size=data['batch_size'])
        model.models = data['models']
        model.classes_ = data['classes_']
        return model
