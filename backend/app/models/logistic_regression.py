import numpy as np
from scipy.sparse import issparse

class LogisticRegressionMultiClass:
    """
    Multiclass Logistic Regression with mini-batch SGD, softmax, L2 regularization,
    validation-based early stopping, and history tracking.
    """

    def __init__(self, 
                 learning_rate=0.1, 
                 n_iters=1000, 
                 batch_size=1024, 
                 l2_lambda=0.01, 
                 class_weight=None, 
                 early_stop_patience=50,
                 verbose=True):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.class_weight = class_weight or {}
        self.early_stop_patience = early_stop_patience
        self.verbose = verbose
        
        self.W = None
        self.b = None
        self.classes_ = None
        self.history = []  # track loss history

    def softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return expZ / expZ.sum(axis=1, keepdims=True)

    def _one_hot(self, y):
        Y_onehot = (y[:, None] == self.classes_[None, :]).astype(float)
        if self.class_weight:
            for idx, c in enumerate(self.classes_):
                Y_onehot[:, idx] *= self.class_weight.get(c, 1.0)
        return Y_onehot

    def fit(self, X, y, X_val=None, y_val=None):
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # Initialize weights
        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)

        Y_onehot = self._one_hot(y)

        best_val_loss = np.inf
        no_improve_count = 0

        for it in range(self.n_iters):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                X_batch = X[batch_idx]
                Y_batch = Y_onehot[batch_idx]

                Z = X_batch.dot(self.W) + self.b if not issparse(X_batch) else X_batch.dot(self.W) + self.b
                Y_hat = self.softmax(Z)

                # Gradients with L2 regularization
                dW = (X_batch.T.dot(Y_hat - Y_batch) / len(batch_idx)) + self.l2_lambda * self.W
                db = np.mean(Y_hat - Y_batch, axis=0)

                self.W -= self.learning_rate * dW
                self.b -= self.learning_rate * db

            # Full dataset training loss
            Z_train = X.dot(self.W) + self.b if not issparse(X) else X.dot(self.W) + self.b
            Y_hat_train = self.softmax(Z_train)
            eps = 1e-12
            train_loss = -np.mean(np.sum(Y_onehot * np.log(np.clip(Y_hat_train, eps, 1.0)), axis=1))
            train_loss += 0.5 * self.l2_lambda * np.sum(self.W ** 2)

            val_loss = None
            if X_val is not None and y_val is not None:
                Y_val_onehot = self._one_hot(y_val)
                Z_val = X_val.dot(self.W) + self.b if not issparse(X_val) else X_val.dot(self.W) + self.b
                Y_hat_val = self.softmax(Z_val)
                val_loss = -np.mean(np.sum(Y_val_onehot * np.log(np.clip(Y_hat_val, eps, 1.0)), axis=1))
                val_loss += 0.5 * self.l2_lambda * np.sum(self.W ** 2)

            self.history.append({
                'iteration': it + 1,
                'train_loss': train_loss,
                'val_loss': val_loss
            })

            # Verbose logging
            if self.verbose and (it % 10 == 0 or it == self.n_iters - 1):
                msg = f"Iter {it+1}/{self.n_iters}, Train Loss: {train_loss:.4f}"
                if val_loss is not None:
                    msg += f", Val Loss: {val_loss:.4f}"
                print(msg)

            # Early stopping based on validation loss
            if val_loss is not None:
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                if no_improve_count >= self.early_stop_patience:
                    if self.verbose:
                        print(f"⏹ Early stopping at iteration {it+1}, best val loss: {best_val_loss:.4f}")
                    break

    def predict_proba(self, X):
        Z = X.dot(self.W) + self.b if not issparse(X) else X.dot(self.W) + self.b
        return self.softmax(Z)

    def predict(self, X):
        Y_hat = self.predict_proba(X)
        indices = np.argmax(Y_hat, axis=1)
        return np.array([self.classes_[i] for i in indices])

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)