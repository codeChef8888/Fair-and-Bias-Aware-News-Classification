#import numpy as np
from collections import defaultdict
import re
import math
import pickle

class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0, class_weight=None):
        self.alpha = alpha # Laplace smoothing parameter
        self.class_weight = class_weight # 'balanced' or dict of weights
        self.class_counts = defaultdict(int) # Counts of documents per class, using defaultdict(int) automatically initializes counts to 0
        self.word_counts = defaultdict(lambda: defaultdict(int)) # Nested defaultdict for word counts per class, automatically creates a new defaultdict(int) for each word
        self.total_words = defaultdict(int) #count(all words in C)
        self.vocab = set() # set of unique words Here, sets automatically handles duplicates
        
        # Dictionary to store probabilites
        self.priors = {} # Prior Probabilities P(C)
        self.cond_probs = {} # Conditional Probabilities P(word|C)
        self.class_weights = {} # Class weights for imbalance handling

    def tokenize(self, text):
        # Apply preprocessing
        text = text.lower().strip()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        # Extract tokens
        tokens = re.findall(r"\b\w+\b", text)
        return [token for token in tokens if not token.isdigit()]
    
    def fit(self, texts, labels):
        #Reset counts
        self.class_counts.clear()
        self.word_counts.clear()
        self.total_words.clear()
        self.vocab.clear()

        # Count occurences
        # Count documents per class and words per class
        # Build Vocabulary
        for text, label in zip(texts, labels): # iterate over texts and labels simultaneously
            self.class_counts[label] += 1
            for word in self.tokenize(text):
                self.word_counts[word][label] += 1 
                self.total_words[label] += 1
                #self.vocab.add(word)
            

        #self.vocab = set(word for word_counts in self.word_counts.values() for word in word_counts.keys())
        self.vocab = sorted(list(self.word_counts.keys())) # convert set to list and sort it
        
        # Get total no. of documents and vocabulary size
        # Sort vocabulary for consistency
        V = len(self.vocab) # Vocabulary size 
        total_docs = len(texts)  
       
        #print("Vocabulary:", [V])
        # Calculate Probabilites
        

        # Calculate class weights for imbalance handling
        if self.class_weight == 'balanced':
            # Balanced weights: n_samples / (n_classes * class_count)
            n_classes = len(self.class_counts)
            self.class_weights = {c: total_docs / (n_classes * count) 
                                for c, count in self.class_counts.items()}
        elif isinstance(self.class_weight, dict):
            self.class_weights = self.class_weight
        else:
            self.class_weights = {c: 1.0 for c in self.class_counts}
        
        #Prior Probabilities with class weighting
        if self.class_weight:
            # Apply class weights to priors
            weighted_priors = {c: (self.class_counts[c] / total_docs) * self.class_weights[c] 
                             for c in self.class_counts}
            # Normalize weighted priors
            total_weighted = sum(weighted_priors.values())
            self.priors = {c: wp / total_weighted for c, wp in weighted_priors.items()}
        else:
            self.priors = {c: self.class_counts[c] / total_docs for c in self.class_counts}
        
        # Conditional Probabilities with Laplace Smoothing
        # Calculate probability of each word given a class i.e. P(word|class) for each word and class
        self.cond_probs = {c: {} for c in self.class_counts}
        for c in self.class_counts:
            #total_words = sum(self.word_counts[word][c] for word in self.vocab)
            total_words_in_class = self.total_words[c]
            for word in self.vocab:
                # self.cond_probs[c][word] = (self.word_counts[word][c] + self.alpha) / \
                # (total_words + self.alpha * V)
                  
                # Handle words not present in a specific class during training
                # Using Laplace smoothing (alpha) to handle unseen words
                word_count_in_class = self.word_counts.get(word, {}).get(c, 0)

                # P(word|class) = (word_count + alpha) / (total_words + alpha * V)
                self.cond_probs[c][word] = (word_count_in_class + self.alpha) / (self.total_words[c] + self.alpha * V)

       # print("Conditional Probabilities:", [dict(self.total_words),self.priors, self.cond_probs])
    
    # Calculate log probabilites for each class
    # Start with log prior
    # Add log conditional probabilities for each word 
    def predict_proba(self, text):
        words = self.tokenize(text)
        scores = {}
        #print("Words:", [words])
        for c in self.class_counts:
            if c in self.priors:
                score = math.log(self.priors[c])
           
                for word in words:
                    if word in self.vocab and word in self.cond_probs[c]:
                        score += math.log(self.cond_probs[c][word])
                scores[c] = score
            else:
                scores[c] = -math.inf
        # Convert log probabilities to probabilities
        # Subtract max score for numerical stability
        # Normalize probabilities sum to 1 
        if scores:
            max_score = max(scores.values())
            exp_scores = {c: math.exp(s - max_score) for c, s in scores.items()} #for numerical stability
            total = sum(exp_scores.values())
            ans ={ c: s/total for c, s in exp_scores.items()}
            #print("Score:", [max_score, scores])
            #print("Normalized Score:", [exp_scores, ans])
            return {c: s/total for c, s in exp_scores.items()} #Normalized probabilities
            # return max(scores, key=scores.get), scores
        else:   
            return None, {}
    
    # Get probabilities for each class
    # Return class with highest probability
    def predict(self, text):
        probs = self.predict_proba(text)
        # print("Probs:", probs)
        return max(probs.items(), key=lambda x: x[1])[0] #Anonymous function to get probability value from (class, prob) pair
    
    def predict_batch(self, texts):
        """Optimized batch prediction"""
        predictions = []
        for i, text in enumerate(texts):
            if i % 1000 == 0:
                print(f"Processed {i}/{len(texts)} samples")
            predictions.append(self.predict(text))
        return predictions
    
    # Convert model attributes to regular Python Objects
    # Save to file using pickle in binary mode
    def save(self, filepath):
        """Save the trained model to a file"""
        model_data = {
            'alpha': self.alpha,
            'class_weight': self.class_weight,
            'class_counts': dict(self.class_counts),
            'class_weights': self.class_weights,
            'vocab': self.vocab,
            'priors': self.priors,
            'cond_probs': self.cond_probs
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    # Load Model Data from file
    # Create new instance with saved parameters
    # Restore model state
    def evaluate(self, texts, labels):
        """Evaluate model and return accuracy and confusion matrix"""
        print(f"Evaluating on {len(texts)} samples...")
        predictions = []
        
        # Process with progress tracking
        for i, text in enumerate(texts):
            if i % 500 == 0:
                print(f"Evaluation progress: {i}/{len(texts)} ({i/len(texts)*100:.1f}%)")
            predictions.append(self.predict(text))
        
        print("Evaluation completed!")
        
        # Calculate accuracy
        correct = sum(1 for pred, true in zip(predictions, labels) if pred == true)
        accuracy = correct / len(labels)
        
        # Create confusion matrix
        classes = sorted(set(labels))
        confusion_matrix = {true_class: {pred_class: 0 for pred_class in classes} for true_class in classes}
        
        for pred, true in zip(predictions, labels):
            confusion_matrix[true][pred] += 1
            
        return accuracy, confusion_matrix, predictions
    
    @classmethod # Decorator to create Alternative Constructor
    def load(cls, filepath):
        """Load a trained model from a file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls(alpha=model_data['alpha'], 
                   class_weight=model_data.get('class_weight', None))
        model.class_counts = defaultdict(int, model_data['class_counts'])
        model.total_words = defaultdict(int)
        model.class_weights = model_data.get('class_weights', {})
        model.vocab = model_data['vocab']
        model.priors = model_data['priors']
        model.cond_probs = model_data['cond_probs']
        
        return model
