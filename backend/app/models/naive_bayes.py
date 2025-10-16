#import numpy as np
from collections import defaultdict
import re
import math
import pickle

class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha # Laplace smoothing parameter
        self.class_counts = defaultdict(int) # Counts of documents per class, using defaultdict(int) automatically initializes counts to 0
        self.word_counts = defaultdict(lambda: defaultdict(int)) # Nested defaultdict for word counts per class, automatically creates a new defaultdict(int) for each word
        self.total_words = defaultdict(int)
        self.vocab = set() # set of unique words Here, sets automatically handles duplicates
        
        # Dictionary to store probabilites
        self.priors = {} # Prior Probabilities P(C)
        self.cond_probs = {} # Conditional Probabilities P(word|C)

    def tokenize(self, text):
        tokens = re.findall(r"\b\w+\b", text.lower())
        return [token for token in tokens if not token.isdigit()]
    
    def fit(self, texts, labels):
        #Reset counts
        self.class_counts.clear()
        self.word_counts.clear()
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
        

        #Prior Probabilities
        # Dictionay comprehension to calculate P(C) for each class
        # P(C) = number of documents in class / total documents
        #self.priors = {c: count/total_docs for c, count in self.class_counts.items()}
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
            exp_scores = {c: math.exp(s - max_score) for c, s in scores.items()}
            total = sum(exp_scores.values())
            ans ={ c: s/total for c, s in exp_scores.items()}
            #print("Score:", [max_score, scores])
            #print("Normalized Score:", [exp_scores, ans])
            return {c: s/total for c, s in exp_scores.items()}
            # return max(scores, key=scores.get), scores
        else:   
            return None, {}
    
    # Get probabilities for each class
    # Return class with highest probability
    def predict(self, text):
        probs = self.predict_proba(text)
        # print("Probs:", probs)
        return max(probs.items(), key=lambda x: x[1])[0] #Anonymous function to get probability value from (class, prob) pair
    
    # Convert model attributes to regular Python Objects
    # Save to file using pickle in binary mode
    def save(self, filepath):
        """Save the trained model to a file"""
        model_data = {
            'alpha': self.alpha,
            'class_counts': dict(self.class_counts),
            'vocab': self.vocab,
            'priors': self.priors,
            'cond_probs': self.cond_probs
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    # Load Model Data from file
    # Create new instance with saved parameters
    # Restore model state
    @classmethod # Decorator to create Alternative Constructor
    def load(cls, filepath):
        """Load a trained model from a file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls(alpha=model_data['alpha'])
        model.class_counts = defaultdict(int, model_data['class_counts'])
        model.vocab = model_data['vocab']
        model.priors = model_data['priors']
        model.cond_probs = model_data['cond_probs']
        
        return model
